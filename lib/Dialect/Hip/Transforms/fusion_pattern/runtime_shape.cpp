/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- runtime_shape.cpp - prove two tensors share their runtime extents --===//

#include "runtime_shape.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

#include "llvm/ADT/Sequence.h"
#include "llvm/Support/MathExtras.h"

#include <limits>
#include <optional>

namespace hip {
namespace fusion_transform {
namespace {

// One dynamic axis after projection producers have been followed. The
// runtime extent is `offset` plus the static size, the extent of axis `dim`
// of `value`, or the scalar `value` itself (dim == -1).
struct Extent {
  bool isStatic = false;
  int64_t staticSize = 0;
  mlir::Value value;
  int64_t dim = 0;
  int64_t offset = 0;

  bool operator==(const Extent &other) const {
    if (isStatic || other.isStatic)
      return isStatic && other.isStatic &&
             static_cast<uint64_t>(staticSize) +
                     static_cast<uint64_t>(offset) ==
                 static_cast<uint64_t>(other.staticSize) +
                     static_cast<uint64_t>(other.offset);
    return value == other.value && dim == other.dim && offset == other.offset;
  }
};

// offset += delta, or false when the sum leaves int64_t.
bool addOffset(int64_t &offset, int64_t delta) {
  int64_t sum = 0;
  if (llvm::AddOverflow(offset, delta, sum))
    return false;
  offset = sum;
  return true;
}

// Follow one matmul-like result axis to the operand axis that supplies it.
// A static result is returned directly. std::nullopt means this op does not
// reveal the axis, so the caller keeps the op result as the extent.
std::optional<Extent> stepProjection(mlir::Operation *op, int64_t outDim) {
  if (op->getNumResults() == 0)
    return std::nullopt;
  auto mapMatmul = [&](mlir::Value a, mlir::Value b, int64_t transA,
                       int64_t transB,
                       int64_t resultRank) -> std::optional<Extent> {
    auto aType = mlir::dyn_cast<mlir::RankedTensorType>(a.getType());
    auto bType = mlir::dyn_cast<mlir::RankedTensorType>(b.getType());
    if (!aType || !bType || aType.getRank() < 2 || bType.getRank() < 2)
      return std::nullopt;
    int64_t aRank = aType.getRank();
    int64_t bRank = bType.getRank();
    int64_t batchRank = std::max(aRank - 2, bRank - 2);
    int64_t outRank = batchRank + 2;
    if (outDim < 0 || outDim >= outRank || outRank != resultRank)
      return std::nullopt;

    if (outDim + 2 == outRank) {
      int64_t aDim = transA ? aRank - 1 : aRank - 2;
      return Extent{false, 0, a, aDim};
    }
    if (outDim + 1 == outRank) {
      int64_t bDim = transB ? bRank - 2 : bRank - 1;
      return Extent{false, 0, b, bDim};
    }

    // A batch axis broadcasts: the result takes one operand's extent only
    // when the other operand lacks the axis or is statically 1 there. Two
    // dynamic axes may be 1 and 2 at runtime, so neither one is the result.
    int64_t aPad = batchRank - (aRank - 2);
    int64_t bPad = batchRank - (bRank - 2);
    int64_t aExtent =
        outDim < aPad ? 1
                      : aType.getDimSize(static_cast<unsigned>(outDim - aPad));
    int64_t bExtent =
        outDim < bPad ? 1
                      : bType.getDimSize(static_cast<unsigned>(outDim - bPad));
    for (int64_t extent : {aExtent, bExtent})
      if (!mlir::ShapedType::isDynamic(extent) && extent != 1)
        return Extent{true, extent, {}, 0};
    if (bExtent == 1 && outDim >= aPad)
      return Extent{false, 0, a, outDim - aPad};
    if (aExtent == 1 && outDim >= bPad)
      return Extent{false, 0, b, outDim - bPad};
    return std::nullopt;
  };

  auto resultType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!resultType)
    return std::nullopt;
  int64_t resultRank = resultType.getRank();

  if (auto matmul = mlir::dyn_cast<mlir::hip::MatmulOp>(op))
    return mapMatmul(matmul.getA(), matmul.getB(), matmul.getTransA(),
                     matmul.getTransB(), resultRank);
  if (auto qmatmul = mlir::dyn_cast<mlir::hip::QMatMulOp>(op))
    return mapMatmul(qmatmul.getA(), qmatmul.getB(), qmatmul.getTransA(),
                     qmatmul.getTransB(), resultRank);
  if (auto nbits = mlir::dyn_cast<mlir::hip::MatMulNBitsOp>(op)) {
    auto aType = mlir::dyn_cast<mlir::RankedTensorType>(nbits.getA().getType());
    if (!aType || aType.getRank() != resultRank || outDim < 0 ||
        outDim >= resultRank)
      return std::nullopt;
    // The trailing axis is the N attribute, not A's contraction axis.
    if (outDim + 1 == resultRank)
      return Extent{true, static_cast<int64_t>(nbits.getN()), {}, 0};
    return Extent{false, 0, nbits.getA(), outDim};
  }
  return std::nullopt;
}

// Follow casts, projections and explicit destination extents through the
// gated-normalization graph. Keep the walk bounded; unsupported or cyclic
// provenance must decline rather than assume equal dynamic dimensions.
constexpr int kMaxExtentHops = 32;

// A declared size is a constant, an existing tensor dimension, or a scalar
// SSA value, plus a constant. A padded or windowed result is sized as its
// input extent plus or minus constants, so `x + c`, `c + x`, `x - c` and
// `x / 1` are peeled into the offset. No other arithmetic equivalence is
// assumed.
std::optional<Extent> shapeSizeExtent(mlir::OpFoldResult size) {
  if (auto constant = mlir::getConstantIntValue(size))
    return Extent{true, *constant, {}, 0};
  auto value = mlir::dyn_cast<mlir::Value>(size);
  if (!value)
    return std::nullopt;
  int64_t offset = 0;
  for (int hop = 0; hop < kMaxExtentHops; ++hop) {
    if (auto add = value.getDefiningOp<mlir::arith::AddIOp>()) {
      std::optional<int64_t> rhs = mlir::getConstantIntValue(add.getRhs());
      std::optional<int64_t> lhs = mlir::getConstantIntValue(add.getLhs());
      if ((rhs || lhs) && addOffset(offset, rhs ? *rhs : *lhs)) {
        value = rhs ? add.getLhs() : add.getRhs();
        continue;
      }
    }
    if (auto sub = value.getDefiningOp<mlir::arith::SubIOp>()) {
      std::optional<int64_t> rhs = mlir::getConstantIntValue(sub.getRhs());
      // -INT64_MIN does not exist; that subtraction stays opaque.
      if (rhs && *rhs != std::numeric_limits<int64_t>::min() &&
          addOffset(offset, -*rhs)) {
        value = sub.getLhs();
        continue;
      }
    }
    if (auto div = value.getDefiningOp<mlir::arith::DivSIOp>()) {
      if (mlir::getConstantIntValue(div.getRhs()) == 1) {
        value = div.getLhs();
        continue;
      }
    }
    if (auto cast = value.getDefiningOp<mlir::arith::IndexCastOp>()) {
      // Only peel the 64-bit index/integer bridge used by shape reification.
      // A narrower integer can truncate an extent and is not equivalent.
      auto integer = mlir::dyn_cast<mlir::IntegerType>(
          cast.getIn().getType().isIndex() ? cast.getType()
                                           : cast.getIn().getType());
      if (integer && integer.getWidth() == 64) {
        value = cast.getIn();
        continue;
      }
    }
    if (auto query = value.getDefiningOp<mlir::tensor::DimOp>())
      if (auto index = query.getConstantIndex())
        return Extent{false, 0, query.getSource(), *index, offset};
    return Extent{false, 0, value, -1, offset};
  }
  return std::nullopt;
}

// Keep every proven anchor, so two branches can meet at a local shared input
// without having to reach the beginning of an arbitrarily deep residual graph.
llvm::SmallVector<Extent> traceExtents(mlir::Value value, int64_t dim) {
  llvm::SmallVector<Extent> extents;
  mlir::Value current = value;
  int64_t axis = dim;
  // The traced extent is `offset` plus the extent of `current` on `axis`.
  int64_t offset = 0;
  for (int hop = 0; hop < kMaxExtentHops; ++hop) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(current.getType());
    if (!type || axis < 0 || axis >= type.getRank())
      break;
    if (!type.isDynamicDim(static_cast<unsigned>(axis))) {
      extents.push_back(Extent{true, type.getDimSize(axis), {}, 0, offset});
      break;
    }
    extents.push_back(Extent{false, 0, current, axis, offset});
    mlir::Operation *def = current.getDefiningOp();
    if (!def)
      break;
    if (auto cast = mlir::dyn_cast<mlir::tensor::CastOp>(def)) {
      current = cast.getSource();
      continue;
    }
    if (auto cast = mlir::dyn_cast<mlir::hip::CastOp>(def)) {
      current = cast.getInput();
      continue;
    }
    if (std::optional<Extent> stepped = stepProjection(def, axis)) {
      if (stepped->isStatic) {
        stepped->offset = offset;
        extents.push_back(*stepped);
        break;
      }
      current = stepped->value;
      axis = stepped->dim;
      continue;
    }
    if (auto dps = mlir::dyn_cast<mlir::DestinationStyleOpInterface>(def)) {
      if (auto result = mlir::dyn_cast<mlir::OpResult>(current)) {
        current = dps.getTiedOpOperand(result)->get();
        continue;
      }
    }
    if (auto collapse = mlir::dyn_cast<mlir::tensor::CollapseShapeOp>(def)) {
      auto groups = collapse.getReassociationIndices();
      // A singleton reassociation preserves this axis. Merged dynamic axes
      // require a product proof and are deliberately left unsupported.
      if (groups[axis].size() != 1)
        break;
      current = collapse.getSrc();
      axis = groups[axis].front();
      continue;
    }
    std::optional<Extent> sizeExtent;
    if (auto expand = mlir::dyn_cast<mlir::tensor::ExpandShapeOp>(def)) {
      sizeExtent = shapeSizeExtent(expand.getMixedOutputShape()[axis]);
    } else if (auto slice = mlir::dyn_cast<mlir::tensor::ExtractSliceOp>(def)) {
      auto sourceType =
          mlir::dyn_cast<mlir::RankedTensorType>(slice.getSource().getType());
      // Restrict to rank-preserving slices; their explicit sizes describe
      // each output axis directly, independently of offsets and data values.
      if (!sourceType || sourceType.getRank() != type.getRank())
        break;
      sizeExtent = shapeSizeExtent(slice.getMixedSizes()[axis]);
    } else if (auto empty = mlir::dyn_cast<mlir::tensor::EmptyOp>(def)) {
      unsigned dynamicIndex = 0;
      for (int64_t i = 0; i < axis; ++i)
        dynamicIndex += type.isDynamicDim(i);
      sizeExtent = shapeSizeExtent(empty.getDynamicSizes()[dynamicIndex]);
    }
    if (!sizeExtent || !addOffset(offset, sizeExtent->offset))
      break;
    if (sizeExtent->isStatic || sizeExtent->dim == -1) {
      sizeExtent->offset = offset;
      extents.push_back(*sizeExtent);
      break;
    }
    current = sizeExtent->value;
    axis = sizeExtent->dim;
  }
  return extents;
}

} // namespace

bool sameRuntimeExtent(mlir::Value lhs, int64_t lhsDim, mlir::Value rhs,
                       int64_t rhsDim) {
  for (const auto &l : traceExtents(lhs, lhsDim))
    for (const auto &r : traceExtents(rhs, rhsDim))
      if (l == r)
        return true;
  return false;
}

// True when each dynamic axis has a common, proven runtime extent. Static
// axes are settled by type equality; equal type spelling alone proves no
// equality between independent dynamic arguments.
bool sameRuntimeShape(mlir::Value lhs, mlir::Value rhs) {
  auto lhsType = mlir::dyn_cast<mlir::RankedTensorType>(lhs.getType());
  auto rhsType = mlir::dyn_cast<mlir::RankedTensorType>(rhs.getType());
  if (!lhsType || lhsType != rhsType)
    return false;
  for (int64_t dim : llvm::seq<int64_t>(0, lhsType.getRank())) {
    if (!lhsType.isDynamicDim(static_cast<unsigned>(dim)))
      continue;
    auto left = traceExtents(lhs, dim);
    auto right = traceExtents(rhs, dim);
    bool equal = false;
    for (const auto &l : left)
      for (const auto &r : right)
        equal |= l == r;
    if (!equal)
      return false;
  }
  return true;
}

bool sizeIsExtent(mlir::OpFoldResult size, mlir::Value value, int64_t dim) {
  std::optional<Extent> declared = shapeSizeExtent(size);
  if (!declared)
    return false;
  llvm::SmallVector<Extent> lhs =
      declared->isStatic || declared->dim == -1
          ? llvm::SmallVector<Extent>{*declared}
          : traceExtents(declared->value, declared->dim);
  // The traced anchors describe the tensor dimension alone; the declared
  // size is that dimension plus the peeled constant.
  if (!declared->isStatic && declared->dim != -1)
    for (auto &l : lhs)
      if (!addOffset(l.offset, declared->offset))
        return false;
  for (const auto &l : lhs)
    for (const auto &r : traceExtents(value, dim))
      if (l == r)
        return true;
  return false;
}

} // namespace fusion_transform
} // namespace hip
