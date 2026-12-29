/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- rope_fusion.cpp - split-half rotary embedding to hip.rope ----------===//
//
// Why this exists and when it declines is in the header; what follows is the
// IR it matches and emits. ONNX Split becomes two tensor.extract_slice and
// Concat an empty tensor with two tensor.insert_slice, so the root is the
// insert of the upper half.
//
//   Before (x [S, 32, 128], cos and sin [S', 1, 64]):
//     %x0 = tensor.extract_slice %x[0, 0, 0] [%s, 32, 64] [1, 1, 1]
//     %x1 = tensor.extract_slice %x[0, 0, 64] [%s, 32, 64] [1, 1, 1]
//     %a = hip.mul(%ctx) ins(%x0, %cos)    %b = hip.mul(%ctx) ins(%x1, %sin)
//     %c = hip.mul(%ctx) ins(%x0, %sin)    %d = hip.mul(%ctx) ins(%x1, %cos)
//     %lo = hip.sub(%ctx) ins(%a, %b)      %hi = hip.add(%ctx) ins(%c, %d)
//     %e = tensor.empty(%n) : tensor<?x32x128xf16>
//     %y0 = tensor.insert_slice %lo into %e[0, 0, 0] [%n, 32, 64] [1, 1, 1]
//     %y = tensor.insert_slice %hi into %y0[0, 0, 64] [%m, 32, 64] [1, 1, 1]
//   After:
//     %xf = tensor.expand_shape (tensor.collapse_shape %x) : [1, S, 4096]
//     %cf = tensor.expand_shape (tensor.collapse_shape %cos) : [1, S', 64]
//     %sf = tensor.expand_shape (tensor.collapse_shape %sin) : [1, S', 64]
//     %r = hip.rope(%ctx) ins(%xf, %cf, %sf) outs(%init)
//         {interleaved = 0, num_heads = 32, rotary_embedding_dim = 128}
//     %y = tensor.expand_shape (tensor.collapse_shape %r) : [S, 32, 128]
//
// hip.rope without position_ids computes x0 * cos - x1 * sin and
// x0 * sin + x1 * cos per pair, rounding once where the chain rounds after
// each op.
//
// The chain's intermediates take the broadcast of x and cos; hip.rope takes
// x's shape. The two differ only when x broadcasts onto cos, which the header
// describes the pattern excluding. The intermediates' tensor.dim queries are
// retargeted to x (for the leading axes) or folded (for the last).
//===----------------------------------------------------------------------===//

#include "rope_fusion.hpp"

#include "fusion_utils.hpp"
#include "runtime_shape.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace hip {
namespace fusion_transform {
namespace {

/// The source of `v` when `v` is the half of it at `offset` on the last axis:
/// a rank-preserving tensor.extract_slice with unit strides of a `source`
/// typed tensor, `half` columns from `offset` on its last axis, and every
/// other axis whole. The type keeps a cos or sin that is itself half of a
/// wider table from passing for x.
mlir::Value halfOf(mlir::Value v, int64_t offset, int64_t half,
                   mlir::RankedTensorType source) {
  auto slice = v.getDefiningOp<mlir::tensor::ExtractSliceOp>();
  if (!slice || !slice.hasUnitStride() || slice.getSourceType() != source)
    return {};
  int64_t rank = source.getRank();
  if (slice.getType().getRank() != rank ||
      source.getDimSize(rank - 1) != 2 * half)
    return {};
  llvm::ArrayRef<int64_t> offsets = slice.getStaticOffsets();
  llvm::SmallVector<mlir::OpFoldResult> sizes = slice.getMixedSizes();
  for (int64_t d = 0; d < rank; ++d)
    if (offsets[d] != (d + 1 == rank ? offset : 0))
      return {};
  if (mlir::getConstantIntValue(sizes.back()) != half)
    return {};
  for (int64_t d = 0; d + 1 < rank; ++d)
    if (!sizeIsExtent(sizes[d], slice.getSource(), d))
      return {};
  return slice.getSource();
}

/// Whether `insert` writes all of its source into its destination at
/// `offset` on the last axis, with unit strides.
bool insertsWhole(mlir::tensor::InsertSliceOp insert, int64_t offset) {
  mlir::RankedTensorType src = insert.getSourceType();
  int64_t rank = src.getRank();
  if (!insert.hasUnitStride() || insert.getDestType().getRank() != rank ||
      src.isDynamicDim(rank - 1))
    return false;
  llvm::ArrayRef<int64_t> offsets = insert.getStaticOffsets();
  llvm::SmallVector<mlir::OpFoldResult> sizes = insert.getMixedSizes();
  for (int64_t d = 0; d < rank; ++d)
    if (offsets[d] != (d + 1 == rank ? offset : 0))
      return false;
  for (int64_t d = 0; d < rank; ++d)
    if (!sizeIsExtent(sizes[d], insert.getSource(), d))
      return false;
  return true;
}

/// Whether `mul` multiplies the half of `x` at `offset` by `table`.
bool multipliesHalf(mlir::hip::MulOp mul, mlir::Value x, int64_t offset,
                    int64_t half, mlir::Value table) {
  auto type = mlir::cast<mlir::RankedTensorType>(x.getType());
  return (halfOf(mul.getLhs(), offset, half, type) == x &&
          mul.getRhs() == table) ||
         (halfOf(mul.getRhs(), offset, half, type) == x &&
          mul.getLhs() == table);
}

/// The other operand of `mul` when one is the half of a `source` typed tensor
/// at `offset`, with that tensor.
std::optional<std::pair<mlir::Value, mlir::Value>>
splitTerm(mlir::hip::MulOp mul, int64_t offset, int64_t half,
          mlir::RankedTensorType source) {
  if (mlir::Value x = halfOf(mul.getLhs(), offset, half, source))
    return std::make_pair(x, mul.getRhs());
  if (mlir::Value x = halfOf(mul.getRhs(), offset, half, source))
    return std::make_pair(x, mul.getLhs());
  return std::nullopt;
}

bool isStatic(int64_t extent, int64_t size) {
  return !mlir::ShapedType::isDynamic(extent) && extent == size;
}

/// Whether axis `xAxis` of x (extent `xs`) can take axis `cAxis` of cos
/// (extent `cs`): cos one row along it, or as many rows as x. x of static
/// extent 1 would broadcast onto any other cos, so it takes only 1.
bool tableAxisFits(int64_t xs, int64_t cs) {
  if (isStatic(cs, 1))
    return true;
  if (isStatic(xs, 1))
    return false;
  return mlir::ShapedType::isDynamic(xs) || mlir::ShapedType::isDynamic(cs) ||
         xs == cs;
}

struct SplitHalfToRope final
    : public mlir::OpRewritePattern<mlir::tensor::InsertSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::tensor::InsertSliceOp outer,
                  mlir::PatternRewriter &rewriter) const override {
    auto resultType = outer.getResultType();
    int64_t rank = resultType.getRank();
    mlir::Type elementType = resultType.getElementType();
    if ((rank != 3 && rank != 4) ||
        !(elementType.isF16() || elementType.isF32()) ||
        resultType.isDynamicDim(rank - 1) ||
        resultType.getDimSize(rank - 1) <= 0 ||
        resultType.getDimSize(rank - 1) % 2 != 0)
      return rewriter.notifyMatchFailure(outer, "not a rank-3/4 f16/f32 "
                                                "tensor of even static width");
    int64_t headDim = resultType.getDimSize(rank - 1);
    int64_t half = headDim / 2;

    // The concat: lo into [0, half) of an empty tensor, hi into the rest.
    auto inner = outer.getDest().getDefiningOp<mlir::tensor::InsertSliceOp>();
    if (!inner || !hasSingleValueUse(inner.getResult(), outer) ||
        !insertsWhole(inner, 0) || !insertsWhole(outer, half))
      return rewriter.notifyMatchFailure(outer, "not a last-axis concat");
    auto empty = inner.getDest().getDefiningOp<mlir::tensor::EmptyOp>();
    mlir::Value lo = inner.getSource();
    mlir::Value hi = outer.getSource();
    if (!empty || lo.getType() != hi.getType() ||
        inner.getSourceType().getDimSize(rank - 1) != half ||
        outer.getSourceType().getDimSize(rank - 1) != half)
      return rewriter.notifyMatchFailure(outer, "not two halves of one row");
    for (int64_t d = 0; d + 1 < rank; ++d)
      if (!sizeIsExtent(empty.getMixedSizes()[d], lo, d))
        return rewriter.notifyMatchFailure(outer,
                                           "concat does not cover its result");

    auto sub = lo.getDefiningOp<mlir::hip::SubOp>();
    auto add = hi.getDefiningOp<mlir::hip::AddOp>();
    if (!sub || !add || sub->getNumResults() != 1 ||
        add->getNumResults() != 1 || sub.getCtx() != add.getCtx() ||
        !hasSingleValueUse(lo, inner) || !hasSingleValueUse(hi, outer))
      return rewriter.notifyMatchFailure(outer, "halves are not sub and add");
    mlir::Value ctx = sub.getCtx();

    // lo = x0 * cos - x1 * sin
    auto m0 = singleUseDef<mlir::hip::MulOp>(sub.getLhs(), sub);
    auto m1 = singleUseDef<mlir::hip::MulOp>(sub.getRhs(), sub);
    if (!m0 || !m1 || m0 == m1)
      return rewriter.notifyMatchFailure(outer, "lo is not a difference of "
                                                "two products");
    std::optional<std::pair<mlir::Value, mlir::Value>> cosTerm =
        splitTerm(m0, 0, half, resultType);
    std::optional<std::pair<mlir::Value, mlir::Value>> sinTerm =
        splitTerm(m1, half, half, resultType);
    if (!cosTerm || !sinTerm || cosTerm->first != sinTerm->first)
      return rewriter.notifyMatchFailure(outer, "lo is not x0 * c - x1 * s");
    mlir::Value x = cosTerm->first;
    mlir::Value cos = cosTerm->second;
    mlir::Value sin = sinTerm->second;

    // hi = x0 * sin + x1 * cos, in either order.
    auto m2 = singleUseDef<mlir::hip::MulOp>(add.getLhs(), add);
    auto m3 = singleUseDef<mlir::hip::MulOp>(add.getRhs(), add);
    if (!m2 || !m3 || m2 == m3)
      return rewriter.notifyMatchFailure(outer, "hi is not a sum of two "
                                                "products");
    if (!multipliesHalf(m2, x, 0, half, sin))
      std::swap(m2, m3);
    if (!multipliesHalf(m2, x, 0, half, sin) ||
        !multipliesHalf(m3, x, half, half, cos))
      return rewriter.notifyMatchFailure(outer, "hi is not x0 * s + x1 * c");
    llvm::SmallVector<mlir::hip::MulOp, 4> muls{m0, m1, m2, m3};
    if (llvm::any_of(muls, [&](mlir::hip::MulOp m) {
          return m.getCtx() != ctx || m->getNumResults() != 1 ||
                 m->getResult(0).getType() != lo.getType();
        }))
      return rewriter.notifyMatchFailure(outer, "products differ in shape "
                                                "or context");

    // x keeps the result's shape; cos and sin are tables of x's element type.
    auto xType = mlir::cast<mlir::RankedTensorType>(x.getType());
    auto cosType = mlir::dyn_cast<mlir::RankedTensorType>(cos.getType());
    auto loType = mlir::cast<mlir::RankedTensorType>(lo.getType());
    if (xType != resultType || !cosType || cos.getType() != sin.getType() ||
        cosType.getRank() != rank || cosType.getElementType() != elementType ||
        cosType.getDimSize(rank - 1) != half)
      return rewriter.notifyMatchFailure(outer, "x, cos and sin do not match");
    for (int64_t d = 0; d + 1 < rank; ++d)
      if (loType.getDimSize(d) != xType.getDimSize(d))
        return rewriter.notifyMatchFailure(outer, "x broadcasts onto cos");

    // Every shape query of an intermediate must be a constant axis: those
    // are retargeted to x, which comes before the chain.
    llvm::SmallVector<mlir::Value, 8> intermediates{lo, hi, inner.getResult()};
    for (mlir::hip::MulOp m : muls)
      intermediates.push_back(m->getResult(0));
    for (mlir::Value v : intermediates)
      for (mlir::Operation *user : v.getUsers())
        if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user))
          if (!dim.getConstantIndex())
            return rewriter.notifyMatchFailure(outer, "dynamic shape query");

    // Head and sequence axes: cos is 1 along the heads.
    //   rank 3:       x [S, H, D],    cos [S', 1, D/2]
    //   rank 4, BNSH: x [B, H, S, D], cos [B', 1, S', D/2]
    //   rank 4, BSNH: x [B, S, H, D], cos [B', S', 1, D/2]
    // With cos 1 on both middle axes either layout reads it, so BSNH is tried
    // when BNSH's checks fail.
    llvm::ArrayRef<int64_t> xShape = xType.getShape();
    llvm::ArrayRef<int64_t> cShape = cosType.getShape();
    auto layoutFits = [&](int64_t headAxis, int64_t seqAxis) {
      if (!isStatic(cShape[headAxis], 1) || xType.isDynamicDim(headAxis) ||
          xShape[headAxis] <= 0)
        return false;
      // x must not broadcast onto cos.
      if (!tableAxisFits(xShape[seqAxis], cShape[seqAxis]))
        return false;
      // hip.rope tells a per-batch table from a shared one by its row count,
      // so cos must either be shared across the batch or hold every token of
      // it.
      return rank == 3 || isStatic(cShape[0], 1) ||
             (isStatic(cShape[0], xShape[0]) &&
              sameRuntimeExtent(cos, seqAxis, x, seqAxis));
    };
    int64_t headAxis, seqAxis;
    if (rank == 3 && layoutFits(1, 0)) {
      headAxis = 1;
      seqAxis = 0;
    } else if (rank == 4 && layoutFits(1, 2)) {
      headAxis = 1;
      seqAxis = 2;
    } else if (rank == 4 && layoutFits(2, 1)) {
      headAxis = 2;
      seqAxis = 1;
    } else {
      return rewriter.notifyMatchFailure(
          outer, "cos is not one row per head and token, or x broadcasts");
    }
    int64_t numHeads = xShape[headAxis];

    mlir::Location loc = outer.getLoc();
    rewriter.setInsertionPoint(outer);
    auto tableType = [&](int64_t batch, int64_t seq) {
      return mlir::RankedTensorType::get({batch, seq, half}, elementType);
    };
    using Groups = llvm::SmallVector<mlir::ReassociationIndices>;
    // [S', 1, D/2] -> [1, S', D/2], and [B', 1, S', D/2] or
    // [B', S', 1, D/2] -> [B', S', D/2].
    auto table = [&](mlir::Value t) -> mlir::Value {
      if (rank == 3) {
        auto flat = mlir::tensor::CollapseShapeOp::create(rewriter, loc, t,
                                                          Groups{{0, 1}, {2}});
        return mlir::tensor::ExpandShapeOp::create(
            rewriter, loc, tableType(1, cShape[0]), flat, Groups{{0, 1}, {2}});
      }
      return mlir::tensor::CollapseShapeOp::create(rewriter, loc, t,
                                                   Groups{{0}, {1, 2}, {3}});
    };
    mlir::Value cosTable = table(cos);
    mlir::Value sinTable = table(sin);

    // hip.rope reads BNSH as 4-D and token-major rows as [B, S, H * D].
    mlir::Value input = x;
    if (rank == 3) {
      auto flat = mlir::tensor::CollapseShapeOp::create(rewriter, loc, x,
                                                        Groups{{0}, {1, 2}});
      input = mlir::tensor::ExpandShapeOp::create(
          rewriter, loc,
          mlir::RankedTensorType::get({1, xShape[0], numHeads * headDim},
                                      elementType),
          flat, Groups{{0, 1}, {2}});
    } else if (headAxis == 2) {
      input = mlir::tensor::CollapseShapeOp::create(rewriter, loc, x,
                                                    Groups{{0}, {1}, {2, 3}});
    }
    auto inputType = mlir::cast<mlir::RankedTensorType>(input.getType());
    llvm::SmallVector<mlir::Value> dynSizes;
    for (int64_t d = 0; d < inputType.getRank(); ++d)
      if (inputType.isDynamicDim(d))
        dynSizes.push_back(
            mlir::tensor::DimOp::create(rewriter, loc, input, d).getResult());
    mlir::Value init = mlir::tensor::EmptyOp::create(
        rewriter, loc, inputType.getShape(), elementType, dynSizes);
    mlir::Value rope =
        mlir::hip::RopeOp::create(
            rewriter, loc, ctx, input, /*position_ids=*/mlir::Value(), cosTable,
            sinTable, init, rewriter.getI64IntegerAttr(/*interleaved=*/0),
            rewriter.getI64IntegerAttr(numHeads),
            rewriter.getI64IntegerAttr(headDim))
            ->getResult(0);
    if (rank == 3) {
      auto flat = mlir::tensor::CollapseShapeOp::create(rewriter, loc, rope,
                                                        Groups{{0, 1}, {2}});
      rope = mlir::tensor::ExpandShapeOp::create(rewriter, loc, resultType,
                                                 flat, Groups{{0}, {1, 2}});
    } else if (headAxis == 2) {
      rope = mlir::tensor::ExpandShapeOp::create(
          rewriter, loc, resultType, rope, Groups{{0}, {1}, {2, 3}});
    }

    // Shape queries of the intermediates: a leading axis is x's, the last a
    // constant.
    for (mlir::Value v : intermediates) {
      auto type = mlir::cast<mlir::RankedTensorType>(v.getType());
      for (mlir::OpOperand &use : llvm::make_early_inc_range(v.getUses())) {
        auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(use.getOwner());
        if (!dim)
          continue;
        int64_t axis = *dim.getConstantIndex();
        if (axis + 1 < rank) {
          rewriter.modifyOpInPlace(dim, [&] { use.set(x); });
          continue;
        }
        rewriter.setInsertionPoint(dim);
        rewriter.replaceOpWithNewOp<mlir::arith::ConstantIndexOp>(
            dim, type.getDimSize(axis));
      }
    }
    rewriter.replaceOp(outer, rope);
    rewriter.eraseOp(inner);
    rewriter.eraseOp(sub);
    rewriter.eraseOp(add);
    for (mlir::hip::MulOp m : muls)
      rewriter.eraseOp(m);
    return mlir::success();
  }
};

} // namespace

void populateSplitHalfRopeFusionPattern(mlir::RewritePatternSet &patterns,
                                        mlir::PatternBenefit benefit) {
  patterns.add<SplitHalfToRope>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
