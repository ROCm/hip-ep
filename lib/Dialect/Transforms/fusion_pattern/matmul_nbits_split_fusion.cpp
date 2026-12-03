/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- matmul_nbits_split_fusion.cpp - one GEMM per output slice ----------===//
//
//   Before:
//     %y  = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<?x?x2560xf16>,
//             tensor<16384x80x16xui8>, tensor<16384x80xf16>)
//             outs(...) {K = 2560, N = 16384, ...} : tensor<?x?x16384xf16>
//     %q  = tensor.extract_slice %y[0, 0, 0] [%d0, %d1, 10240] [1, 1, 1]
//     %z  = tensor.extract_slice %y[0, 0, 10240] [%d0, %d1, 6144] [1, 1, 1]
//   After:
//     %q  = hip.matmul_nbits(%ctx) ins(%a, %b, %s : ...)
//             outs(...) {K = 2560, N = 10240, ...} : tensor<?x?x10240xf16>
//     %z  = hip.matmul_nbits(%ctx) ins(%a, %b, %s : ...)
//             outs(...) {K = 2560, N = 6144, row_offset = 10240, ...}
//             : tensor<?x?x6144xf16>
//
// A last-axis slice of the GEMM output is strided, so a consumer that needs a
// contiguous operand copies it after bufferization. One GEMM per slice reading
// its rows of the shared weights writes each piece contiguously instead.
//
// The slices must tile [0, N) and keep every leading axis whole. Splitting
// into P pieces re-reads A P-1 more times (M * K elements each) and saves
// writing and reading back the N outputs (2 * M * N), so it only fires when
// 2 * N > (P - 1) * K; M cancels.
//
//===----------------------------------------------------------------------===//

#include "matmul_nbits_split_fusion.hpp"

#include "hip/Dialect/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>
#include <utility>

namespace hip {
namespace fusion_transform {
namespace {

/// bytes per weight row of operand when it is static and holds a whole number
/// of elements for each of the n rows (scales and zero points may be flattened
/// to [n * blocks]); nullopt otherwise, 0 for an absent operand
std::optional<int64_t> rowBytes(mlir::Value operand, int64_t n) {
  if (!operand)
    return 0;
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(operand.getType());
  if (!type || !type.hasStaticShape() || type.getNumElements() % n != 0)
    return std::nullopt;
  int64_t bits = type.getNumElements() / n * type.getElementTypeBitWidth();
  if (bits % 8 != 0)
    return std::nullopt;
  return bits / 8;
}

/// size is the whole extent of axis of value
bool isWholeAxis(mlir::OpFoldResult size, mlir::Value value, int64_t axis) {
  auto type = mlir::cast<mlir::RankedTensorType>(value.getType());
  if (auto attr = mlir::dyn_cast<mlir::Attribute>(size)) {
    auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(attr);
    return intAttr && !type.isDynamicDim(axis) &&
           intAttr.getInt() == type.getDimSize(axis);
  }
  auto dim = mlir::cast<mlir::Value>(size).getDefiningOp<mlir::tensor::DimOp>();
  if (!dim || dim.getSource() != value)
    return false;
  std::optional<int64_t> index = dim.getConstantIndex();
  return index && *index == axis;
}

struct MatMulNBitsSplitSlicedOutput
    : public mlir::OpRewritePattern<mlir::hip::MatMulNBitsOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::MatMulNBitsOp op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "expected tensor mode");
    if (op.getRowOffset() != 0)
      return rewriter.notifyMatchFailure(op, "already a row slice");
    if (op.getGIdx())
      return rewriter.notifyMatchFailure(op, "g_idx reorders weight rows");
    auto n = static_cast<int64_t>(op.getN());
    auto k = static_cast<int64_t>(op.getK());
    auto bType = mlir::dyn_cast<mlir::RankedTensorType>(op.getB().getType());
    if (n <= 0 || mlir::failed(mlir::hip::verifyMatMulNBitsRowLayout(op)) ||
        !bType || !bType.hasStaticShape() || bType.getRank() < 1 ||
        bType.getDimSize(0) != n)
      return rewriter.notifyMatchFailure(op, "B must be static with N rows");
    llvm::SmallVector<int64_t, 4> weightRowBytes;
    for (mlir::Value weight :
         {op.getB(), op.getScales(), op.getZeroPoints(), op.getBias()}) {
      std::optional<int64_t> bytes = rowBytes(weight, n);
      if (!bytes)
        return rewriter.notifyMatchFailure(
            op, "weights must be static with whole bytes per row");
      weightRowBytes.push_back(*bytes);
    }

    mlir::Value result = op->getResult(0);
    auto resultType = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
    if (!resultType || resultType.getRank() < 1)
      return rewriter.notifyMatchFailure(op, "unranked result");
    int64_t last = resultType.getRank() - 1;

    // Identical slices share one piece.
    llvm::MapVector<std::pair<int64_t, int64_t>,
                    llvm::SmallVector<mlir::tensor::ExtractSliceOp>>
        pieces;
    llvm::SmallVector<mlir::tensor::DimOp> dimUsers;
    for (mlir::Operation *user : result.getUsers()) {
      if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user)) {
        if (!dim.getConstantIndex())
          return rewriter.notifyMatchFailure(dim, "dynamic dim index");
        dimUsers.push_back(dim);
        continue;
      }
      auto slice = mlir::dyn_cast<mlir::tensor::ExtractSliceOp>(user);
      if (!slice || slice.getSource() != result)
        return rewriter.notifyMatchFailure(op, "output has a non-slice user");
      if (slice.getType().getRank() != resultType.getRank())
        return rewriter.notifyMatchFailure(slice, "rank-reducing slice");
      if (!slice.hasUnitStride())
        return rewriter.notifyMatchFailure(slice, "strided slice");
      llvm::ArrayRef<int64_t> offsets = slice.getStaticOffsets();
      llvm::ArrayRef<int64_t> sizes = slice.getStaticSizes();
      if (mlir::ShapedType::isDynamic(offsets[last]) ||
          mlir::ShapedType::isDynamic(sizes[last]))
        return rewriter.notifyMatchFailure(slice, "dynamic last-axis slice");
      llvm::SmallVector<mlir::OpFoldResult> mixedSizes = slice.getMixedSizes();
      for (int64_t axis = 0; axis < last; ++axis)
        if (offsets[axis] != 0 || !isWholeAxis(mixedSizes[axis], result, axis))
          return rewriter.notifyMatchFailure(slice, "partial leading axis");
      pieces[{offsets[last], sizes[last]}].push_back(slice);
    }
    if (pieces.size() < 2)
      return rewriter.notifyMatchFailure(op, "fewer than two pieces");

    llvm::SmallVector<std::pair<int64_t, int64_t>> ranges;
    for (auto &entry : pieces)
      ranges.push_back(entry.first);
    llvm::sort(ranges);
    int64_t next = 0;
    for (auto [offset, size] : ranges) {
      if (offset != next || size <= 0)
        return rewriter.notifyMatchFailure(op, "slices do not tile [0, N)");
      // The kernels load weights with 16-byte vectors.
      for (int64_t bytes : weightRowBytes)
        if (offset * bytes % 16 != 0)
          return rewriter.notifyMatchFailure(
              op, "a piece's weights would not be 16-byte aligned");
      next += size;
    }
    if (next != n)
      return rewriter.notifyMatchFailure(op, "slices do not tile [0, N)");

    int64_t extraReads = static_cast<int64_t>(pieces.size()) - 1;
    if (2 * n <= extraReads * k)
      return rewriter.notifyMatchFailure(
          op, "re-reading A costs more than the copies save");

    mlir::Value a = op.getA();
    for (const std::pair<int64_t, int64_t> &range : ranges) {
      llvm::SmallVector<mlir::tensor::ExtractSliceOp> &slices = pieces[range];
      auto pieceType = slices.front().getType();
      rewriter.setInsertionPoint(op);
      llvm::SmallVector<mlir::Value> dynSizes;
      for (int64_t axis = 0; axis < last; ++axis)
        if (pieceType.isDynamicDim(axis))
          dynSizes.push_back(
              mlir::tensor::DimOp::create(rewriter, op.getLoc(), a, axis));
      mlir::Value init = mlir::tensor::EmptyOp::create(
          rewriter, op.getLoc(), pieceType.getShape(),
          pieceType.getElementType(), dynSizes);
      auto piece = mlir::cast<mlir::hip::MatMulNBitsOp>(rewriter.clone(*op));
      rewriter.modifyOpInPlace(piece, [&] {
        piece.getOutputMutable().assign(init);
        piece.setNAttr(rewriter.getI64IntegerAttr(range.second));
        if (range.first != 0)
          piece.setRowOffsetAttr(rewriter.getI64IntegerAttr(range.first));
        piece->getResult(0).setType(pieceType);
      });
      for (mlir::tensor::ExtractSliceOp slice : slices)
        rewriter.replaceOp(slice, piece->getResults());
    }

    // The output's leading extents are A's and its last is N.
    for (mlir::tensor::DimOp dim : dimUsers) {
      rewriter.setInsertionPoint(dim);
      int64_t axis = *dim.getConstantIndex();
      mlir::Value extent =
          axis == last
              ? mlir::arith::ConstantIndexOp::create(rewriter, dim.getLoc(), n)
                    .getResult()
              : mlir::tensor::DimOp::create(rewriter, dim.getLoc(), a, axis)
                    .getResult();
      rewriter.replaceOp(dim, extent);
    }
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

} // namespace

void populateMatMulNBitsSplitSlicedOutputPattern(
    mlir::RewritePatternSet &patterns, mlir::PatternBenefit benefit) {
  patterns.add<MatMulNBitsSplitSlicedOutput>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
