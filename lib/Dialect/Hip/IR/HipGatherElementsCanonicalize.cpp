/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Turn a GatherElements whose indices are one index vector, broadcast over
// the other axes, into a Gather.
//
// GatherElements reads one index per output element. When the index tensor
// is a vector along the gather axis broadcast to the shape of the data, every
// position along the other axes reads the same indices:
//
//   %i = hip.expand(%ctx) ins(%idx, %shape : tensor<1x8x1xi64>, tensor<3xi64>)
//                         outs(%e0 : tensor<4x8x256xi64>)
//   %y = hip.gather_elements(%ctx) ins(%x, %i : tensor<4x32x256xf16>,
//                                      tensor<4x8x256xi64>)
//                                  outs(%e1 : tensor<4x8x256xf16>) {axis = 1}
//
// which is what Gather computes from the vector itself:
//
//   %v = tensor.collapse_shape %idx [[0, 1, 2]]
//        : tensor<1x8x1xi64> into tensor<8xi64>
//   %y = hip.gather(%ctx) ins(%x, %v : tensor<4x32x256xf16>, tensor<8xi64>)
//                         outs(%e1 : tensor<4x8x256xf16>) {axis = 1}
//
// The broadcast index tensor is no longer written or read. Exporters emit the
// first form for an index_select-like gather written with per-element indices,
// where the index vector is unsqueezed and expanded to the data shape. Both
// kernels wrap a negative index once and write zero for an index out of range,
// so the result is the same for every index value.
//
// The pattern runs in the tensor domain, on the canonicalizer Pipelines.cpp
// schedules before bufferization and CompilerDriver.cpp schedules before the
// rocMLIR fusion. It reads types only, no constant payload.
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::hip;

namespace {

/// Whether broadcasting `vectorType` to `indicesType` only repeats a vector
/// that lies along `axis`: its extent on `axis` is the one of `indicesType`
/// and every other extent is 1. Both types are static.
bool isVectorAlongAxis(RankedTensorType vectorType,
                       RankedTensorType indicesType, int64_t axis) {
  int64_t rank = indicesType.getRank();
  int64_t vectorRank = vectorType.getRank();
  if (vectorRank < 1 || vectorRank > rank)
    return false;
  // Broadcasting aligns the trailing dimensions; the leading ones the vector
  // lacks count as 1.
  int64_t lead = rank - vectorRank;
  if (axis < lead)
    return false;
  for (int64_t dim : llvm::seq<int64_t>(0, vectorRank)) {
    int64_t extent = vectorType.getDimSize(dim);
    if (dim + lead == axis ? extent != indicesType.getDimSize(axis)
                           : extent != 1)
      return false;
  }
  return true;
}

struct BroadcastIndexGatherElementsToGather
    : public OpRewritePattern<GatherElementsOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(GatherElementsOp op,
                                PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "not in tensor form");
    auto expand = op.getIndices().getDefiningOp<ExpandOp>();
    if (!expand || expand.getCtx() != op.getCtx())
      return rewriter.notifyMatchFailure(op, "indices are not a broadcast");

    auto dataType = dyn_cast<RankedTensorType>(op.getData().getType());
    auto indicesType = dyn_cast<RankedTensorType>(op.getIndices().getType());
    auto vectorType = dyn_cast<RankedTensorType>(expand.getInput().getType());
    if (!dataType || !indicesType || !vectorType ||
        !indicesType.hasStaticShape() || !vectorType.hasStaticShape() ||
        dataType.getRank() != indicesType.getRank())
      return rewriter.notifyMatchFailure(op, "shapes are not static");
    int64_t rank = dataType.getRank();
    int64_t axis = static_cast<int64_t>(op.getAxis());
    if (axis < 0)
      axis += rank;
    if (axis < 0 || axis >= rank)
      return rewriter.notifyMatchFailure(op, "axis out of range");

    // GatherElements may read a part of the data along the other axes; Gather
    // reads all of it.
    for (int64_t dim : llvm::seq<int64_t>(0, rank))
      if (dim != axis &&
          dataType.getDimSize(dim) != indicesType.getDimSize(dim))
        return rewriter.notifyMatchFailure(op, "indices do not span the data");
    if (!isVectorAlongAxis(vectorType, indicesType, axis))
      return rewriter.notifyMatchFailure(
          op, "indices vary along an axis other than the gather axis");

    Value vector = expand.getInput();
    if (vectorType.getRank() > 1) {
      ReassociationIndices all(
          llvm::seq<int64_t>(0, vectorType.getRank()).begin(),
          llvm::seq<int64_t>(0, vectorType.getRank()).end());
      vector = tensor::CollapseShapeOp::create(
          rewriter, op.getLoc(), vector, ArrayRef<ReassociationIndices>{all});
    }
    rewriter.replaceOpWithNewOp<GatherOp>(
        op, TypeRange{op->getResult(0).getType()}, op.getCtx(), op.getData(),
        vector, op.getOutput(), rewriter.getI64IntegerAttr(axis));
    return success();
  }
};

} // namespace

void GatherElementsOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                   MLIRContext *context) {
  patterns.add<BroadcastIndexGatherElementsToGather>(context);
}
