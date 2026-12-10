/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Gather the rows a LayerNorm is read from before normalizing them.
//
// A layer normalization works on each row of its normalized axes on its own.
// When the only reader of its result gathers along an earlier axis, the rows
// that are not gathered are normalized for nothing:
//
//   %n = hip.layer_norm(%ctx) ins(%x, %scale, %bias : tensor<8x197x768xf16>,
//                                 tensor<768xf16>, tensor<768xf16>)
//                             outs(%e0 : tensor<8x197x768xf16>)
//   %y = hip.gather(%ctx) ins(%n, %index : tensor<8x197x768xf16>, tensor<i64>)
//                         outs(%e1 : tensor<8x768xf16>) {axis = 1}
//
// Gathering first gives the same rows to the normalization and no others:
//
//   %g = hip.gather(%ctx) ins(%x, %index : tensor<8x197x768xf16>, tensor<i64>)
//                         outs(%e1 : tensor<8x768xf16>) {axis = 1}
//   %y = hip.layer_norm(%ctx) ins(%g, %scale, %bias : tensor<8x768xf16>,
//                                 tensor<768xf16>, tensor<768xf16>)
//                             outs(%e2 : tensor<8x768xf16>)
//
// Here the norm runs on 8 rows instead of 1576. A classifier that normalizes
// every token and then reads the class token has this form.
//
// The gather becomes a kernel of its own, where in the rocMLIR flow a gather
// of one constant index behind the norm was a slice inside the kernel that
// reads it. The norm of the rows left out must cost more than that launch:
// on gfx1151 (f16, rows of 768, one token of T read by a Gemm) the rewrite
// costs 6-9% up to T = 400, is even at T = 800 and gains 5% at T = 1500 and
// 19% at T = 3000 with rocMLIR; without rocMLIR it is even up to T = 400 and
// gains 10% at T = 1500. So it is taken from 2^20 input elements on.
//
// The pattern runs in the tensor domain, on the canonicalizer Pipelines.cpp
// schedules before bufferization and CompilerDriver.cpp schedules before the
// rocMLIR fusion. It reads types and attributes only, no constant payload.
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace mlir::hip;

namespace {

/// Whether `value`, a scale or bias that broadcasts onto the trailing
/// dimensions of a rank-`rank` tensor, lies entirely behind axis `axis`, so
/// that it has the same value for every index along `axis` and the axes in
/// front of it.
bool broadcastsBehindAxis(Value value, int64_t rank, int64_t axis) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getRank() <= rank - 1 - axis;
}

/// The smallest layer_norm input the gather is moved in front of, in elements.
constexpr int64_t kMinNormElements = int64_t(1) << 20;

/// The number of elements of `type`, with every dynamic extent counted as 1.
int64_t getMinNumElements(RankedTensorType type) {
  int64_t count = 1;
  for (int64_t extent : type.getShape())
    if (!ShapedType::isDynamic(extent))
      count *= extent;
  return count;
}

struct GatherBeforeLayerNorm : public OpRewritePattern<GatherOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(GatherOp gather,
                                PatternRewriter &rewriter) const override {
    if (gather->getNumResults() != 1)
      return rewriter.notifyMatchFailure(gather, "not in tensor form");
    auto norm = gather.getData().getDefiningOp<LayerNormOp>();
    // With one output the norm writes only the normalized tensor; the saved
    // mean and deviation of the other forms cover every row.
    if (!norm || norm->getNumResults() != 1 || !gather.getData().hasOneUse() ||
        norm.getCtx() != gather.getCtx())
      return rewriter.notifyMatchFailure(
          gather, "data is not a layer_norm read by this gather only");

    auto inputType = dyn_cast<RankedTensorType>(norm.getInput().getType());
    auto indexType = dyn_cast<RankedTensorType>(gather.getIndices().getType());
    auto resultType =
        dyn_cast<RankedTensorType>(gather->getResult(0).getType());
    if (!inputType || !indexType || !resultType ||
        norm->getResult(0).getType() != inputType)
      return rewriter.notifyMatchFailure(gather, "unranked operand");
    int64_t rank = inputType.getRank();
    int64_t gatherAxis = static_cast<int64_t>(gather.getAxis());
    int64_t normAxis = static_cast<int64_t>(norm.getAxis());
    if (gatherAxis < 0)
      gatherAxis += rank;
    if (normAxis < 0)
      normAxis += rank;
    // The gather must select whole rows of the normalized axes
    // [normAxis, rank).
    if (gatherAxis < 0 || normAxis >= rank || gatherAxis >= normAxis)
      return rewriter.notifyMatchFailure(
          gather, "gather axis is not in front of the normalized axes");
    if (!broadcastsBehindAxis(norm.getScale(), rank, gatherAxis) ||
        (norm.getBias() &&
         !broadcastsBehindAxis(norm.getBias(), rank, gatherAxis)))
      return rewriter.notifyMatchFailure(
          gather, "scale or bias varies along the gather axis");
    // Only a gather that reads fewer rows than there are makes the norm
    // cheaper behind it.
    if (!indexType.hasStaticShape() || inputType.isDynamicDim(gatherAxis) ||
        indexType.getNumElements() >= inputType.getDimSize(gatherAxis))
      return rewriter.notifyMatchFailure(gather, "gather does not shrink");
    if (getMinNumElements(inputType) < kMinNormElements)
      return rewriter.notifyMatchFailure(
          gather, "the norm is too small to pay for a gather kernel");

    Location loc = gather.getLoc();
    Value gathered =
        GatherOp::create(rewriter, loc, TypeRange{resultType}, gather.getCtx(),
                         norm.getInput(), gather.getIndices(),
                         gather.getOutput(), gather.getAxisAttr())
            ->getResult(0);
    // The destination of the old norm has the shape of its input; the new
    // one has the shape of the gather's destination.
    Value init = tensor::EmptyOp::create(
        rewriter, loc, tensor::getMixedSizes(rewriter, loc, gather.getOutput()),
        resultType.getElementType());
    // The gather replaces one axis in front of the normalized ones by the
    // axes of its indices, so the norm axis keeps its distance to the end.
    Operation *moved = rewriter.clone(*norm);
    auto movedNorm = cast<LayerNormOp>(moved);
    movedNorm.getInputMutable().assign(gathered);
    movedNorm.getOutputsMutable().assign(init);
    movedNorm.setAxis(normAxis - rank);
    moved->getResult(0).setType(resultType);

    rewriter.replaceOp(gather, moved->getResult(0));
    rewriter.eraseOp(norm);
    return success();
  }
};

} // namespace

void GatherOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                           MLIRContext *context) {
  patterns.add<GatherBeforeLayerNorm>(context);
}
