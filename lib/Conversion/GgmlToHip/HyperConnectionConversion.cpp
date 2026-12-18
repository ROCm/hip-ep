/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- HyperConnectionConversion.cpp - GGML hyper-connections to HIP ------===//
//
// GGML's DSV4_HC_PRE and DSV4_HC_POST (DeepSeek-V4's and Qwen3.8's
// hyper-connections) are the mixes hip-ep already runs for the ONNX models
// that have them: hip.hyper_connection_pre_mix and
// hip.hyper_connection_post_mix, each token a row of [streams, features].
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::hip {
namespace {

/// `value` reshaped to `sizes`, static or not.
Value reshapeTo(PatternRewriter &rewriter, Location loc, Value value,
                ArrayRef<OpFoldResult> sizes) {
  SmallVector<int64_t> shape;
  for (OpFoldResult size : sizes)
    shape.push_back(getConstantIntValue(size).value_or(ShapedType::kDynamic));
  auto type = RankedTensorType::get(
      shape, cast<RankedTensorType>(value.getType()).getElementType());
  // (Two types alike say the extents are only when every one is a number.)
  if (type == value.getType() && type.hasStaticShape())
    return value;
  return reshapeTensor(rewriter, loc, value, type, sizes);
}

/// The streams reduced to one row of features a token.
///
/// Before: %r = ggml.dsv4_hc_pre(%x : 1xTxCxE, %w : 1xTxCxE (gated) or
///                                1x1xTxC) : 1x1xTxE
/// After:  %m = hip.hyper_connection_pre_mix(%x, %w : 1xTxC) : 1xTxE
///         %r = reshape %m : 1x1xTxE
struct HcPreToHip final : OpRewritePattern<ggml::Dsv4HcPreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::Dsv4HcPreOp op,
                                PatternRewriter &rewriter) const override {
    auto xType = cast<RankedTensorType>(op.getX().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    const int64_t streams = xType.getDimSize(2);
    const int64_t width = xType.getDimSize(3);
    if (ShapedType::isDynamic(streams) || ShapedType::isDynamic(width))
      return op.emitOpError("HIP lowering requires static streams and width");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    const OpFoldResult tokens =
        tensor::getMixedSize(rewriter, loc, op.getX(), 1);
    // A weight a stream and token: [T, C] beside the streams' [T, C, E].
    Value weights = op.getWeights();
    if (!op.getGated())
      weights = reshapeTo(
          rewriter, loc, weights,
          {rewriter.getIndexAttr(1), tokens, rewriter.getIndexAttr(streams)});
    Value init = tensor::EmptyOp::create(
        rewriter, loc,
        ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1), tokens,
                               rewriter.getIndexAttr(width)},
        resultType.getElementType());
    auto mixed = HyperConnectionPreMixOp::create(
        rewriter, loc, *context, op.getX(), weights, init,
        /*quant_outputs=*/ValueRange{}, rewriter.getI64IntegerAttr(streams),
        rewriter.getI64IntegerAttr(width), /*flattened=*/
        rewriter.getI64IntegerAttr(0),
        rewriter.getStringAttr(op.getGated() ? "feature" : "branch"),
        op.getScaleAttr(), rewriter.getI64IntegerAttr(op.getGated() ? 1 : 0),
        /*quant_block_size=*/rewriter.getI64IntegerAttr(0));
    Value result =
        reshapeTo(rewriter, loc, mixed->getResult(0),
                  {rewriter.getIndexAttr(1), rewriter.getIndexAttr(1), tokens,
                   rewriter.getIndexAttr(width)});
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// A block's output written back into the streams.
///
/// Before: %r = ggml.dsv4_hc_post(%x : 1x1xTxE, %res : 1xTxCxE,
///                                %post : 1x1xTxC [, %comb : 1xTxCxC])
/// After:  %r = hip.hyper_connection_post_mix(%res, %x : 1xTxE,
///                                            %post : 1xTxC [, %comb])
struct HcPostToHip final : OpRewritePattern<ggml::Dsv4HcPostOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::Dsv4HcPostOp op,
                                PatternRewriter &rewriter) const override {
    auto residualType = cast<RankedTensorType>(op.getResidual().getType());
    const int64_t streams = residualType.getDimSize(2);
    const int64_t width = residualType.getDimSize(3);
    if (ShapedType::isDynamic(streams) || ShapedType::isDynamic(width))
      return op.emitOpError("HIP lowering requires static streams and width");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    const OpFoldResult one = rewriter.getIndexAttr(1);
    const OpFoldResult tokens =
        tensor::getMixedSize(rewriter, loc, op.getResidual(), 1);
    Value block = reshapeTo(rewriter, loc, op.getX(),
                            {one, tokens, rewriter.getIndexAttr(width)});
    Value post = reshapeTo(rewriter, loc, op.getPost(),
                           {one, tokens, rewriter.getIndexAttr(streams)});
    Value init =
        createGgmlEmptyTensor(rewriter, loc, residualType, op.getResidual());
    if (!init)
      return failure();
    // GGML's comb [to, from, T] is the mix [T, from, to] the op reads.
    auto mixed = HyperConnectionPostMixOp::create(
        rewriter, loc, *context, op.getResidual(), block, post, op.getComb(),
        init, rewriter.getI64IntegerAttr(streams),
        rewriter.getI64IntegerAttr(width), /*flattened=*/
        rewriter.getI64IntegerAttr(0), rewriter.getStringAttr("branch"));
    rewriter.replaceOp(op, mixed->getResult(0));
    return success();
  }
};

} // namespace

void populateGgmlHyperConnectionConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<HcPreToHip, HcPostToHip>(patterns.getContext());
}

} // namespace mlir::hip
