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
#include "mlir/IR/IRMapping.h"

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

/// The single F32 factor of `scale` when it multiplies only.
static std::optional<float> plainScale(ggml::ScaleOp scale) {
  if (!scale || scale.getBias().convertToDouble() != 0.0)
    return std::nullopt;
  return scale.getScale().convertToFloat();
}

/// A block's output written back into the streams, and the streams'
/// normalization by the next mix (llama.cpp's Qwen3.8 build_hc_combine, then
/// build_hc_mix's grouped RMSNorm), as one hip.hyper_connection_post_mix_norm,
/// whose gate activation 2 * sigmoid(z / 4) is the injection's:
///
///   %w = scale(sigmoid(scale(%z, 0.25)), 2)
///   %r = dsv4_hc_post(%x, %res, %w)                  [1, T, C, E]
///   %n = mul(rms_norm(%r), %gamma)                   %gamma [1, 1, C, E]
///
/// The streams %r keep their other readers (the next block's residual). The
/// injection may also be a view of a product scaled with others (Qwen4's
/// hc_*_down_inject: one product's columns), %z then the same view of the
/// unscaled product:
///
///   %w = scale(sigmoid(view(scale(%p, 0.25))), 2)
struct FuseHcPostNorm final : OpRewritePattern<ggml::MulOp> {
  explicit FuseHcPostNorm(MLIRContext *context)
      : OpRewritePattern<ggml::MulOp>(context, PatternBenefit(3)) {}

  LogicalResult matchAndRewrite(ggml::MulOp mul,
                                PatternRewriter &rewriter) const override {
    auto norm = mul.getLhs().getDefiningOp<ggml::RmsNormOp>();
    Value gamma = mul.getRhs();
    if (!norm || !norm->hasOneUse())
      return failure();
    auto post = norm.getInput().getDefiningOp<ggml::Dsv4HcPostOp>();
    if (!post || post.getComb())
      return failure();
    auto outer = post.getPost().getDefiningOp<ggml::ScaleOp>();
    std::optional<float> two = plainScale(outer);
    if (!two || *two != 2.0f || !outer->hasOneUse())
      return failure();
    auto sigmoid = outer.getInput().getDefiningOp<ggml::UnaryOp>();
    if (!sigmoid || sigmoid.getUnaryKind() != ggml::UnaryKind::Sigmoid ||
        !sigmoid->hasOneUse())
      return failure();
    auto view = sigmoid.getInput().getDefiningOp<ggml::ViewOp>();
    if (view && !view->hasOneUse())
      return failure();
    auto inner = (view ? view.getInput() : sigmoid.getInput())
                     .getDefiningOp<ggml::ScaleOp>();
    std::optional<float> quarter = plainScale(inner);
    // A scale only the gate reads; through a view, others may read it too.
    if (!quarter || *quarter != 0.25f || (!view && !inner->hasOneUse()))
      return failure();

    auto residualType = cast<RankedTensorType>(post.getResidual().getType());
    auto gammaType = dyn_cast<RankedTensorType>(gamma.getType());
    if (residualType.getRank() != 4 || !residualType.getElementType().isF32())
      return failure();
    const int64_t streams = residualType.getDimSize(2);
    const int64_t width = residualType.getDimSize(3);
    if (ShapedType::isDynamic(streams) || ShapedType::isDynamic(width) ||
        !gammaType || !gammaType.hasStaticShape() ||
        !gammaType.getElementType().isF32() ||
        gammaType.getNumElements() != streams * width ||
        gammaType.getRank() != 4 || gammaType.getDimSize(2) != streams ||
        gammaType.getDimSize(3) != width ||
        mul.getResult().getType() != post.getResult().getType() ||
        norm.getResult().getType() != post.getResult().getType())
      return failure();
    FailureOr<Value> context = getHipContext(mul, rewriter);
    if (failed(context))
      return failure();

    const Location loc = mul.getLoc();
    const OpFoldResult one = rewriter.getIndexAttr(1);
    const OpFoldResult tokens =
        tensor::getMixedSize(rewriter, loc, post.getResidual(), 1);
    Value block = reshapeTo(rewriter, loc, post.getX(),
                            {one, tokens, rewriter.getIndexAttr(width)});
    // The pre-activation: the scale's input, or the same view of it (the
    // scale by a power of two is exact, so the kernel's quarter matches).
    Value z = inner.getInput();
    if (view) {
      IRMapping mapping;
      mapping.map(view.getInput(), inner.getInput());
      z = rewriter.clone(*view, mapping)->getResult(0);
    }
    Value gate = reshapeTo(rewriter, loc, z,
                           {one, tokens, rewriter.getIndexAttr(streams)});
    Value scale = reshapeTo(rewriter, loc, gamma,
                            {rewriter.getIndexAttr(streams * width)});
    Value residualInit =
        createGgmlEmptyTensor(rewriter, loc, residualType, post.getResidual());
    Value normedInit =
        createGgmlEmptyTensor(rewriter, loc, residualType, post.getResidual());
    if (!residualInit || !normedInit)
      return failure();
    auto fused = HyperConnectionPostMixNormOp::create(
        rewriter, loc, TypeRange{residualType, residualType}, *context,
        post.getResidual(), block, gate, scale, /*stream_mix=*/Value(),
        ValueRange{residualInit, normedInit}, /*quant_outputs=*/ValueRange{},
        rewriter.getI64IntegerAttr(streams), rewriter.getI64IntegerAttr(width),
        /*flattened=*/rewriter.getI64IntegerAttr(0),
        rewriter.getStringAttr("branch"), /*gate_activation=*/
        rewriter.getI64IntegerAttr(1), norm.getEpsilonAttr(),
        /*quant_block_size=*/rewriter.getI64IntegerAttr(0));
    // Each result's layout, as its own (GgmlProvenance.h's `name#N`).
    const SmallVector<Operation *, 2> sources{post, mul};
    for (auto [index, source] : llvm::enumerate(sources))
      for (NamedAttribute attribute : source->getAttrs())
        if (attribute.getName().getValue().starts_with("ggml."))
          fused->setAttr(
              (attribute.getName().getValue() + "#" + Twine(index)).str(),
              attribute.getValue());
    rewriter.replaceAllUsesWith(post.getResult(), fused.getResult(0));
    rewriter.replaceOp(mul, fused.getResult(1));
    rewriter.eraseOp(norm);
    rewriter.eraseOp(post);
    rewriter.eraseOp(outer);
    rewriter.eraseOp(sigmoid);
    if (view)
      rewriter.eraseOp(view);
    else
      rewriter.eraseOp(inner);
    return success();
  }
};

} // namespace

void populateGgmlHyperConnectionConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<HcPreToHip, HcPostToHip>(patterns.getContext());
}

void populateGgmlHyperConnectionFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseHcPostNorm>(patterns.getContext());
}

} // namespace mlir::hip
