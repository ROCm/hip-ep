/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- SparseAttentionConversion.cpp - GGML sparse attention to HIP -------===//
//
// GGML's LIGHTNING_INDEXER and TOP_K_MASK (the indexer of DeepSeek-V3.2/V4's
// and Qwen3.8's sparse attention, and the mask it leaves the attention) as
// hip-ep's general operations: products, a rectifier, gathers and a scatter.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include <limits>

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

/// `size` times `factor`, plus `bias`: folded when `size` is static.
OpFoldResult affineOf(PatternRewriter &rewriter, Location loc,
                      OpFoldResult size, int64_t factor, int64_t bias = 0) {
  if (std::optional<int64_t> value = getConstantIntValue(size))
    return rewriter.getIndexAttr(*value * factor + bias);
  Value result = arith::MulIOp::create(
      rewriter, loc, getValueOrCreateConstantIndexOp(rewriter, loc, size),
      arith::ConstantIndexOp::create(rewriter, loc, factor));
  if (bias != 0)
    result = arith::AddIOp::create(
        rewriter, loc, result,
        arith::ConstantIndexOp::create(rewriter, loc, bias));
  return result;
}

/// `lhs` times `rhs`, and `lhs` plus `rhs`: folded when both are static.
OpFoldResult productOf(PatternRewriter &rewriter, Location loc,
                       OpFoldResult lhs, OpFoldResult rhs) {
  std::optional<int64_t> a = getConstantIntValue(lhs);
  std::optional<int64_t> b = getConstantIntValue(rhs);
  if (a && b)
    return rewriter.getIndexAttr(*a * *b);
  return arith::MulIOp::create(
             rewriter, loc, getValueOrCreateConstantIndexOp(rewriter, loc, lhs),
             getValueOrCreateConstantIndexOp(rewriter, loc, rhs))
      .getResult();
}
OpFoldResult sumOf(PatternRewriter &rewriter, Location loc, OpFoldResult lhs,
                   OpFoldResult rhs) {
  std::optional<int64_t> a = getConstantIntValue(lhs);
  std::optional<int64_t> b = getConstantIntValue(rhs);
  if (a && b)
    return rewriter.getIndexAttr(*a + *b);
  return arith::AddIOp::create(
             rewriter, loc, getValueOrCreateConstantIndexOp(rewriter, loc, lhs),
             getValueOrCreateConstantIndexOp(rewriter, loc, rhs))
      .getResult();
}

Value emptyOf(PatternRewriter &rewriter, Location loc,
              ArrayRef<OpFoldResult> sizes, Type element) {
  return tensor::EmptyOp::create(rewriter, loc, sizes, element);
}

/// A device constant of `shape` holding `value`.
Value splat(PatternRewriter &rewriter, Location loc, ArrayRef<int64_t> shape,
            Type element, double value) {
  auto type = RankedTensorType::get(shape, element);
  Attribute scalar = isa<FloatType>(element)
                         ? Attribute(rewriter.getFloatAttr(element, value))
                         : Attribute(rewriter.getIntegerAttr(
                               element, static_cast<int64_t>(value)));
  return hip::ConstantOp::create(rewriter, loc, type,
                                 DenseElementsAttr::get(type, scalar))
      .getResult();
}

/// The indexer's scores: per token, the sum over its heads of each head's
/// weight times the rectified dot product of the head's query and the key,
/// plus the mask.
///
///   qk     = hip.matmul(q : S x (T*H) x D, k : S x N x D, transB)
///   scores = hip.matmul(w : S x T x 1 x H, relu(qk) : S x T x H x N)
///   result = scores + cast(mask)
struct LightningIndexerToHip final
    : OpRewritePattern<ggml::LightningIndexerOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::LightningIndexerOp op,
                                PatternRewriter &rewriter) const override {
    auto qType = cast<RankedTensorType>(op.getQ().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    // Tensor types spell GGML's dimensions outermost first: q [S, T, H, D],
    // k [S, N, 1, D], weights [S, 1, T, H], mask [S', 1, T, N].
    const int64_t streams = qType.getDimSize(0);
    const int64_t heads = qType.getDimSize(2);
    const int64_t width = qType.getDimSize(3);
    if (ShapedType::isDynamic(streams) || ShapedType::isDynamic(heads) ||
        ShapedType::isDynamic(width))
      return op.emitOpError(
          "HIP lowering requires static streams, heads and width");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    Type f32 = rewriter.getF32Type();
    const OpFoldResult s = rewriter.getIndexAttr(streams);
    const OpFoldResult h = rewriter.getIndexAttr(heads);
    const OpFoldResult d = rewriter.getIndexAttr(width);
    const OpFoldResult one = rewriter.getIndexAttr(1);
    const OpFoldResult tokens =
        tensor::getMixedSize(rewriter, loc, op.getQ(), 1);
    const OpFoldResult keys = tensor::getMixedSize(rewriter, loc, op.getK(), 1);
    const OpFoldResult rows = affineOf(rewriter, loc, tokens, heads);

    // One stream: hip.lightning_indexer, which reads an f16 key or mask as
    // it is.
    auto kType = cast<RankedTensorType>(op.getK().getType());
    auto maskType = cast<RankedTensorType>(op.getMask().getType());
    const auto f16OrF32 = [](Type type) {
      return type.isF16() || type.isF32();
    };
    if (streams == 1 && maskType.getDimSize(0) == 1 &&
        f16OrF32(kType.getElementType()) &&
        f16OrF32(maskType.getElementType())) {
      const OpFoldResult maskRows =
          tensor::getMixedSize(rewriter, loc, op.getMask(), 2);
      Value q = reshapeTo(rewriter, loc, op.getQ(), {one, tokens, h, d});
      Value k = reshapeTo(rewriter, loc, op.getK(), {one, keys, one, d});
      Value weights =
          reshapeTo(rewriter, loc, op.getWeights(), {one, one, tokens, h});
      Value mask =
          reshapeTo(rewriter, loc, op.getMask(), {one, one, maskRows, keys});
      Value init = emptyOf(rewriter, loc, {one, one, tokens, keys}, f32);
      Value scores =
          LightningIndexerOp::create(rewriter, loc, TypeRange{init.getType()},
                                     *context, q, k, weights, mask, init)
              .getResultTensors()
              .front();
      rewriter.replaceOp(
          op, reshapeTo(rewriter, loc, scores, {s, one, tokens, keys}));
      return success();
    }

    Value q = reshapeTo(rewriter, loc, op.getQ(), {s, rows, d});
    Value k = castTensor(rewriter, loc, *context, op.getK(), f32);
    k = reshapeTo(rewriter, loc, k, {s, keys, d});
    Value qk = MatmulOp::create(rewriter, loc, *context, q, k,
                                emptyOf(rewriter, loc, {s, rows, keys}, f32),
                                /*transA=*/0, /*transB=*/1)
                   .getResultTensors()
                   .front();
    Value rectified =
        LeakyReluOp::create(rewriter, loc, TypeRange{qk.getType()}, *context,
                            qk, emptyOf(rewriter, loc, {s, rows, keys}, f32),
                            rewriter.getF64FloatAttr(0.0))
            .getResultTensors()
            .front();
    rectified = reshapeTo(rewriter, loc, rectified, {s, tokens, h, keys});
    Value weights =
        reshapeTo(rewriter, loc, op.getWeights(), {s, tokens, one, h});
    Value scores =
        MatmulOp::create(rewriter, loc, *context, weights, rectified,
                         emptyOf(rewriter, loc, {s, tokens, one, keys}, f32),
                         /*transA=*/0, /*transB=*/0)
            .getResultTensors()
            .front();
    scores = reshapeTo(rewriter, loc, scores, {s, one, tokens, keys});
    Value mask = castTensor(rewriter, loc, *context, op.getMask(), f32);
    Value init = createGgmlEmptyTensor(rewriter, loc, resultType, scores);
    if (!init)
      return failure();
    rewriter.replaceOp(
        op, AddOp::create(rewriter, loc, *context, scores, mask, init)
                .getResultTensors()
                .front());
    return success();
  }
};

/// A mask that keeps only the picked cells, in a row of each of the picks'
/// rows: hip.top_k_mask over the rows, its operands as [rows, extent].
struct TopKMaskToHip final : OpRewritePattern<ggml::TopKMaskOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::TopKMaskOp op,
                                PatternRewriter &rewriter) const override {
    auto maskType = cast<RankedTensorType>(op.getMask().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    // Tensor types, outermost first: mask [1, 1, 1|R, N], top_k [1, 1, R,
    // P], score [1, 1, R, Q], blocks [1, 1, Q, L], extra [1, 1, R, E].
    const auto leadingOnes = [](Value value) {
      if (!value)
        return true;
      auto type = cast<RankedTensorType>(value.getType());
      return type.getDimSize(0) == 1 && type.getDimSize(1) == 1;
    };
    const int64_t maskRows = maskType.getDimSize(2);
    Value blocks = op.getBlocks();
    Value extra = op.getExtra();
    if (!leadingOnes(op.getMask()) || !leadingOnes(op.getTopK()) ||
        !leadingOnes(op.getScore()) || !leadingOnes(blocks) ||
        !leadingOnes(extra) ||
        (maskRows != 1 &&
         !haveEquivalentGgmlDimensionExtent(op.getMask(), 2, op.getTopK(), 2)))
      return op.emitOpError("HIP lowering takes one plane of rows and a mask "
                            "of one row or one a row");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    const OpFoldResult one = rewriter.getIndexAttr(1);
    const OpFoldResult rows =
        tensor::getMixedSize(rewriter, loc, op.getTopK(), 2);
    const OpFoldResult cells =
        tensor::getMixedSize(rewriter, loc, op.getMask(), 3);
    const auto rowsOf = [&](Value value) -> Value {
      if (!value)
        return {};
      return reshapeTo(rewriter, loc, value,
                       {tensor::getMixedSize(rewriter, loc, value, 2),
                        tensor::getMixedSize(rewriter, loc, value, 3)});
    };
    Value init =
        emptyOf(rewriter, loc, {rows, cells}, resultType.getElementType());
    Value masked =
        TopKMaskOp::create(rewriter, loc, TypeRange{init.getType()}, *context,
                           rowsOf(op.getMask()), rowsOf(op.getTopK()),
                           rowsOf(op.getScore()), rowsOf(blocks), rowsOf(extra),
                           init)
            ->getResult(0);
    rewriter.replaceOp(
        op, reshapeTo(rewriter, loc, masked, {one, one, rows, cells}));
    return success();
  }
};

} // namespace

void populateGgmlSparseAttentionConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<LightningIndexerToHip, TopKMaskToHip>(patterns.getContext());
}

} // namespace mlir::hip
