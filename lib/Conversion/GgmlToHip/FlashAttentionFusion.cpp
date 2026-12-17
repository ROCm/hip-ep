/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- FlashAttentionFusion.cpp - GGML grouped-attention fusion ---------===//

#include "GgmlToHipUtils.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace hip {
namespace {

static bool hasPermutation(ggml::PermuteOp op, ArrayRef<int64_t> expected) {
  ArrayAttr axes = op.getAxes();
  if (axes.size() != expected.size())
    return false;
  for (auto [attribute, value] : llvm::zip_equal(axes, expected)) {
    auto axis = dyn_cast<IntegerAttr>(attribute);
    if (!axis || axis.getInt() != value)
      return false;
  }
  return true;
}

/// Prove the result extents of a candidate layout-only permutation. The
/// BSHD/BNSH permutation used here is self-inverse, so the GGML axes attribute
/// and MLIR output-to-input dimension map are both [0, 2, 1, 3].
static bool hasPermutationExtents(ggml::PermuteOp op,
                                  ArrayRef<int64_t> outputToInput) {
  auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!inputType || !resultType ||
      inputType.getRank() != static_cast<int64_t>(outputToInput.size()) ||
      resultType.getRank() != static_cast<int64_t>(outputToInput.size()) ||
      inputType.getElementType() != resultType.getElementType()) {
    return false;
  }

  for (auto [outputDimension, inputDimension] :
       llvm::enumerate(outputToInput)) {
    if (!haveEquivalentGgmlDimensionExtent(op.getInput(), inputDimension,
                                           op.getResult(), outputDimension)) {
      return false;
    }
  }
  return true;
}

static bool isKnownContiguous(Value value) {
  return hasDenseInputEvidence(value);
}

/// Whether `value` is the first columns of each of `key`'s rows: a latent
/// attention reads its values from its keys' cache (a view of the keys at
/// their start, in their strides, narrower).
static bool isLeadingColumnsOf(Value value, Value key) {
  auto view = value.getDefiningOp<ggml::ViewOp>();
  auto valueType = dyn_cast<RankedTensorType>(value.getType());
  auto keyType = dyn_cast<RankedTensorType>(key.getType());
  if (!view || view.getInput() != key || !view->hasOneUse() || !valueType ||
      !keyType || valueType.getElementType() != keyType.getElementType() ||
      valueType.getShape().drop_back() != keyType.getShape().drop_back() ||
      ShapedType::isDynamic(valueType.getDimSize(3)) ||
      ShapedType::isDynamic(keyType.getDimSize(3)) ||
      valueType.getDimSize(3) >= keyType.getDimSize(3))
    return false;
  ArrayRef<Attribute> valueStrides = getConvertedGgmlStrides(value);
  ArrayRef<Attribute> keyStrides = getConvertedGgmlStrides(key);
  Attribute valueOffset = getConvertedGgmlOffset(value);
  return !valueStrides.empty() && valueStrides == keyStrides && valueOffset &&
         valueOffset == getConvertedGgmlOffset(key);
}

/// Recognize the layout boundary around GGML FLASH_ATTN_EXT and retain its
/// explicit-mask semantics in one HIP operation. This is deliberately a
/// pre-conversion fusion: erasing the now-dead source permutes is safe in the
/// ordinary greedy rewrite driver and prevents them from becoming observable
/// device copies during the subsequent full dialect conversion.
struct FuseFlashAttentionLayout final
    : OpRewritePattern<ggml::FlashAttentionExtOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::FlashAttentionExtOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getMask() || op.getScale().convertToDouble() <= 0.0 ||
        op.getMaxBias().convertToDouble() != 0.0 ||
        op.getLogitSoftcap().convertToDouble() != 0.0 ||
        op.getPrecision() != ggml::ComputePrecision::F32) {
      return rewriter.notifyMatchFailure(
          op, "requires explicit-mask f32 GGML flash-attention semantics");
    }

    auto queryPermute = op.getQuery().getDefiningOp<ggml::PermuteOp>();
    auto keyPermute = op.getKey().getDefiningOp<ggml::PermuteOp>();
    auto valuePermute = op.getValue().getDefiningOp<ggml::PermuteOp>();
    constexpr int64_t kTokenMajorToHeadMajor[] = {0, 2, 1, 3};
    if (!queryPermute || !keyPermute || !valuePermute ||
        !queryPermute->hasOneUse() || !keyPermute->hasOneUse() ||
        !valuePermute->hasOneUse() ||
        !hasPermutation(queryPermute, kTokenMajorToHeadMajor) ||
        !hasPermutation(keyPermute, kTokenMajorToHeadMajor) ||
        !hasPermutation(valuePermute, kTokenMajorToHeadMajor)) {
      return rewriter.notifyMatchFailure(
          op, "requires single-use BSHD-to-BNSH input permutations");
    }
    if (!hasPermutationExtents(queryPermute, kTokenMajorToHeadMajor) ||
        !hasPermutationExtents(keyPermute, kTokenMajorToHeadMajor) ||
        !hasPermutationExtents(valuePermute, kTokenMajorToHeadMajor)) {
      return rewriter.notifyMatchFailure(
          op, "requires each input permutation to preserve every mapped "
              "dimension");
    }

    Value query = queryPermute.getInput();
    Value key = keyPermute.getInput();
    Value value = valuePermute.getInput();
    Value mask = op.getMask();
    auto queryType = dyn_cast<RankedTensorType>(query.getType());
    auto keyType = dyn_cast<RankedTensorType>(key.getType());
    auto valueType = dyn_cast<RankedTensorType>(value.getType());
    auto maskType = dyn_cast<RankedTensorType>(mask.getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!queryType || !keyType || !valueType || !maskType || !resultType ||
        queryType.getRank() != 4 || keyType.getRank() != 4 ||
        valueType.getRank() != 4 || maskType.getRank() != 4 ||
        resultType.getRank() != 4 || !queryType.getElementType().isF32() ||
        !resultType.getElementType().isF32() ||
        !keyType.getElementType().isF16() ||
        !valueType.getElementType().isF16() ||
        !maskType.getElementType().isF16() ||
        resultType.getShape().drop_back() != queryType.getShape().drop_back() ||
        resultType.getDimSize(3) != valueType.getDimSize(3)) {
      return rewriter.notifyMatchFailure(
          op, "requires F32 BSHD query/result and F16 BSGD caches");
    }
    // The values: a cache like the keys', or the first columns of the keys'.
    const bool latentValues = valueType != keyType;
    if (latentValues && !isLeadingColumnsOf(value, key)) {
      return rewriter.notifyMatchFailure(
          op, "requires the values' cache to be the keys' or their first "
              "columns");
    }
    if (!isKnownContiguous(query) || !isKnownContiguous(key) ||
        (!latentValues && !isKnownContiguous(value))) {
      return rewriter.notifyMatchFailure(
          op, "requires contiguous token-major query and cache inputs");
    }

    const int64_t batch = queryType.getDimSize(0);
    const int64_t queryHeads = queryType.getDimSize(2);
    const int64_t headDimension = queryType.getDimSize(3);
    const int64_t valueDimension = valueType.getDimSize(3);
    // The cache's slots may be the session's (dynamic): the kernel takes
    // them at run time, and the mask must cover the same slots.
    const int64_t cacheCapacity = keyType.getDimSize(1);
    const bool sessionCapacity = ShapedType::isDynamic(cacheCapacity);
    const int64_t kvHeads = keyType.getDimSize(2);
    if (ShapedType::isDynamic(batch) || batch <= 0 ||
        ShapedType::isDynamic(queryHeads) || queryHeads <= 0 ||
        ShapedType::isDynamic(kvHeads) || kvHeads <= 0 ||
        (!sessionCapacity && cacheCapacity <= 0) ||
        ShapedType::isDynamic(headDimension) ||
        ShapedType::isDynamic(valueDimension) ||
        !isTokenMajorGqaDimensions(headDimension, valueDimension) ||
        // A session's capacity is checked when it runs.
        (!sessionCapacity &&
         !isTokenMajorGqaCapacity(headDimension, cacheCapacity)) ||
        queryHeads % kvHeads != 0 || keyType.getDimSize(0) != batch ||
        keyType.getDimSize(3) != headDimension ||
        (maskType.getDimSize(0) != 1 && maskType.getDimSize(0) != batch) ||
        maskType.getDimSize(1) != 1 ||
        !haveEquivalentGgmlDimensionExtent(key, 1, mask, 3) ||
        !haveEquivalentGgmlDimensionExtent(key, 1, value, 1)) {
      return rewriter.notifyMatchFailure(
          op, "requires compatible grouped-attention geometry");
    }
    if (!haveEquivalentGgmlDimensionExtent(query, 1, mask, 2)) {
      return op.emitOpError(
          "cannot prove matching query and mask token dimensions for fused "
          "HIP attention");
    }
    // The result has the query's extents, but for the values' width.
    for (int64_t dimension = 0; dimension < queryType.getRank() - 1;
         ++dimension) {
      if (!haveEquivalentGgmlDimensionExtent(query, dimension, op.getResult(),
                                             dimension)) {
        return op.emitOpError(
                   "cannot prove shape-preserving fused attention dimension ")
               << dimension;
      }
    }

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    Value init =
        createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, query);
    if (!init)
      return failure();

    // The rows this step's cache update writes do not bound the rows its
    // queries see: llama.cpp reuses freed cells (seq_rm moves the head back),
    // so a step can write below cells that are still live. Without
    // written_rows the kernel reads the extent off the mask.
    // Sinks: one f32 logit per query head, read as stored.
    Value sinks = op.getSinks();
    if (sinks) {
      auto sinksType = dyn_cast<RankedTensorType>(sinks.getType());
      if (!sinksType || !sinksType.getElementType().isF32() ||
          !sinksType.hasStaticShape() ||
          sinksType.getNumElements() != queryType.getDimSize(2))
        return rewriter.notifyMatchFailure(
            op, "requires f32 attention sinks, one per query head");
    }
    Operation *valueView = latentValues ? value.getDefiningOp() : nullptr;
    auto fused = TokenMajorGqaOp::create(
        rewriter, op.getLoc(), TypeRange{resultType}, *context, query, key,
        latentValues ? key : value, mask, sinks, /*written_rows=*/Value(), init,
        op.getScaleAttr());
    copyGgmlResultProvenanceAttrs(op, fused);

    rewriter.replaceOp(op, fused.getResultTensors());
    rewriter.eraseOp(queryPermute);
    rewriter.eraseOp(keyPermute);
    rewriter.eraseOp(valuePermute);
    if (valueView)
      rewriter.eraseOp(valueView);
    return success();
  }
};

/// Unmasked self-attention - every query attends every key of its sequence,
/// as a vision encoder's does - onto hip.mha_flash_prefill:
///
///   flash_attn_ext(permute(q), k, v, mask = none)
///
/// with q [B, S, N, D] f32 token-major, and k and v [B, N, S, D] f16
/// head-major copies (GGML's cast of the permuted keys and values). The
/// kernel reads the query in f16 and writes an f16 [B, S, N, D] result, which
/// is the flash attention's own layout; both are cast. Nothing masked, nothing
/// grouped (as many key heads as query heads), as many keys as queries, and a
/// width of at most 128 (the widths the kernel was measured faster than the
/// token-major path at); anything else is left to the token-major path.
struct FuseMasklessSelfAttention final
    : OpRewritePattern<ggml::FlashAttentionExtOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::FlashAttentionExtOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getMask() || op.getSinks() || !op.getScale().isFinite() ||
        op.getScale().convertToDouble() <= 0.0 ||
        op.getMaxBias().convertToDouble() != 0.0 ||
        op.getLogitSoftcap().convertToDouble() != 0.0 ||
        op.getPrecision() != ggml::ComputePrecision::F32)
      return rewriter.notifyMatchFailure(
          op, "requires unmasked f32 GGML flash attention without sinks");
    auto queryPermute = op.getQuery().getDefiningOp<ggml::PermuteOp>();
    constexpr int64_t kTokenMajorToHeadMajor[] = {0, 2, 1, 3};
    if (!queryPermute || !queryPermute->hasOneUse() ||
        !hasPermutation(queryPermute, kTokenMajorToHeadMajor) ||
        !hasPermutationExtents(queryPermute, kTokenMajorToHeadMajor))
      return rewriter.notifyMatchFailure(
          op, "requires a single-use BSHD-to-BNSH query permutation");

    Value query = queryPermute.getInput();
    Value key = op.getKey();
    Value value = op.getValue();
    auto queryType = dyn_cast<RankedTensorType>(query.getType());
    auto keyType = dyn_cast<RankedTensorType>(key.getType());
    auto valueType = dyn_cast<RankedTensorType>(value.getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!queryType || !keyType || !valueType || !resultType ||
        queryType.getRank() != 4 || keyType.getRank() != 4 ||
        resultType.getRank() != 4 || keyType != valueType ||
        !queryType.getElementType().isF32() ||
        !resultType.getElementType().isF32() ||
        !keyType.getElementType().isF16() || resultType != queryType)
      return rewriter.notifyMatchFailure(
          op, "requires f32 [B,S,N,D] query and result and f16 [B,N,S,D] keys "
              "and values of one shape");
    // The kernel reads the keys and values as dense head-major rows: GGML's
    // cast makes them a new, dense tensor.
    // (A copy into a destination of its own is dense; one into a view of
    // another tensor need not be.)
    for (Value headMajor : {key, value}) {
      auto copy = headMajor.getDefiningOp<ggml::CpyOp>();
      if (!(copy && copy.getImplicitDestination()) &&
          !isKnownContiguous(headMajor))
        return rewriter.notifyMatchFailure(
            op, "requires dense head-major keys and values");
    }
    if (!isKnownContiguous(query))
      return rewriter.notifyMatchFailure(op, "requires a dense query");
    const int64_t heads = queryType.getDimSize(2);
    const int64_t width = queryType.getDimSize(3);
    if (ShapedType::isDynamic(heads) || ShapedType::isDynamic(width) ||
        heads <= 0 || width <= 0 || width > 128 ||
        keyType.getDimSize(1) != heads || keyType.getDimSize(3) != width ||
        !haveEquivalentGgmlDimensionExtent(query, 0, key, 0) ||
        !haveEquivalentGgmlDimensionExtent(query, 1, key, 2) ||
        !haveEquivalentGgmlDimensionExtent(key, 0, value, 0) ||
        !haveEquivalentGgmlDimensionExtent(key, 2, value, 2) ||
        !haveEquivalentGgmlDimensionExtent(key, 3, value, 3))
      return rewriter.notifyMatchFailure(
          op, "requires self-attention of one key head a query head and a "
              "width of at most 128");
    for (int64_t dimension : llvm::seq<int64_t>(4))
      if (!haveEquivalentGgmlDimensionExtent(query, dimension, op.getResult(),
                                             dimension))
        return rewriter.notifyMatchFailure(
            op, "cannot prove the attention result has the query's shape");

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    Value halfQuery =
        castTensor(rewriter, loc, *context, query, rewriter.getF16Type());
    if (!halfQuery)
      return failure();
    auto halfType =
        RankedTensorType::get(queryType.getShape(), rewriter.getF16Type());
    Value init = createGgmlEmptyTensor(rewriter, loc, halfType, query);
    if (!init)
      return failure();
    auto attention = MhaFlashPrefillOp::create(
        rewriter, loc, TypeRange{halfType}, *context, halfQuery, key, value,
        init, op.getScaleAttr());
    Value widened =
        castTensor(rewriter, loc, *context,
                   attention.getResultTensors().front(), rewriter.getF32Type());
    if (!widened)
      return failure();
    if (Operation *producer = widened.getDefiningOp())
      copyGgmlResultProvenanceAttrs(op, producer);
    rewriter.replaceOp(op, widened);
    rewriter.eraseOp(queryPermute);
    return success();
  }
};

} // namespace

void populateGgmlFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseFlashAttentionLayout, FuseMasklessSelfAttention>(
      patterns.getContext());
}

} // namespace hip
} // namespace mlir
