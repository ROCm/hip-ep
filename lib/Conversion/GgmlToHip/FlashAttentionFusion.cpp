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

/// The most cells a row of `mask` keeps when it is a TOP_K_MASK's (through
/// reshapes): its picks times their members, plus its extra cells - GGML's
/// n_kv_max of a sparse attention, from extents the step's context sets, so
/// computed rather than read off the operation. Null for any other mask.
static Value maxVisibleCells(PatternRewriter &rewriter, Location loc,
                             Value mask) {
  while (auto reshape = mask.getDefiningOp<ggml::ReshapeOp>())
    mask = reshape.getInput();
  auto topKMask = mask.getDefiningOp<ggml::TopKMaskOp>();
  if (!topKMask)
    return {};
  // Tensor types, outermost first: top_k [.., rows, picks], blocks [..,
  // picks, members], extra [.., rows, cells].
  const auto innermost = [&](Value value) -> Value {
    auto type = cast<RankedTensorType>(value.getType());
    return tensor::DimOp::create(rewriter, loc, value, type.getRank() - 1)
        .getResult();
  };
  Value cells = innermost(topKMask.getTopK());
  if (Value blocks = topKMask.getBlocks())
    cells = arith::MulIOp::create(rewriter, loc, cells, innermost(blocks));
  if (Value extra = topKMask.getExtra())
    cells = arith::AddIOp::create(rewriter, loc, cells, innermost(extra));
  return cells;
}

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
    // Sinks: one f32 logit per query head, read as stored.
    Value sinks = op.getSinks();
    if (sinks) {
      auto sinksType = dyn_cast<RankedTensorType>(sinks.getType());
      if (!sinksType || !sinksType.getElementType().isF32() ||
          !sinksType.hasStaticShape() ||
          sinksType.getNumElements() != queryHeads)
        return rewriter.notifyMatchFailure(
            op, "requires f32 attention sinks, one per query head");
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
    Value maxVisible = maxVisibleCells(rewriter, op.getLoc(), mask);
    Operation *valueView = latentValues ? value.getDefiningOp() : nullptr;
    auto fused = TokenMajorGqaOp::create(
        rewriter, op.getLoc(), TypeRange{resultType}, *context, query, key,
        latentValues ? key : value, mask, sinks, /*written_rows=*/Value(),
        maxVisible, init, op.getScaleAttr());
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

} // namespace

void populateGgmlFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseFlashAttentionLayout>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
