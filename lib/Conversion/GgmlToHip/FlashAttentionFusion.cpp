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

/// The head widths the execution provider's token-major flash prefill takes
/// (hip_mha_flash_prefill_bsnd_supports_head_dim): any other would run its
/// attention through a materialized score matrix.
static bool hasFlashPrefillHeadWidth(int64_t width) {
  return width > 0 && width % 8 == 0 && width <= 160;
}

/// A mask of zeros, [1, 1, queries, keys] f16: every query sees every key.
static Value zeroMask(PatternRewriter &rewriter, Location loc, Value context,
                      Value query, Value key) {
  auto queryType = cast<RankedTensorType>(query.getType());
  auto keyType = cast<RankedTensorType>(key.getType());
  Type f16 = rewriter.getF16Type();
  auto maskType = RankedTensorType::get(
      {1, 1, queryType.getDimSize(1), keyType.getDimSize(1)}, f16);
  SmallVector<Value> extents, dynamicSizes;
  for (int64_t dimension : llvm::seq<int64_t>(4)) {
    Value extent =
        dimension < 2
            ? arith::ConstantIndexOp::create(rewriter, loc, 1).getResult()
            : tensor::DimOp::create(rewriter, loc, dimension == 2 ? query : key,
                                    1)
                  .getResult();
    if (maskType.isDynamicDim(dimension))
      dynamicSizes.push_back(extent);
    extents.push_back(arith::IndexCastOp::create(
        rewriter, loc, rewriter.getI64Type(), extent));
  }
  Value shape = tensor::FromElementsOp::create(
      rewriter, loc, RankedTensorType::get({4}, rewriter.getI64Type()),
      extents);
  auto zeroType = RankedTensorType::get({1, 1, 1, 1}, f16);
  Value zero = hip::ConstantOp::create(
      rewriter, loc, zeroType,
      DenseElementsAttr::get(zeroType, rewriter.getFloatAttr(f16, 0.0)));
  Value init = tensor::EmptyOp::create(rewriter, loc, maskType.getShape(), f16,
                                       dynamicSizes);
  return hip::ExpandOp::create(rewriter, loc, context, zero, shape, init)
      ->getResult(0);
}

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
    if (op.getScale().convertToDouble() <= 0.0 ||
        op.getMaxBias().convertToDouble() != 0.0 ||
        op.getLogitSoftcap().convertToDouble() != 0.0 ||
        op.getPrecision() != ggml::ComputePrecision::F32) {
      return rewriter.notifyMatchFailure(
          op, "requires f32 GGML flash-attention semantics");
    }

    // Keys and values may be f16 copies of the permutations (a vision
    // encoder casts its head-major keys): the token-major source, cast to
    // f16 instead, is the same cache.
    const auto halfCopy = [](Value value) -> ggml::CpyOp {
      auto copy = value.getDefiningOp<ggml::CpyOp>();
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!copy || copy.getDestination() || !copy->hasOneUse() || !type ||
          !type.getElementType().isF16() ||
          !copy.getSource().getDefiningOp<ggml::PermuteOp>())
        return {};
      return copy;
    };
    ggml::CpyOp keyCopy = halfCopy(op.getKey());
    ggml::CpyOp valueCopy = halfCopy(op.getValue());
    auto queryPermute = op.getQuery().getDefiningOp<ggml::PermuteOp>();
    auto keyPermute = (keyCopy ? keyCopy.getSource() : op.getKey())
                          .getDefiningOp<ggml::PermuteOp>();
    auto valuePermute = (valueCopy ? valueCopy.getSource() : op.getValue())
                            .getDefiningOp<ggml::PermuteOp>();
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
    // The type the kernel reads a copied source at.
    const auto readType = [](Value source, ggml::CpyOp copy) {
      auto type = dyn_cast<RankedTensorType>(source.getType());
      return type && copy
                 ? RankedTensorType::get(type.getShape(),
                                         copy.getType().getElementType())
                 : type;
    };
    // Without a mask (a vision encoder's attention over all its patches)
    // every query sees every key: a mask of zeros, made below.
    Value mask = op.getMask();
    auto queryType = dyn_cast<RankedTensorType>(query.getType());
    auto keyType = readType(key, keyCopy);
    auto valueType = readType(value, valueCopy);
    if ((keyCopy || valueCopy) &&
        (!keyCopy || !valueCopy || keyPermute == valuePermute ||
         !isa<FloatType>(
             cast<RankedTensorType>(key.getType()).getElementType()) ||
         !isa<FloatType>(
             cast<RankedTensorType>(value.getType()).getElementType())))
      return rewriter.notifyMatchFailure(
          op, "requires both keys and values copied from their own "
              "permutations");
    auto maskType =
        mask ? dyn_cast<RankedTensorType>(mask.getType()) : RankedTensorType();
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!queryType || !keyType || !valueType || (mask && !maskType) ||
        !resultType || queryType.getRank() != 4 || keyType.getRank() != 4 ||
        valueType.getRank() != 4 || (maskType && maskType.getRank() != 4) ||
        resultType.getRank() != 4 ||
        !(queryType.getElementType().isF32() ||
          queryType.getElementType().isF16()) ||
        resultType.getElementType() != queryType.getElementType() ||
        !keyType.getElementType().isF16() ||
        !valueType.getElementType().isF16() ||
        (maskType && !maskType.getElementType().isF16()) ||
        resultType.getShape().drop_back() != queryType.getShape().drop_back() ||
        resultType.getDimSize(3) != valueType.getDimSize(3)) {
      return rewriter.notifyMatchFailure(
          op, "requires F32 BSHD query/result and F16 BSGD caches");
    }
    // The values: a cache like the keys', or the first columns of the keys'.
    const bool latentValues = !valueCopy && valueType != keyType;
    if (latentValues && !isLeadingColumnsOf(value, key)) {
      return rewriter.notifyMatchFailure(
          op, "requires the values' cache to be the keys' or their first "
              "columns");
    }
    // A copied key or value is read from its cast, which is dense.
    if (!isKnownContiguous(query) || (!keyCopy && !isKnownContiguous(key)) ||
        (!latentValues && !valueCopy && !isKnownContiguous(value))) {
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
        (mask &&
         ((maskType.getDimSize(0) != 1 && maskType.getDimSize(0) != batch) ||
          maskType.getDimSize(1) != 1 ||
          !haveEquivalentGgmlDimensionExtent(key, 1, mask, 3))) ||
        !haveEquivalentGgmlDimensionExtent(key, 1, value, 1)) {
      return rewriter.notifyMatchFailure(
          op, "requires compatible grouped-attention geometry");
    }
    if (mask && !haveEquivalentGgmlDimensionExtent(query, 1, mask, 2)) {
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
    // Sinks: one f32 logit per query head, read as stored. Checked before
    // anything is created, so a refusal leaves the IR as it was.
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
    // Without a mask, every query of an image over every key of it, head for
    // head: the execution provider's flash prefill (hip.multi_head_attention,
    // its token-major form) - not the cache kernel over a mask of zeros.
    if (!mask && !sinks && !latentValues && queryHeads == kvHeads &&
        hasFlashPrefillHeadWidth(headDimension) &&
        valueDimension == headDimension) {
      if (failed(multiHeadAttention(op, rewriter, *context, query, key, value,
                                    init)))
        return failure();
      eraseInputs(rewriter, queryPermute, keyPermute, valuePermute, keyCopy,
                  valueCopy);
      return success();
    }
    // A sparse attention's mask bounds the keys each query sees.
    Value maxVisible =
        mask ? maxVisibleCells(rewriter, op.getLoc(), mask) : Value();
    if (!mask)
      mask = zeroMask(rewriter, op.getLoc(), *context, query, key);
    if (keyCopy) {
      key = castTensor(rewriter, op.getLoc(), *context, key,
                       rewriter.getF16Type());
      value = castTensor(rewriter, op.getLoc(), *context, value,
                         rewriter.getF16Type());
      if (!key || !value)
        return failure();
    }

    if (queryType.getElementType().isF16()) {
      if (sinks || latentValues || headDimension != valueDimension)
        return rewriter.notifyMatchFailure(
            op, "FP16 GQA requires equal key/value widths and no sinks");
      if (failed(halfAttention(op, rewriter, *context, query, key, value, mask,
                               init)))
        return failure();
      eraseInputs(rewriter, queryPermute, keyPermute, valuePermute, keyCopy,
                  valueCopy);
      return success();
    }

    // The rows this step's cache update writes do not bound the rows its
    // queries see: llama.cpp reuses freed cells (seq_rm moves the head back),
    // so a step can write below cells that are still live. Without
    // written_rows the kernel reads the extent off the mask.
    Operation *valueView = latentValues ? value.getDefiningOp() : nullptr;
    auto fused = TokenMajorGqaOp::create(
        rewriter, op.getLoc(), TypeRange{resultType}, *context, query, key,
        latentValues ? key : value, mask, sinks, /*written_rows=*/Value(),
        maxVisible, init, op.getScaleAttr());
    copyGgmlResultProvenanceAttrs(op, fused);

    rewriter.replaceOp(op, fused.getResultTensors());
    eraseInputs(rewriter, queryPermute, keyPermute, valuePermute, keyCopy,
                valueCopy);
    if (valueView)
      rewriter.eraseOp(valueView);
    return success();
  }

  static void eraseInputs(PatternRewriter &rewriter, ggml::PermuteOp query,
                          ggml::PermuteOp key, ggml::PermuteOp value,
                          ggml::CpyOp keyCopy, ggml::CpyOp valueCopy) {
    rewriter.eraseOp(query);
    if (keyCopy)
      rewriter.eraseOp(keyCopy);
    if (valueCopy)
      rewriter.eraseOp(valueCopy);
    rewriter.eraseOp(key);
    rewriter.eraseOp(value);
  }

  /// `op` as hip.multi_head_attention over the token-major query, keys and
  /// values [B, S, H, D] read as [B, S, H * D] in f16, its f16 result widened
  /// into `init`, `op`'s result.
  // The existing GGML token-major kernel takes FP32 rows. For an FP16
  // graph preserve Q/Y and feed the explicit GGML mask to the complete
  // HIP GQA entry as additive bias. It consumes all cache rows with no
  // implicit causal triangle: the GGML mask defines every visible cell.
  // This entry can use its existing decomposed path and private BNSH cache
  // outputs; those layout/copy costs belong in the reported full entry.
  static LogicalResult halfAttention(ggml::FlashAttentionExtOp op,
                                     PatternRewriter &rewriter, Value context,
                                     Value query, Value key, Value value,
                                     Value mask, Value init) {
    const Location loc = op.getLoc();
    auto qType = cast<RankedTensorType>(query.getType());
    auto kType = cast<RankedTensorType>(key.getType());
    const int64_t batch = qType.getDimSize(0);
    const int64_t heads = qType.getDimSize(2);
    const int64_t groups = kType.getDimSize(2);
    const int64_t width = qType.getDimSize(3);
    auto rows = [&](Value tensor) -> Value {
      auto type = cast<RankedTensorType>(tensor.getType());
      return tensor::CollapseShapeOp::create(
          rewriter, loc,
          RankedTensorType::get({type.getDimSize(0), type.getDimSize(1),
                                 type.getDimSize(2) * type.getDimSize(3)},
                                type.getElementType()),
          tensor, SmallVector<ReassociationIndices>{{0}, {1}, {2, 3}});
    };
    Value q = rows(query), k = rows(key), v = rows(value), out = rows(init);
    Value capacity = tensor::DimOp::create(rewriter, loc, key, 1);
    Value length = arith::IndexCastOp::create(rewriter, loc,
                                              rewriter.getI32Type(), capacity);
    // Match the GQA uniform-length contract. With no past cache the
    // bidirectional entry uses the full key extent; the explicit mask
    // determines visibility. Uniform metadata also forwards the host length
    // instead of reading this device tensor back before dispatch.
    Value lastIndex = arith::SubIOp::create(
        rewriter, loc, length,
        arith::ConstantIntOp::create(rewriter, loc, 1, 32));
    auto lengthsType = RankedTensorType::get({batch}, rewriter.getI32Type());
    Value lengths = tensor::FromElementsOp::create(
        rewriter, loc, lengthsType, SmallVector<Value>(batch, lastIndex));
    Value total = tensor::FromElementsOp::create(
        rewriter, loc, RankedTensorType::get({}, rewriter.getI32Type()),
        ValueRange{length});
    auto cacheType = RankedTensorType::get(
        {batch, groups, kType.getDimSize(1), width}, rewriter.getF16Type());
    SmallVector<Value> dynamicSizes;
    if (kType.isDynamicDim(1))
      dynamicSizes.push_back(capacity);
    Value presentKey =
        tensor::EmptyOp::create(rewriter, loc, cacheType.getShape(),
                                cacheType.getElementType(), dynamicSizes);
    Value presentValue =
        tensor::EmptyOp::create(rewriter, loc, cacheType.getShape(),
                                cacheType.getElementType(), dynamicSizes);
    auto attended = hip::GqaOp::create(
        rewriter, loc, TypeRange{out.getType(), cacheType, cacheType}, context,
        q, k, v, /*past_key=*/Value(), /*past_value=*/Value(), lengths, total,
        /*cos=*/Value(), /*sin=*/Value(), /*positions=*/Value(), mask,
        /*head_sink=*/Value(), /*k_scale=*/Value(), /*v_scale=*/Value(),
        /*key_bias=*/Value(), out, presentKey, presentValue, /*qk=*/Value(),
        rewriter.getI64IntegerAttr(heads), rewriter.getI64IntegerAttr(groups),
        op.getScaleAttr(), rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(0), rewriter.getF32FloatAttr(0.0f),
        rewriter.getI64IntegerAttr(-1), rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(0), rewriter.getStringAttr("NONE"),
        rewriter.getStringAttr("NONE"), rewriter.getI64IntegerAttr(8),
        rewriter.getBoolAttr(true), rewriter.getUnitAttr());
    OpFoldResult tokens = tensor::getMixedSize(rewriter, loc, init, 1);
    Value result = tensor::ExpandShapeOp::create(
        rewriter, loc, cast<RankedTensorType>(init.getType()),
        attended.getResultTensors().front(),
        SmallVector<ReassociationIndices>{{0}, {1}, {2, 3}},
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(batch), tokens,
                                  rewriter.getIndexAttr(heads),
                                  rewriter.getIndexAttr(width)});
    copyGgmlResultProvenanceAttrs(op, result.getDefiningOp());
    rewriter.replaceOp(op, result);
    return success();
  }

  static LogicalResult multiHeadAttention(ggml::FlashAttentionExtOp op,
                                          PatternRewriter &rewriter,
                                          Value context, Value query, Value key,
                                          Value value, Value init) {
    const Location loc = op.getLoc();
    Type f16 = rewriter.getF16Type();
    const auto rows = [&](Value tensor) {
      Value half = castTensor(rewriter, loc, context, tensor, f16);
      if (!half)
        return Value();
      auto type = cast<RankedTensorType>(half.getType());
      const int64_t width = type.getDimSize(2) * type.getDimSize(3);
      return Value(tensor::CollapseShapeOp::create(
          rewriter, loc,
          RankedTensorType::get({type.getDimSize(0), type.getDimSize(1), width},
                                f16),
          half, SmallVector<ReassociationIndices>{{0}, {1}, {2, 3}}));
    };
    Value q = rows(query), k = rows(key), v = rows(value);
    if (!q || !k || !v)
      return failure();
    auto queryType = cast<RankedTensorType>(query.getType());
    auto rowsType = cast<RankedTensorType>(q.getType());
    SmallVector<Value> dynamicSizes;
    const OpFoldResult tokens = tensor::getMixedSize(rewriter, loc, q, 1);
    if (rowsType.isDynamicDim(1))
      dynamicSizes.push_back(cast<Value>(tokens));
    Value outputInit = tensor::EmptyOp::create(
        rewriter, loc, rowsType.getShape(), f16, dynamicSizes);
    auto attended = hip::MultiHeadAttentionOp::create(
        rewriter, loc, TypeRange{rowsType}, context, q, k, v,
        /*bias=*/Value(), /*key_padding_mask=*/Value(),
        /*attention_bias=*/Value(), /*past_key=*/Value(),
        /*past_value=*/Value(), /*past_sequence_length=*/Value(),
        /*cache_indirection=*/Value(), /*row_ids=*/Value(),
        /*col_ids=*/Value(), outputInit, /*present_key=*/Value(),
        /*present_value=*/Value(), /*qk=*/Value(),
        rewriter.getI64IntegerAttr(queryType.getDimSize(2)),
        rewriter.getF32FloatAttr(-10000.0f), op.getScaleAttr(),
        rewriter.getI64IntegerAttr(0));
    auto headsType = RankedTensorType::get(queryType.getShape(), f16);
    Value heads = tensor::ExpandShapeOp::create(
        rewriter, loc, headsType, attended.getResultTensors().front(),
        SmallVector<ReassociationIndices>{{0}, {1}, {2, 3}},
        SmallVector<OpFoldResult>{
            rewriter.getIndexAttr(queryType.getDimSize(0)), tokens,
            rewriter.getIndexAttr(queryType.getDimSize(2)),
            rewriter.getIndexAttr(queryType.getDimSize(3))});
    if (cast<RankedTensorType>(init.getType()).getElementType().isF16()) {
      copyGgmlResultProvenanceAttrs(op, heads.getDefiningOp());
      rewriter.replaceOp(op, heads);
      return success();
    }
    auto widened = hip::CastOp::create(
        rewriter, loc, TypeRange{init.getType()}, context, heads, init,
        rewriter.getI64IntegerAttr(
            *getHipCastElementTypeCode(rewriter.getF32Type())));
    copyGgmlResultProvenanceAttrs(op, widened);
    rewriter.replaceOp(op, widened.getResultTensors());
    return success();
  }
};

} // namespace

void populateGgmlFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseFlashAttentionLayout>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
