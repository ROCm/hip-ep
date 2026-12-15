/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "GemmGemm.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include <cmath>
#include <limits>

namespace mlir::hip {
#define GEN_PASS_DEF_DECOMPOSEMULTIHEADATTENTIONPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

Value emptyTensor(PatternRewriter &rewriter, Location loc,
                  RankedTensorType type) {
  return tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                 type.getElementType());
}

Value reshapeByExpand(PatternRewriter &rewriter, Location loc, Value input,
                      RankedTensorType resultType,
                      ArrayRef<ReassociationIndices> reassociation) {
  return tensor::ExpandShapeOp::create(rewriter, loc, resultType, input,
                                       reassociation)
      .getResult();
}

Value reshapeByCollapse(PatternRewriter &rewriter, Location loc, Value input,
                        RankedTensorType resultType,
                        ArrayRef<ReassociationIndices> reassociation) {
  return tensor::CollapseShapeOp::create(rewriter, loc, resultType, input,
                                         reassociation)
      .getResult();
}

Value transposeTensor(PatternRewriter &rewriter, Location loc, Value ctx,
                      Value input, ArrayRef<int64_t> perm) {
  auto inputType = cast<RankedTensorType>(input.getType());
  SmallVector<int64_t> shape;
  shape.reserve(perm.size());
  for (int64_t axis : perm)
    shape.push_back(inputType.getDimSize(axis));
  auto resultType = RankedTensorType::get(shape, inputType.getElementType());
  return TransposeOp::create(rewriter, loc, ctx, input,
                             emptyTensor(rewriter, loc, resultType),
                             rewriter.getI64ArrayAttr(perm))
      .getResult(0);
}

Value sliceBias(PatternRewriter &rewriter, Location loc, Value bias,
                int64_t offset, int64_t size) {
  auto biasType = cast<RankedTensorType>(bias.getType());
  auto sliceType = RankedTensorType::get({size}, biasType.getElementType());
  SmallVector<OpFoldResult> offsets{rewriter.getIndexAttr(offset)};
  SmallVector<OpFoldResult> sizes{rewriter.getIndexAttr(size)};
  SmallVector<OpFoldResult> strides{rewriter.getIndexAttr(1)};
  return tensor::ExtractSliceOp::create(rewriter, loc, sliceType, bias, offsets,
                                        sizes, strides)
      .getResult();
}

Value addTensors(PatternRewriter &rewriter, Location loc, Value ctx,
                 RankedTensorType type, Value lhs, Value rhs) {
  return AddOp::create(rewriter, loc, type, ctx, lhs, rhs,
                       emptyTensor(rewriter, loc, type))
      .getResult(0);
}

// [B, 1, 1, Sk] additive mask in the element type: 0 where a key is kept and
// the filter value where it is padded. A 1-D mask holds the number of valid
// keys per batch, a 2-D mask holds 1 for a kept key and 0 for a padded one.
Value additiveKeyMask(PatternRewriter &rewriter, Location loc, Value ctx,
                      Value mask, int64_t batch, int64_t seqKv,
                      Type elementType, const APFloat &filter) {
  auto maskType = cast<RankedTensorType>(mask.getType());
  Type i32 = maskType.getElementType();
  auto condType =
      RankedTensorType::get({batch, 1, 1, seqKv}, rewriter.getI1Type());
  auto scalarType = RankedTensorType::get({}, elementType);
  Value zero = ConstantOp::create(
      rewriter, loc, scalarType,
      DenseElementsAttr::get(
          scalarType,
          APFloat::getZero(cast<FloatType>(elementType).getFloatSemantics())));
  Value fill = ConstantOp::create(rewriter, loc, scalarType,
                                  DenseElementsAttr::get(scalarType, filter));
  auto additiveType = RankedTensorType::get({batch, 1, 1, seqKv}, elementType);
  auto select = [&](Value cond, Value whenTrue, Value whenFalse) {
    return WhereOp::create(rewriter, loc, additiveType, ctx, cond, whenTrue,
                           whenFalse, emptyTensor(rewriter, loc, additiveType))
        .getResult(0);
  };

  if (maskType.getRank() == 1) {
    auto lengthsType = RankedTensorType::get({batch, 1, 1, 1}, i32);
    SmallVector<ReassociationIndices> toBatch{{0, 1, 2, 3}};
    Value lengths = reshapeByExpand(rewriter, loc, mask, lengthsType, toBatch);
    auto keyIndexType = RankedTensorType::get({1, 1, 1, seqKv}, i32);
    SmallVector<int32_t> keyIndices(seqKv);
    for (int64_t i = 0; i < seqKv; ++i)
      keyIndices[i] = static_cast<int32_t>(i);
    Value keyIndex = ConstantOp::create(
        rewriter, loc, keyIndexType,
        DenseElementsAttr::get(keyIndexType, ArrayRef<int32_t>(keyIndices)));
    Value kept = LessOp::create(rewriter, loc, condType, ctx, keyIndex, lengths,
                                emptyTensor(rewriter, loc, condType))
                     .getResult(0);
    return select(kept, zero, fill);
  }

  auto flagsType = RankedTensorType::get({batch, 1, 1, seqKv}, i32);
  SmallVector<ReassociationIndices> toBatchKeys{{0, 1, 2}, {3}};
  Value flags = reshapeByExpand(rewriter, loc, mask, flagsType, toBatchKeys);
  auto flagZeroType = RankedTensorType::get({}, i32);
  Value flagZero = ConstantOp::create(
      rewriter, loc, flagZeroType,
      DenseElementsAttr::get(flagZeroType, ArrayRef<int32_t>{0}));
  Value padded = EqualOp::create(rewriter, loc, condType, ctx, flags, flagZero,
                                 emptyTensor(rewriter, loc, condType))
                     .getResult(0);
  return select(padded, fill, zero);
}

// Whether the product of `dims` (all non-negative) is above INT32_MAX,
// without overflowing int64_t.
static bool exceedsInt32Elements(ArrayRef<int64_t> dims) {
  if (llvm::is_contained(dims, 0))
    return false;
  int64_t limit = std::numeric_limits<int32_t>::max();
  for (int64_t dim : dims)
    limit /= dim;
  return limit == 0;
}

// Static separate query, key, and value, with an optional 1-D projection bias
// and an optional key padding mask of per-batch lengths or [B, Sk] flags.
// Everything else keeps the runtime hip.multi_head_attention kernel.
class DecomposeMultiHeadAttention
    : public OpRewritePattern<MultiHeadAttentionOp> {
public:
  // prefillMinScores: an f16 prefill whose query sequence times key sequence
  // reaches it is decomposed instead of staying on the runtime flash kernel.
  // 0 keeps every f16 prefill on the runtime kernel.
  // decomposeF16: false keeps every f16 op on the runtime kernel.
  DecomposeMultiHeadAttention(MLIRContext *ctx, int64_t prefillMinScores,
                              bool decomposeF16)
      : OpRewritePattern(ctx), prefillMinScores(prefillMinScores),
        decomposeF16(decomposeF16) {}

  LogicalResult matchAndRewrite(MultiHeadAttentionOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "present key, value, or qk");
    // row_ids/col_ids mask which keys a query may attend. The split never
    // reads them, so an op that carries them would become unmasked attention.
    if (op.getAttentionBias() || op.getPastKey() || op.getPastValue() ||
        op.getPastSequenceLength() || op.getCacheIndirection() ||
        op.getRowIds() || op.getColIds() || op.getUnidirectional() != 0)
      return rewriter.notifyMatchFailure(
          op, "attention bias, ids, past, or causal attention");
    if (!op.getKey() || !op.getValue())
      return rewriter.notifyMatchFailure(op, "packed QKV");

    auto queryType = dyn_cast<RankedTensorType>(op.getQuery().getType());
    auto keyType = dyn_cast<RankedTensorType>(op.getKey().getType());
    auto valueType = dyn_cast<RankedTensorType>(op.getValue().getType());
    auto outputType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!queryType || !keyType || !valueType || !outputType ||
        !queryType.hasStaticShape() || !keyType.hasStaticShape() ||
        !valueType.hasStaticShape() || !outputType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic shape");
    if (queryType.getRank() != 3 || keyType.getRank() != 3 ||
        valueType.getRank() != 3 || outputType.getRank() != 3)
      return rewriter.notifyMatchFailure(op, "expected rank-3 Q, K, and V");
    // An empty batch, sequence, or hidden size leaves nothing to score. The
    // split would build a matmul and a softmax over a zero extent, which no
    // test covers, so the runtime op keeps it.
    if (queryType.getNumElements() == 0 || keyType.getNumElements() == 0 ||
        valueType.getNumElements() == 0 || outputType.getNumElements() == 0)
      return rewriter.notifyMatchFailure(op, "zero-size tensor");

    // HipToTosa lowers a float matmul only for f16, bf16, and f32, and an
    // outlined kernel that fails that conversion aborts the module. f64 and
    // float8 stay on the runtime op. bf16 is not rewritten and is rejected
    // after this pattern: wrap_multi_head_attention only receives a byte
    // size, so a bf16 buffer would be read as f16.
    Type elementType = queryType.getElementType();
    if ((!elementType.isF16() && !elementType.isF32()) ||
        keyType.getElementType() != elementType ||
        valueType.getElementType() != elementType ||
        outputType.getElementType() != elementType)
      return rewriter.notifyMatchFailure(
          op, "expected f16 or f32 on Q, K, V, and the output");

    // The runtime kernel keeps f16 scores in fp32 through the scale and the
    // softmax. The split keeps them in fp32 only when the attention fusion
    // merges the two matmuls and the softmax into one rock.attention (see the
    // cast after the first matmul below). Without that fusion the first
    // matmul writes f16 scores, a large dot product overflows to infinity,
    // and the softmax returns NaN, so the caller turns f16 off when it knows
    // the fusion will not run.
    if (elementType.isF16() && !decomposeF16)
      return rewriter.notifyMatchFailure(
          op, "f16 stays on the runtime kernel without attention fusion");
    // The fusion outlines and merges only the entry block of main_graph (see
    // FuseRocMlirAnchor). An f16 op in another function, such as an outlined
    // If or Loop body, nested in a region, or in a later block of main_graph,
    // would split into f16 scores that are never merged.
    if (elementType.isF16()) {
      auto parent = dyn_cast<func::FuncOp>(op->getParentOp());
      if (!parent || parent.getSymName() != "main_graph" ||
          op->getBlock() != &parent.getBody().front())
        return rewriter.notifyMatchFailure(
            op, "f16 outside the entry block of main_graph is not fused");
    }

    int64_t numHeads = op.getNumHeads();
    int64_t batch = queryType.getDimSize(0);
    int64_t seqQ = queryType.getDimSize(1);
    int64_t queryHidden = queryType.getDimSize(2);
    int64_t seqKv = keyType.getDimSize(1);
    if (numHeads <= 0 || queryHidden % numHeads != 0 ||
        keyType.getDimSize(0) != batch ||
        keyType.getDimSize(2) != queryHidden ||
        valueType.getDimSize(0) != batch || valueType.getDimSize(1) != seqKv)
      return rewriter.notifyMatchFailure(op, "Q, K, or V shape mismatch");

    int64_t headDim = queryHidden / numHeads;
    int64_t valueHidden = valueType.getDimSize(2);
    if (valueHidden % numHeads != 0)
      return rewriter.notifyMatchFailure(op, "value hidden is not heads * dim");
    int64_t headDimV = valueHidden / numHeads;
    // The attention merge refuses heads wider than kMaxAttentionHeadDim, and
    // an unmerged f16 split writes f16 scores to memory, which can overflow.
    // The runtime kernel keeps f32 scores, so a wide f16 head stays on it. f32
    // always splits: the runtime MHA kernel is f16-only.
    if (elementType.isF16() &&
        (headDim > kMaxAttentionHeadDim || headDimV > kMaxAttentionHeadDim))
      return rewriter.notifyMatchFailure(
          op, "f16 head dim above the attention merge limit stays on the "
              "runtime kernel");
    if (outputType.getDimSize(0) != batch || outputType.getDimSize(1) != seqQ ||
        outputType.getDimSize(2) != valueHidden)
      return rewriter.notifyMatchFailure(op, "output shape mismatch");

    // Unmerged, the split writes the [B, N, Sq, Skv] scores to memory as one
    // buffer, and the kernels that read and write it (the two matmuls, the
    // mask add and the softmax) index it with 32-bit offsets. Only the merged
    // rock.attention never materializes the scores. decomposeF16 is the
    // caller's statement that the merge is on, so without it a score tensor
    // of more than INT32_MAX elements stays on the runtime kernel. An f16 op
    // without the merge was left above, so this holds f32 to the same rule
    // at that size: the runtime kernel rejects f32, which is an error instead
    // of a wrapped offset.
    if (!decomposeF16 && exceedsInt32Elements({batch, numHeads, seqQ, seqKv}))
      return rewriter.notifyMatchFailure(
          op, "score tensor above INT32_MAX elements splits only for the "
              "attention merge");

    Value bias = op.getBias();
    if (bias) {
      auto biasType = dyn_cast<RankedTensorType>(bias.getType());
      if (!biasType || biasType.getRank() != 1 ||
          biasType.getDimSize(0) != 2 * queryHidden + valueHidden ||
          biasType.getElementType() != elementType)
        return rewriter.notifyMatchFailure(
            op, "bias is not a static 1-D Q, K, and V bias");
    }

    // The 3 * B + 2 left-padding form, the 2 * B start and end form, and 3-D
    // masks stay on the runtime kernel.
    Value mask = op.getKeyPaddingMask();
    if (mask) {
      auto maskType = dyn_cast<RankedTensorType>(mask.getType());
      bool lengths = maskType && maskType.getRank() == 1 &&
                     maskType.getDimSize(0) == batch;
      bool flags = maskType && maskType.getRank() == 2 &&
                   maskType.getDimSize(0) == batch &&
                   maskType.getDimSize(1) == seqKv;
      if (!maskType || !maskType.hasStaticShape() ||
          !maskType.getElementType().isInteger(32) || !(lengths || flags))
        return rewriter.notifyMatchFailure(
            op, "key padding mask is not i32 lengths or [B, Sk] flags");
    }

    // hip_mha_flash_prefill is the f16 non-causal prefill path: query sequence
    // longer than one, and a head dim that still fits after rounding up to a
    // multiple of 16 (the kernel rejects a padded dim above 256). Wave32 takes
    // that kernel and never writes the score matrix; wave64 keeps the runtime
    // score GEMM. The pass gets target facts only as options, not the device,
    // so decomposing those shapes would drop the flash path. Decode stays
    // eligible (a head wider than the merge limit was left above), and so does
    // a prefill whose score matrix is large enough (prefillMinScores):
    // there the fusion keeps the scores on chip in one rocMLIR attention
    // kernel, which beats the runtime flash kernel. The EP defaults it to 1.
    int64_t paddedHeadDim = ((headDim + 15) / 16) * 16;
    if (elementType.isF16() && seqQ > 1 && headDimV == headDim &&
        paddedHeadDim <= 256) {
      // seqQ * seqKv >= prefillMinScores, as a ceiling division by quotient
      // and remainder: adding seqKv - 1 to a threshold near INT64_MAX would
      // overflow.
      bool largeScores = false;
      if (prefillMinScores > 0 && seqKv > 0) {
        int64_t neededQ =
            prefillMinScores / seqKv + (prefillMinScores % seqKv != 0 ? 1 : 0);
        largeScores = seqQ >= neededQ;
      }
      if (!largeScores)
        return rewriter.notifyMatchFailure(
            op, "f16 prefill stays on the runtime flash path");
    }

    // The scale attribute is f32. An f16 split scales the widened scores in
    // f32 (see below), so the scale is never rounded to f16.
    float scale = op.getScale().convertToFloat();
    if (scale == 0.0f)
      scale = 1.0f / std::sqrt(static_cast<float>(headDim));

    // f16 scores are widened to f32 before the scale (see below), so the
    // scale, the mask and the softmax all run in f32 for f16 and f32
    // attention alike.
    bool widen = elementType.isF16();
    Type softmaxElementType = widen ? rewriter.getF32Type() : elementType;

    // The runtime adds the filter in fp32, and so does the split: the mask
    // joins the f32 scores after the cast, so the f32 filter attribute is
    // used as is. A non-finite filter would turn a fully padded row into NaN
    // here, so leave such masked ops on the runtime kernel.
    APFloat filter(op.getMaskFilterValue());
    bool losesInfo = false;
    filter.convert(cast<FloatType>(softmaxElementType).getFloatSemantics(),
                   APFloat::rmNearestTiesToEven, &losesInfo);
    if (mask && (losesInfo || !filter.isFinite()))
      return rewriter.notifyMatchFailure(
          op, "mask filter is not a finite value of the score type");

    Location loc = op.getLoc();
    Value ctx = op.getCtx();
    Value query = op.getQuery();
    Value key = op.getKey();
    Value value = op.getValue();
    if (bias) {
      query = addTensors(rewriter, loc, ctx, queryType, query,
                         sliceBias(rewriter, loc, bias, 0, queryHidden));
      key =
          addTensors(rewriter, loc, ctx, keyType, key,
                     sliceBias(rewriter, loc, bias, queryHidden, queryHidden));
      value = addTensors(
          rewriter, loc, ctx, valueType, value,
          sliceBias(rewriter, loc, bias, 2 * queryHidden, valueHidden));
    }
    SmallVector<ReassociationIndices> splitLast{{0}, {1}, {2, 3}};
    auto queryHeadsType =
        RankedTensorType::get({batch, seqQ, numHeads, headDim}, elementType);
    auto keyHeadsType =
        RankedTensorType::get({batch, seqKv, numHeads, headDim}, elementType);
    auto valueHeadsType =
        RankedTensorType::get({batch, seqKv, numHeads, headDimV}, elementType);

    Value queryHeads =
        reshapeByExpand(rewriter, loc, query, queryHeadsType, splitLast);
    Value keyHeads =
        reshapeByExpand(rewriter, loc, key, keyHeadsType, splitLast);
    Value valueHeads =
        reshapeByExpand(rewriter, loc, value, valueHeadsType, splitLast);
    // [B, N, Sq, D], [B, N, D, Sk], [B, N, Sk, Dv].
    Value queryBnsh =
        transposeTensor(rewriter, loc, ctx, queryHeads, {0, 2, 1, 3});
    Value keyT = transposeTensor(rewriter, loc, ctx, keyHeads, {0, 2, 3, 1});
    Value valueBnsh =
        transposeTensor(rewriter, loc, ctx, valueHeads, {0, 2, 1, 3});

    // f16 scores are cast to f32 directly after the first matmul, and the
    // scale and the softmax run in f32; the probabilities are cast back to
    // f16 for the second matmul. The attention fusion merges this chain into
    // one rock.attention. rocMLIR narrows the f32 accumulator of the first
    // gemm to the matmul's f16 result type before the pre-softmax region, and
    // the region starts with the cast back to f32; its fast-math pass folds
    // that narrow-and-widen pair, so the accumulator reaches the softmax in
    // f32 and a dot product above the f16 range stays finite. Any f16 op
    // between the matmul and the cast would keep the narrowing.
    auto scoresType =
        RankedTensorType::get({batch, numHeads, seqQ, seqKv}, elementType);
    auto softmaxType = scoresType.clone(softmaxElementType);
    Value scores =
        MatmulOp::create(rewriter, loc, scoresType, ctx, queryBnsh, keyT,
                         emptyTensor(rewriter, loc, scoresType))
            .getResult(0);
    if (widen)
      scores = CastOp::create(rewriter, loc, TypeRange{softmaxType}, ctx,
                              scores, emptyTensor(rewriter, loc, softmaxType),
                              rewriter.getI64IntegerAttr(/*ONNX FLOAT=*/1))
                   .getResult(0);

    // The scores are f32 here for both f16 and f32 attention.
    auto scaleType = RankedTensorType::get({}, rewriter.getF32Type());
    Value scaleConst =
        ConstantOp::create(rewriter, loc, scaleType,
                           DenseElementsAttr::get(scaleType, APFloat(scale)));
    scores = MulOp::create(rewriter, loc, softmaxType, ctx, scores, scaleConst,
                           emptyTensor(rewriter, loc, softmaxType))
                 .getResult(0);
    if (mask)
      scores = addTensors(rewriter, loc, ctx, softmaxType, scores,
                          additiveKeyMask(rewriter, loc, ctx, mask, batch,
                                          seqKv, softmaxElementType, filter));
    scores = MiopenSoftmaxOp::create(rewriter, loc, softmaxType, ctx, scores,
                                     emptyTensor(rewriter, loc, softmaxType))
                 .getResult(0);
    if (widen)
      scores = CastOp::create(rewriter, loc, TypeRange{scoresType}, ctx, scores,
                              emptyTensor(rewriter, loc, scoresType),
                              rewriter.getI64IntegerAttr(/*ONNX FLOAT16=*/10))
                   .getResult(0);

    auto contextType =
        RankedTensorType::get({batch, numHeads, seqQ, headDimV}, elementType);
    Value context =
        MatmulOp::create(rewriter, loc, contextType, ctx, scores, valueBnsh,
                         emptyTensor(rewriter, loc, contextType))
            .getResult(0);
    Value outputHeads =
        transposeTensor(rewriter, loc, ctx, context, {0, 2, 1, 3});
    Value output =
        reshapeByCollapse(rewriter, loc, outputHeads, outputType, splitLast);
    rewriter.replaceOp(op, output);
    return success();
  }

private:
  int64_t prefillMinScores;
  bool decomposeF16;
};

static bool isBf16(Type type) {
  if (auto shaped = dyn_cast<ShapedType>(type))
    return shaped.getElementType().isBF16();
  return type.isBF16();
}

// The runtime kernel accepts any 2-byte element and dispatches the fp16
// path. Leaving a bf16 op in place is that miscompile, so the rocMLIR
// pipeline reports it instead of falling back.
static bool rejectBf16Attention(Operation *root) {
  bool rejected = false;
  root->walk([&](MultiHeadAttentionOp op) {
    bool bf16 = false;
    for (Value v : op->getOperands())
      bf16 = bf16 || isBf16(v.getType());
    for (Value v : op->getResults())
      bf16 = bf16 || isBf16(v.getType());
    if (!bf16)
      return;
    op.emitOpError("bf16 is not supported; the runtime kernel would "
                   "reinterpret it as f16");
    rejected = true;
  });
  return rejected;
}

struct DecomposeMultiHeadAttentionPass
    : public impl::DecomposeMultiHeadAttentionPassBase<
          DecomposeMultiHeadAttentionPass> {
  using impl::DecomposeMultiHeadAttentionPassBase<
      DecomposeMultiHeadAttentionPass>::DecomposeMultiHeadAttentionPassBase;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<DecomposeMultiHeadAttention>(&getContext(), prefillMinScores,
                                              decomposeF16);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))) ||
        rejectBf16Attention(getOperation()))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
