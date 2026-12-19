/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include <cmath>

namespace mlir {
namespace hip {
namespace {

/// onnx.Custom(com.microsoft.MultiHeadAttention) -> hip.{multi_head_attention,
/// gqa}.
///
/// Dispatch (in order):
///   1. 9-input MHA with past_key/past_value AND past_sequence_length, with
///      `past_present_share_buffer = 1` — this is Whisper decoder self-attn
///      AFTER the Task-9 ONNX surgery threads `past_sequence_length` into the
///      graph.  Lower to `hip.gqa(no_causal=false)` with `seqlens_k =
///      operands[8]` (runtime value).  Causal mask is kept (autoregressive).
///
///   2. 8-input MHA with EMPTY past_key/past_value slots — this is Whisper
///      decoder cross-attn (K/V come from encoder output, not a KV cache).
///      Lower to `hip.gqa(no_causal=true)` with `seqlens_k` as a constant
///      tensor [Skv,…,Skv] equal to the K's static sequence length.  Cross-
///      attention is bidirectional (Q can see all of K).
///
///   3. 8-input MHA with past_key/past_value but no past_sequence_length,
///      present unshared (= concat(past, this step)) - Whisper decoder
///      self-attn as onnxruntime-genai exports it. Lower to `hip.gqa` with
///      seqlens_k and the total length taken from the past's and the step's
///      shapes, causal when `unidirectional`. A rank-4 attention_bias is
///      passed to hip.gqa.
///
///   4. Self-attn with K/V the whole history [B, T, hidden], no past, and a
///      rank-4 attention_bias carrying the mask (unidirectional = 0) - the
///      decoders of onnxruntime-genai's DirectML-style builder. Lower to a
///      bidirectional `hip.gqa` over all T keys.
///
///   5. Everything else (8-input pre-surgery decoder self-attn, plain 3-input
///      MHA, models with bias / key_padding_mask, etc.) — keep the
///      existing `hip.multi_head_attention` lowering.  This preserves Llama
///      and gpt-oss behaviour and gives the unmodified Whisper self-attn form
///      a working (if slower) CPU-fallback path.
///
/// The constant `seqlens_k` / `total_sequence_length` for the cross-attn case
/// are emitted as `arith.constant` (not `onnx.Constant`): the greedy rewrite
/// driver runs with `ExistingOps` strictness, so newly-emitted onnx.* ops
/// would NOT be picked up by their lowering patterns in this pass.  See the
/// same comment in `AttentionConversion.cpp`.
/// Present key and value are both produced, present_key as the
/// concatenation of past_key [B, N, P, d] and this step's key [B, S, hidden]
/// (dynamic, or P + S when all three are static). A present as long as the
/// past is a shared buffer, which this form cannot express.
bool presentConcatenatesPast(mlir::Operation *op, mlir::Value pastKey,
                             mlir::Value key) {
  if (op->getNumResults() < 3)
    return false;
  auto present =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(1).getType());
  auto past = mlir::dyn_cast<mlir::RankedTensorType>(pastKey.getType());
  auto step = mlir::dyn_cast<mlir::RankedTensorType>(key.getType());
  if (!present || !past || !step || present.getRank() != 4 ||
      past.getRank() != 4 || step.getRank() != 3)
    return false;
  if (present.isDynamicDim(2))
    return true;
  return !past.isDynamicDim(2) && !step.isDynamicDim(1) &&
         present.getDimSize(2) == past.getDimSize(2) + step.getDimSize(1);
}

struct MultiHeadAttentionToHip : public mlir::RewritePattern {
  MultiHeadAttentionToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult MultiHeadAttentionToHip::matchAndRewrite(
    mlir::Operation *op, mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "MultiHeadAttention")
    return rewriter.notifyMatchFailure(op,
                                       "not a MultiHeadAttention operation");

  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft")
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for MultiHeadAttention");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();

  // MS MultiHeadAttention spec: 1-10 inputs.
  size_t numOps = op->getNumOperands();
  if (numOps < 1 || numOps > 10)
    return rewriter.notifyMatchFailure(
        op, "MultiHeadAttention expects 1-10 operands");

  // Helper: get optional operand (check for NoneType / out-of-range).
  auto getOptionalOperand = [&](size_t idx) -> mlir::Value {
    if (idx >= numOps)
      return nullptr;
    mlir::Value val = op->getOperand(idx);
    if (mlir::isa<mlir::NoneType>(val.getType()))
      return nullptr;
    return val;
  };

  // === Extract Inputs (MS MultiHeadAttention spec order 1-10) ===

  // Input 1: query (required)
  mlir::Value query = op->getOperand(0);

  // Inputs 2-3: key / value (optional - packed QKV in query if both absent)
  mlir::Value key = getOptionalOperand(1);
  mlir::Value value = getOptionalOperand(2);

  // Input 4: bias (optional - input projection bias)
  mlir::Value bias = getOptionalOperand(3);

  // Input 5: key_padding_mask (optional)
  mlir::Value keyPaddingMask = getOptionalOperand(4);

  // Input 6: attention_bias (optional - added to Q*K')
  mlir::Value attentionBias = getOptionalOperand(5);

  // Inputs 7-8: past_key / past_value (optional - KV cache)
  mlir::Value pastKey = getOptionalOperand(6);
  mlir::Value pastValue = getOptionalOperand(7);

  // Input 9: past_sequence_length (optional - buffer sharing)
  mlir::Value pastSequenceLength = getOptionalOperand(8);

  // Input 10: cache_indirection (optional - beam search)
  mlir::Value cacheIndirection = getOptionalOperand(9);

  // === Extract Attributes ===

  auto numHeadsAttrOnnx = op->getAttrOfType<mlir::IntegerAttr>("num_heads");
  if (!numHeadsAttrOnnx)
    return rewriter.notifyMatchFailure(op, "missing num_heads attribute");
  auto numHeadsAttr =
      rewriter.getI64IntegerAttr(numHeadsAttrOnnx.getValue().getSExtValue());

  // Optional attribute helpers with defaults.
  auto getFloatAttr = [&](const char *name,
                          float defaultVal) -> mlir::FloatAttr {
    auto attr = op->getAttrOfType<mlir::FloatAttr>(name);
    return attr ? attr : rewriter.getF32FloatAttr(defaultVal);
  };

  auto getI64Attr = [&](const char *name,
                        int64_t defaultVal) -> mlir::IntegerAttr {
    auto attr = op->getAttrOfType<mlir::IntegerAttr>(name);
    // Convert ONNX signed integer to signless integer for HIP dialect.
    return attr ? rewriter.getI64IntegerAttr(attr.getValue().getSExtValue())
                : rewriter.getI64IntegerAttr(defaultVal);
  };

  // ONNX spec defaults: mask_filter_value = -10000.0, scale = 1/sqrt(head_size)
  // (we pass 0.0 as a runtime sentinel meaning "auto-compute at runtime",
  // matching the GQA convention).
  auto maskFilterValueAttr = getFloatAttr("mask_filter_value", -10000.0f);
  auto scaleAttr = getFloatAttr("scale", 0.0f);
  auto unidirectionalAttr = getI64Attr("unidirectional", 0);

  // === Whisper-style dispatch to hip.gqa ====================================
  //
  // Branch 2 (decoder self-attn after Task-9 surgery): 9-input form, both
  // past_* present, AND the past_sequence_length operand (slot 8) present.
  // Bias / mask / attention_bias / cache_indirection must all be absent —
  // those signals would require additional hip.gqa wiring that this
  // Whisper-targeted path doesn't model.
  //
  // The discriminator is the PRESENCE of the past_sequence_length operand, NOT
  // a past_present_share_buffer attribute. ORT's
  // com.microsoft.MultiHeadAttention schema rejects that attribute (it lives on
  // GroupQueryAttention/Attention), so the Task-9 surgery threads only the
  // input — and the input alone uniquely identifies the shared-buffer self-attn
  // form (cross-attn has empty slot 8; plain self-attn without surgery has no
  // slot 8 at all).
  const bool noExtraInputs =
      !bias && !keyPaddingMask && !attentionBias && !cacheIndirection;
  // hip.gqa adds a rank-4 [B|1, N|1, S, T] attention_bias of the query's
  // element type to the scores; any other bias keeps the default lowering.
  auto gqaBias = [&]() -> bool {
    if (!attentionBias)
      return false;
    auto biasType =
        mlir::dyn_cast<mlir::RankedTensorType>(attentionBias.getType());
    auto queryType = mlir::dyn_cast<mlir::RankedTensorType>(query.getType());
    return biasType && queryType && biasType.getRank() == 4 &&
           biasType.getElementType() == queryType.getElementType();
  };
  const bool noExtraInputsButBias = !bias && !keyPaddingMask &&
                                    !cacheIndirection &&
                                    (!attentionBias || gqaBias());
  const bool hasFullSelfAttnTrio =
      key && value && pastKey && pastValue && pastSequenceLength;

  if (noExtraInputs && hasFullSelfAttnTrio) {
    // Decoder self-attn with past, post-surgery → hip.gqa(no_causal=false).
    //
    // seqlens_k: ONNX threads this as a [1]-i32 input named
    // `past_sequence_length` (1-D, batch=1 today).  hip.gqa expects a 1-D
    // [B]-i32 seqlens_k.  These match — we forward operand[8] directly.
    //
    // total_seq_len: the runtime infers `(past_seq_len + S)` itself from
    // seqlens_k + the query's S dim, so we don't need to compute it on the
    // MLIR side.  We pass `seqlens_k` again as a placeholder (any rank-0 or
    // rank-1 i32 tensor works since the kernel reads seqlens_k for the actual
    // KV length).  Actually hip.gqa REQUIRES a scalar total_seq_len, so we
    // emit a constant tensor of `present_key.shape[2]` — the static buffer
    // size from the IR (== `past_sequence_length_max + S`, baked in at compile
    // time).
    auto presentKType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(1).getType());
    if (!presentKType || presentKType.getRank() != 4 ||
        presentKType.isDynamicDim(2))
      return rewriter.notifyMatchFailure(
          op, "post-surgery self-attn requires present_key with static dim 2");
    const int64_t totalLen = presentKType.getDimSize(2);

    auto i32Ty = rewriter.getIntegerType(32);
    auto totalSeqLenType = mlir::RankedTensorType::get({}, i32Ty);
    auto totalSeqLenAttr = mlir::DenseElementsAttr::get(
        totalSeqLenType, llvm::APInt(32, totalLen, /*isSigned=*/true));
    mlir::Value totalSeqLen =
        mlir::arith::ConstantOp::create(rewriter, loc, totalSeqLenAttr);

    auto outputType =
        mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    auto presentValueType =
        mlir::cast<mlir::RankedTensorType>(op->getResult(2).getType());

    return buildHipGqaCall(
        op, rewriter, context, query, key, value, pastKey, pastValue,
        /*seqlensK=*/pastSequenceLength, totalSeqLen,
        numHeadsAttr.getValue().getSExtValue(),
        scaleAttr.getValue().convertToFloat(), /*noCausal=*/false, outputType,
        presentKType, presentValueType);
  }

  // Branch 3 (decoder self-attn as onnxruntime-genai exports Whisper, past
  // and present unshared): K/V of this step [B, S, hidden], past [B, N, P,
  // head], present = concat(past, this step) [B, N, P + S, head], no
  // past_sequence_length. Lower to hip.gqa with seqlens_k = P + S - 1 and
  // total P + S taken from the shapes, causal when unidirectional. An
  // attention_bias [B, N, S, P + S] (onnxruntime-genai's DirectML-style
  // decoders, unidirectional = 0, the bias carrying the causal mask) is added
  // to the scores.
  if (noExtraInputsButBias && key && value && pastKey && pastValue &&
      !pastSequenceLength && presentConcatenatesPast(op, pastKey, key)) {
    auto pastType = mlir::dyn_cast<mlir::RankedTensorType>(pastKey.getType());
    auto queryType = mlir::dyn_cast<mlir::RankedTensorType>(query.getType());
    auto keyType = mlir::dyn_cast<mlir::RankedTensorType>(key.getType());
    if (!pastType || pastType.getRank() != 4 || !queryType ||
        queryType.getRank() != 3 || !keyType || keyType.getRank() != 3)
      return rewriter.notifyMatchFailure(
          op, "unshared self-attn expects BSH query/key and BNSH past");

    auto i32Ty = rewriter.getIntegerType(32);
    mlir::Value pastLen =
        mlir::tensor::DimOp::create(rewriter, loc, pastKey, 2);
    mlir::Value stepLen = mlir::tensor::DimOp::create(rewriter, loc, key, 1);
    mlir::Value total =
        mlir::arith::AddIOp::create(rewriter, loc, pastLen, stepLen);
    mlir::Value one = mlir::arith::ConstantIndexOp::create(rewriter, loc, 1);
    mlir::Value last = mlir::arith::SubIOp::create(rewriter, loc, total, one);
    mlir::Value lastI32 =
        mlir::arith::IndexCastOp::create(rewriter, loc, i32Ty, last);
    mlir::Value totalI32 =
        mlir::arith::IndexCastOp::create(rewriter, loc, i32Ty, total);
    mlir::Value batchSize =
        mlir::tensor::DimOp::create(rewriter, loc, query, 0);
    mlir::Value seqlensK = mlir::tensor::SplatOp::create(
        rewriter, loc, lastI32,
        mlir::RankedTensorType::get({mlir::ShapedType::kDynamic}, i32Ty),
        mlir::ValueRange{batchSize});
    mlir::Value totalSeqLen = mlir::tensor::FromElementsOp::create(
        rewriter, loc, mlir::RankedTensorType::get({}, i32Ty),
        mlir::ValueRange{totalI32});
    auto outputType =
        mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    auto presentKType =
        mlir::cast<mlir::RankedTensorType>(op->getResult(1).getType());
    auto presentVType =
        mlir::cast<mlir::RankedTensorType>(op->getResult(2).getType());
    return buildHipGqaCall(
        op, rewriter, context, query, key, value, pastKey, pastValue, seqlensK,
        totalSeqLen, numHeadsAttr.getValue().getSExtValue(),
        scaleAttr.getValue().convertToFloat(),
        /*noCausal=*/unidirectionalAttr.getValue().getSExtValue() == 0,
        outputType, presentKType, presentVType, attentionBias,
        /*presentLength=*/total);
  }

  // Branch 4 (decoder self-attn whose graph concatenates the cache and
  // repeats the KV heads itself, as onnxruntime-genai's DirectML-style
  // builder exports GQA models): key/value [B, T, hidden] are the whole
  // history, there is no past, and attention_bias [B, N, S, T] carries the
  // causal and padding mask (unidirectional = 0). Lower to a bidirectional
  // hip.gqa over all T keys; its present cache is internal.
  // The layout checks are part of the condition so that a key that does not
  // fit (BNSH, dynamic hidden size) falls through to the default lowering.
  auto fullHistoryTypes = [&]() -> bool {
    auto queryType = mlir::dyn_cast<mlir::RankedTensorType>(query.getType());
    auto keyType = mlir::dyn_cast<mlir::RankedTensorType>(key.getType());
    auto valueType = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
    const int64_t heads = numHeadsAttr.getValue().getSExtValue();
    return queryType && queryType.getRank() == 3 && keyType &&
           keyType.getRank() == 3 && valueType == keyType &&
           !keyType.isDynamicDim(2) && heads > 0 &&
           keyType.getDimSize(2) % heads == 0;
  };
  if (noExtraInputsButBias && attentionBias && key && value && !pastKey &&
      !pastValue && !pastSequenceLength && op->getNumResults() == 1 &&
      unidirectionalAttr.getValue().getSExtValue() == 0 && fullHistoryTypes()) {
    auto keyType = mlir::cast<mlir::RankedTensorType>(key.getType());
    const int64_t numHeads = numHeadsAttr.getValue().getSExtValue();

    auto i32Ty = rewriter.getIntegerType(32);
    mlir::Value total = mlir::tensor::DimOp::create(rewriter, loc, key, 1);
    mlir::Value totalI32 =
        mlir::arith::IndexCastOp::create(rewriter, loc, i32Ty, total);
    mlir::Value batchSize =
        mlir::tensor::DimOp::create(rewriter, loc, query, 0);
    // Bidirectional no-past attention reads every key as valid: seqlens_k
    // holds the full length T.
    mlir::Value seqlensK = mlir::tensor::SplatOp::create(
        rewriter, loc, totalI32,
        mlir::RankedTensorType::get({mlir::ShapedType::kDynamic}, i32Ty),
        mlir::ValueRange{batchSize});
    mlir::Value totalSeqLen = mlir::tensor::FromElementsOp::create(
        rewriter, loc, mlir::RankedTensorType::get({}, i32Ty),
        mlir::ValueRange{totalI32});
    auto presentType = mlir::RankedTensorType::get(
        {keyType.getDimSize(0), numHeads, keyType.getDimSize(1),
         keyType.getDimSize(2) / numHeads},
        keyType.getElementType());
    auto outputType =
        mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    return buildHipGqaCall(
        op, rewriter, context, query, key, value, /*pastKey=*/nullptr,
        /*pastValue=*/nullptr, seqlensK, totalSeqLen, numHeads,
        scaleAttr.getValue().convertToFloat(), /*noCausal=*/true, outputType,
        presentType, presentType, attentionBias, /*presentLength=*/total);
  }

  // Branch 1 (decoder cross-attn): 8-input form, K/V supplied, past slots
  // EMPTY (no KV cache — K/V come directly from encoder output), no
  // bias/mask/attention_bias/cache_indirection.  The past_sequence_length
  // slot (input 9) is also empty for this form.
  //
  // CRITICAL: gate on `numOps >= 8` so plain 3-input MHA (basic self-attn
  // with just Q/K/V, no past slots even declared) keeps using the existing
  // hip.multi_head_attention path.  The Whisper cross-attn pattern is
  // recognisable specifically by the 8 (or more) operands with empty past
  // slots — a graph author that built the op with only 3 operands didn't
  // intend cross-attn semantics.
  if (numOps >= 8 && noExtraInputs && key && value && !pastKey && !pastValue &&
      !pastSequenceLength && !cacheIndirection) {
    // Cross-attn: no_causal=true, seqlens_k = constant [Skv,…,Skv].
    //
    // Skv is K's sequence-length dim.  ONNX MHA's K can come in two layouts:
    //   * 3-D [B, Skv, hidden]            (separate K activation)
    //   * 4-D [B, num_heads, Skv, head]   (pre-split K cache — Whisper cross)
    // Detect by rank.
    // The batch may be dynamic (onnxruntime-genai's export leaves it so);
    // heads, Skv and head size must be static.
    auto keyType = mlir::dyn_cast<mlir::RankedTensorType>(key.getType());
    if (!keyType || keyType.getRank() < 1 ||
        llvm::any_of(keyType.getShape().drop_front(),
                     mlir::ShapedType::isDynamic))
      return rewriter.notifyMatchFailure(
          op, "cross-attn dispatch requires a key static but for its batch");
    int64_t batch = keyType.getDimSize(0);
    int64_t skv;
    // We currently only support rank-4 BNSH cross-attention keys (the Whisper
    // path). Rank-3 keys would require synthesizing BNSH layout via a reshape;
    // no test exercises this path today, so reject loudly rather than ship
    // silent dead code.
    if (keyType.getRank() == 4)
      skv = keyType.getDimSize(2);
    else
      return rewriter.notifyMatchFailure(
          op, "cross-attn rank-3 key not yet supported; expected rank-4 BNSH");

    auto i32Ty = rewriter.getIntegerType(32);
    mlir::Value seqlensK;
    if (mlir::ShapedType::isDynamic(batch)) {
      // [Skv] x the key's batch, splatted at run time. The GQA runtime
      // caches seqlens_k by address within a forward pass, so a buffer that
      // dies and comes back at the same address with another value (a
      // self-attention layer's) would read stale. When the key is a function
      // argument the splat goes at the function's entry, one for every
      // cross-attention layer of this Skv, alive until the last of them.
      auto blockArg = mlir::dyn_cast<mlir::BlockArgument>(key);
      mlir::Block *entry = blockArg ? blockArg.getOwner() : nullptr;
      const bool hoist = entry && entry->isEntryBlock();
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      if (hoist) {
        for (mlir::Operation &existing : *entry) {
          auto attr =
              existing.getAttrOfType<mlir::IntegerAttr>("hip.cross_seqlens");
          if (attr && attr.getInt() == skv &&
              mlir::isa<mlir::tensor::SplatOp>(existing))
            seqlensK = existing.getResult(0);
        }
        rewriter.setInsertionPointToStart(entry);
      }
      if (!seqlensK) {
        mlir::Value skvValue = mlir::arith::ConstantOp::create(
            rewriter, loc, rewriter.getIntegerAttr(i32Ty, skv));
        mlir::Value batchSize =
            mlir::tensor::DimOp::create(rewriter, loc, key, 0);
        auto splat = mlir::tensor::SplatOp::create(
            rewriter, loc, skvValue,
            mlir::RankedTensorType::get({mlir::ShapedType::kDynamic}, i32Ty),
            mlir::ValueRange{batchSize});
        if (hoist)
          splat->setAttr("hip.cross_seqlens", rewriter.getI64IntegerAttr(skv));
        seqlensK = splat;
      }
    } else {
      auto seqlensKType = mlir::RankedTensorType::get({batch}, i32Ty);
      llvm::SmallVector<llvm::APInt, 1> seqlensVals(
          static_cast<size_t>(batch), llvm::APInt(32, skv, /*isSigned=*/true));
      auto seqlensKAttr = mlir::DenseElementsAttr::get(
          seqlensKType, llvm::ArrayRef<llvm::APInt>(seqlensVals));
      seqlensK = mlir::arith::ConstantOp::create(rewriter, loc, seqlensKAttr);
    }

    auto totalSeqLenType = mlir::RankedTensorType::get({}, i32Ty);
    auto totalSeqLenAttr = mlir::DenseElementsAttr::get(
        totalSeqLenType, llvm::APInt(32, skv, /*isSigned=*/true));
    mlir::Value totalSeqLen =
        mlir::arith::ConstantOp::create(rewriter, loc, totalSeqLenAttr);

    auto outputType =
        mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());

    // hip.gqa always emits present_key / present_value buffers.  Cross-attn
    // has no KV cache exposed at the ONNX boundary, so the present_* types
    // just mirror K/V (they're discarded after the call).  K is guaranteed to
    // be rank-4 BNSH here — the rank-3 case was rejected above.
    auto valueType = mlir::cast<mlir::RankedTensorType>(value.getType());
    mlir::RankedTensorType presentKType = keyType;
    mlir::RankedTensorType presentVType = valueType;
    const int64_t numHeads = numHeadsAttr.getValue().getSExtValue();

    return buildHipGqaCall(
        op, rewriter, context, query, key, value,
        /*pastKey=*/nullptr, /*pastValue=*/nullptr, seqlensK, totalSeqLen,
        numHeads, scaleAttr.getValue().convertToFloat(),
        /*noCausal=*/true, outputType, presentKType, presentVType);
  }

  // === Default: existing hip.multi_head_attention lowering (unchanged) =====

  // === Check Outputs (1-4: output, [present_key, present_value, qk]) ===

  size_t numResults = op->getNumResults();
  if (numResults < 1 || numResults > 4)
    return rewriter.notifyMatchFailure(
        op, "MultiHeadAttention expects 1-4 results");

  auto outputType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());

  mlir::RankedTensorType presentKeyType = nullptr;
  mlir::RankedTensorType presentValueType = nullptr;
  mlir::RankedTensorType qkType = nullptr;
  if (numResults >= 2)
    presentKeyType =
        mlir::cast<mlir::RankedTensorType>(op->getResult(1).getType());
  if (numResults >= 3)
    presentValueType =
        mlir::cast<mlir::RankedTensorType>(op->getResult(2).getType());
  if (numResults >= 4)
    qkType = mlir::cast<mlir::RankedTensorType>(op->getResult(3).getType());

  // === Create DPS init tensors ===

  mlir::Value outputInit = createEmptyTensor(rewriter, loc, outputType, query);

  // For present_key/present_value, derive dynamic dims from the most
  // appropriate source: past_key/past_value when present (same buffer
  // shape), otherwise key/value, otherwise query (packed QKV).
  mlir::Value presentKeyInit = nullptr;
  mlir::Value presentValueInit = nullptr;
  mlir::Value qkInit = nullptr;
  if (presentKeyType)
    presentKeyInit = createEmptyTensor(rewriter, loc, presentKeyType,
                                       pastKey ? pastKey : (key ? key : query));
  if (presentValueType)
    presentValueInit =
        createEmptyTensor(rewriter, loc, presentValueType,
                          pastValue ? pastValue : (value ? value : query));
  if (qkType)
    qkInit = createEmptyTensor(rewriter, loc, qkType, query);

  // === Build the new hip.multi_head_attention op ===

  mlir::SmallVector<mlir::Type> resultTypes;
  resultTypes.push_back(outputType);
  if (presentKeyType)
    resultTypes.push_back(presentKeyType);
  if (presentValueType)
    resultTypes.push_back(presentValueType);
  if (qkType)
    resultTypes.push_back(qkType);

  // Build operands: ctx + inputs (only non-null) + outputs (only non-null).
  mlir::SmallVector<mlir::Value> operands;
  operands.push_back(context);
  operands.push_back(query);
  if (key)
    operands.push_back(key);
  if (value)
    operands.push_back(value);
  if (bias)
    operands.push_back(bias);
  if (keyPaddingMask)
    operands.push_back(keyPaddingMask);
  if (attentionBias)
    operands.push_back(attentionBias);
  if (pastKey)
    operands.push_back(pastKey);
  if (pastValue)
    operands.push_back(pastValue);
  if (pastSequenceLength)
    operands.push_back(pastSequenceLength);
  if (cacheIndirection)
    operands.push_back(cacheIndirection);
  operands.push_back(outputInit);
  if (presentKeyInit)
    operands.push_back(presentKeyInit);
  if (presentValueInit)
    operands.push_back(presentValueInit);
  if (qkInit)
    operands.push_back(qkInit);

  // Build named attributes.
  mlir::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("num_heads", numHeadsAttr));
  attrs.push_back(
      rewriter.getNamedAttr("mask_filter_value", maskFilterValueAttr));
  attrs.push_back(rewriter.getNamedAttr("scale", scaleAttr));
  attrs.push_back(rewriter.getNamedAttr("unidirectional", unidirectionalAttr));

  auto state = mlir::OperationState(loc, "hip.multi_head_attention");
  state.addOperands(operands);
  state.addAttributes(attrs);
  state.addTypes(resultTypes);

  // operand_segment_sizes for AttrSizedOperandSegments trait.
  // Segments match the order in HipOps.td:
  //   ctx(1), query(1), key(0|1), value(0|1), bias(0|1),
  //   key_padding_mask(0|1), attention_bias(0|1),
  //   past_key(0|1), past_value(0|1),
  //   past_sequence_length(0|1), cache_indirection(0|1),
  //   row_ids(0), col_ids(0),
  //   output(1), present_key(0|1), present_value(0|1), qk(0|1)
  llvm::SmallVector<int32_t> segmentSizes;
  segmentSizes.push_back(1); // ctx
  segmentSizes.push_back(1); // query
  segmentSizes.push_back(key ? 1 : 0);
  segmentSizes.push_back(value ? 1 : 0);
  segmentSizes.push_back(bias ? 1 : 0);
  segmentSizes.push_back(keyPaddingMask ? 1 : 0);
  segmentSizes.push_back(attentionBias ? 1 : 0);
  segmentSizes.push_back(pastKey ? 1 : 0);
  segmentSizes.push_back(pastValue ? 1 : 0);
  segmentSizes.push_back(pastSequenceLength ? 1 : 0);
  segmentSizes.push_back(cacheIndirection ? 1 : 0);
  segmentSizes.push_back(0); // row_ids
  segmentSizes.push_back(0); // col_ids
  segmentSizes.push_back(1); // output
  segmentSizes.push_back(presentKeyInit ? 1 : 0);
  segmentSizes.push_back(presentValueInit ? 1 : 0);
  segmentSizes.push_back(qkInit ? 1 : 0);

  state.addAttribute("operand_segment_sizes",
                     rewriter.getDenseI32ArrayAttr(segmentSizes));

  auto hipOp = rewriter.create(state);

  rewriter.replaceOp(op, hipOp->getResults());
  return mlir::success();
}

} // namespace

void populateMultiHeadAttentionConversionPatterns(RewritePatternSet &patterns,
                                                  MLIRContext *ctx) {
  patterns.add<MultiHeadAttentionToHip>(ctx);
}

} // namespace hip
} // namespace mlir
