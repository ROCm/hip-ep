/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include <algorithm>
#include <array>
#include <tuple>

namespace mlir {
namespace hip {
namespace {

// hip.multi_head_attention(ctx,
//     query, [key], [value], [bias], [key_padding_mask], [attention_bias],
//     [past_key], [past_value], [past_sequence_length], [cache_indirection],
//     [row_ids, col_ids], output, [present_key], [present_value], [qk])
//     {attributes...}
struct MultiHeadAttentionOpLowering
    : public ConvertOpToLLVMPattern<MultiHeadAttentionOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(MultiHeadAttentionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // wrap_multi_head_attention is told only the element size in bytes.
    // bf16 is 2 bytes, and the runtime then dispatches the fp16 kernels.
    auto isBf16 = [](Type type) {
      if (auto shaped = dyn_cast<ShapedType>(type))
        type = shaped.getElementType();
      return type.isBF16();
    };
    bool bf16 = false;
    for (Value v : op->getOperands())
      bf16 = bf16 || isBf16(v.getType());
    for (Value v : op->getResults())
      bf16 = bf16 || isBf16(v.getType());
    if (bf16)
      return op.emitOpError("bf16 is not supported: the runtime would "
                            "reinterpret it as f16");

    // The runtime reads key and value as [B, seq_kv, hidden], or as
    // [B, N, seq_kv, head_size] next to a rank-4 [B, N, seq_q, head_size]
    // query. Any other layout would take its dims from the wrong axes, so
    // refuse it here rather than run on misread extents.
    const bool headsMajor =
        cast<MemRefType>(op.getQuery().getType()).getRank() == 4;
    std::array<std::tuple<Value, StringRef, bool>, 3> checkedOperands = {
        {{op.getKey(), "key", headsMajor},
         {op.getValue(), "value", headsMajor},
         {op.getOutput(), "output", false}}};
    for (auto [operand, name, perHead] : checkedOperands) {
      if (!operand)
        continue;
      int64_t rank = cast<MemRefType>(operand.getType()).getRank();
      if (rank != (perHead ? 4 : 3))
        return op.emitOpError() << name << " must be "
                                << (perHead ? "rank-4 [B, N, S, head_size]"
                                            : "rank-3 [B, S, hidden]")
                                << ", got rank " << rank;
    }

    // The runtime is told one element size, and its kernels read every float
    // buffer as fp16. A key, value, bias, past, present or output buffer of
    // another element type would be read at the wrong width and overrun, so
    // each must match an f16 query. An f32 or bf16 op could only fail in the
    // runtime, so it is refused here.
    Type queryElementType =
        cast<MemRefType>(op.getQuery().getType()).getElementType();
    if (!queryElementType.isF16())
      return op.emitOpError("only f16 is supported by the runtime kernel, "
                            "query has element type ")
             << queryElementType;
    std::array<std::pair<Value, StringRef>, 9> sameTypeOperands = {
        {{op.getKey(), "key"},
         {op.getValue(), "value"},
         {op.getBias(), "bias"},
         {op.getAttentionBias(), "attention_bias"},
         {op.getPastKey(), "past_key"},
         {op.getPastValue(), "past_value"},
         {op.getOutput(), "output"},
         {op.getPresentKey(), "present_key"},
         {op.getPresentValue(), "present_value"}}};
    for (auto [operand, name] : sameTypeOperands) {
      if (!operand)
        continue;
      Type elementType = cast<MemRefType>(operand.getType()).getElementType();
      if (elementType != queryElementType)
        return op.emitOpError() << name << " has element type " << elementType
                                << " but the query has " << queryElementType;
    }

    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };
    auto createF32Const = [&](float value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, f32Type,
                                      rewriter.getF32FloatAttr(value));
    };

    Value nullPtr = LLVM::ZeroOp::create(rewriter, loc, ptrType);
    auto getMemRefPtrOrNull = [&](Value memref) -> Value {
      if (!memref)
        return nullPtr;
      return extractContiguousMemRefPtr(memref, rewriter, loc);
    };

    // === Pointers ===
    Value statePtr = adaptor.getCtx();

    Value queryPtr =
        extractContiguousMemRefPtr(adaptor.getQuery(), rewriter, loc);
    Value keyPtr = getMemRefPtrOrNull(adaptor.getKey());
    Value valuePtr = getMemRefPtrOrNull(adaptor.getValue());
    Value biasPtr = getMemRefPtrOrNull(adaptor.getBias());
    Value keyPaddingMaskPtr = getMemRefPtrOrNull(adaptor.getKeyPaddingMask());
    Value attentionBiasPtr = getMemRefPtrOrNull(adaptor.getAttentionBias());
    Value pastKeyPtr = getMemRefPtrOrNull(adaptor.getPastKey());
    Value pastValuePtr = getMemRefPtrOrNull(adaptor.getPastValue());
    Value pastSequenceLengthPtr =
        getMemRefPtrOrNull(adaptor.getPastSequenceLength());
    Value cacheIndirectionPtr =
        getMemRefPtrOrNull(adaptor.getCacheIndirection());
    Value rowIdsPtr = getMemRefPtrOrNull(adaptor.getRowIds());
    Value colIdsPtr = getMemRefPtrOrNull(adaptor.getColIds());
    auto idsLen = [&](Value ids, Value converted) -> Value {
      if (!ids)
        return createI64Const(0);
      return getMemRefDimSize(cast<MemRefType>(ids.getType()), /*dimIdx=*/0,
                              converted, rewriter, loc);
    };
    Value rowIdsLen = idsLen(op.getRowIds(), adaptor.getRowIds());
    Value colIdsLen = idsLen(op.getColIds(), adaptor.getColIds());

    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);
    Value presentKeyPtr = getMemRefPtrOrNull(adaptor.getPresentKey());
    Value presentValuePtr = getMemRefPtrOrNull(adaptor.getPresentValue());
    Value qkPtr = getMemRefPtrOrNull(adaptor.getQk());

    // === Attributes ===
    Value numHeads = createI64Const(op.getNumHeads());
    Value maskFilterValue =
        createF32Const(op.getMaskFilterValue().convertToFloat());
    Value scale = createF32Const(op.getScale().convertToFloat());
    Value unidirectional = createI64Const(op.getUnidirectional());

    // === Shape info from query: [batch, seq_q, hidden] (standard),
    //                            [batch, num_heads, seq_q, head_size]
    //                            (heads-major) or
    //                            [batch, seq_kv, num_heads, 3, head_size]
    //                            (packed QKV).
    // Runtime distinguishes by query rank (3, 4 or 5) and key/value presence.
    auto queryType = cast<MemRefType>(op.getQuery().getType());
    int64_t queryRank = queryType.getRank();

    // Batch size = query dim 0 (always).
    Value batchSize = getMemRefDimSize(queryType, /*dimIdx=*/0,
                                       adaptor.getQuery(), rewriter, loc);

    // Dim of an operand; 0 when it is absent.
    auto dimOrZero = [&](Value operand, Value adapted,
                         int64_t dimIdx) -> Value {
      if (!operand)
        return createI64Const(0);
      return getMemRefDimSize(cast<MemRefType>(operand.getType()), dimIdx,
                              adapted, rewriter, loc);
    };
    // Hidden size of a query, key or value: dim 2, or num_heads * head_size of
    // a heads-major one.
    auto hiddenOrZero = [&](Value operand, Value adapted) -> Value {
      if (!operand || !headsMajor)
        return dimOrZero(operand, adapted, 2);
      return LLVM::MulOp::create(rewriter, loc, dimOrZero(operand, adapted, 1),
                                 dimOrZero(operand, adapted, 3));
    };
    const int64_t seqDim = headsMajor ? 2 : 1;

    // Sequence length of query = query dim 1, or dim 2 heads-major.
    Value seqLenQ = dimOrZero(op.getQuery(), adaptor.getQuery(), seqDim);

    // Hidden / packed-QKV-related fields are extracted from the right dim.
    // Rank 3 standard: query[..., 2] = hidden_size.
    // Rank 4 heads-major: hidden_size = query[1] * query[3].
    // Rank 5 packed:  query[..., 2] = num_heads, [..., 4] = head_size,
    //                                 hidden_size = num_heads * head_size.
    Value queryHidden;
    if (queryRank >= 3) {
      queryHidden = hiddenOrZero(op.getQuery(), adaptor.getQuery());
    } else {
      queryHidden = createI64Const(0);
    }

    // head_size derivation:
    //   * packed QKV (rank 5) and heads-major (rank 4): head_size =
    //     query.shape[-1]
    //   * standard (rank 3, separate K/V): head_size = hidden / num_heads
    //   * else (rank 3, packed QKV in hidden): head_size = hidden / (3*H)
    // We compute this in runtime via num_heads + hidden_size to keep static
    // and dynamic shape paths uniform; the runtime stub today only needs the
    // raw values forwarded.
    Value headSize;
    if (queryRank == 4 || queryRank == 5) {
      headSize = dimOrZero(op.getQuery(), adaptor.getQuery(), queryRank - 1);
    } else {
      // Sentinel 0 -- runtime derives head_size from hidden / num_heads.
      headSize = createI64Const(0);
    }

    // KV sequence length from key, or 0 without one (the runtime treats 0 as
    // "self-attention, seq_kv == seq_q"). For past_key present, runtime adds
    // past_seq.
    Value seqLenKV = dimOrZero(op.getKey(), adaptor.getKey(), seqDim);

    // Key, value and output [B, seq_q, v_hidden] extents (ranks checked
    // above), so the runtime can match them against the query's batch,
    // sequence and hidden and the key's sequence. 0 when absent.
    Value keyBatch = dimOrZero(op.getKey(), adaptor.getKey(), 0);
    Value keyHidden = hiddenOrZero(op.getKey(), adaptor.getKey());
    Value valueBatch = dimOrZero(op.getValue(), adaptor.getValue(), 0);
    Value valueSeqLen = dimOrZero(op.getValue(), adaptor.getValue(), seqDim);
    Value vHidden = hiddenOrZero(op.getValue(), adaptor.getValue());
    Value outputBatch = dimOrZero(op.getOutput(), adaptor.getOutput(), 0);
    Value outputSeqLen = dimOrZero(op.getOutput(), adaptor.getOutput(), 1);
    Value outputHidden = dimOrZero(op.getOutput(), adaptor.getOutput(), 2);

    unsigned elementSizeBytes = getElementSizeBytes(queryType.getElementType());
    Value elemSizeVal = createI64Const(elementSizeBytes);
    Value queryRankVal = createI64Const(queryRank);

    // key_padding_mask rank and extents let the runtime tell [B] key lengths
    // from [B, seq_kv] / [B, seq_q, seq_kv] masks and from the unsupported
    // [2B] / [3B] forms, and check that each extent matches the problem.
    // Extents past the rank are 0. Rank -1 marks a non-int32 mask for the
    // runtime to reject.
    Value maskRankVal = createI64Const(0);
    std::array<Value, 3> maskDims = {createI64Const(0), createI64Const(0),
                                     createI64Const(0)};
    if (op.getKeyPaddingMask()) {
      auto maskType = cast<MemRefType>(op.getKeyPaddingMask().getType());
      if (!maskType.getElementType().isInteger(32)) {
        maskRankVal = createI64Const(-1);
      } else {
        maskRankVal = createI64Const(maskType.getRank());
        for (int64_t d = 0; d < std::min<int64_t>(maskType.getRank(), 3); ++d)
          maskDims[d] = getMemRefDimSize(
              maskType, d, adaptor.getKeyPaddingMask(), rewriter, loc);
      }
    }

    // The runtime reads the bias as 3 * hidden elements of the query type.
    // Pass its length when it is a rank-1 tensor of that type, and -1 for
    // anything else so the runtime rejects it. 0 means absent, so an empty
    // bias is also passed as -1: an empty tensor arrives with a null pointer,
    // which would otherwise look like no bias at all.
    Value biasLen = createI64Const(0);
    if (op.getBias()) {
      auto biasType = cast<MemRefType>(op.getBias().getType());
      if (biasType.getRank() == 1 &&
          biasType.getElementType() == queryType.getElementType()) {
        biasLen = getMemRefDimSize(biasType, /*dimIdx=*/0, adaptor.getBias(),
                                   rewriter, loc);
        Value zeroLen = createI64Const(0);
        Value biasIsEmpty = LLVM::ICmpOp::create(
            rewriter, loc, LLVM::ICmpPredicate::eq, biasLen, zeroLen);
        biasLen = LLVM::SelectOp::create(rewriter, loc, biasIsEmpty,
                                         createI64Const(-1), biasLen);
      } else {
        biasLen = createI64Const(-1);
      }
    }

    // === Build call ===
    // wrap_multi_head_attention signature (declared in hipdnn_ep_runtime.h).
    SmallVector<Type> paramTypes = {
        ptrType, // state
        i32Type, // op_state_slot
        // Inputs (10 pointers - some may be nullptr)
        ptrType, // query
        ptrType, // key
        ptrType, // value
        ptrType, // bias
        ptrType, // key_padding_mask
        ptrType, // attention_bias
        ptrType, // past_key
        ptrType, // past_value
        ptrType, // past_sequence_length
        ptrType, // cache_indirection
        // Optional id mask (2 pointers - both nullptr when absent)
        ptrType, // row_ids
        ptrType, // col_ids
        // Outputs (4 pointers - last 3 may be nullptr)
        ptrType, // output
        ptrType, // present_key
        ptrType, // present_value
        ptrType, // qk
        // Attributes (4 values)
        i64Type, // num_heads
        f32Type, // mask_filter_value
        f32Type, // scale
        i64Type, // unidirectional
        // Shape info (22 values)
        i64Type, // batch_size
        i64Type, // seq_len_q
        i64Type, // seq_len_kv
        i64Type, // query_hidden
        i64Type, // v_hidden
        i64Type, // head_size
        i64Type, // query_rank
        i64Type, // element_size_bytes
        i64Type, // key_padding_mask_rank
        i64Type, // key_padding_mask_dim0
        i64Type, // key_padding_mask_dim1
        i64Type, // key_padding_mask_dim2
        i64Type, // bias_len
        i64Type, // key_batch
        i64Type, // key_hidden
        i64Type, // value_batch
        i64Type, // value_seq_len
        i64Type, // output_batch
        i64Type, // output_seq_len
        i64Type, // output_hidden
        i64Type, // row_ids_len
        i64Type  // col_ids_len
    };

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapMultiHeadAttention, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value> args = {
        statePtr,
        // Per-instance op-state slot (threaded by
        // --assign-op-state-slots)
        getOpStateSlotValue(op, rewriter, loc),
        // Inputs (10)
        queryPtr, keyPtr, valuePtr, biasPtr, keyPaddingMaskPtr,
        attentionBiasPtr, pastKeyPtr, pastValuePtr, pastSequenceLengthPtr,
        cacheIndirectionPtr,
        // Id mask (2)
        rowIdsPtr, colIdsPtr,
        // Outputs (4)
        outputPtr, presentKeyPtr, presentValuePtr, qkPtr,
        // Attributes (4)
        numHeads, maskFilterValue, scale, unidirectional,
        // Shape info (22)
        batchSize, seqLenQ, seqLenKV, queryHidden, vHidden, headSize,
        queryRankVal, elemSizeVal, maskRankVal, maskDims[0], maskDims[1],
        maskDims[2], biasLen, keyBatch, keyHidden, valueBatch, valueSeqLen,
        outputBatch, outputSeqLen, outputHidden, rowIdsLen, colIdsLen};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);

    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateMultiHeadAttentionLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns) {
  patterns.add<MultiHeadAttentionOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
