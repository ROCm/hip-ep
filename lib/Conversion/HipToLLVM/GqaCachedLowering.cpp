/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

namespace mlir {
namespace hip {
namespace {

// hip.gqa_cached(%ctx) ins(%q, %k, %v) [kv_seqlen(..)] outs(%out) {attrs}
// -> wrap_gqa_cached(state, slot, q, k, v, kv_seqlen, out, num_heads,
//                      kv_num_heads, scale, batch, seq_len_q, kv_rows,
//                      key_dim, value_dim, shape_mismatch, kv_seqlen_key)
//
// The runtime is fp16 attention with one head dim for keys and values;
// anything else is a compile error here rather than a failed call later.
//
// batch and seq_len_q come from the query, kv_rows from the key. The verifier
// compares dims only where both sides are static, so the runtime sizes of the
// others are compared here: the batch of key, value, output and kv_seqlen,
// the output sequence length, the value rows, the K/V head counts and the
// query and output widths. shape_mismatch is 1 when any of them differ.
struct GqaCachedOpLowering : public ConvertOpToLLVMPattern<GqaCachedOp> {
  GqaCachedOpLowering(const LLVMTypeConverter &converter,
                      const DenseMap<Operation *, int32_t> &kvSeqlenKeys)
      : ConvertOpToLLVMPattern<GqaCachedOp>(converter),
        kvSeqlenKeys(kvSeqlenKeys) {}

  const DenseMap<Operation *, int32_t> &kvSeqlenKeys;

  LogicalResult
  matchAndRewrite(GqaCachedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    auto queryType = cast<MemRefType>(op.getQuery().getType());
    auto keyType = cast<MemRefType>(op.getKey().getType());
    auto valueType = cast<MemRefType>(op.getValue().getType());
    auto outputType = cast<MemRefType>(op.getOutput().getType());
    for (MemRefType t : {queryType, keyType, valueType, outputType})
      if (!t.getElementType().isF16())
        return op.emitOpError("runtime supports fp16 only");
    const int64_t keyDim = keyType.getDimSize(3);
    const int64_t valueDim = valueType.getDimSize(3);
    if (keyDim != valueDim)
      return op.emitOpError("runtime needs one head dim for key and value");

    auto i64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };
    Value nullPtr = LLVM::ZeroOp::create(rewriter, loc, ptrType);
    auto ptrOrNull = [&](Value memref) -> Value {
      return memref ? extractContiguousMemRefPtr(memref, rewriter, loc)
                    : nullPtr;
    };

    SmallVector<Value> args = {
        adaptor.getCtx(),
        getOpStateSlotValue(op, rewriter, loc),
        ptrOrNull(adaptor.getQuery()),
        ptrOrNull(adaptor.getKey()),
        ptrOrNull(adaptor.getValue()),
        ptrOrNull(adaptor.getKvSeqlen()),
        ptrOrNull(adaptor.getOutput()),
        i64Const(op.getNumHeads()),
        i64Const(op.getKvNumHeads()),
        LLVM::ConstantOp::create(
            rewriter, loc, f32Type,
            rewriter.getF32FloatAttr(op.getScale().convertToFloat())),
        getMemRefDimSize(queryType, 0, adaptor.getQuery(), rewriter, loc),
        getMemRefDimSize(queryType, 1, adaptor.getQuery(), rewriter, loc),
        getMemRefDimSize(keyType, 2, adaptor.getKey(), rewriter, loc),
        i64Const(keyDim),
        i64Const(valueDim)};

    Value q = op.getQuery(), qDesc = adaptor.getQuery();
    Value k = op.getKey(), kDesc = adaptor.getKey();
    Value v = op.getValue(), vDesc = adaptor.getValue();
    Value out = op.getOutput(), outDesc = adaptor.getOutput();
    RuntimeDimCheck check(rewriter, loc);
    check.equal(k, kDesc, 0, q, qDesc, 0);
    check.equal(v, vDesc, 0, q, qDesc, 0);
    check.equal(out, outDesc, 0, q, qDesc, 0);
    if (Value lengths = op.getKvSeqlen())
      check.equal(lengths, adaptor.getKvSeqlen(), 0, q, qDesc, 0);
    check.equal(out, outDesc, 1, q, qDesc, 1);
    check.equal(v, vDesc, 2, k, kDesc, 2);
    check.equal(k, kDesc, 1, op.getKvNumHeads());
    check.equal(v, vDesc, 1, op.getKvNumHeads());
    check.equal(q, qDesc, 2, op.getNumHeads() * keyDim);
    check.equal(out, outDesc, 2, op.getNumHeads() * valueDim);
    args.push_back(check.result());
    args.push_back(getKvSeqlenKey(op, kvSeqlenKeys, rewriter, loc));

    SmallVector<Type> paramTypes = {ptrType, i32Type};
    paramTypes.append(5, ptrType);
    paramTypes.append(2, i64Type);
    paramTypes.push_back(f32Type);
    paramTypes.append(6, i64Type);
    paramTypes.push_back(i32Type);

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapGqaCached, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateGqaCachedLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns,
    const DenseMap<Operation *, int32_t> &kvSeqlenKeys) {
  patterns.add<GqaCachedOpLowering>(converter, kvSeqlenKeys);
}

} // namespace hip
} // namespace mlir
