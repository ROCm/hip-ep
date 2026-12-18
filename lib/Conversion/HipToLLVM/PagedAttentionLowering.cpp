/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include <cmath>

namespace mlir {
namespace hip {
namespace {

struct PagedAttentionBf16Lowering : ConvertOpToLLVMPattern<PagedAttentionBf16Op> {
    using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

    LogicalResult matchAndRewrite(
            PagedAttentionBf16Op op, OpAdaptor adaptor,
            ConversionPatternRewriter &rewriter) const override {
        auto loc = op.getLoc();
        SmallVector<Type> types(14, getPtrType());
        SmallVector<Value> args{adaptor.getCtx()};
        for (Value operand : adaptor.getOperands().drop_front())
            args.push_back(extractContiguousMemRefPtr(operand, rewriter, loc));
        const auto dim = [&](unsigned operand, unsigned axis) {
            types.push_back(rewriter.getI64Type());
            args.push_back(getMemRefDimSize(
                    cast<MemRefType>(op->getOperand(operand).getType()), axis,
                    adaptor.getOperands()[operand], rewriter, loc));
        };
        for (unsigned operand : {1u, 11u, 5u, 4u})
            dim(operand, 0);
        for (unsigned operand : {6u, 2u, 3u, 12u, 13u}) {
            dim(operand, 0);
            dim(operand, 1);
        }
        dim(7, 0);
        dim(8, 0);
        for (int64_t value : {op.getNumHeads(), op.getKvNumHeads(), op.getLocalWindowSize()}) {
            types.push_back(rewriter.getI64Type());
            args.push_back(LLVM::ConstantOp::create(
                    rewriter, loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(value)));
        }
        for (auto value : {op.getScaleAttr(), op.getQkNormEpsilonAttr()}) {
            types.push_back(rewriter.getF32Type());
            args.push_back(LLVM::ConstantOp::create(rewriter, loc, rewriter.getF32Type(), value));
        }
        auto function = LLVM::lookupOrCreateFn(
                rewriter, op->getParentOfType<ModuleOp>(), "wrap_paged_attention_bf16",
                types, rewriter.getI32Type());
        if (failed(function))
            return failure();
        LLVM::CallOp::create(rewriter, loc, *function, args);
        rewriter.eraseOp(op);
        return success();
    }
};

struct PagedAttentionOpLowering
    : public ConvertOpToLLVMPattern<PagedAttentionOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(PagedAttentionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type i32Type = rewriter.getI32Type();
    Type f32Type = rewriter.getF32Type();

    auto queryTy = cast<MemRefType>(op.getQuery().getType());

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };
    auto createF32Const = [&](float value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, f32Type,
                                      rewriter.getF32FloatAttr(value));
    };

    Value statePtr = adaptor.getCtx();
    Value queryPtr =
        extractContiguousMemRefPtr(adaptor.getQuery(), rewriter, loc);
    Value keyPtr = extractOptionalMemRefPtr(adaptor.getKey(), rewriter, loc);
    Value valuePtr =
        extractOptionalMemRefPtr(adaptor.getValue(), rewriter, loc);
    Value keyCachePtr =
        extractContiguousMemRefPtr(adaptor.getKeyCache(), rewriter, loc);
    Value valueCachePtr =
        extractContiguousMemRefPtr(adaptor.getValueCache(), rewriter, loc);
    Value cumSeqPtr = extractContiguousMemRefPtr(
        adaptor.getCumulativeSequenceLength(), rewriter, loc);
    Value pastSeqlensPtr =
        extractContiguousMemRefPtr(adaptor.getPastSeqlens(), rewriter, loc);
    Value blockTablePtr =
        extractContiguousMemRefPtr(adaptor.getBlockTable(), rewriter, loc);
    Value cosPtr =
        extractOptionalMemRefPtr(adaptor.getCosCache(), rewriter, loc);
    Value sinPtr =
        extractOptionalMemRefPtr(adaptor.getSinCache(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);
    Value keyCacheOutPtr =
        extractContiguousMemRefPtr(adaptor.getKeyCacheOut(), rewriter, loc);
    Value valueCacheOutPtr =
        extractContiguousMemRefPtr(adaptor.getValueCacheOut(), rewriter, loc);

    Value numHeads = createI64Const(op.getNumHeads());
    Value kvNumHeads = createI64Const(op.getKvNumHeads());
    Value doRotary = createI64Const(op.getDoRotary());
    Value rotaryInterleaved = createI64Const(op.getRotaryInterleaved());
    Value localWindowSize = createI64Const(op.getLocalWindowSize());

    MemRefDescriptor qDesc(adaptor.getQuery());
    Value numTokens = queryTy.isDynamicDim(0)
                          ? qDesc.size(rewriter, loc, 0)
                          : createI64Const(queryTy.getDimSize(0));
    Value queryDim1 = queryTy.isDynamicDim(1)
                          ? qDesc.size(rewriter, loc, 1)
                          : createI64Const(queryTy.getDimSize(1));
    Value elemSizeBytes =
        createI64Const(queryTy.getElementType().getIntOrFloatBitWidth() / 8);

    auto dimAt = [&](MemRefType type, MemRefDescriptor descriptor,
                     unsigned index) -> Value {
      if (type.isDynamicDim(index))
        return descriptor.size(rewriter, loc, index);
      return createI64Const(type.getDimSize(index));
    };
    auto cacheTy = cast<MemRefType>(op.getKeyCache().getType());
    MemRefDescriptor cacheDesc(adaptor.getKeyCache());
    auto pastTy = cast<MemRefType>(op.getPastSeqlens().getType());
    MemRefDescriptor pastDesc(adaptor.getPastSeqlens());
    auto tableTy = cast<MemRefType>(op.getBlockTable().getType());
    MemRefDescriptor tableDesc(adaptor.getBlockTable());
    Value batch = dimAt(pastTy, pastDesc, 0);
    Value numBlocks = dimAt(cacheTy, cacheDesc, 0);
    Value blockSize = dimAt(cacheTy, cacheDesc, 1);
    Value headSize = dimAt(cacheTy, cacheDesc, 3);
    Value maxBlocks = dimAt(tableTy, tableDesc, 1);

    // scale == 0 selects 1 / sqrt(head_size). Fold it when head_size is
    // static. Otherwise the runtime resolves it from the actual head size.
    float scaleValue = op.getScale().convertToFloat();
    if (scaleValue == 0.0f && !cacheTy.isDynamicDim(3))
      scaleValue = 1.0f / std::sqrt(static_cast<float>(cacheTy.getDimSize(3)));
    Value scale = createF32Const(scaleValue);

    SmallVector<Type, 32> paramTypes = {
        ptrType,                                     // state
        ptrType, ptrType, ptrType, ptrType, ptrType, // query..value_cache
        ptrType, ptrType, ptrType,                   // cu, past, block_table
        ptrType, ptrType,                            // cos, sin
        ptrType, ptrType, ptrType,                   // outputs
        i64Type, i64Type, i64Type, i64Type, i64Type, // heads, kv heads, rotary,
                                                     // interleaved, window
        f32Type,                                     // scale
        i64Type, i64Type, i64Type, // num_tokens, query_dim1, elem size
        i64Type, i64Type, i64Type, i64Type, i64Type // batch, blocks, block,
                                                    // head, cols
    };

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapPagedAttention, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 32> args = {
        statePtr,        queryPtr,
        keyPtr,          valuePtr,
        keyCachePtr,     valueCachePtr,
        cumSeqPtr,       pastSeqlensPtr,
        blockTablePtr,   cosPtr,
        sinPtr,          outputPtr,
        keyCacheOutPtr,  valueCacheOutPtr,
        numHeads,        kvNumHeads,
        doRotary,        rotaryInterleaved,
        localWindowSize, scale,
        numTokens,       queryDim1,
        elemSizeBytes,   batch,
        numBlocks,       blockSize,
        headSize,        maxBlocks,
    };

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populatePagedAttentionLoweringPatterns(const LLVMTypeConverter &converter,
                                            RewritePatternSet &patterns) {
    patterns.add<PagedAttentionOpLowering, PagedAttentionBf16Lowering>(converter);
}

} // namespace hip
} // namespace mlir
