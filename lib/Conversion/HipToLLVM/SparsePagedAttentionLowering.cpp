/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include <cmath>

namespace mlir {
namespace hip {
namespace {

struct SparsePagedAttentionOpLowering
    : public ConvertOpToLLVMPattern<SparsePagedAttentionOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SparsePagedAttentionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type i32Type = rewriter.getI32Type();
    Type f32Type = rewriter.getF32Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };
    auto dimOf = [&](Value memref, Value converted, unsigned index) -> Value {
      auto type = cast<MemRefType>(memref.getType());
      if (type.isDynamicDim(index)) {
        return MemRefDescriptor(converted).size(rewriter, loc, index);
      }
      return createI64Const(type.getDimSize(index));
    };
    auto contiguousPtr = [&](Value converted) {
      return extractContiguousMemRefPtr(converted, rewriter, loc);
    };

    auto cacheType = cast<MemRefType>(op.getKeyCache().getType());
    const int64_t headSize = cacheType.getDimSize(3);
    // scale == 0 selects 1 / sqrt(head_size); the verifier makes head_size
    // static.
    float scaleValue = op.getScale().convertToFloat();
    if (scaleValue == 0.0f) {
      scaleValue = 1.0f / std::sqrt(static_cast<float>(headSize));
    }
    Value scale = LLVM::ConstantOp::create(
        rewriter, loc, f32Type, rewriter.getF32FloatAttr(scaleValue));

    SmallVector<Type, 32> paramTypes(14, ptrType);
    paramTypes.append(10, i64Type);
    paramTypes.push_back(f32Type);

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapSparsePagedAttention, paramTypes, i32Type);
    if (failed(funcOp)) {
      return failure();
    }

    Value tokens = dimOf(op.getQuery(), adaptor.getQuery(), 0);
    Value batch = dimOf(op.getPastSeqlens(), adaptor.getPastSeqlens(), 0);
    Value numBlocks = dimOf(op.getKeyCache(), adaptor.getKeyCache(), 0);
    Value blockSize = dimOf(op.getKeyCache(), adaptor.getKeyCache(), 1);
    Value maxBlocks = dimOf(op.getBlockTable(), adaptor.getBlockTable(), 1);
    Value maxSelected =
        dimOf(op.getSelectedIndices(), adaptor.getSelectedIndices(), 1);
    Value elemSize = createI64Const(cast<MemRefType>(op.getQuery().getType())
                                        .getElementType()
                                        .getIntOrFloatBitWidth() /
                                    8);

    SmallVector<Value, 32> args = {
        adaptor.getCtx(),
        contiguousPtr(adaptor.getQuery()),
        contiguousPtr(adaptor.getKey()),
        contiguousPtr(adaptor.getValue()),
        contiguousPtr(adaptor.getKeyCache()),
        contiguousPtr(adaptor.getValueCache()),
        contiguousPtr(adaptor.getCumulativeSequenceLength()),
        contiguousPtr(adaptor.getPastSeqlens()),
        contiguousPtr(adaptor.getBlockTable()),
        contiguousPtr(adaptor.getSelectedIndices()),
        contiguousPtr(adaptor.getSelectedCounts()),
        contiguousPtr(adaptor.getOutput()),
        contiguousPtr(adaptor.getKeyCacheOut()),
        contiguousPtr(adaptor.getValueCacheOut()),
        tokens,
        batch,
        createI64Const(op.getNumHeads()),
        createI64Const(op.getKvNumHeads()),
        createI64Const(headSize),
        numBlocks,
        blockSize,
        maxBlocks,
        maxSelected,
        elemSize,
        scale};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateSparsePagedAttentionLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns) {
  patterns.add<SparsePagedAttentionOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
