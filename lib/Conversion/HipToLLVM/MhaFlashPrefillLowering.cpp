/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

namespace mlir {
namespace hip {
namespace {

// hip.mha_flash_prefill(ctx, query, key, value, output)
//   -> wrap_mha_flash_prefill(state, query, key, value, output, batch, heads,
//                             tokens, width, scale, key_batch, key_tokens,
//                             value_batch, value_tokens, output_batch,
//                             output_tokens)
// The tokens are the query's; the keys and values have as many (the op's
// verifier), so the kernel's key count and cache rows are the same number.
struct MhaFlashPrefillOpLowering
    : public ConvertOpToLLVMPattern<MhaFlashPrefillOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(MhaFlashPrefillOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    auto queryType = cast<MemRefType>(op.getQuery().getType());
    MemRefDescriptor queryDesc(adaptor.getQuery());
    auto extent = [&](int64_t dimension) -> Value {
      return queryType.isDynamicDim(dimension)
                 ? queryDesc.size(rewriter, loc, dimension)
                 : LLVM::ConstantOp::create(
                       rewriter, loc, i64Type,
                       rewriter.getI64IntegerAttr(
                           queryType.getDimSize(dimension)));
    };

    // The key's, value's and output's own batch and token extents: the
    // wrapper checks them against the query's, which the verifier cannot prove
    // equal when they are dynamic.
    auto extentOf = [&](Value original, Value converted,
                        int64_t dimension) -> Value {
      auto type = cast<MemRefType>(original.getType());
      return type.isDynamicDim(dimension)
                 ? MemRefDescriptor(converted).size(rewriter, loc, dimension)
                 : LLVM::ConstantOp::create(
                       rewriter, loc, i64Type,
                       rewriter.getI64IntegerAttr(type.getDimSize(dimension)));
    };

    Value args[] = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getQuery(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getKey(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getValue(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        extent(0),
        extent(2),
        extent(1),
        extent(3),
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getScaleAttr()),
        extentOf(op.getKey(), adaptor.getKey(), 0),
        extentOf(op.getKey(), adaptor.getKey(), 2),
        extentOf(op.getValue(), adaptor.getValue(), 0),
        extentOf(op.getValue(), adaptor.getValue(), 2),
        extentOf(op.getOutput(), adaptor.getOutput(), 0),
        extentOf(op.getOutput(), adaptor.getOutput(), 1)};
    SmallVector<Type, 16> paramTypes = {
        ptrType, ptrType, ptrType, ptrType, ptrType, i64Type, i64Type, i64Type,
        i64Type, f32Type, i64Type, i64Type, i64Type, i64Type, i64Type, i64Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapMhaFlashPrefill, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateMhaFlashPrefillLoweringPatterns(const LLVMTypeConverter &converter,
                                             RewritePatternSet &patterns) {
  patterns.add<MhaFlashPrefillOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
