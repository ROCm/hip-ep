/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

namespace mlir {
namespace hip {
namespace {

struct SinkhornNormOpLowering
    : public ConvertOpToLLVMPattern<SinkhornNormOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SinkhornNormOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type i32Type = rewriter.getI32Type();

    auto inputType = dyn_cast<MemRefType>(op.getInput().getType());
    auto outputType = dyn_cast<MemRefType>(op.getOutput().getType());
    if (!inputType || !outputType || inputType.getRank() != 4 ||
        outputType.getRank() != 4 || inputType.getShape() != outputType.getShape() ||
        inputType.getElementType() != rewriter.getF16Type() ||
        outputType.getElementType() != rewriter.getF16Type() ||
        inputType.getDimSize(2) != 4 || inputType.getDimSize(3) != 4)
      return rewriter.notifyMatchFailure(
          op, "expected same-shaped FP16 memrefs with trailing 4x4");

    Value batch = getMemRefDimSize(inputType, 0, adaptor.getInput(), rewriter,
                                   loc);
    Value sequence = getMemRefDimSize(inputType, 1, adaptor.getInput(),
                                      rewriter, loc);
    SmallVector<Type> paramTypes = {ptrType, ptrType, ptrType, i64Type,
                                    i64Type, i64Type, i64Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapSinkhornNorm, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        batch,
        sequence,
        LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                 rewriter.getI64IntegerAttr(
                                     op.getEpsilonBits())),
        LLVM::ConstantOp::create(
            rewriter, loc, i64Type,
            rewriter.getI64IntegerAttr(op.getIterations()))};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateSinkhornNormLoweringPatterns(const LLVMTypeConverter &converter,
                                          RewritePatternSet &patterns) {
  patterns.add<SinkhornNormOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
