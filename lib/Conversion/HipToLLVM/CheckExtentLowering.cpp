/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

namespace mlir {
namespace hip {
namespace {

// hip.check_extent(%actual, %expected)
//   -> llvm.call @wrap_check_extent(%actual, %expected) : (i64, i64) -> i32
//
// The call returns a status. generate-interface branches to the failure block
// of the graph on a non-zero one, as it does for every wrap_* call, so the
// inference ends there and reports the error.
struct CheckExtentOpLowering : public ConvertOpToLLVMPattern<CheckExtentOp> {
  using ConvertOpToLLVMPattern<CheckExtentOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(CheckExtentOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type i64Type = rewriter.getI64Type();
    FailureOr<LLVM::LLVMFuncOp> check =
        LLVM::lookupOrCreateFn(rewriter, module, kWrapCheckExtent,
                               {i64Type, i64Type}, rewriter.getI32Type());
    if (failed(check))
      return failure();
    LLVM::CallOp::create(
        rewriter, op.getLoc(), *check,
        ValueRange{adaptor.getActual(), adaptor.getExpected()});
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateCheckExtentLoweringPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns) {
  patterns.add<CheckExtentOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
