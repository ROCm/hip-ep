/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

namespace mlir {
namespace hip {
namespace {

// hip.div(ctx, lhs, rhs, output)
//   -> wrap_div(state, lhs, rhs, output,
//               lhs_n, lhs_c, lhs_h, lhs_w,
//               rhs_n, rhs_c, rhs_h, rhs_w,
//               out_n, out_c, out_h, out_w,
//               data_type)
//
// Ranks up to 4 use the legacy ABI and materialise broadcasts via hip_expand.
// Higher ranks use the rank-generic wrap_elementwise_nd broadcast kernel.
struct DivOpLowering : public ConvertOpToLLVMPattern<DivOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(DivOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto lhsType = cast<MemRefType>(op.getLhs().getType());
    auto rhsType = cast<MemRefType>(op.getRhs().getType());
    auto outputType = cast<MemRefType>(op.getOutput().getType());

    auto sameStaticShape = [](MemRefType a, MemRefType b) {
      if (!a.hasStaticShape() || !b.hasStaticShape() ||
          a.getRank() != b.getRank())
        return false;
      for (int64_t dim = 0; dim < a.getRank(); ++dim)
        if (a.getDimSize(dim) != b.getDimSize(dim))
          return false;
      return true;
    };
    const bool hasBroadcast = !sameStaticShape(lhsType, outputType) ||
                              !sameStaticShape(rhsType, outputType);

    // Keep supported broadcast operands intact for the stride-aware kernel.
    // f64 remains on the legacy ABI, whose broadcast kernel supports it.
    Type elemType = outputType.getElementType();
    if (outputType.getRank() > 4 || (hasBroadcast && !elemType.isF64())) {
      if (!elemType.isF16() && !elemType.isBF16() && !elemType.isF32() &&
          !elemType.isInteger(32) && !elemType.isInteger(64))
        return rewriter.notifyMatchFailure(
            op, "unsupported element type for N-D division");
      int64_t dataType = getHipdnnDataType(elemType);
      if (dataType < 0)
        return rewriter.notifyMatchFailure(op, "unsupported element type");
      return lowerElementwiseBroadcastNd(
          op, adaptor.getCtx(), op.getLhs(), op.getRhs(), op.getOutput(),
          adaptor.getLhs(), adaptor.getRhs(), adaptor.getOutput(), dataType,
          HIP_ELEMENTWISE_BINARY_DIV, rewriter);
    }

    if (lhsType.getRank() > 4 || rhsType.getRank() > 4 ||
        outputType.getRank() > 4)
      return rewriter.notifyMatchFailure(
          op, "rank > 4 unsupported by 4D broadcast descriptor API");

    auto lhsDims =
        extractShape4D(lhsType, adaptor.getLhs(), rewriter, loc, i64Type);
    auto rhsDims =
        extractShape4D(rhsType, adaptor.getRhs(), rewriter, loc, i64Type);
    auto outDims =
        extractShape4D(outputType, adaptor.getOutput(), rewriter, loc, i64Type);

    int64_t dataType = getHipdnnDataType(outputType.getElementType());
    if (dataType < 0)
      return rewriter.notifyMatchFailure(op, "unsupported element type");

    auto createI64Const = [&](int64_t v) {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };

    // 17 params: state + 3 data ptrs + 12 shape dims + data_type
    SmallVector<Type, 17> paramTypes(4, ptrType);
    paramTypes.append(13, i64Type);

    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, kWrapDiv, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 17> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getLhs(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getRhs(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc)};
    args.append(lhsDims.begin(), lhsDims.end());
    args.append(rhsDims.begin(), rhsDims.end());
    args.append(outDims.begin(), outDims.end());
    args.push_back(createI64Const(dataType));

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateDivLoweringPatterns(const LLVMTypeConverter &converter,
                                 RewritePatternSet &patterns) {
  patterns.add<DivOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
