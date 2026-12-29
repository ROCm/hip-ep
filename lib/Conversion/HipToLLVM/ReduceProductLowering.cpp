/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include <algorithm>

namespace mlir {
namespace hip {

namespace {

// hip.reduce_product(%ctx) ins(%lhs, %rhs) outs(%output)
//   -> wrap_reduce_product(state, lhs, rhs, output,
//                          lhs_shape, lhs_rank, rhs_shape, rhs_rank,
//                          first_axis, num_axes, mean, data_type)
// The shapes are static (the verifier holds them to that), so the runtime
// derives the broadcast shape and the strides from the two arrays.
struct ReduceProductOpLowering
    : public ConvertOpToLLVMPattern<ReduceProductOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(ReduceProductOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto lhsType = dyn_cast<MemRefType>(op.getLhs().getType());
    auto rhsType = dyn_cast<MemRefType>(op.getRhs().getType());
    auto outputType = dyn_cast<MemRefType>(op.getOutput().getType());
    if (!lhsType || !rhsType || !outputType || !lhsType.hasStaticShape() ||
        !rhsType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "expected static memref operands");
    int64_t dataType = getHipdnnDataType(outputType.getElementType());
    if (dataType != HIPDNN_EP_DATATYPE_FLOAT &&
        dataType != HIPDNN_EP_DATATYPE_HALF)
      return rewriter.notifyMatchFailure(op, "expected f16 or f32");

    auto createI64Const = [&](int64_t v) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };
    // A stack [max(rank, 1) x i64] array of the extents.
    Value one = createI64Const(1);
    auto emitShapeArray = [&](MemRefType type) -> Value {
      int rank = type.getRank();
      auto arrType = LLVM::LLVMArrayType::get(i64Type, std::max(rank, 1));
      Value arr =
          LLVM::AllocaOp::create(rewriter, loc, ptrType, arrType, one, 8);
      for (int i = 0; i < rank; ++i) {
        Value idx = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                             rewriter.getI32IntegerAttr(i));
        Value elemPtr =
            LLVM::GEPOp::create(rewriter, loc, ptrType, i64Type, arr, idx);
        LLVM::StoreOp::create(rewriter, loc, createI64Const(type.getDimSize(i)),
                              elemPtr);
      }
      return arr;
    };

    ArrayRef<int64_t> axes = op.getReducedAxes();
    SmallVector<Type> paramTypes = {ptrType, ptrType, ptrType, ptrType,
                                    ptrType, i64Type,  // lhs_shape, lhs_rank
                                    ptrType, i64Type,  // rhs_shape, rhs_rank
                                    i64Type, i64Type,  // first_axis, num_axes
                                    i64Type, i64Type}; // mean, data_type
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapReduceProduct, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getLhs(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getRhs(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        emitShapeArray(lhsType),
        createI64Const(lhsType.getRank()),
        emitShapeArray(rhsType),
        createI64Const(rhsType.getRank()),
        createI64Const(axes.front()),
        createI64Const(static_cast<int64_t>(axes.size())),
        createI64Const(op.getMean()),
        createI64Const(dataType)};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateReduceProductLoweringPatterns(const LLVMTypeConverter &converter,
                                           RewritePatternSet &patterns) {
  patterns.add<ReduceProductOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
