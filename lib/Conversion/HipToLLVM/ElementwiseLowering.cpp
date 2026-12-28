/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include <type_traits>

namespace mlir {
namespace hip {
namespace {

// hip.miopen.add / hip.mul  (element-wise binary ops)
// Lowered call: hip_miopen_{add,mul}(handle, A_ptr, B_ptr, C_ptr, numA, numB)
// numA/numB are computed as the product of all memref dimensions for each
// operand.  When numB == 1 (scalar broadcast), the runtime broadcasts B
// over all elements of A.
template <typename OpTy>
struct MiopenBinaryOpLowering : public ConvertOpToLLVMPattern<OpTy> {
  using ConvertOpToLLVMPattern<OpTy>::ConvertOpToLLVMPattern;
  const char *funcName;

  MiopenBinaryOpLowering(const LLVMTypeConverter &converter, const char *name)
      : ConvertOpToLLVMPattern<OpTy>(converter), funcName(name) {}

  Value computeNumElements(MemRefType type, Value descriptor,
                           ConversionPatternRewriter &rewriter,
                           Location loc) const {
    Type indexType = this->getIndexType();
    int rank = type.getRank();
    Value num = LLVM::ConstantOp::create(rewriter, loc, indexType,
                                         rewriter.getIndexAttr(1));
    for (int dimIdx : llvm::seq<int>(rank))
      num = LLVM::MulOp::create(
          rewriter, loc, num,
          MemRefDescriptor(descriptor).size(rewriter, loc, dimIdx));
    return num;
  }

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->template getParentOfType<ModuleOp>();
    Type voidType = this->getVoidType();
    Type ptrType = this->getPtrType();
    Type indexType = this->getIndexType();

    SmallVector<Type> paramTypes = {ptrType, ptrType,   ptrType,
                                    ptrType, indexType, indexType};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, funcName, paramTypes, voidType);
    if (failed(funcOp))
      return failure();

    auto aType = cast<MemRefType>(op.getA().getType());
    auto bType = cast<MemRefType>(op.getB().getType());
    Value numA = computeNumElements(aType, adaptor.getA(), rewriter, loc);
    Value numB = computeNumElements(bType, adaptor.getB(), rewriter, loc);

    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getA(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getB(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getC(), rewriter, loc),
        numA,
        numB};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// Unified lowering for elementwise binary ops (hip.mul, hip.add, hip.min,
// hip.max)
//   -> wrap_elementwise(state, lhs_ptr, rhs_ptr, out_ptr,
//       lhs_n, lhs_c, lhs_h, lhs_w,
//       rhs_n, rhs_c, rhs_h, rhs_w,
//       out_n, out_c, out_h, out_w,
//       data_type, tensor_op)
//
// Ranks up to 4 use the legacy fixed-shape ABI. Higher-rank Add/Mul/Sub use
// `wrap_elementwise_nd`, which receives per-operand shape arrays and supports
// ranks through HIP_ELEMENTWISE_MAX_BROADCAST_RANK.
// E.g. Add(memref<1x128x32xf16>, memref<32xf16>) passes:
//   lhs=[1,1,128,32], rhs=[1,1,1,32], out=[1,1,128,32]
// dims of 1 broadcast against the corresponding larger dim.
template <typename OpTy, HipdnnTensorOp tensorOpEnum>
struct ElementwiseOpLowering : public ConvertOpToLLVMPattern<OpTy> {
  using ConvertOpToLLVMPattern<OpTy>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->template getParentOfType<ModuleOp>();
    Type ptrType = this->getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto lhsType = cast<MemRefType>(op.getLhs().getType());
    auto rhsType = cast<MemRefType>(op.getRhs().getType());
    auto outputType = cast<MemRefType>(op.getOutput().getType());

    if (outputType.getRank() > 4) {
      constexpr bool isAddOrMul =
          std::is_same_v<OpTy, AddOp> || std::is_same_v<OpTy, MulOp>;
      if constexpr (isAddOrMul) {
        int64_t rank = outputType.getRank();
        if (rank <= HIP_ELEMENTWISE_MAX_BROADCAST_RANK &&
            lhsType.getRank() <= rank && rhsType.getRank() <= rank) {
          auto createI64Const = [&](int64_t value) {
            return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                            rewriter.getI64IntegerAttr(value));
          };
          auto extractShapeArray = [&](MemRefType type, Value descriptor) {
            Value one = createI64Const(1);
            auto arrayType = LLVM::LLVMArrayType::get(i64Type, rank);
            Value array =
                LLVM::AllocaOp::create(rewriter, loc, ptrType, arrayType, one,
                                       /*alignment=*/8);
            MemRefDescriptor desc(descriptor);
            int64_t padding = rank - type.getRank();
            for (int64_t dim = 0; dim < rank; ++dim) {
              Value size;
              if (dim < padding) {
                size = createI64Const(1);
              } else {
                int64_t sourceDim = dim - padding;
                size = type.isDynamicDim(sourceDim)
                           ? desc.size(rewriter, loc, sourceDim)
                           : createI64Const(type.getDimSize(sourceDim));
              }
              Value index = createI64Const(dim);
              Value slot = LLVM::GEPOp::create(rewriter, loc, ptrType, i64Type,
                                               array, ValueRange(index));
              LLVM::StoreOp::create(rewriter, loc, size, slot);
            }
            return array;
          };

          int64_t dataType = getHipdnnDataType(outputType.getElementType());
          if (dataType < 0)
            return rewriter.notifyMatchFailure(op, "unsupported element type");

          SmallVector<Type> paramTypes = {ptrType, i32Type, ptrType, ptrType,
                                          ptrType, ptrType, ptrType, ptrType,
                                          i64Type, i64Type, i64Type};
          FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
              rewriter, module, kWrapElementwiseND, paramTypes, i32Type);
          if (failed(funcOp))
            return failure();

          SmallVector<Value> args = {
              adaptor.getCtx(),
              getOpStateSlotValue(op, rewriter, loc),
              extractContiguousMemRefPtr(adaptor.getLhs(), rewriter, loc),
              extractContiguousMemRefPtr(adaptor.getRhs(), rewriter, loc),
              extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
              extractShapeArray(lhsType, adaptor.getLhs()),
              extractShapeArray(rhsType, adaptor.getRhs()),
              extractShapeArray(outputType, adaptor.getOutput()),
              createI64Const(rank),
              createI64Const(dataType),
              createI64Const(tensorOpEnum == kTensorOpAdd
                                 ? HIP_ELEMENTWISE_BINARY_ADD
                                 : HIP_ELEMENTWISE_BINARY_MUL)};

          LLVM::CallOp::create(rewriter, loc, *funcOp, args);
          rewriter.eraseOp(op);
          return success();
        }
      }
      return rewriter.notifyMatchFailure(
          op, "rank exceeds the supported elementwise broadcast limit");
    }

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

    // 19 params: state + 3 data ptrs + 12 shape dims + data_type + tensor_op
    // + op_state_slot
    SmallVector<Type, 19> paramTypes = {ptrType, i32Type, ptrType, ptrType,
                                        ptrType};
    paramTypes.append(14, i64Type);

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapElementwise, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 19> args = {
        adaptor.getCtx(), getOpStateSlotValue(op, rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getLhs(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getRhs(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc)};
    args.append(lhsDims.begin(), lhsDims.end());
    args.append(rhsDims.begin(), rhsDims.end());
    args.append(outDims.begin(), outDims.end());
    args.push_back(createI64Const(dataType));
    args.push_back(createI64Const(tensorOpEnum));

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.sub(ctx, lhs, rhs, output)
//   -> wrap_elementwise_sub(state, lhs, rhs, output,
//                           lhs_n..lhs_w, rhs_n..rhs_w, out_n..out_w,
//                           data_type)
//
// Ranks up to 4 use the legacy ABI and materialise broadcasts via hip_expand.
// Higher ranks use the rank-generic wrap_elementwise_nd broadcast kernel.
struct SubOpLowering : public ConvertOpToLLVMPattern<SubOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SubOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto lhsType = cast<MemRefType>(op.getLhs().getType());
    auto rhsType = cast<MemRefType>(op.getRhs().getType());
    auto outputType = cast<MemRefType>(op.getOutput().getType());

    if (outputType.getRank() > 4) {
      Type elemType = outputType.getElementType();
      if (!elemType.isF16() && !elemType.isF32() && !elemType.isInteger(32) &&
          !elemType.isInteger(64))
        return rewriter.notifyMatchFailure(
            op, "unsupported element type for N-D subtraction");
      int64_t dataType = getHipdnnDataType(elemType);
      if (dataType < 0)
        return rewriter.notifyMatchFailure(op, "unsupported element type");
      return lowerElementwiseBroadcastNd(
          op, adaptor.getCtx(), op.getLhs(), op.getRhs(), op.getOutput(),
          adaptor.getLhs(), adaptor.getRhs(), adaptor.getOutput(), dataType,
          HIP_ELEMENTWISE_BINARY_SUB, rewriter);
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

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapElementwiseSub, paramTypes, i32Type);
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

void populateElementwiseLoweringPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns) {
  patterns.add<ElementwiseOpLowering<MulOp, kTensorOpMul>,
               ElementwiseOpLowering<AddOp, kTensorOpAdd>,
               ElementwiseOpLowering<MinOp, kTensorOpMin>,
               ElementwiseOpLowering<MaxOp, kTensorOpMax>, SubOpLowering>(
      converter);
  patterns.insert<MiopenBinaryOpLowering<MiopenAddOp>>(converter, kMiopenAdd);
}

} // namespace hip
} // namespace mlir
