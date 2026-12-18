/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"
#include "hip/bitwise_abi.h"

#include <algorithm>

namespace mlir::hip {
namespace {

// The runtime receives right-aligned operand shapes of the output rank.
template <typename Op, int Kind>
struct BitwiseLowering : ConvertOpToLLVMPattern<Op> {
  using ConvertOpToLLVMPattern<Op>::ConvertOpToLLVMPattern;
  using OpAdaptor = typename Op::Adaptor;

  LogicalResult
  matchAndRewrite(Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr bool unary = Kind == HIP_BITWISE_NOT;
    Value a, b, out, aDesc, bDesc, outDesc;
    if constexpr (unary) {
      a = op.getX();
      out = op.getY();
      aDesc = adaptor.getX();
      outDesc = adaptor.getY();
    } else {
      a = op.getA();
      b = op.getB();
      out = op.getC();
      aDesc = adaptor.getA();
      bDesc = adaptor.getB();
      outDesc = adaptor.getC();
    }

    auto aType = dyn_cast<MemRefType>(a.getType());
    auto outType = dyn_cast<MemRefType>(out.getType());
    auto bType = b ? dyn_cast<MemRefType>(b.getType()) : MemRefType{};
    if (!aType || !outType || (!unary && !bType))
      return rewriter.notifyMatchFailure(op, "expected bufferized operands");
    if (!aType.getLayout().isIdentity() || !outType.getLayout().isIdentity() ||
        (bType && !bType.getLayout().isIdentity()))
      return rewriter.notifyMatchFailure(op,
                                         "expected identity memref layouts");

    auto elem = dyn_cast<IntegerType>(outType.getElementType());
    if (!elem ||
        (elem.getWidth() != 8 && elem.getWidth() != 16 &&
         elem.getWidth() != 32 && elem.getWidth() != 64) ||
        aType.getElementType() != elem ||
        (bType && bType.getElementType() != elem))
      return rewriter.notifyMatchFailure(op, "expected matching integer types");

    int64_t rank = outType.getRank();
    if ((unary && aType.getRank() != rank) ||
        (!unary && (rank != std::max(aType.getRank(), bType.getRank()) ||
                    rank > HIP_BITWISE_MAX_BROADCAST_RANK)))
      return rewriter.notifyMatchFailure(op, "unsupported bitwise ranks");

    Location loc = op.getLoc();
    Type ptr = this->getPtrType();
    Type i64 = rewriter.getI64Type();
    Type i32 = rewriter.getI32Type();
    SmallVector<Type> params = {ptr, ptr, ptr, ptr, ptr,
                                ptr, ptr, i64, i32, i32};
    auto func = LLVM::lookupOrCreateFn(rewriter,
                                       op->template getParentOfType<ModuleOp>(),
                                       kWrapBitwise, params, i32);
    if (failed(func))
      return failure();

    auto constI32 = [&](int32_t value) {
      return LLVM::ConstantOp::create(rewriter, loc, i32,
                                      rewriter.getI32IntegerAttr(value));
    };
    auto constI64 = [&](int64_t value) {
      return LLVM::ConstantOp::create(rewriter, loc, i64,
                                      rewriter.getI64IntegerAttr(value));
    };
    Value one = constI64(1);
    auto shape = [&](MemRefType type, Value desc) -> Value {
      auto arrayType =
          LLVM::LLVMArrayType::get(i64, std::max<int64_t>(rank, 1));
      Value array =
          LLVM::AllocaOp::create(rewriter, loc, ptr, arrayType, one, 8);
      int64_t pad = rank - type.getRank();
      for (int64_t i = 0; i < rank; ++i) {
        Value dim = i < pad
                        ? one
                        : getMemRefDimSize(type, i - pad, desc, rewriter, loc);
        Value index = constI64(i);
        Value slot = LLVM::GEPOp::create(rewriter, loc, ptr, i64, array,
                                         ValueRange(index));
        LLVM::StoreOp::create(rewriter, loc, dim, slot);
      }
      return array;
    };

    Value bPtr = extractOptionalMemRefPtr(bDesc, rewriter, loc);
    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(aDesc, rewriter, loc),
        bPtr,
        extractContiguousMemRefPtr(outDesc, rewriter, loc),
        shape(aType, aDesc),
        bType ? shape(bType, bDesc) : bPtr,
        shape(outType, outDesc),
        constI64(rank),
        constI32(elem.getWidth() / 8),
        constI32(Kind),
    };
    LLVM::CallOp::create(rewriter, loc, *func, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateBitwiseLoweringPatterns(const LLVMTypeConverter &converter,
                                     RewritePatternSet &patterns) {
  patterns.add<BitwiseLowering<BitwiseAndOp, HIP_BITWISE_AND>,
               BitwiseLowering<BitwiseOrOp, HIP_BITWISE_OR>,
               BitwiseLowering<BitwiseXorOp, HIP_BITWISE_XOR>,
               BitwiseLowering<BitwiseNotOp, HIP_BITWISE_NOT>>(converter);
}
} // namespace mlir::hip
