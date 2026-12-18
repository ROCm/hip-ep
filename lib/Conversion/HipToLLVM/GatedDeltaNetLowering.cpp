/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

namespace mlir {
namespace hip {
namespace {

struct GatedDeltaNetOpLowering
    : public ConvertOpToLLVMPattern<GatedDeltaNetOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GatedDeltaNetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    auto qkvType = cast<MemRefType>(op.getQkv().getType());
    auto stateType = cast<MemRefType>(op.getInitialState().getType());
    const int64_t numHeadsV = stateType.getDimSize(1);
    const int64_t headSizeV = stateType.getDimSize(2);
    const int64_t headSizeQk = stateType.getDimSize(3);
    const int64_t packed = qkvType.getDimSize(qkvType.getRank() - 1);
    const int64_t numHeadsQk =
        (packed - numHeadsV * headSizeV) / (2 * headSizeQk);

    // Every dim but the packed one is a token axis, whether qkv is the
    // uniform [B, L, P] or the ragged [T, P] form.
    Value totalTokens =
        getMemRefDimSize(qkvType, 0, adaptor.getQkv(), rewriter, loc);
    for (int64_t i = 1; i < qkvType.getRank() - 1; ++i) {
      Value dim = getMemRefDimSize(qkvType, i, adaptor.getQkv(), rewriter, loc);
      totalTokens = LLVM::MulOp::create(rewriter, loc, totalTokens, dim);
    }

    Value cu = op.getCumulativeSequenceLength()
                   ? extractContiguousMemRefPtr(
                         adaptor.getCumulativeSequenceLength(), rewriter, loc)
                   : LLVM::ZeroOp::create(rewriter, loc, ptrType).getResult();

    // decay and beta: f32 [.., Hv], or f16 views with one shared token
    // stride, such as the halves of a [.., 2*Hv] projection. The runtime
    // reads each from its first element. hip-promote-strided-operands copies
    // other layouts.
    auto decayType = cast<MemRefType>(op.getDecay().getType());
    auto betaType = cast<MemRefType>(op.getBeta().getType());
    auto tokenStride = [](MemRefType type) -> int64_t {
      SmallVector<int64_t> strides;
      int64_t offset;
      if (failed(type.getStridesAndOffset(strides, offset)) ||
          strides.size() < 2 || strides.back() != 1)
        return ShapedType::kDynamic;
      return strides[strides.size() - 2];
    };
    const bool gateF16 = decayType.getElementType().isF16();
    const int64_t gateStride = tokenStride(decayType);
    if (ShapedType::isDynamic(gateStride) ||
        gateStride != tokenStride(betaType) ||
        (!gateF16 && gateStride != numHeadsV)) {
      return rewriter.notifyMatchFailure(op, "unsupported decay/beta layout");
    }
    Value decayPtr = extractMemRefDataPtr(adaptor.getDecay(), decayType,
                                          getTypeConverter(), rewriter, loc);
    Value betaPtr = extractMemRefDataPtr(adaptor.getBeta(), betaType,
                                         getTypeConverter(), rewriter, loc);
    if (!decayPtr || !betaPtr) {
      return rewriter.notifyMatchFailure(op, "unsupported gate element type");
    }

    SmallVector<Value, 20> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getQkv(), rewriter, loc),
        decayPtr,
        betaPtr,
        cu,
        extractContiguousMemRefPtr(adaptor.getInitialState(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getALog(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getDtBias(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getFinalState(), rewriter, loc),
        totalTokens,
        getMemRefDimSize(stateType, 0, adaptor.getInitialState(), rewriter,
                         loc),
        createI64Const(numHeadsQk),
        createI64Const(numHeadsV),
        createI64Const(headSizeQk),
        createI64Const(headSizeV),
        LLVM::ConstantOp::create(
            rewriter, loc, f32Type,
            rewriter.getF32FloatAttr(op.getScale().convertToFloat())),
        createI64Const(getElementSizeBytes(qkvType.getElementType())),
        createI64Const(gateF16 ? 1 : 0),
        createI64Const(gateStride)};

    SmallVector<Type, 20> paramTypes(10, ptrType);
    paramTypes.append(6, i64Type);
    paramTypes.push_back(f32Type);
    paramTypes.append(3, i64Type);

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapGatedDeltaNet, paramTypes, i32Type);
    if (failed(funcOp)) {
      return failure();
    }
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

struct GatedDeltaNetStateReplayLowering
    : ConvertOpToLLVMPattern<GatedDeltaNetStateReplayOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GatedDeltaNetStateReplayOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Type> types(6, getPtrType());
    SmallVector<Value> args{adaptor.getCtx()};
    for (Value operand : adaptor.getOperands().drop_front())
      args.push_back(extractContiguousMemRefPtr(operand, rewriter, loc));
    for (unsigned index : {1u, 2u, 3u, 5u}) {
      args.push_back(
          getMemRefDimSize(cast<MemRefType>(op->getOperand(index).getType()), 0,
                           adaptor.getOperands()[index], rewriter, loc));
      types.push_back(rewriter.getI64Type());
    }
    auto function = LLVM::lookupOrCreateFn(
        rewriter, op->getParentOfType<ModuleOp>(),
        "wrap_gated_delta_net_state_replay", types, rewriter.getI32Type());
    if (failed(function))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *function, args);
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename Op>
struct CompactCaptureLowering : ConvertOpToLLVMPattern<Op> {
  using ConvertOpToLLVMPattern<Op>::ConvertOpToLLVMPattern;
  using OpAdaptor = typename Op::Adaptor;

  LogicalResult
  matchAndRewrite(Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr bool convolution = std::is_same_v<Op, VarlenCausalConvUpdatesOp>;
    Location loc = op.getLoc();
    SmallVector<Type> types(op->getNumOperands(), this->getPtrType());
    SmallVector<Value> args{adaptor.getCtx()};
    for (Value operand : adaptor.getOperands().drop_front())
      args.push_back(extractContiguousMemRefPtr(operand, rewriter, loc));
    const auto dim = [&](unsigned operand, unsigned axis) {
      args.push_back(getMemRefDimSize(
          cast<MemRefType>(op->getOperand(operand).getType()), axis,
          adaptor.getOperands()[operand], rewriter, loc));
      types.push_back(rewriter.getI64Type());
    };
    const auto integer = [&](int64_t value) {
      types.push_back(rewriter.getI64Type());
      args.push_back(
          LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(),
                                   rewriter.getI64IntegerAttr(value)));
    };
    if constexpr (convolution) {
      for (unsigned operand : {1u, 3u, 5u, 6u, 7u, 8u, 9u})
        dim(operand, 0);
      dim(1, 1);
    } else {
      for (unsigned operand : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 10u, 11u, 12u})
        dim(operand, 0);
      integer(op.getKeyHeads());
      integer(op.getValueHeads());
    }
    integer(op.getStateUpdateCapacity());
    if constexpr (!convolution) {
      types.push_back(rewriter.getF32Type());
      args.push_back(LLVM::ConstantOp::create(
          rewriter, loc, rewriter.getF32Type(), op.getScaleAttr()));
    }
    auto function = LLVM::lookupOrCreateFn(
        rewriter, op->template getParentOfType<ModuleOp>(),
        convolution ? "wrap_varlen_causal_conv_updates"
                    : "wrap_varlen_gated_delta_net_updates",
        types, rewriter.getI32Type());
    if (failed(function))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *function, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateGatedDeltaNetLoweringPatterns(const LLVMTypeConverter &converter,
                                           RewritePatternSet &patterns) {
  patterns.add<GatedDeltaNetOpLowering, GatedDeltaNetStateReplayLowering,
               CompactCaptureLowering<VarlenCausalConvUpdatesOp>,
               CompactCaptureLowering<VarlenGatedDeltaNetUpdatesOp>>(converter);
}

} // namespace hip
} // namespace mlir
