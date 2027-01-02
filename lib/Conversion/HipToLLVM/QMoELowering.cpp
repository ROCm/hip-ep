/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"
#include "hip/qmoe_abi.h"

#include "mlir/IR/Matchers.h"

namespace mlir {
namespace hip {
namespace {

//===----------------------------------------------------------------------===//
// QMoE Lowering
//===----------------------------------------------------------------------===//

struct QMoEOpLowering : public ConvertOpToLLVMPattern<QMoEOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(QMoEOp op, OpAdaptor adaptor,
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
    auto createF32Const = [&](float value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, f32Type,
                                      rewriter.getF32FloatAttr(value));
    };

    Value statePtr = adaptor.getHandle();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value routerPtr =
        extractContiguousMemRefPtr(adaptor.getRouterProbs(), rewriter, loc);
    Value fc1WeightsPtr = extractContiguousMemRefPtr(
        adaptor.getFc1ExpertsWeights(), rewriter, loc);
    Value fc1ScalesPtr =
        extractContiguousMemRefPtr(adaptor.getFc1Scales(), rewriter, loc);
    Value fc1BiasPtr =
        extractOptionalMemRefPtr(adaptor.getFc1ExpertsBias(), rewriter, loc);
    Value fc2WeightsPtr = extractContiguousMemRefPtr(
        adaptor.getFc2ExpertsWeights(), rewriter, loc);
    Value fc2ScalesPtr =
        extractContiguousMemRefPtr(adaptor.getFc2Scales(), rewriter, loc);
    Value fc2BiasPtr =
        extractOptionalMemRefPtr(adaptor.getFc2ExpertsBias(), rewriter, loc);
    Value fc3WeightsPtr =
        extractOptionalMemRefPtr(adaptor.getFc3ExpertsWeights(), rewriter, loc);
    Value fc3ScalesPtr =
        extractOptionalMemRefPtr(adaptor.getFc3Scales(), rewriter, loc);
    Value fc3BiasPtr =
        extractOptionalMemRefPtr(adaptor.getFc3ExpertsBias(), rewriter, loc);
    Value fc1ZpPtr =
        extractOptionalMemRefPtr(adaptor.getFc1ZeroPoints(), rewriter, loc);
    Value fc2ZpPtr =
        extractOptionalMemRefPtr(adaptor.getFc2ZeroPoints(), rewriter, loc);
    Value fc3ZpPtr =
        extractOptionalMemRefPtr(adaptor.getFc3ZeroPoints(), rewriter, loc);
    Value routerWeightsPtr =
        extractOptionalMemRefPtr(adaptor.getRouterWeights(), rewriter, loc);
    Value correctionBiasPtr =
        extractOptionalMemRefPtr(adaptor.getCorrectionBias(), rewriter, loc);
    Value inputQuantPtr =
        extractOptionalMemRefPtr(adaptor.getInputQuant(), rewriter, loc);
    Value inputScalePtr =
        extractOptionalMemRefPtr(adaptor.getInputScale(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    auto inputType = cast<MemRefType>(op.getInput().getType());
    auto routerType = cast<MemRefType>(op.getRouterProbs().getType());
    auto fc1Type = cast<MemRefType>(op.getFc1ExpertsWeights().getType());
    int64_t elemSize = getElementSizeBytes(inputType.getElementType());

    // input shape: [batch, seq, ..., hidden] — numTokens = product of all
    // dims except the last (hidden), supporting dynamic batch/seq dimensions.
    int64_t inputRank = inputType.getRank();
    Value numTokensVal = createI64Const(1);
    for (int64_t i = 0; i < inputRank - 1; ++i) {
      numTokensVal = LLVM::MulOp::create(
          rewriter, loc, numTokensVal,
          getMemRefDimSize(inputType, i, adaptor.getInput(), rewriter, loc));
    }
    Value hiddenSizeVal = getMemRefDimSize(inputType, inputRank - 1,
                                           adaptor.getInput(), rewriter, loc);
    Value numExpertsVal =
        getMemRefDimSize(routerType, routerType.getRank() - 1,
                         adaptor.getRouterProbs(), rewriter, loc);

    int64_t swigluFusion = op.getSwigluFusion();
    const auto *activation =
        hip_ep::findQMoEActivation(op.getActivationType(), swigluFusion);
    if (!activation) {
      return rewriter.notifyMatchFailure(
          op, "QMoE: unsupported activation_type/swiglu_fusion combination");
    }

    int64_t fusionSize = (swigluFusion == 1) ? 2 : 1;
    Value interSizeVal = getMemRefDimSize(
        fc1Type, 1, adaptor.getFc1ExpertsWeights(), rewriter, loc);
    if (fusionSize > 1) {
      interSizeVal = LLVM::SDivOp::create(rewriter, loc, interSizeVal,
                                          createI64Const(fusionSize));
    }

    Value kVal = createI64Const(op.getK());
    Value expertWeightBitsVal = createI64Const(op.getExpertWeightBits());
    Value blockSizeVal = createI64Const(op.getBlockSize());
    Value swigluFusionVal = createI64Const(swigluFusion);
    Value activationTypeVal = createI64Const(activation->id);
    Value activationAlphaVal =
        createF32Const(op.getActivationAlpha().convertToFloat());
    Value activationBetaVal =
        createF32Const(op.getActivationBeta().convertToFloat());
    Value swigluLimitVal = createF32Const(op.getSwigluLimit().convertToFloat());
    Value normalizeVal = createI64Const(op.getNormalizeRoutingWeights());
    Value elemSizeVal = createI64Const(elemSize);
    Value routedScaleVal =
        createF32Const(op.getRoutedScalingFactor().convertToFloat());
    Value routingNormEpsVal =
        createF32Const(op.getRoutingNormEps().convertToFloat());
    Value routingTypeVal =
        createI64Const(op.getRoutingType() == "sigmoid_bias"
                           ? HIPDNN_EP_QMOE_ROUTING_SIGMOID_BIAS
                           : HIPDNN_EP_QMOE_ROUTING_SOFTMAX);

    Value expertOperands[] = {
        op.getFc1ExpertsWeights(), op.getFc1Scales(), op.getFc1ExpertsBias(),
        op.getFc2ExpertsWeights(), op.getFc2Scales(), op.getFc2ExpertsBias()};
    SmallVector<int64_t, 6> diskIndices;
    int numPresent = 0;
    int numDisk = 0;
    for (Value operand : expertOperands) {
      int64_t diskIndex = -1;
      if (operand) {
        ++numPresent;
        auto getConst = operand.getDefiningOp<GetConstantOp>();
        if (getConst && getConst->hasAttr("hip.disk_resident")) {
          llvm::APInt index;
          if (!matchPattern(getConst.getIndex(), m_ConstantInt(&index))) {
            return op.emitOpError(
                "disk-resident expert constant index is not a constant");
          }
          diskIndex = index.getSExtValue();
          ++numDisk;
        }
      }
      diskIndices.push_back(diskIndex);
    }
    const bool offload = numDisk != 0;
    auto offloadNode =
        op->getAttrOfType<DenseI64ArrayAttr>("hip.expert_offload_node");
    if (offload &&
        (numDisk != numPresent || !offloadNode || offloadNode.size() != 2)) {
      return op.emitOpError("expert offload needs every fc1/fc2 weight, scale, "
                            "and bias disk-resident and a "
                            "hip.expert_offload_node attribute");
    }

    SmallVector<Type, 37> paramTypes = {
        ptrType, // state
        ptrType, // input
        ptrType, // router_probs
        ptrType, // router_weights (nullable)
        ptrType, // fc1_weights
        ptrType, // fc1_scales
        ptrType, // fc1_bias (nullable)
        ptrType, // fc2_weights
        ptrType, // fc2_scales
        ptrType, // fc2_bias (nullable)
        ptrType, // fc3_weights (nullable)
        ptrType, // fc3_scales (nullable)
        ptrType, // fc3_bias (nullable)
        ptrType, // fc1_zero_points (nullable)
        ptrType, // fc2_zero_points (nullable)
        ptrType, // fc3_zero_points (nullable)
        ptrType, // output
        i64Type, // num_tokens
        i64Type, // hidden_size
        i64Type, // inter_size
        i64Type, // num_experts
        i64Type, // k
        i64Type, // expert_weight_bits
        i64Type, // block_size
        i64Type, // swiglu_fusion
        i64Type, // activation_type
        f32Type, // activation_alpha
        f32Type, // activation_beta
        f32Type, // swiglu_limit
        i64Type, // normalize_routing_weights
        i64Type, // elem_size
        ptrType, // correction_bias (nullable)
        i64Type, // routing_type
        f32Type, // routed_scaling_factor
        f32Type, // routing_norm_eps
        ptrType, // input_quant (nullable)
        ptrType, // input_scale (nullable)
        ptrType  // offload (nullable)
    };

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapQMoE, paramTypes, i32Type);
    if (failed(funcOp)) {
      return failure();
    }

    SmallVector<Value, 37> args = {statePtr,
                                   inputPtr,
                                   routerPtr,
                                   routerWeightsPtr,
                                   fc1WeightsPtr,
                                   fc1ScalesPtr,
                                   fc1BiasPtr,
                                   fc2WeightsPtr,
                                   fc2ScalesPtr,
                                   fc2BiasPtr,
                                   fc3WeightsPtr,
                                   fc3ScalesPtr,
                                   fc3BiasPtr,
                                   fc1ZpPtr,
                                   fc2ZpPtr,
                                   fc3ZpPtr,
                                   outputPtr,
                                   numTokensVal,
                                   hiddenSizeVal,
                                   interSizeVal,
                                   numExpertsVal,
                                   kVal,
                                   expertWeightBitsVal,
                                   blockSizeVal,
                                   swigluFusionVal,
                                   activationTypeVal,
                                   activationAlphaVal,
                                   activationBetaVal,
                                   swigluLimitVal,
                                   normalizeVal,
                                   elemSizeVal,
                                   correctionBiasPtr,
                                   routingTypeVal,
                                   routedScaleVal,
                                   routingNormEpsVal,
                                   inputQuantPtr,
                                   inputScalePtr};
    if (offload) {
      // Layout of hipdnn_qmoe_offload_t: constants[6], node, num_nodes.
      SmallVector<int64_t, 8> fields(diskIndices.begin(), diskIndices.end());
      fields.push_back(offloadNode[0]);
      fields.push_back(offloadNode[1]);
      auto arrType = LLVM::LLVMArrayType::get(i64Type, fields.size());
      Value info = LLVM::AllocaOp::create(rewriter, loc, ptrType, arrType,
                                          createI64Const(1), 8);
      for (auto [i, field] : llvm::enumerate(fields)) {
        Value slot = LLVM::GEPOp::create(
            rewriter, loc, ptrType, i64Type, info,
            ArrayRef<LLVM::GEPArg>{static_cast<int32_t>(i)});
        LLVM::StoreOp::create(rewriter, loc, createI64Const(field), slot);
      }
      for (size_t i = 0; i < diskIndices.size(); ++i) {
        args[4 + i] = LLVM::ZeroOp::create(rewriter, loc, ptrType);
      }
      args.push_back(info);
    } else {
      args.push_back(LLVM::ZeroOp::create(rewriter, loc, ptrType));
    }

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateQMoELoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns) {
  patterns.add<QMoEOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
