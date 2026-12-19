/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

/// The type of present_state. An unused optional output is imported as
/// `none`, but the runtime still writes the state, so the type is taken from
/// past_state (the two always match) or derived from the rank-3 input and a
/// static (C, 1, K) weight. Returns null when none of these applies.
mlir::RankedTensorType
getPresentStateType(mlir::Operation *op, mlir::RankedTensorType inputType,
                    mlir::Value weight, mlir::Value pastState,
                    bool channelsLast, int64_t dilation) {
  mlir::Type type = op->getResult(1).getType();
  if (!mlir::isa<mlir::NoneType>(type))
    return mlir::dyn_cast<mlir::RankedTensorType>(type);
  if (pastState)
    return mlir::dyn_cast<mlir::RankedTensorType>(pastState.getType());
  auto weightType = mlir::dyn_cast<mlir::RankedTensorType>(weight.getType());
  if (inputType.getRank() != 3 || !weightType || weightType.getRank() != 3 ||
      !weightType.hasStaticShape() || weightType.getDimSize(1) != 1)
    return nullptr;
  int64_t batch = inputType.getDimSize(0);
  int64_t channels = weightType.getDimSize(0);
  int64_t inputChannels = inputType.getDimSize(channelsLast ? 2 : 1);
  if (!mlir::ShapedType::isDynamic(inputChannels) && inputChannels != channels)
    return nullptr;
  int64_t stateLen = (weightType.getDimSize(2) - 1) * dilation;
  llvm::SmallVector<int64_t> shape =
      channelsLast ? llvm::SmallVector<int64_t>{batch, stateLen, channels}
                   : llvm::SmallVector<int64_t>{batch, channels, stateLen};
  return mlir::RankedTensorType::get(shape, inputType.getElementType());
}

/// com.microsoft.CausalConvWithState -> hip.causal_conv_with_state
struct CausalConvWithStateToHip : public mlir::RewritePattern {
  CausalConvWithStateToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult CausalConvWithStateToHip::matchAndRewrite(
    mlir::Operation *op, mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "CausalConvWithState")
    return rewriter.notifyMatchFailure(op,
                                       "not a CausalConvWithState operation");

  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft")
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for CausalConvWithState");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();

  // CausalConvWithState has 2-4 inputs:
  //   input (required), weight (required), bias (optional), past_state
  //   (optional)
  size_t numOps = op->getNumOperands();
  if (numOps < 2 || numOps > 4)
    return rewriter.notifyMatchFailure(
        op, "CausalConvWithState expects 2-4 operands");

  auto getOptionalOperand = [&](size_t idx) -> mlir::Value {
    if (idx >= numOps)
      return nullptr;
    mlir::Value val = op->getOperand(idx);
    if (mlir::isa<mlir::NoneType>(val.getType()))
      return nullptr;
    return val;
  };

  mlir::Value input = op->getOperand(0);
  mlir::Value weight = op->getOperand(1);
  mlir::Value bias = getOptionalOperand(2);
  mlir::Value pastState = getOptionalOperand(3);

  // Extract attributes with defaults
  auto activationAttr = op->getAttrOfType<mlir::StringAttr>("activation");
  if (!activationAttr)
    activationAttr = rewriter.getStringAttr("none");

  auto ndimAttrOnnx = op->getAttrOfType<mlir::IntegerAttr>("ndim");
  auto ndimAttr =
      ndimAttrOnnx
          ? rewriter.getI64IntegerAttr(ndimAttrOnnx.getValue().getSExtValue())
          : rewriter.getI64IntegerAttr(1);

  auto getIntAttr = [&](llvm::StringRef name, int64_t dflt) -> int64_t {
    auto attr = op->getAttrOfType<mlir::IntegerAttr>(name);
    return attr ? attr.getValue().getSExtValue() : dflt;
  };
  int64_t channelsLast = getIntAttr("channels_last", 0);
  int64_t dilation = getIntAttr("dilation", 1);
  if (getIntAttr("state_window", 0) != 0) {
    return rewriter.notifyMatchFailure(op, "state_window > 0 is unsupported");
  }
  if (dilation < 1) {
    return rewriter.notifyMatchFailure(op, "dilation must be at least 1");
  }
  if (!channelsLast && dilation != 1) {
    return rewriter.notifyMatchFailure(
        op, "dilation > 1 is only supported with channels_last = 1");
  }

  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
  if (!inputType) {
    return rewriter.notifyMatchFailure(op, "input must be ranked");
  }
  mlir::Type elemType = inputType.getElementType();
  if (!elemType.isF16() && !elemType.isF32()) {
    return rewriter.notifyMatchFailure(op, "only f16 and f32 are supported");
  }
  if (channelsLast && (ndimAttr.getInt() != 1 || inputType.getRank() != 3)) {
    return rewriter.notifyMatchFailure(
        op, "channels_last = 1 is only supported for rank-3 (B, L, C) input");
  }

  // Outputs: output (same shape as input), present_state
  size_t numResults = op->getNumResults();
  if (numResults != 2)
    return rewriter.notifyMatchFailure(
        op, "CausalConvWithState expects exactly 2 results");

  auto outputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!outputType)
    return rewriter.notifyMatchFailure(op, "output must be ranked");
  bool stateUnused = mlir::isa<mlir::NoneType>(op->getResult(1).getType());
  if (stateUnused && !op->getResult(1).use_empty())
    return rewriter.notifyMatchFailure(op, "none present_state has uses");
  auto presentStateType = getPresentStateType(op, inputType, weight, pastState,
                                              channelsLast, dilation);
  if (!presentStateType)
    return rewriter.notifyMatchFailure(
        op, "present_state type is unknown (needs a ranked present_state, a "
            "ranked past_state, or a static (C, 1, K) weight)");

  if (channelsLast) {
    auto weightType = mlir::dyn_cast<mlir::RankedTensorType>(weight.getType());
    int64_t channels = inputType.getDimSize(2);
    if (!weightType || weightType.getRank() != 3 ||
        !weightType.hasStaticShape() || weightType.getDimSize(1) != 1 ||
        mlir::ShapedType::isDynamic(channels) ||
        weightType.getDimSize(0) != channels) {
      return rewriter.notifyMatchFailure(
          op, "channels_last = 1 needs a static (C, 1, K) weight matching the "
              "input channels");
    }
    int64_t stateLen = (weightType.getDimSize(2) - 1) * dilation;
    auto isStateType = [&](mlir::Type type) {
      auto st = mlir::dyn_cast<mlir::RankedTensorType>(type);
      return st && st.getRank() == 3 && st.getDimSize(1) == stateLen &&
             st.getDimSize(2) == channels;
    };
    if (!isStateType(presentStateType) ||
        (pastState && !isStateType(pastState.getType()))) {
      return rewriter.notifyMatchFailure(
          op, "channels_last = 1 state must be (B, (K - 1) * dilation, C)");
    }
  }

  // Create DPS init tensors
  mlir::Value outputInit = createEmptyTensor(rewriter, loc, outputType, input);
  mlir::Value presentStateInit = createEmptyTensor(
      rewriter, loc, presentStateType, pastState ? pastState : input);

  // Build operands
  mlir::SmallVector<mlir::Value> operands;
  operands.push_back(context);
  operands.push_back(input);
  operands.push_back(weight);
  if (bias)
    operands.push_back(bias);
  if (pastState)
    operands.push_back(pastState);
  operands.push_back(outputInit);
  operands.push_back(presentStateInit);

  // Build attributes
  mlir::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("activation", activationAttr));
  attrs.push_back(rewriter.getNamedAttr("ndim", ndimAttr));
  if (channelsLast) {
    attrs.push_back(
        rewriter.getNamedAttr("channels_last", rewriter.getBoolAttr(true)));
    attrs.push_back(rewriter.getNamedAttr("state_channels_last",
                                          rewriter.getBoolAttr(true)));
    attrs.push_back(rewriter.getNamedAttr(
        "dilation", rewriter.getI64IntegerAttr(dilation)));
  }

  // Build result types
  mlir::SmallVector<mlir::Type> resultTypes;
  resultTypes.push_back(outputType);
  resultTypes.push_back(presentStateType);

  // Create operation with operand_segment_sizes
  auto state = mlir::OperationState(loc, "hip.causal_conv_with_state");
  state.addOperands(operands);
  state.addAttributes(attrs);
  state.addTypes(resultTypes);

  // Segments: [ctx(1), input(1), weight(1), bias(0|1), past_state(0|1),
  //            output(1), present_state(1)]
  llvm::SmallVector<int32_t> segmentSizes;
  segmentSizes.push_back(1); // ctx
  segmentSizes.push_back(1); // input
  segmentSizes.push_back(1); // weight
  segmentSizes.push_back(bias ? 1 : 0);
  segmentSizes.push_back(pastState ? 1 : 0);
  segmentSizes.push_back(1); // output
  segmentSizes.push_back(1); // present_state

  state.addAttribute("operand_segment_sizes",
                     rewriter.getDenseI32ArrayAttr(segmentSizes));

  auto hipOp = rewriter.create(state);
  if (stateUnused) {
    rewriter.replaceAllUsesWith(op->getResult(0), hipOp->getResult(0));
    rewriter.eraseOp(op);
  } else {
    rewriter.replaceOp(op, hipOp->getResults());
  }
  return mlir::success();
}

//===----------------------------------------------------------------------===//
// Plain rank-3 depthwise causal onnx.Conv -> hip.causal_conv_with_state
//
// A depthwise 1D convolution with left-only padding IS a causal convolution
// whose carry state happens to be zero:
//
//   ONNX Conv(pads=[k-1, 0], stride 1, dilation 1, group=C, W=[C,1,k])
//     out[b,c,t] = sum_j W[c,0,j] * Xpad[b,c,t+j]
//     Xpad[i]    = 0 for i < k-1, else X[i-(k-1)]
//
// which is exactly the "virtual sequence" hip_causal_conv_prefill slides over
// with a null past_state (see causal_conv_step_kernel.hip). Routing these here
// buys two things over the generic hip.conv path: one fused launch instead of
// MIOpen conv + a separate bias miopenOpTensor, and eligibility for the
// canonicalizer in HipCausalConvCanonicalize.cpp, which absorbs the [0,2,1]
// Transpose pair that a channels-last exporter wraps around every one of these.
//
// The gemma-4 E2B/E4B audio encoders contain 12 of these each (k=5, C=1024).
//
// Benefit 2 beats ConvToHip's 1: ConvConversion.cpp accepts every rank-3 Conv,
// so without the higher benefit this pattern would never be tried.
//===----------------------------------------------------------------------===//
struct DepthwiseCausalConvToHip : public mlir::RewritePattern {
  DepthwiseCausalConvToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Conv", /*benefit=*/2, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

/// Read an i64 ArrayAttr into `out`. Returns false when the attribute exists
/// but is not an array of integers.
bool readIntArrayAttr(mlir::Operation *op, llvm::StringRef name,
                      llvm::SmallVectorImpl<int64_t> &out) {
  auto attr = op->getAttrOfType<mlir::ArrayAttr>(name);
  if (!attr)
    return true; // absent: caller applies the ONNX default
  for (mlir::Attribute a : attr) {
    auto i = mlir::dyn_cast<mlir::IntegerAttr>(a);
    if (!i)
      return false;
    out.push_back(i.getValue().getSExtValue());
  }
  return true;
}

mlir::LogicalResult DepthwiseCausalConvToHip::matchAndRewrite(
    mlir::Operation *op, mlir::PatternRewriter &rewriter) const {
  // auto_pad rewrites the pads we are about to inspect, so only the explicit
  // form can be matched on.
  if (auto autoPad = op->getAttrOfType<mlir::StringAttr>("auto_pad"))
    if (autoPad.getValue() != "NOTSET")
      return rewriter.notifyMatchFailure(op, "causal_conv.auto_pad");

  auto inputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  auto weightType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType());
  auto resultType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!inputType || !weightType || !resultType)
    return rewriter.notifyMatchFailure(op, "causal_conv.unranked");

  // 1D only: the fused kernel, and `channels_last`, are both ndim=1.
  if (inputType.getRank() != 3 || weightType.getRank() != 3 ||
      resultType.getRank() != 3)
    return rewriter.notifyMatchFailure(op, "causal_conv.not_rank3");

  // fp16/fp32 -- the element sizes wrap_causal_conv_with_state accepts.
  mlir::Type elemType = inputType.getElementType();
  if (!elemType.isF16() && !elemType.isF32())
    return rewriter.notifyMatchFailure(op, "causal_conv.dtype");
  if (weightType.getElementType() != elemType ||
      resultType.getElementType() != elemType)
    return rewriter.notifyMatchFailure(op, "causal_conv.mixed_dtype");

  // Depthwise: weight is [C, 1, k], and C must agree with both the input and
  // the output channel count. All three extents have to be static -- the
  // channel count and kernel width are kernel launch parameters.
  const int64_t channels = weightType.getDimSize(0);
  const int64_t kernel = weightType.getDimSize(2);
  if (channels == mlir::ShapedType::kDynamic ||
      kernel == mlir::ShapedType::kDynamic || weightType.getDimSize(1) != 1)
    return rewriter.notifyMatchFailure(op, "causal_conv.weight_not_depthwise");
  if (inputType.getDimSize(1) != channels ||
      resultType.getDimSize(1) != channels)
    return rewriter.notifyMatchFailure(op, "causal_conv.channel_mismatch");

  // k == 1 is excluded on purpose: the carry state is [B, C, k-1], so k == 1
  // would need a zero-extent buffer for a convolution that is only a
  // per-channel scale. The generic conv path handles it without that wrinkle.
  if (kernel < 2 || kernel > 8)
    return rewriter.notifyMatchFailure(op, "causal_conv.kernel_width");

  int64_t group = 1;
  if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("group"))
    group = attr.getValue().getSExtValue();
  if (group != channels)
    return rewriter.notifyMatchFailure(op,
                                       "causal_conv.not_grouped_by_channel");

  llvm::SmallVector<int64_t> kernelShape, strides, pads, dilations;
  if (!readIntArrayAttr(op, "kernel_shape", kernelShape) ||
      !readIntArrayAttr(op, "strides", strides) ||
      !readIntArrayAttr(op, "pads", pads) ||
      !readIntArrayAttr(op, "dilations", dilations))
    return rewriter.notifyMatchFailure(op, "causal_conv.bad_attr");

  if (!kernelShape.empty() &&
      (kernelShape.size() != 1 || kernelShape[0] != kernel))
    return rewriter.notifyMatchFailure(op, "causal_conv.kernel_shape_mismatch");
  if (!strides.empty() && (strides.size() != 1 || strides[0] != 1))
    return rewriter.notifyMatchFailure(op, "causal_conv.stride_ne_1");
  if (!dilations.empty() && (dilations.size() != 1 || dilations[0] != 1))
    return rewriter.notifyMatchFailure(op, "causal_conv.dilation_ne_1");
  // Left-only padding of exactly k-1 is what makes the convolution causal and
  // length-preserving. Any other padding is a different operation.
  if (pads.size() != 2 || pads[0] != kernel - 1 || pads[1] != 0)
    return rewriter.notifyMatchFailure(op, "causal_conv.pads_not_causal");

  // With stride 1 and pads [k-1, 0] the output length equals the input length.
  // When both are static, say so explicitly rather than trusting the importer.
  if (!inputType.isDynamicDim(2) && !resultType.isDynamicDim(2) &&
      inputType.getDimSize(2) != resultType.getDimSize(2))
    return rewriter.notifyMatchFailure(op, "causal_conv.length_not_preserved");
  if (!inputType.isDynamicDim(0) && !resultType.isDynamicDim(0) &&
      inputType.getDimSize(0) != resultType.getDimSize(0))
    return rewriter.notifyMatchFailure(op, "causal_conv.batch_mismatch");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "causal_conv.no_context");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);
  mlir::Value weight = op->getOperand(1);
  mlir::Value bias = nullptr;
  if (op->getNumOperands() > 2 &&
      !mlir::isa<mlir::NoneType>(op->getOperand(2).getType()))
    bias = op->getOperand(2);

  // Output shape matches the input positionally, so dynamic batch/length come
  // straight off the input rather than off this op's own (about to be replaced)
  // result.
  mlir::Value outputInit = createEmptyTensor(rewriter, loc, resultType, input);

  // present_state is [B, C, k-1]. Nothing reads it here -- ONNX Conv is
  // stateless -- but the runtime requires the buffer, so materialise it and let
  // PoolAllocs fold it into the byte pool with everything else.
  llvm::SmallVector<int64_t> stateShape = {resultType.getDimSize(0), channels,
                                           kernel - 1};
  auto presentStateType = mlir::RankedTensorType::get(stateShape, elemType);
  llvm::SmallVector<mlir::Value> stateDynSizes;
  if (presentStateType.isDynamicDim(0))
    stateDynSizes.push_back(
        mlir::tensor::DimOp::create(rewriter, loc, input, /*index=*/0));
  mlir::Value presentStateInit = mlir::tensor::EmptyOp::create(
      rewriter, loc, presentStateType.getShape(), elemType, stateDynSizes);

  llvm::SmallVector<mlir::Value> operands = {context, input, weight};
  if (bias)
    operands.push_back(bias);
  operands.push_back(outputInit);
  operands.push_back(presentStateInit);

  // Segments: [ctx, input, weight, bias(0|1), past_state(0), output,
  //            present_state]. past_state is absent, which the kernel reads as
  //            a zero carry -- the definition of pads=[k-1, 0].
  llvm::SmallVector<int32_t> segmentSizes = {1, 1, 1, bias ? 1 : 0, 0, 1, 1};

  auto state = mlir::OperationState(loc, "hip.causal_conv_with_state");
  state.addOperands(operands);
  state.addAttribute("activation", rewriter.getStringAttr("none"));
  state.addAttribute("ndim", rewriter.getI64IntegerAttr(1));
  state.addAttribute("operand_segment_sizes",
                     rewriter.getDenseI32ArrayAttr(segmentSizes));
  state.addTypes({resultType, presentStateType});

  auto hipOp = rewriter.create(state);
  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

/// com.microsoft.VarlenCausalConvWithState -> hip.varlen_causal_conv_with_state
struct VarlenCausalConvWithStateToHip : public mlir::RewritePattern {
  VarlenCausalConvWithStateToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult VarlenCausalConvWithStateToHip::matchAndRewrite(
    mlir::Operation *op, mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "VarlenCausalConvWithState")
    return rewriter.notifyMatchFailure(
        op, "not a VarlenCausalConvWithState operation");

  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft")
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for VarlenCausalConvWithState");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;
  mlir::Location loc = op->getLoc();

  auto capacityAttr =
      op->getAttrOfType<mlir::IntegerAttr>("state_update_capacity");
  const auto capacity = capacityAttr ? capacityAttr.getInt() : 0;
  if (capacity < 0 || op->getNumOperands() != (capacity ? 6u : 5u) ||
      op->getNumResults() != (capacity ? 3u : 2u))
    return rewriter.notifyMatchFailure(
        op, "invalid VarlenCausalConvWithState capture signature");

  auto optionalOrNull = [&](size_t idx) -> mlir::Value {
    mlir::Value val = op->getOperand(idx);
    if (mlir::isa<mlir::NoneType>(val.getType()))
      return nullptr;
    return val;
  };

  mlir::Value input = op->getOperand(0);
  mlir::Value weight = op->getOperand(1);
  mlir::Value cumulative = op->getOperand(2);
  mlir::Value bias = optionalOrNull(3);
  mlir::Value initialState = op->getOperand(4);

  auto activationAttr = op->getAttrOfType<mlir::StringAttr>("activation");
  if (!activationAttr)
    activationAttr = rewriter.getStringAttr("none");
  auto activation = activationAttr.getValue();
  if (activation != "none" && activation != "silu" && activation != "swish")
    return rewriter.notifyMatchFailure(op, "unsupported activation");

  auto dilationAttrOnnx = op->getAttrOfType<mlir::IntegerAttr>("dilation");
  int64_t dilation =
      dilationAttrOnnx ? dilationAttrOnnx.getValue().getSExtValue() : 1;
  if (dilation < 1)
    return rewriter.notifyMatchFailure(op, "dilation must be at least 1");

  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
  auto weightType = mlir::dyn_cast<mlir::RankedTensorType>(weight.getType());
  auto cuType = mlir::dyn_cast<mlir::RankedTensorType>(cumulative.getType());
  auto stateType =
      mlir::dyn_cast<mlir::RankedTensorType>(initialState.getType());
  if (!inputType || !weightType || !cuType || !stateType)
    return rewriter.notifyMatchFailure(op, "operands must be ranked");
  if (!cuType.getElementType().isInteger(32))
    return rewriter.notifyMatchFailure(
        op, "cumulative_sequence_length must be i32");

  auto outputType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  auto finalType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(1).getType());

  if (capacity) {
    const auto f16 = rewriter.getF16Type();
    const auto channels =
        inputType.getRank() == 2 ? inputType.getDimSize(1) : 0;
    auto matches = [](Value value, Type element, ArrayRef<int64_t> shape) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type || type.getElementType() != element ||
          type.getRank() != static_cast<int64_t>(shape.size()))
        return false;
      for (auto [index, dim] : llvm::enumerate(shape))
        if (dim >= 0 && dim != type.getDimSize(index))
          return false;
      return true;
    };
    auto counts = op->getOperand(5);
    auto updates = dyn_cast<RankedTensorType>(op->getResult(2).getType());
    if (channels <= 0 || !inputType.getElementType().isF16() ||
        !matches(weight, f16, {channels, 1, 4}) || !bias ||
        !matches(bias, f16, {channels}) ||
        !matches(initialState, f16, {-1, channels, 3}) ||
        !matches(cumulative, rewriter.getI32Type(), {-1}) ||
        !matches(counts, rewriter.getI32Type(), {-1}) ||
        outputType != inputType || finalType != stateType ||
        !matches(op->getResult(2), f16, {-1, capacity, channels}) ||
        activation != "silu" || dilation != 1)
      return rewriter.notifyMatchFailure(
          op, "unsupported packed causal convolution capture layout");
    auto outputInit = createEmptyTensor(rewriter, loc, outputType, input);
    auto finalInit = createEmptyTensor(rewriter, loc, finalType, initialState);
    OperationState state(loc, "hip.varlen_causal_conv_updates");
    state.addOperands(
        {context, input, weight, cumulative, bias, initialState, counts,
         outputInit, finalInit,
         createEmptyTensor(rewriter, loc, updates, initialState)});
    state.addTypes({outputType, finalType, updates});
    state.addAttribute("state_update_capacity",
                       rewriter.getI64IntegerAttr(capacity));
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }

  mlir::Value outputInit = createEmptyTensor(rewriter, loc, outputType, input);
  // Whether the caller binds final_state to initial_state's allocation is a
  // runtime decision, so the IR keeps them as distinct values.
  mlir::Value finalInit =
      createEmptyTensor(rewriter, loc, finalType, initialState);
  mlir::SmallVector<mlir::Value> operands = {context, input, weight,
                                             cumulative};
  if (bias)
    operands.push_back(bias);
  operands.push_back(initialState);
  operands.push_back(outputInit);
  operands.push_back(finalInit);

  auto state = mlir::OperationState(loc, "hip.varlen_causal_conv_with_state");
  state.addOperands(operands);
  state.addAttribute("activation", activationAttr);
  state.addAttribute("dilation", rewriter.getI64IntegerAttr(dilation));
  state.addTypes({outputType, finalType});

  auto hipOp = rewriter.create(state);
  rewriter.replaceOp(op, hipOp->getResults());
  return mlir::success();
}

} // namespace

void populateCausalConvWithStateConversionPatterns(RewritePatternSet &patterns,
                                                   MLIRContext *ctx) {
  patterns.add<CausalConvWithStateToHip>(ctx);
  patterns.add<DepthwiseCausalConvToHip>(ctx);
  patterns.add<VarlenCausalConvWithStateToHip>(ctx);
}

} // namespace hip
} // namespace mlir
