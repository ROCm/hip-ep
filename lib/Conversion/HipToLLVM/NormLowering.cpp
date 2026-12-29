/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// HIP -> LLVM lowering for the Norm operator family.
//
// Each Norm op gets its own lowering struct here. Helpers shared across all
// Norm variants (e.g. nullable memref pointer extraction) live at the top of
// the anonymous namespace so that future Norm ops (BatchNorm, GroupNorm,
// InstanceNorm, ...) can plug in without duplicating boilerplate.
//===----------------------------------------------------------------------===//

#include "HipToLLVMUtils.h"

namespace mlir {
namespace hip {
namespace {

// HIPDNN_EP_DATATYPE_* of a tensor the RMS norm kernels can run (fp16 or fp32),
// or -1.
static int64_t normKernelDatatype(Type elemType) {
  int64_t dt = getHipdnnDataType(elemType);
  return dt == HIPDNN_EP_DATATYPE_FLOAT || dt == HIPDNN_EP_DATATYPE_HALF ? dt
                                                                         : -1;
}

// Returns the aligned data pointer for an optional memref operand, or a null
// pointer of address space 0 when the operand is absent. Local equivalent of
// extractOptionalMemRefPtr that explicitly takes the rewriter, kept here so
// the Norm lowerings can share it without leaking into the public utils.
inline Value getNullableMemRefPtr(Value memref,
                                  ConversionPatternRewriter &rewriter,
                                  Location loc) {
  if (!memref)
    return LLVM::ZeroOp::create(
        rewriter, loc, LLVM::LLVMPointerType::get(rewriter.getContext(), 0));
  return extractContiguousMemRefPtr(memref, rewriter, loc);
}

// hip.rms_norm(%ctx) ins(%input, %scale) outs(%output)
//   -> wrap_rms_norm(state, input, scale, output,
//        input_num_elements, scale_num_elements, norm_num_elements,
//        element_size_bytes, axis, epsilon, stash_type)
// round_steps calls wrap_rms_norm_steps with the same arguments.
// Rank-generic. norm_num_elements is the ONNX reduction width -- the product
// of the input dims from `axis` on -- so a 3D [B,S,D] input with axis = -1
// normalizes B*S rows of width D. It has to be computed here, the only place
// that sees both the attribute and the input shape. Taking it from
// scale_num_elements instead is wrong for any norm whose scale spans more than
// the reduced axes, such as a grouped scale [G,D] against an [N,G,D] input:
// that reduces over G*D rather than D.
struct RmsNormOpLowering : public ConvertOpToLLVMPattern<RmsNormOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(RmsNormOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    // Extract pointers
    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value scalePtr =
        extractContiguousMemRefPtr(adaptor.getScale(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    // Compute num_elements with dynamic shape support
    auto inputType = cast<MemRefType>(op.getInput().getType());
    Value inputNumElements =
        computeNumElements(inputType, adaptor.getInput(), rewriter, loc);

    auto scaleType = cast<MemRefType>(op.getScale().getType());
    Value scaleNumElements =
        computeNumElements(scaleType, adaptor.getScale(), rewriter, loc);

    // Reduction width = product of the input dims from `axis` on.
    int64_t rank = inputType.getRank();
    int64_t normAxis = op.getAxis();
    if (normAxis < 0)
      normAxis += rank;
    if (normAxis < 0 || normAxis >= rank)
      return rewriter.notifyMatchFailure(op, "rms_norm.axis_out_of_range");
    Value normNumElements = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(1));
    for (int64_t dimIdx = normAxis; dimIdx < rank; ++dimIdx)
      normNumElements = LLVM::MulOp::create(
          rewriter, loc, normNumElements,
          getMemRefDimSize(inputType, static_cast<unsigned>(dimIdx),
                           adaptor.getInput(), rewriter, loc));

    // Each tensor carries its own dtype: casts folded into the norm leave a
    // different scale or output type, and equal dtypes keep the fast paths.
    Type elementType = inputType.getElementType();
    Type scaleElem = scaleType.getElementType();
    Type outElem = cast<MemRefType>(op.getOutput().getType()).getElementType();
    const int64_t inDt = normKernelDatatype(elementType);
    const int64_t scaleDt = normKernelDatatype(scaleElem);
    const int64_t outDt = normKernelDatatype(outElem);
    if (inDt < 0 || scaleDt < 0 || outDt < 0)
      return rewriter.notifyMatchFailure(
          op, "hip.rms_norm requires f16 or f32 tensors");
    auto i64Const = [&](int64_t v) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };

    // Extract attributes
    Value axisVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(op.getAxis()));
    Value epsilonVal =
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getEpsilonAttr());
    Value stashTypeVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(op.getStashType()));

    // Runtime function signature (13 params)
    SmallVector<Type> paramTypes = {
        ptrType,                   // state
        ptrType, ptrType, ptrType, // input, scale, output
        i64Type, i64Type,          // input_num_elements, scale_num_elements
        i64Type,                   // norm_num_elements
        i64Type, i64Type, i64Type, // input, scale, output dtype
        i64Type, f32Type, i64Type  // axis, epsilon, stash_type
    };

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, op.getRoundSteps() ? kWrapRmsNormSteps : kWrapRmsNorm,
        paramTypes, rewriter.getI32Type());
    if (failed(funcOp))
      return failure();

    SmallVector<Value> args = {
        statePtr,          inputPtr,         scalePtr,        outputPtr,
        inputNumElements,  scaleNumElements, normNumElements, i64Const(inDt),
        i64Const(scaleDt), i64Const(outDt),  axisVal,         epsilonVal,
        stashTypeVal};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.skip_rms_norm lowering with dynamic shape support
struct SkipRmsNormOpLowering : public ConvertOpToLLVMPattern<SkipRmsNormOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SkipRmsNormOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    Value nullPtr = LLVM::ZeroOp::create(rewriter, loc, ptrType);

    // Extract pointers
    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value skipPtr =
        extractContiguousMemRefPtr(adaptor.getSkip(), rewriter, loc);
    Value gammaPtr =
        extractContiguousMemRefPtr(adaptor.getGamma(), rewriter, loc);
    Value biasPtr = getNullableMemRefPtr(adaptor.getBias(), rewriter, loc);
    // DPS outputs: outputs[0]=output, outputs[1]=input_skip_bias_sum (optional)
    auto outputs = adaptor.getOutputs();
    Value outputPtr = extractContiguousMemRefPtr(outputs[0], rewriter, loc);
    Value skipOutputPtr =
        outputs.size() > 1
            ? extractContiguousMemRefPtr(outputs[1], rewriter, loc)
            : nullPtr;

    // Compute num_elements for input and gamma
    auto inputType = cast<MemRefType>(op.getInput().getType());
    Value inputNumElements =
        computeNumElements(inputType, adaptor.getInput(), rewriter, loc);

    auto gammaType = cast<MemRefType>(op.getGamma().getType());
    Value gammaNumElements =
        computeNumElements(gammaType, adaptor.getGamma(), rewriter, loc);

    // Compute element_size_bytes based on element type
    Type elementType = inputType.getElementType();
    unsigned elementSizeBytes = getElementSizeBytes(elementType);
    Value elementSizeBytesVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(elementSizeBytes));

    // Extract epsilon attribute
    Value epsilonVal =
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getEpsilonAttr());

    // Per-tensor element sizes: an fp32 residual can carry fp16 skip, gamma
    // and output (the Casts around the norm folded away), which takes the
    // _mixed runtime entry. Bias shares skip's type. Quantized outputs are
    // an fp16-only contract, so a mixed-dtype norm that also asks for them
    // is rejected rather than dropping the copy.
    auto elemBytes = [](Value v) -> unsigned {
      return getElementSizeBytes(
          cast<MemRefType>(v.getType()).getElementType());
    };
    const unsigned skipBytes = elemBytes(op.getSkip());
    const unsigned gammaBytes = elemBytes(op.getGamma());
    const unsigned outBytes = elemBytes(op.getOutputs()[0]);
    const unsigned sumBytes = op.getOutputs().size() > 1
                                  ? elemBytes(op.getOutputs()[1])
                                  : elementSizeBytes;
    const bool mixed =
        skipBytes != elementSizeBytes || gammaBytes != elementSizeBytes ||
        outBytes != elementSizeBytes || sumBytes != elementSizeBytes;
    if (mixed && !op.getQuantOutputs().empty())
      return op.emitOpError(
          "quant_outputs require uniform fp16 skip-rms-norm operands");
    // Only the _mixed entry carries round_sum.
    if (mixed || op.getRoundSum()) {
      auto i64Const = [&](unsigned v) -> Value {
        return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                        rewriter.getI64IntegerAttr(v));
      };
      Type i32Type = rewriter.getI32Type();
      SmallVector<Type> mixedTypes = {ptrType, ptrType, ptrType, ptrType,
                                      ptrType, ptrType, ptrType, i64Type,
                                      i64Type, i64Type, i64Type, i64Type,
                                      i64Type, i64Type, f32Type, i32Type};
      FailureOr<LLVM::LLVMFuncOp> mixedFn = LLVM::lookupOrCreateFn(
          rewriter, module, kWrapSkipSimplifiedLayerNormMixed, mixedTypes,
          rewriter.getI32Type());
      if (failed(mixedFn))
        return failure();
      SmallVector<Value> mixedArgs = {
          statePtr,
          inputPtr,
          skipPtr,
          gammaPtr,
          biasPtr,
          outputPtr,
          skipOutputPtr,
          inputNumElements,
          gammaNumElements,
          elementSizeBytesVal,
          i64Const(skipBytes),
          i64Const(gammaBytes),
          i64Const(outBytes),
          i64Const(sumBytes),
          epsilonVal,
          LLVM::ConstantOp::create(
              rewriter, loc, i32Type,
              rewriter.getI32IntegerAttr(op.getRoundSum() ? 1 : 0))};
      LLVM::CallOp::create(rewriter, loc, *mixedFn, mixedArgs);
      rewriter.eraseOp(op);
      return success();
    }

    auto quantOutputs = adaptor.getQuantOutputs();
    Value aQuantPtr =
        quantOutputs.empty()
            ? nullPtr
            : extractContiguousMemRefPtr(quantOutputs[0], rewriter, loc);
    Value aScalePtr =
        quantOutputs.empty()
            ? nullPtr
            : extractContiguousMemRefPtr(quantOutputs[1], rewriter, loc);
    Value quantBlockSizeVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type,
        rewriter.getI64IntegerAttr(
            quantOutputs.empty() ? 0 : op.getQuantBlockSize()));

    // Runtime function signature (14 params)
    SmallVector<Type> paramTypes = {
        ptrType, // state
        ptrType, // input
        ptrType, // skip
        ptrType, // gamma
        ptrType, // bias (may be nullptr)
        ptrType, // output
        ptrType, // input_skip_bias_sum (may be nullptr)
        i64Type, // input_num_elements
        i64Type, // gamma_num_elements
        i64Type, // element_size_bytes
        f32Type, // epsilon
        ptrType, // a_quant (may be nullptr)
        ptrType, // a_scale (may be nullptr)
        i64Type  // quant_block_size
    };

    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, kWrapSkipSimplifiedLayerNorm,
                               paramTypes, rewriter.getI32Type());
    if (failed(funcOp))
      return failure();

    SmallVector<Value> args = {statePtr,         inputPtr,
                               skipPtr,          gammaPtr,
                               biasPtr,          outputPtr,
                               skipOutputPtr,    inputNumElements,
                               gammaNumElements, elementSizeBytesVal,
                               epsilonVal,       aQuantPtr,
                               aScalePtr,        quantBlockSizeVal};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.layer_norm(%ctx) ins(%input, %scale, [%bias])
//                       outs(%output, [%mean, [%inv_std]])
//   -> wrap_layer_normalization(state,
//        input, scale, bias_or_null,
//        output, mean_or_null, inv_std_or_null,
//        input_num_elements, scale_num_elements, element_size_bytes,
//        axis, epsilon, stash_type)
//
// bias / mean / inv_std are optional — when absent, a null pointer (address
// space 0) is forwarded so the runtime can early-out for that step.
struct LayerNormOpLowering : public ConvertOpToLLVMPattern<LayerNormOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(LayerNormOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    // Required pointers
    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value scalePtr =
        extractContiguousMemRefPtr(adaptor.getScale(), rewriter, loc);
    Value biasPtr = getNullableMemRefPtr(adaptor.getBias(), rewriter, loc);

    // DPS outputs: [output] | [output, mean] | [output, mean, inv_std]
    auto outputs = adaptor.getOutputs();
    if (outputs.empty())
      return rewriter.notifyMatchFailure(
          op, "hip.layer_norm requires at least one output buffer");

    Value outputPtr = extractContiguousMemRefPtr(outputs[0], rewriter, loc);
    Value meanPtr = outputs.size() > 1
                        ? extractContiguousMemRefPtr(outputs[1], rewriter, loc)
                        : LLVM::ZeroOp::create(rewriter, loc, ptrType);
    Value invStdPtr =
        outputs.size() > 2
            ? extractContiguousMemRefPtr(outputs[2], rewriter, loc)
            : LLVM::ZeroOp::create(rewriter, loc, ptrType);

    // Compute num_elements for input and scale, with dynamic-shape support.
    auto inputType = cast<MemRefType>(op.getInput().getType());
    Value inputNumElements =
        computeNumElements(inputType, adaptor.getInput(), rewriter, loc);

    auto scaleType = cast<MemRefType>(op.getScale().getType());
    Value scaleNumElements =
        computeNumElements(scaleType, adaptor.getScale(), rewriter, loc);

    // element_size_bytes derived from input element type.
    Type elementType = inputType.getElementType();
    unsigned elementSizeBytes = getElementSizeBytes(elementType);
    Value elementSizeBytesVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(elementSizeBytes));

    // Attribute lowering.
    Value axisVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(op.getAxis()));
    Value epsilonVal =
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getEpsilonAttr());
    Value stashTypeVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(op.getStashType()));

    // Runtime function signature (13 params):
    //   state, input, scale, bias, output, mean, inv_std,
    //   input_num_elements, scale_num_elements, element_size_bytes,
    //   axis, epsilon, stash_type
    SmallVector<Type> paramTypes = {
        ptrType,                   // state
        ptrType, ptrType, ptrType, // input, scale, bias (may be null)
        ptrType, ptrType, ptrType, // output, mean (may be null), inv_std
                                   // (may be null)
        i64Type, i64Type, i64Type, // input_num, scale_num, element_size_bytes
        i64Type, f32Type, i64Type  // axis, epsilon, stash_type
    };

    SmallVector<Value> args = {statePtr,         inputPtr,
                               scalePtr,         biasPtr,
                               outputPtr,        meanPtr,
                               invStdPtr,        inputNumElements,
                               scaleNumElements, elementSizeBytesVal,
                               axisVal,          epsilonVal,
                               stashTypeVal};

    // With quantized I/O the rows are codes and the parameters stay fp32;
    // the entry also takes the type of the codes, which their size alone
    // does not give, and the parameters of the two ends.
    std::optional<QdqIo> qdqIo = getQdqIo(op.getOperation());
    if (qdqIo) {
      auto biasType = op.getBias()
                          ? dyn_cast<MemRefType>(op.getBias().getType())
                          : MemRefType();
      if (outputs.size() != 1 || !scaleType.getElementType().isF32() ||
          (biasType && !biasType.getElementType().isF32()))
        return rewriter.notifyMatchFailure(
            op, "hip.layer_norm with quantized I/O takes fp32 scale and bias "
                "and one output");
      paramTypes.push_back(i64Type);
      args.push_back(LLVM::ConstantOp::create(
          rewriter, loc, i64Type,
          rewriter.getI64IntegerAttr(getHipdnnDataType(elementType))));
      appendQdqIoArgs(*qdqIo, rewriter, loc, paramTypes, args);
    }

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module,
        qdqIo ? kWrapLayerNormalizationQdq : kWrapLayerNormalization,
        paramTypes, rewriter.getI32Type());
    if (failed(funcOp))
      return failure();

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.skip_layer_norm(%ctx) ins(%input, %skip, %gamma, [beta], [bias])
//                           outs(%output, [%sum])
//   -> wrap_skip_layer_norm(state, input, skip, gamma, beta_or_null,
//        bias_or_null, output, sum_or_null, input_num_elements,
//        skip_num_elements, gamma_num_elements, element_size_bytes, epsilon,
//        round_sum)
struct SkipLayerNormOpLowering
    : public ConvertOpToLLVMPattern<SkipLayerNormOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SkipLayerNormOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();
    Type i32Type = rewriter.getI32Type();

    auto outputs = adaptor.getOutputs();
    Value sumPtr = outputs.size() > 1
                       ? extractContiguousMemRefPtr(outputs[1], rewriter, loc)
                       : LLVM::ZeroOp::create(rewriter, loc, ptrType);

    auto inputType = cast<MemRefType>(op.getInput().getType());
    auto skipType = cast<MemRefType>(op.getSkip().getType());
    auto gammaType = cast<MemRefType>(op.getGamma().getType());
    unsigned elementSizeBytes = getElementSizeBytes(inputType.getElementType());

    SmallVector<Type> paramTypes = {
        ptrType, // state
        ptrType, // input
        ptrType, // skip
        ptrType, // gamma
        ptrType, // beta (may be null)
        ptrType, // bias (may be null)
        ptrType, // output
        ptrType, // input_skip_bias_sum (may be null)
        i64Type, // input_num_elements
        i64Type, // skip_num_elements
        i64Type, // gamma_num_elements
        i64Type, // element_size_bytes
        f32Type, // epsilon
        i32Type  // round_sum
    };
    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getSkip(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getGamma(), rewriter, loc),
        getNullableMemRefPtr(adaptor.getBeta(), rewriter, loc),
        getNullableMemRefPtr(adaptor.getBias(), rewriter, loc),
        extractContiguousMemRefPtr(outputs[0], rewriter, loc),
        sumPtr,
        computeNumElements(inputType, adaptor.getInput(), rewriter, loc),
        computeNumElements(skipType, adaptor.getSkip(), rewriter, loc),
        computeNumElements(gammaType, adaptor.getGamma(), rewriter, loc),
        LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                 rewriter.getI64IntegerAttr(elementSizeBytes)),
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getEpsilonAttr()),
        LLVM::ConstantOp::create(
            rewriter, loc, i32Type,
            rewriter.getI32IntegerAttr(op.getRoundSum() ? 1 : 0))};

    // With quantized I/O the two inputs and the output are codes: the entry
    // also takes their type and the parameters of the input, the output and
    // the skip.
    std::optional<QdqIo> qdqIo = getQdqIo(op.getOperation());
    std::optional<QdqSecondInput> skipIo = getQdqSecondInput(op.getOperation());
    if (qdqIo) {
      if (!skipIo || outputs.size() != 1)
        return rewriter.notifyMatchFailure(
            op, "hip.skip_layer_norm with quantized I/O takes the skip "
                "parameters and one output");
      paramTypes.push_back(i64Type);
      args.push_back(
          LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                   rewriter.getI64IntegerAttr(getHipdnnDataType(
                                       inputType.getElementType()))));
      appendQdqIoArgs(*qdqIo, rewriter, loc, paramTypes, args);
      paramTypes.append({f32Type, i64Type});
      args.push_back(LLVM::ConstantOp::create(
          rewriter, loc, f32Type, rewriter.getF32FloatAttr(skipIo->scale)));
      args.push_back(LLVM::ConstantOp::create(
          rewriter, loc, i64Type,
          rewriter.getI64IntegerAttr(skipIo->zeroPoint)));
    }

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, qdqIo ? kWrapSkipLayerNormQdq : kWrapSkipLayerNorm,
        paramTypes, i32Type);
    if (failed(funcOp))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.instance_norm(%ctx) ins(%input, %scale, %bias) outs(%output)
//   -> wrap_instance_normalization(state, input, scale, bias, output,
//        n, c, spatial, data_type, epsilon)
struct InstanceNormOpLowering : public ConvertOpToLLVMPattern<InstanceNormOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(InstanceNormOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value scalePtr =
        extractContiguousMemRefPtr(adaptor.getScale(), rewriter, loc);
    Value biasPtr =
        extractContiguousMemRefPtr(adaptor.getBias(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    auto inputType = cast<MemRefType>(op.getInput().getType());
    if (inputType.getRank() < 3)
      return rewriter.notifyMatchFailure(
          op, "hip.instance_norm requires input rank >= 3");

    Value n = getMemRefDimSize(inputType, 0, adaptor.getInput(), rewriter, loc);
    Value c = getMemRefDimSize(inputType, 1, adaptor.getInput(), rewriter, loc);
    Value spatial = LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                             rewriter.getI64IntegerAttr(1));
    for (int64_t dimIdx = 2, rank = inputType.getRank(); dimIdx < rank;
         ++dimIdx) {
      spatial = LLVM::MulOp::create(
          rewriter, loc,
          getMemRefDimSize(inputType, static_cast<unsigned>(dimIdx),
                           adaptor.getInput(), rewriter, loc),
          spatial);
    }

    int64_t dataType = getHipdnnDataType(inputType.getElementType());
    if (dataType < 0)
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    Value dataTypeVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(dataType));
    Value epsilonVal =
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getEpsilonAttr());

    SmallVector<Type> paramTypes = {
        ptrType,                   // state
        ptrType, ptrType, ptrType, // input, scale, bias
        ptrType,                   // output
        i64Type, i64Type, i64Type, // n, c, spatial
        i64Type, f32Type           // data_type, epsilon
    };

    SmallVector<Value> args = {statePtr,    inputPtr,  scalePtr, biasPtr,
                               outputPtr,   n,         c,        spatial,
                               dataTypeVal, epsilonVal};
    // With quantized I/O data_type is the type of the codes and the entry
    // takes the parameters of the two ends.
    std::optional<QdqIo> qdqIo = getQdqIo(op.getOperation());
    if (qdqIo)
      appendQdqIoArgs(*qdqIo, rewriter, loc, paramTypes, args);

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module,
        qdqIo ? kWrapInstanceNormalizationQdq : kWrapInstanceNormalization,
        paramTypes, rewriter.getI32Type());
    if (failed(funcOp))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.batch_norm(%ctx) ins(%input, %scale, %bias, %mean, %variance)
//   outs(%output)
//   -> wrap_batch_normalization(state, input, scale, bias, mean, variance,
//        output, n, c, spatial, data_type, epsilon)
struct BatchNormOpLowering : public ConvertOpToLLVMPattern<BatchNormOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(BatchNormOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value scalePtr =
        extractContiguousMemRefPtr(adaptor.getScale(), rewriter, loc);
    Value biasPtr =
        extractContiguousMemRefPtr(adaptor.getBias(), rewriter, loc);
    Value meanPtr =
        extractContiguousMemRefPtr(adaptor.getMean(), rewriter, loc);
    Value variancePtr =
        extractContiguousMemRefPtr(adaptor.getVariance(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    auto inputType = cast<MemRefType>(op.getInput().getType());
    if (inputType.getRank() < 2)
      return rewriter.notifyMatchFailure(
          op, "hip.batch_norm requires input rank >= 2");

    Value n = getMemRefDimSize(inputType, 0, adaptor.getInput(), rewriter, loc);
    Value c = getMemRefDimSize(inputType, 1, adaptor.getInput(), rewriter, loc);
    Value spatial = LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                             rewriter.getI64IntegerAttr(1));
    for (int64_t dimIdx = 2, rank = inputType.getRank(); dimIdx < rank;
         ++dimIdx) {
      spatial = LLVM::MulOp::create(
          rewriter, loc,
          getMemRefDimSize(inputType, static_cast<unsigned>(dimIdx),
                           adaptor.getInput(), rewriter, loc),
          spatial);
    }

    int64_t dataType = getHipdnnDataType(inputType.getElementType());
    if (dataType < 0)
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    Value dataTypeVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(dataType));
    Value epsilonVal =
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getEpsilonAttr());

    SmallVector<Type> paramTypes = {
        ptrType, // state
        ptrType, ptrType, ptrType,
        ptrType, ptrType,          // input, scale, bias, mean, var
        ptrType,                   // output
        i64Type, i64Type, i64Type, // n, c, spatial
        i64Type, f32Type           // data_type, epsilon
    };

    SmallVector<Value> args = {statePtr, inputPtr,    scalePtr,    biasPtr,
                               meanPtr,  variancePtr, outputPtr,   n,
                               c,        spatial,     dataTypeVal, epsilonVal};
    // With quantized I/O data_type is the type of the codes and the entry
    // takes the parameters of the two ends.
    std::optional<QdqIo> qdqIo = getQdqIo(op.getOperation());
    if (qdqIo)
      appendQdqIoArgs(*qdqIo, rewriter, loc, paramTypes, args);

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module,
        qdqIo ? kWrapBatchNormalizationQdq : kWrapBatchNormalization,
        paramTypes, rewriter.getI32Type());
    if (failed(funcOp))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.group_norm -> wrap_group_norm(state, input, scale, bias, residual,
//   output, n, c, spatial, groups, channels_last, activation, data_type,
//   alpha, epsilon). residual is null when the op has none.
struct GroupNormOpLowering : public ConvertOpToLLVMPattern<GroupNormOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GroupNormOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value scalePtr =
        extractContiguousMemRefPtr(adaptor.getScale(), rewriter, loc);
    Value biasPtr =
        extractContiguousMemRefPtr(adaptor.getBias(), rewriter, loc);
    Value residualPtr =
        adaptor.getResidual()
            ? extractContiguousMemRefPtr(adaptor.getResidual(), rewriter, loc)
            : LLVM::ZeroOp::create(rewriter, loc, ptrType).getResult();
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    auto inputType = cast<MemRefType>(op.getInput().getType());
    if (inputType.getRank() < 3)
      return rewriter.notifyMatchFailure(
          op, "hip.group_norm requires input rank >= 3");

    int64_t channelAxis = op.getChannelsLast() ? inputType.getRank() - 1 : 1;
    Value n = getMemRefDimSize(inputType, 0, adaptor.getInput(), rewriter, loc);
    Value c = getMemRefDimSize(inputType, static_cast<unsigned>(channelAxis),
                               adaptor.getInput(), rewriter, loc);
    Value spatial = LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                             rewriter.getI64IntegerAttr(1));
    for (int64_t dimIdx = 1, rank = inputType.getRank(); dimIdx < rank;
         ++dimIdx) {
      if (dimIdx == channelAxis)
        continue;
      spatial = LLVM::MulOp::create(
          rewriter, loc,
          getMemRefDimSize(inputType, static_cast<unsigned>(dimIdx),
                           adaptor.getInput(), rewriter, loc),
          spatial);
    }

    int64_t dataType = getHipdnnDataType(inputType.getElementType());
    if (dataType < 0)
      return rewriter.notifyMatchFailure(op, "unsupported element type");

    auto i64Const = [&](int64_t v) {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };
    Value dataTypeVal = i64Const(dataType);
    Value groupsVal = i64Const(op.getGroups());
    Value channelsLastVal = i64Const(op.getChannelsLast());
    Value activationVal = i64Const(op.getActivation());
    Value alphaVal =
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getAlphaAttr());
    Value epsilonVal =
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getEpsilonAttr());

    SmallVector<Type> paramTypes = {
        ptrType,                   // state
        ptrType, ptrType, ptrType, // input, scale, bias
        ptrType, ptrType,          // residual, output
        i64Type, i64Type, i64Type, // n, c, spatial
        i64Type, i64Type, i64Type, // groups, channels_last, activation
        i64Type, f32Type, f32Type  // data_type, alpha, epsilon
    };

    SmallVector<Value> args = {statePtr,
                               inputPtr,
                               scalePtr,
                               biasPtr,
                               residualPtr,
                               outputPtr,
                               n,
                               c,
                               spatial,
                               groupsVal,
                               channelsLastVal,
                               activationVal,
                               dataTypeVal,
                               alphaVal,
                               epsilonVal};
    // With quantized I/O data_type is the type of the codes and the entry
    // takes the parameters of the two ends. That entry has no residual and
    // no alpha: the op verifies that it has neither a residual nor a
    // LeakyReLU.
    std::optional<QdqIo> qdqIo = getQdqIo(op.getOperation());
    if (qdqIo) {
      paramTypes = {
          ptrType,                   // state
          ptrType, ptrType, ptrType, // input, scale, bias
          ptrType,                   // output
          i64Type, i64Type, i64Type, // n, c, spatial
          i64Type, i64Type, i64Type, // groups, channels_last, activation
          i64Type, f32Type           // data_type, epsilon
      };
      args = {statePtr,
              inputPtr,
              scalePtr,
              biasPtr,
              outputPtr,
              n,
              c,
              spatial,
              groupsVal,
              channelsLastVal,
              activationVal,
              dataTypeVal,
              epsilonVal};
      appendQdqIoArgs(*qdqIo, rewriter, loc, paramTypes, args);
    }

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, qdqIo ? kWrapGroupNormQdq : kWrapGroupNorm,
        paramTypes, rewriter.getI32Type());
    if (failed(funcOp))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.gated_rms_norm -> wrap_gated_rms_norm(state, input, scale, gate, output,
//   input_num_elements, norm_size, element_size_bytes, activation, epsilon)
// activation: 0 = sigmoid, 1 = silu.
struct GatedRmsNormOpLowering : public ConvertOpToLLVMPattern<GatedRmsNormOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GatedRmsNormOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value scalePtr =
        extractContiguousMemRefPtr(adaptor.getScale(), rewriter, loc);
    Value gatePtr =
        extractContiguousMemRefPtr(adaptor.getGate(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    auto inputType = cast<MemRefType>(op.getInput().getType());
    auto scaleType = cast<MemRefType>(op.getScale().getType());
    Value inputNumElements =
        computeNumElements(inputType, adaptor.getInput(), rewriter, loc);
    Value normSize =
        computeNumElements(scaleType, adaptor.getScale(), rewriter, loc);

    auto i64Const = [&](int64_t v) {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };
    Value activation = i64Const(op.getActivation() == "silu" ? 1 : 0);
    Value epsilon =
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getEpsilonAttr());

    auto elemOf = [](Value v) {
      return cast<MemRefType>(v.getType()).getElementType();
    };
    Type inElem = inputType.getElementType();
    Type scaleElem = scaleType.getElementType();
    Type gateElem = elemOf(op.getGate());
    Type outElem = elemOf(op.getOutput());
    const int64_t inDt = normKernelDatatype(inElem);
    const int64_t scaleDt = normKernelDatatype(scaleElem);
    const int64_t gateDt = normKernelDatatype(gateElem);
    const int64_t outDt = normKernelDatatype(outElem);
    if (inDt < 0 || scaleDt < 0 || gateDt < 0 || outDt < 0)
      return rewriter.notifyMatchFailure(
          op, "hip.gated_rms_norm requires f16 or f32 tensors");

    SmallVector<Type> paramTypes = {
        ptrType,                   // state
        ptrType, ptrType, ptrType, // input, scale, gate
        ptrType,                   // output
        i64Type, i64Type,          // input_num_elements, norm_size
        i64Type, i64Type, i64Type, // input, scale, gate dtype
        i64Type,                   // output dtype
        i64Type, f32Type           // activation, epsilon
    };
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapGatedRmsNorm, paramTypes, rewriter.getI32Type());
    if (failed(funcOp)) {
      return failure();
    }

    SmallVector<Value> args = {
        statePtr,         inputPtr,        scalePtr,
        gatePtr,          outputPtr,       inputNumElements,
        normSize,         i64Const(inDt),  i64Const(scaleDt),
        i64Const(gateDt), i64Const(outDt), activation,
        epsilon};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.engram_gate -> wrap_engram_gate(state, key, query, value, key_scale,
//   query_scale, conv_scale_or_null, output, normed_or_null,
//   key_num_elements, hc, hidden, element_size_bytes, epsilon)
struct EngramGateOpLowering : public ConvertOpToLLVMPattern<EngramGateOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(EngramGateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    auto ptr = [&](Value memref) {
      return extractContiguousMemRefPtr(memref, rewriter, loc);
    };
    auto outputs = adaptor.getOutputs();
    Value normedPtr = outputs.size() > 1
                          ? ptr(outputs[1])
                          : LLVM::ZeroOp::create(rewriter, loc, ptrType);
    Value convScalePtr =
        getNullableMemRefPtr(adaptor.getConvNormScale(), rewriter, loc);

    auto keyType = cast<MemRefType>(op.getKey().getType());
    Value keyNumElements =
        computeNumElements(keyType, adaptor.getKey(), rewriter, loc);
    Value hc = getMemRefDimSize(keyType, 2, adaptor.getKey(), rewriter, loc);
    Value hidden =
        getMemRefDimSize(keyType, 3, adaptor.getKey(), rewriter, loc);
    Value elementSize =
        LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                 rewriter.getI64IntegerAttr(getElementSizeBytes(
                                     keyType.getElementType())));
    Value epsilon =
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getEpsilonAttr());

    SmallVector<Type> paramTypes = {
        ptrType,                   // state
        ptrType, ptrType, ptrType, // key, query, value
        ptrType, ptrType, ptrType, // key_scale, query_scale, conv_scale
        ptrType, ptrType,          // output, normed
        i64Type, i64Type, i64Type, // key_num_elements, hc, hidden
        i64Type, f32Type           // element_size_bytes, epsilon
    };
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapEngramGate, paramTypes, rewriter.getI32Type());
    if (failed(funcOp)) {
      return failure();
    }

    SmallVector<Value> args = {adaptor.getCtx(),
                               ptr(adaptor.getKey()),
                               ptr(adaptor.getQuery()),
                               ptr(adaptor.getValue()),
                               ptr(adaptor.getKeyNormScale()),
                               ptr(adaptor.getQueryNormScale()),
                               convScalePtr,
                               ptr(outputs[0]),
                               normedPtr,
                               keyNumElements,
                               hc,
                               hidden,
                               elementSize,
                               epsilon};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.hyper_connection_pre_mix -> wrap_hyper_connection_pre_mix
struct HyperConnectionPreMixOpLowering
    : public ConvertOpToLLVMPattern<HyperConnectionPreMixOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(HyperConnectionPreMixOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();
    auto streamsType = cast<MemRefType>(op.getStreams().getType());
    auto i64Const = [&](int64_t v) {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };

    Value elementSize =
        i64Const(getElementSizeBytes(streamsType.getElementType()));
    Value featureGate = i64Const(op.getGateLayout() == "feature" ? 1 : 0);
    Value gateSigmoid = i64Const(op.getGateSigmoid());
    Value scale = LLVM::ConstantOp::create(rewriter, loc, f32Type,
                                           op.getReductionScaleAttr());

    ValueRange quant = adaptor.getQuantOutputs();
    // One quantized output: its Q8_1 blocks (llama.cpp's ggml path).
    if (quant.size() == 1) {
      SmallVector<Type> q8ParamTypes = {ptrType, ptrType, ptrType, ptrType,
                                        ptrType, i64Type, i64Type, i64Type,
                                        i64Type, i64Type, f32Type};
      FailureOr<LLVM::LLVMFuncOp> q8Func = LLVM::lookupOrCreateFn(
          rewriter, module, kWrapHyperConnectionPreMixQ8_1, q8ParamTypes,
          rewriter.getI32Type());
      if (failed(q8Func))
        return failure();
      SmallVector<Value> q8Args = {
          adaptor.getCtx(),
          extractContiguousMemRefPtr(adaptor.getStreams(), rewriter, loc),
          extractContiguousMemRefPtr(adaptor.getPreMix(), rewriter, loc),
          extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
          extractContiguousMemRefPtr(quant[0], rewriter, loc),
          computeNumElements(streamsType, adaptor.getStreams(), rewriter, loc),
          i64Const(op.getBranches()),
          i64Const(op.getHidden()),
          featureGate,
          gateSigmoid,
          scale};
      LLVM::CallOp::create(rewriter, loc, *q8Func, q8Args);
      rewriter.eraseOp(op);
      return success();
    }

    SmallVector<Type> paramTypes = {ptrType, ptrType, ptrType, ptrType, i64Type,
                                    i64Type, i64Type, i64Type, i64Type, i64Type,
                                    f32Type, ptrType, ptrType};
    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, kWrapHyperConnectionPreMix,
                               paramTypes, rewriter.getI32Type());
    if (failed(funcOp))
      return failure();
    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getStreams(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getPreMix(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        computeNumElements(streamsType, adaptor.getStreams(), rewriter, loc),
        i64Const(op.getBranches()),
        i64Const(op.getHidden()),
        featureGate,
        gateSigmoid,
        elementSize,
        scale,
        getNullableMemRefPtr(quant.empty() ? Value() : quant[0], rewriter, loc),
        getNullableMemRefPtr(quant.empty() ? Value() : quant[1], rewriter,
                             loc)};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.hyper_connection_up_pre_mix -> wrap_hyper_connection_up_pre_mix
struct HyperConnectionUpPreMixOpLowering
    : public ConvertOpToLLVMPattern<HyperConnectionUpPreMixOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(HyperConnectionUpPreMixOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();
    Type f64Type = rewriter.getF64Type();
    auto i64Const = [&](int64_t v) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };
    auto f64Const = [&](FloatAttr attr) -> Value {
      return LLVM::ConstantOp::create(
          rewriter, loc, f64Type,
          rewriter.getF64FloatAttr(attr.getValue().convertToDouble()));
    };

    // x is [..., M, K], as hip.matmul_nbits's A.
    auto xType = cast<MemRefType>(op.getX().getType());
    int64_t xRank = xType.getRank();
    Value m = xRank >= 2 ? getMemRefDimSize(xType, xRank - 2, adaptor.getX(),
                                            rewriter, loc)
                         : i64Const(1);
    Value batch = i64Const(1);
    for (int64_t i = 0; i < xRank - 2; ++i)
      batch = LLVM::MulOp::create(
          rewriter, loc, batch,
          getMemRefDimSize(xType, i, adaptor.getX(), rewriter, loc));
    auto streamsType = cast<MemRefType>(op.getStreams().getType());

    SmallVector<Type> paramTypes = {
        ptrType, i32Type, ptrType, ptrType, ptrType, ptrType, ptrType, ptrType,
        ptrType, ptrType, ptrType, ptrType, ptrType, i64Type, i64Type, i64Type,
        i64Type, i64Type, i64Type, i64Type, i64Type, i64Type, f64Type, f64Type,
        i64Type, i64Type, i64Type, i64Type, f32Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapHyperConnectionUpPreMix, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();
    ValueRange quant = adaptor.getQuantOutputs();
    SmallVector<Value> args = {
        adaptor.getCtx(),
        getOpStateSlotValue(op, rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getX(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getB(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getScales(), rewriter, loc),
        extractOptionalMemRefPtr(adaptor.getZeroPoints(), rewriter, loc),
        extractOptionalMemRefPtr(adaptor.getBias(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getStreams(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getSiluOut(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getGate(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        getNullableMemRefPtr(quant.empty() ? Value() : quant[0], rewriter, loc),
        getNullableMemRefPtr(quant.empty() ? Value() : quant[1], rewriter, loc),
        m,
        batch,
        i64Const(op.getK()),
        i64Const(op.getN()),
        i64Const(op.getBits()),
        i64Const(op.getBlockSize()),
        i64Const(op.getZpElemSize()),
        i64Const(op.getScaleElemSize()),
        i64Const(getHipdnnDataType(xType.getElementType())),
        f64Const(op.getSiluAlphaAttr()),
        f64Const(op.getSiluScaleAttr()),
        computeNumElements(streamsType, adaptor.getStreams(), rewriter, loc),
        i64Const(op.getBranches()),
        i64Const(op.getHidden()),
        i64Const(op.getGateSigmoid()),
        LLVM::ConstantOp::create(rewriter, loc, f32Type,
                                 op.getReductionScaleAttr())};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.hyper_connection_post_mix -> wrap_hyper_connection_post_mix
struct HyperConnectionPostMixOpLowering
    : public ConvertOpToLLVMPattern<HyperConnectionPostMixOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(HyperConnectionPostMixOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    auto streamsType = cast<MemRefType>(op.getStreams().getType());
    auto i64Const = [&](int64_t v) {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };

    SmallVector<Type> paramTypes = {ptrType, ptrType, ptrType, ptrType,
                                    ptrType, ptrType, i64Type, i64Type,
                                    i64Type, i64Type, i64Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, kWrapHyperConnectionPostMix,
                               paramTypes, rewriter.getI32Type());
    if (failed(funcOp))
      return failure();
    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getStreams(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getBlockOutput(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getPostMix(), rewriter, loc),
        getNullableMemRefPtr(adaptor.getStreamMix(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        computeNumElements(streamsType, adaptor.getStreams(), rewriter, loc),
        i64Const(op.getBranches()),
        i64Const(op.getHidden()),
        i64Const(op.getGateLayout() == "feature" ? 1 : 0),
        i64Const(getElementSizeBytes(streamsType.getElementType()))};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

struct HyperConnectionPostMixNormOpLowering
    : public ConvertOpToLLVMPattern<HyperConnectionPostMixNormOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(HyperConnectionPostMixNormOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();
    auto streamsType = cast<MemRefType>(op.getStreams().getType());
    auto outputs = adaptor.getOutputs();
    if (outputs.size() != 2)
      return failure();
    auto i64Const = [&](int64_t v) {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };
    ValueRange quant = adaptor.getQuantOutputs();
    Value epsilon =
        LLVM::ConstantOp::create(rewriter, loc, f32Type, op.getEpsilonAttr());
    // One quantized output: its Q8_1 blocks (llama.cpp's ggml path).
    if (quant.size() == 1) {
      SmallVector<Type> q8ParamTypes = {ptrType, ptrType, ptrType, ptrType,
                                        ptrType, ptrType, ptrType, ptrType,
                                        ptrType, i64Type, i64Type, i64Type,
                                        i64Type, i64Type, f32Type};
      FailureOr<LLVM::LLVMFuncOp> q8Func = LLVM::lookupOrCreateFn(
          rewriter, module, kWrapHyperConnectionPostMixNormQ8_1, q8ParamTypes,
          rewriter.getI32Type());
      if (failed(q8Func))
        return failure();
      SmallVector<Value> q8Args = {
          adaptor.getCtx(),
          extractContiguousMemRefPtr(adaptor.getStreams(), rewriter, loc),
          extractContiguousMemRefPtr(adaptor.getBlockOutput(), rewriter, loc),
          extractContiguousMemRefPtr(adaptor.getGate(), rewriter, loc),
          getNullableMemRefPtr(adaptor.getStreamMix(), rewriter, loc),
          extractContiguousMemRefPtr(adaptor.getNormScale(), rewriter, loc),
          extractContiguousMemRefPtr(outputs[0], rewriter, loc),
          extractContiguousMemRefPtr(outputs[1], rewriter, loc),
          extractContiguousMemRefPtr(quant[0], rewriter, loc),
          computeNumElements(streamsType, adaptor.getStreams(), rewriter, loc),
          i64Const(op.getBranches()),
          i64Const(op.getHidden()),
          i64Const(op.getGateLayout() == "feature" ? 1 : 0),
          i64Const(op.getGateActivation()),
          epsilon};
      LLVM::CallOp::create(rewriter, loc, *q8Func, q8Args);
      rewriter.eraseOp(op);
      return success();
    }
    SmallVector<Type> paramTypes = {ptrType, ptrType, ptrType, ptrType, ptrType,
                                    ptrType, ptrType, ptrType, i64Type, i64Type,
                                    i64Type, i64Type, i64Type, i64Type, f32Type,
                                    ptrType, ptrType};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapHyperConnectionPostMixNorm, paramTypes,
        rewriter.getI32Type());
    if (failed(funcOp))
      return failure();
    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getStreams(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getBlockOutput(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getGate(), rewriter, loc),
        getNullableMemRefPtr(adaptor.getStreamMix(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getNormScale(), rewriter, loc),
        extractContiguousMemRefPtr(outputs[0], rewriter, loc),
        extractContiguousMemRefPtr(outputs[1], rewriter, loc),
        computeNumElements(streamsType, adaptor.getStreams(), rewriter, loc),
        i64Const(op.getBranches()),
        i64Const(op.getHidden()),
        i64Const(op.getGateLayout() == "feature" ? 1 : 0),
        i64Const(op.getGateActivation()),
        i64Const(getElementSizeBytes(streamsType.getElementType())),
        epsilon,
        getNullableMemRefPtr(quant.empty() ? Value() : quant[0], rewriter, loc),
        getNullableMemRefPtr(quant.empty() ? Value() : quant[1], rewriter,
                             loc)};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateNormLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns) {
  patterns
      .add<RmsNormOpLowering, SkipRmsNormOpLowering, LayerNormOpLowering,
           SkipLayerNormOpLowering, InstanceNormOpLowering, BatchNormOpLowering,
           GroupNormOpLowering, GatedRmsNormOpLowering, EngramGateOpLowering,
           HyperConnectionPreMixOpLowering, HyperConnectionUpPreMixOpLowering,
           HyperConnectionPostMixOpLowering,
           HyperConnectionPostMixNormOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
