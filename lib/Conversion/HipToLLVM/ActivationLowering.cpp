/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include <limits>

namespace mlir {
namespace hip {
namespace {

//===----------------------------------------------------------------------===//
// Individual Activation Lowering Patterns
//===----------------------------------------------------------------------===//

// hip.softplus(ctx, x, y)
//   -> wrap_softplus(state, input, output, num_elements, data_type)
// Uses custom HIP kernel (hip_softplus).
// Supports static and dynamic shapes (computes num_elements at runtime).
struct SoftplusOpLowering : public ConvertOpToLLVMPattern<SoftplusOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SoftplusOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    Value statePtr = adaptor.getCtx();
    Value inputPtr = extractContiguousMemRefPtr(adaptor.getX(), rewriter, loc);
    Value outputPtr = extractContiguousMemRefPtr(adaptor.getY(), rewriter, loc);

    auto outputType = cast<MemRefType>(op.getY().getType());

    Value numElements = createI64Const(1);
    MemRefDescriptor outputDesc(adaptor.getY());

    for (auto dimIdx : llvm::seq<int64_t>(outputType.getRank())) {
      Value dimSize;
      if (outputType.isDynamicDim(dimIdx)) {
        dimSize = outputDesc.size(rewriter, loc, dimIdx);
      } else {
        dimSize = createI64Const(outputType.getDimSize(dimIdx));
      }
      numElements = LLVM::MulOp::create(rewriter, loc, numElements, dimSize);
    }

    Type elemType = outputType.getElementType();
    int64_t dataType = getHipdnnDataType(elemType);
    Value dataTypeVal = createI64Const(dataType);

    // int wrap_softplus(RuntimeState* state, void* input, void* output,
    //                   int64_t num_elements, int64_t data_type)
    SmallVector<Type, 5> paramTypes = {ptrType, ptrType, ptrType, i64Type,
                                       i64Type};

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapSoftplus, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 5> args = {statePtr, inputPtr, outputPtr, numElements,
                                  dataTypeVal};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.gelu(ctx, input, output)
//   -> wrap_gelu(state, input, output, num_elements, data_type, approximate)
// Uses custom HIP kernel (hip_elementwise_gelu) instead of MIOpen.
// Supports static and dynamic shapes (computes num_elements at runtime).
// Supports data types: f32, f16, bf16, f64 (per ONNX Gelu spec).
// Supports approximate modes: "none" (erf) and "tanh".
struct GeluOpLowering : public ConvertOpToLLVMPattern<GeluOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GeluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    // Helper to create i64 constants
    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    // Extract pointers
    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    auto outputType = cast<MemRefType>(op.getOutput().getType());

    // Compute num_elements (supports dynamic shapes)
    Value numElements = createI64Const(1);
    MemRefDescriptor outputDesc(adaptor.getOutput());

    for (auto dimIdx : llvm::seq<int64_t>(outputType.getRank())) {
      Value dimSize;
      if (outputType.isDynamicDim(dimIdx)) {
        dimSize = outputDesc.size(rewriter, loc, dimIdx);
      } else {
        dimSize = createI64Const(outputType.getDimSize(dimIdx));
      }
      numElements = LLVM::MulOp::create(rewriter, loc, numElements, dimSize);
    }

    // Get data type enum (f32=0, f16=1, bf16=2, i32=3, i64=4, i8=5, f64=6)
    Type elemType = outputType.getElementType();
    int64_t dataType = getHipdnnDataType(elemType);

    // Validate: only f32, f16, bf16, f64 are supported (per ONNX Gelu spec)
    if (dataType < 0 || (dataType > 2 && dataType != 6)) {
      std::string errorMsg;
      llvm::raw_string_ostream os(errorMsg);
      os << "unsupported element type '" << elemType
         << "' for GELU. Only f32, f16, bf16, and f64 are supported";
      return rewriter.notifyMatchFailure(op, os.str());
    }

    Value dataTypeVal = createI64Const(dataType);

    // Get approximate mode: "none" -> 0, "tanh" -> 1
    std::string approximateStr = op.getApproximate().str();
    int64_t approximateMode = (approximateStr == "tanh") ? 1 : 0;
    Value approximateModeVal = createI64Const(approximateMode);

    // int wrap_gelu(RuntimeState* state, void* input, void* output,
    //               int64_t num_elements, int64_t data_type, int64_t
    //               approximate)
    SmallVector<Type, 6> paramTypes = {ptrType, ptrType, ptrType,
                                       i64Type, i64Type, i64Type};

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapGelu, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 6> args = {statePtr,    inputPtr,    outputPtr,
                                  numElements, dataTypeVal, approximateModeVal};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.leaky_relu(ctx, input, output)
//   -> wrap_leaky_relu(state, input, output, num_elements, data_type, alpha)
// Uses custom HIP kernel (hip_leaky_relu).
// Supports static and dynamic shapes (computes num_elements at runtime).
// Supports data types: f32, f16, f64.
struct LeakyReluOpLowering : public ConvertOpToLLVMPattern<LeakyReluOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(LeakyReluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f64Type = rewriter.getF64Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    auto outputType = cast<MemRefType>(op.getOutput().getType());

    // Compute num_elements (supports dynamic shapes)
    Value numElements = createI64Const(1);
    MemRefDescriptor outputDesc(adaptor.getOutput());

    for (auto dimIdx : llvm::seq<int64_t>(outputType.getRank())) {
      Value dimSize;
      if (outputType.isDynamicDim(dimIdx)) {
        dimSize = outputDesc.size(rewriter, loc, dimIdx);
      } else {
        dimSize = createI64Const(outputType.getDimSize(dimIdx));
      }
      numElements = LLVM::MulOp::create(rewriter, loc, numElements, dimSize);
    }

    Type elemType = outputType.getElementType();
    int64_t dataType = getHipdnnDataType(elemType);

    if (dataType != 0 && dataType != 1 && dataType != 6) {
      std::string errorMsg;
      llvm::raw_string_ostream os(errorMsg);
      os << "unsupported element type '" << elemType
         << "' for LeakyRelu. Only f32, f16, and f64 are supported";
      return rewriter.notifyMatchFailure(op, os.str());
    }

    Value dataTypeVal = createI64Const(dataType);

    double alphaVal = op.getAlpha().convertToDouble();
    Value alphaConst = LLVM::ConstantOp::create(
        rewriter, loc, f64Type, rewriter.getF64FloatAttr(alphaVal));

    // int wrap_leaky_relu(RuntimeState* state, void* input, void* output,
    //                     int64_t num_elements, int64_t data_type, double
    //                     alpha)
    SmallVector<Type, 6> paramTypes = {ptrType, ptrType, ptrType,
                                       i64Type, i64Type, f64Type};

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapLeakyRelu, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 6> args = {statePtr,    inputPtr,    outputPtr,
                                  numElements, dataTypeVal, alphaConst};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.lrn(ctx, input, output) {size, alpha, beta, bias}
//   -> wrap_lrn(state, input, output, n, c, spatial, size, alpha, beta, bias,
//               data_type)
// Channel axis is 1. spatial is the product of the remaining dimensions.
struct LRNOpLowering : public ConvertOpToLLVMPattern<LRNOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(LRNOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f64Type = rewriter.getF64Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };
    auto createF64Const = [&](double value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, f64Type,
                                      rewriter.getF64FloatAttr(value));
    };

    auto outputType = dyn_cast<MemRefType>(op.getOutput().getType());
    if (!outputType || outputType.getRank() < 2)
      return op.emitError("hip.lrn output must be a memref of rank >= 2");

    Type elemType = outputType.getElementType();
    int64_t dataType = getHipdnnDataType(elemType);
    if (dataType != HIPDNN_EP_DATATYPE_FLOAT &&
        dataType != HIPDNN_EP_DATATYPE_HALF &&
        dataType != HIPDNN_EP_DATATYPE_BFLOAT16 &&
        dataType != HIPDNN_EP_DATATYPE_DOUBLE)
      return op.emitError(
          "hip.lrn element type must be f16, bf16, f32, or f64");

    Value outputDesc = adaptor.getOutput();
    MemRefDescriptor desc(outputDesc);
    auto dimSize = [&](int64_t dimIdx) -> Value {
      if (outputType.isDynamicDim(dimIdx))
        return desc.size(rewriter, loc, dimIdx);
      return createI64Const(outputType.getDimSize(dimIdx));
    };

    Value n = dimSize(0);
    Value channels = dimSize(1);
    Value spatial = createI64Const(1);
    for (int64_t dimIdx : llvm::seq<int64_t>(2, outputType.getRank()))
      spatial = LLVM::MulOp::create(rewriter, loc, spatial, dimSize(dimIdx));

    SmallVector<Type, 11> paramTypes = {ptrType, ptrType, ptrType, i64Type,
                                        i64Type, i64Type, i64Type, f64Type,
                                        f64Type, f64Type, i64Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, kWrapLRN, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 11> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc),
        extractContiguousMemRefPtr(outputDesc, rewriter, loc),
        n,
        channels,
        spatial,
        createI64Const(op.getSize()),
        createF64Const(op.getAlpha().convertToDouble()),
        createF64Const(op.getBeta().convertToDouble()),
        createF64Const(op.getBias().convertToDouble()),
        createI64Const(dataType)};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.swish(ctx, input, output)
//   -> wrap_swish(state, input, output, num_elements, data_type, alpha,
//                 input_scale)
// Supports static and dynamic shapes and the complete ONNX Swish type set.
struct SwishOpLowering : public ConvertOpToLLVMPattern<SwishOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SwishOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f64Type = rewriter.getF64Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    auto outputType = cast<MemRefType>(op.getOutput().getType());
    Value numElements = createI64Const(1);
    MemRefDescriptor outputDesc(adaptor.getOutput());
    for (auto dimIdx : llvm::seq<int64_t>(outputType.getRank())) {
      Value dimSize = outputType.isDynamicDim(dimIdx)
                          ? outputDesc.size(rewriter, loc, dimIdx)
                          : createI64Const(outputType.getDimSize(dimIdx));
      numElements = LLVM::MulOp::create(rewriter, loc, numElements, dimSize);
    }

    Type elemType = outputType.getElementType();
    int64_t dataType = getHipdnnDataType(elemType);
    if (dataType < 0 || (dataType > 2 && dataType != 6)) {
      std::string errorMsg;
      llvm::raw_string_ostream os(errorMsg);
      os << "unsupported element type '" << elemType
         << "' for Swish. Only f32, f16, bf16, and f64 are supported";
      return rewriter.notifyMatchFailure(op, os.str());
    }

    Value dataTypeVal = createI64Const(dataType);
    Value alphaConst = LLVM::ConstantOp::create(
        rewriter, loc, f64Type,
        rewriter.getF64FloatAttr(op.getAlpha().convertToDouble()));
    Value inputScaleConst = LLVM::ConstantOp::create(
        rewriter, loc, f64Type,
        rewriter.getF64FloatAttr(op.getInputScale().convertToDouble()));

    SmallVector<Type, 7> paramTypes = {ptrType, ptrType, ptrType, i64Type,
                                       i64Type, f64Type, f64Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapSwish, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 7> args = {statePtr,       inputPtr,    outputPtr,
                                  numElements,    dataTypeVal, alphaConst,
                                  inputScaleConst};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.pow(ctx, input, output) {exponent}
//   -> wrap_pow(state, input, output, num_elements, data_type, exponent)
struct PowOpLowering : public ConvertOpToLLVMPattern<PowOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(PowOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f64Type = rewriter.getF64Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    Value statePtr = adaptor.getCtx();
    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    auto outputType = cast<MemRefType>(op.getOutput().getType());
    Value numElements = createI64Const(1);
    MemRefDescriptor outputDesc(adaptor.getOutput());
    for (auto dimIdx : llvm::seq<int64_t>(outputType.getRank())) {
      Value dimSize = outputType.isDynamicDim(dimIdx)
                          ? outputDesc.size(rewriter, loc, dimIdx)
                          : createI64Const(outputType.getDimSize(dimIdx));
      numElements = LLVM::MulOp::create(rewriter, loc, numElements, dimSize);
    }

    Type elemType = outputType.getElementType();
    int64_t dataType = getHipdnnDataType(elemType);
    if (dataType < 0 || (dataType > 2 && dataType != 6)) {
      std::string errorMsg;
      llvm::raw_string_ostream os(errorMsg);
      os << "unsupported element type '" << elemType
         << "' for Pow. Only f32, f16, bf16, and f64 are supported";
      return rewriter.notifyMatchFailure(op, os.str());
    }

    Value dataTypeVal = createI64Const(dataType);
    Value exponentConst = LLVM::ConstantOp::create(
        rewriter, loc, f64Type,
        rewriter.getF64FloatAttr(op.getExponent().convertToDouble()));

    SmallVector<Type, 6> paramTypes = {ptrType, ptrType, ptrType,
                                       i64Type, i64Type, f64Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, kWrapPow, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 6> args = {statePtr,    inputPtr,    outputPtr,
                                  numElements, dataTypeVal, exponentConst};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.pow_scalar_base(ctx, exponent, output) {base}
//   -> wrap_pow_scalar_base(state, exponent, output, num_elements, data_type,
//                           base)
struct PowScalarBaseOpLowering
    : public ConvertOpToLLVMPattern<PowScalarBaseOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(PowScalarBaseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f64Type = rewriter.getF64Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    auto outputType = cast<MemRefType>(op.getOutput().getType());
    Type elemType = outputType.getElementType();
    int64_t dataType = getHipdnnDataType(elemType);
    if (dataType < 0 || (dataType > 2 && dataType != 6)) {
      std::string errorMsg;
      llvm::raw_string_ostream os(errorMsg);
      os << "unsupported element type '" << elemType
         << "' for pow_scalar_base. Only f32, f16, bf16, and f64 are "
            "supported";
      return rewriter.notifyMatchFailure(op, os.str());
    }

    Value statePtr = adaptor.getCtx();
    Value exponentPtr =
        extractContiguousMemRefPtr(adaptor.getExponent(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    Value numElements = createI64Const(1);
    MemRefDescriptor outputDesc(adaptor.getOutput());
    for (auto dimIdx : llvm::seq<int64_t>(outputType.getRank())) {
      Value dimSize = outputType.isDynamicDim(dimIdx)
                          ? outputDesc.size(rewriter, loc, dimIdx)
                          : createI64Const(outputType.getDimSize(dimIdx));
      numElements = LLVM::MulOp::create(rewriter, loc, numElements, dimSize);
    }

    Value dataTypeVal = createI64Const(dataType);
    Value baseConst = LLVM::ConstantOp::create(
        rewriter, loc, f64Type,
        rewriter.getF64FloatAttr(op.getBase().convertToDouble()));

    SmallVector<Type, 6> paramTypes = {ptrType, ptrType, ptrType,
                                       i64Type, i64Type, f64Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapPowScalarBase, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 6> args = {statePtr,    exponentPtr, outputPtr,
                                  numElements, dataTypeVal, baseConst};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.swiglu(ctx, gate, up, output)
//   -> wrap_swiglu(state, gate, up, output, num_elements, data_type)
// promote_activation:
//   -> wrap_swiglu_promoted(<same>, round_before_cast : i32)
// The clamped form (activation_alpha / activation_beta / swiglu_limit):
//   -> wrap_swiglu_clamped(<same>, alpha, beta, limit : f32)
struct SwigluOpLowering : public ConvertOpToLLVMPattern<SwigluOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SwigluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    Value statePtr = adaptor.getCtx();
    Value gatePtr =
        extractContiguousMemRefPtr(adaptor.getGate(), rewriter, loc);
    Value upPtr = extractContiguousMemRefPtr(adaptor.getUp(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    auto outputType = cast<MemRefType>(op.getOutput().getType());
    Value numElements = createI64Const(1);
    MemRefDescriptor outputDesc(adaptor.getOutput());
    for (auto dimIdx : llvm::seq<int64_t>(outputType.getRank())) {
      Value dimSize = outputType.isDynamicDim(dimIdx)
                          ? outputDesc.size(rewriter, loc, dimIdx)
                          : createI64Const(outputType.getDimSize(dimIdx));
      numElements = LLVM::MulOp::create(rewriter, loc, numElements, dimSize);
    }

    Type elemType = outputType.getElementType();
    int64_t dataType = getHipdnnDataType(elemType);
    if (dataType < 0 || (dataType > 2 && dataType != 6)) {
      std::string errorMsg;
      llvm::raw_string_ostream os(errorMsg);
      os << "unsupported element type '" << elemType
         << "' for SwiGLU. Only f32, f16, bf16, and f64 are supported";
      return rewriter.notifyMatchFailure(op, os.str());
    }

    if (op.getPromoteActivation() && !elemType.isF16())
      return rewriter.notifyMatchFailure(
          op, "promoted SwiGLU requires f16 input/output");

    Value dataTypeVal = createI64Const(dataType);
    if (op.isClamped()) {
      // wrap_swiglu_clamped(..., alpha, beta, limit : f32); limit 0 (no
      // clamp) is passed as +inf.
      Type f32Type = rewriter.getF32Type();
      auto createF32Const = [&](float value) -> Value {
        return LLVM::ConstantOp::create(rewriter, loc, f32Type,
                                        rewriter.getF32FloatAttr(value));
      };
      const float limit = op.getSwigluLimit().convertToFloat();
      SmallVector<Type, 9> clampedTypes = {ptrType, ptrType, ptrType,
                                           ptrType, i64Type, i64Type,
                                           f32Type, f32Type, f32Type};
      FailureOr<LLVM::LLVMFuncOp> clampedFn = LLVM::lookupOrCreateFn(
          rewriter, module, kWrapSwigluClamped, clampedTypes, i32Type);
      if (failed(clampedFn))
        return failure();
      SmallVector<Value, 9> clampedArgs = {
          statePtr,
          gatePtr,
          upPtr,
          outputPtr,
          numElements,
          dataTypeVal,
          createF32Const(op.getActivationAlpha().convertToFloat()),
          createF32Const(op.getActivationBeta().convertToFloat()),
          createF32Const(
              limit != 0.0f ? limit : std::numeric_limits<float>::infinity())};
      LLVM::CallOp::create(rewriter, loc, *clampedFn, clampedArgs);
      rewriter.eraseOp(op);
      return success();
    }
    SmallVector<Type, 7> paramTypes = {ptrType, ptrType, ptrType,
                                       ptrType, i64Type, i64Type};
    if (op.getPromoteActivation())
      paramTypes.push_back(i32Type);
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module,
        op.getPromoteActivation() ? kWrapSwigluPromoted : kWrapSwiglu,
        paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 7> args = {statePtr,  gatePtr,     upPtr,
                                  outputPtr, numElements, dataTypeVal};
    if (op.getPromoteActivation())
      args.push_back(LLVM::ConstantOp::create(
          rewriter, loc, i32Type,
          rewriter.getI32IntegerAttr(op.getRoundBeforeCast() ? 1 : 0)));
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.geglu(ctx, input [.., 2F], output [.., F])
//   -> wrap_geglu(state, input, output, rows, half_cols, data_type)
struct GegluOpLowering : public ConvertOpToLLVMPattern<GegluOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GegluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    auto outputType = cast<MemRefType>(op.getOutput().getType());
    Type elemType = outputType.getElementType();
    if (!elemType.isF16() && !elemType.isF32())
      return rewriter.notifyMatchFailure(op, "GEGLU supports f16 and f32");

    Value inputPtr =
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    // rows = product of the leading extents, half_cols = the last extent.
    MemRefDescriptor outputDesc(adaptor.getOutput());
    auto dimSize = [&](int64_t d) -> Value {
      return outputType.isDynamicDim(d)
                 ? outputDesc.size(rewriter, loc, d)
                 : createI64Const(outputType.getDimSize(d));
    };
    const int64_t rank = outputType.getRank();
    Value rows = createI64Const(1);
    for (int64_t d : llvm::seq<int64_t>(0, rank - 1))
      rows = LLVM::MulOp::create(rewriter, loc, rows, dimSize(d));
    Value halfCols = dimSize(rank - 1);
    Value dataType = createI64Const(getHipdnnDataType(elemType));

    SmallVector<Type, 6> paramTypes = {ptrType, ptrType, ptrType,
                                       i64Type, i64Type, i64Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapGeglu, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();
    SmallVector<Value, 6> args = {adaptor.getCtx(), inputPtr, outputPtr, rows,
                                  halfCols,         dataType};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.silu(handle, input, output)
struct SiluOpLowering : public ConvertOpToLLVMPattern<SiluOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SiluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type voidType = getVoidType();
    Type ptrType = getPtrType();

    SmallVector<Type> paramTypes(3, ptrType);
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kHipSilu, paramTypes, voidType);
    if (failed(funcOp))
      return failure();

    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc)};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.miopen.softmax(%handle) ins(%input) outs(%output)
//   -> hip_softmax_typed(handle, input, output, rows, cols, data_type)
// for the last axis (or the default, -1), or hip_log_softmax_typed with the
// same arguments when `log_output` is set. Rows = product of all other dims,
// cols = last dim; a rank-1 input is a single row. data_type is the
// HIPDNN_EP_DATATYPE_* code of the element type: f16 and bf16 have the same
// size but need different kernels, so the byte size alone cannot select one.
//
// Any other axis -> hip_softmax_strided_typed(handle, input, output, outer,
// axis_len, inner, data_type), with the input viewed as [outer, axis_len,
// inner].
struct MiopenSoftmaxOpLowering
    : public ConvertOpToLLVMPattern<MiopenSoftmaxOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult lowerStrided(MiopenSoftmaxOp op, OpAdaptor adaptor,
                             ConversionPatternRewriter &rewriter,
                             int64_t axis) const {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type voidType = getVoidType();
    Type ptrType = getPtrType();
    Type indexType = getIndexType();

    auto inputMemrefType = cast<MemRefType>(op.getInput().getType());
    const int rank = inputMemrefType.getRank();
    Type elemType = inputMemrefType.getElementType();
    if (!elemType.isF16() && !elemType.isBF16() && !elemType.isF32())
      return op.emitOpError("hip_softmax_strided_typed: unsupported element "
                            "type; only fp16/bf16/fp32 are supported");
    MemRefDescriptor inputDesc(adaptor.getInput());

    SmallVector<Type> paramTypes = {ptrType,   ptrType,   ptrType,  indexType,
                                    indexType, indexType, indexType};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kSoftmaxStrided, paramTypes, voidType);
    if (failed(funcOp))
      return failure();

    // Product of sizes over [from, to); an empty range is 1.
    auto productOfSizes = [&](int from, int to) -> Value {
      Value product = LLVM::ConstantOp::create(
          rewriter, loc, indexType, rewriter.getIntegerAttr(indexType, 1));
      for (int i : llvm::seq(from, to))
        product = LLVM::MulOp::create(rewriter, loc, product,
                                      inputDesc.size(rewriter, loc, i));
      return product;
    };
    Value outer = productOfSizes(0, static_cast<int>(axis));
    Value axisLen = inputDesc.size(rewriter, loc, static_cast<int>(axis));
    Value inner = productOfSizes(static_cast<int>(axis) + 1, rank);

    Value dataType = LLVM::ConstantOp::create(
        rewriter, loc, indexType,
        rewriter.getIntegerAttr(indexType, getHipdnnDataType(elemType)));

    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        outer,
        axisLen,
        inner,
        dataType};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }

  LogicalResult
  matchAndRewrite(MiopenSoftmaxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getAxis() != -1 &&
        op.getAxis() !=
            cast<MemRefType>(op.getInput().getType()).getRank() - 1) {
      if (op.getLogOutput() || getQdqIo(op.getOperation()))
        return op.emitOpError(
            "strided softmax does not support log_output or qdq_* attributes");
      return lowerStrided(op, adaptor, rewriter, op.getAxis());
    }

    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type voidType = getVoidType();
    Type ptrType = getPtrType();
    Type indexType = getIndexType();

    SmallVector<Type> paramTypes = {ptrType,   ptrType,   ptrType,
                                    indexType, indexType, indexType};

    auto inputMemrefType = cast<MemRefType>(op.getInput().getType());
    int rank = inputMemrefType.getRank();
    MemRefDescriptor inputDesc(adaptor.getInput());

    // With quantized I/O the element type is the storage type of the codes
    // (the verifier holds it to 8 or 16 bits) and the entry takes the
    // parameters behind the float entry's arguments.
    std::optional<QdqIo> qdqIo = getQdqIo(op.getOperation());
    Type elemType = inputMemrefType.getElementType();
    if (!qdqIo && !elemType.isF16() && !elemType.isBF16() && !elemType.isF32())
      return op.emitOpError("hip_softmax_typed: unsupported element type; "
                            "only fp16/bf16/fp32 are supported");
    if (rank < 1)
      return op.emitOpError("hip_softmax_typed: expected rank >= 1");

    // cols = last dim; rows = product of all other dims (1 for rank 1).
    Value cols = inputDesc.size(rewriter, loc, rank - 1);
    Value rows = LLVM::ConstantOp::create(
        rewriter, loc, indexType, rewriter.getIntegerAttr(indexType, 1));
    for (int i : llvm::seq(0, rank - 1))
      rows = LLVM::MulOp::create(rewriter, loc, rows,
                                 inputDesc.size(rewriter, loc, i));

    Value dataType = LLVM::ConstantOp::create(
        rewriter, loc, indexType,
        rewriter.getIntegerAttr(indexType, getHipdnnDataType(elemType)));

    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        rows,
        cols,
        dataType};
    if (qdqIo)
      appendQdqIoArgs(*qdqIo, rewriter, loc, paramTypes, args);

    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module,
                               qdqIo               ? kSoftmaxTypedQdq
                               : op.getLogOutput() ? kLogSoftmaxTyped
                                                   : kSoftmaxTyped,
                               paramTypes, voidType);
    if (failed(funcOp))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.scaled_masked_softmax(ctx, input, row_ids, col_ids, output)
//   -> hip_scaled_masked_softmax(state, input, row_ids, col_ids, output,
//                                outer, R, C, row_ids_len, col_ids_len,
//                                elem_size_bytes, scale, fill)
// R and C are the last two input axes and outer is the product of the rest.
struct ScaledMaskedSoftmaxOpLowering
    : public ConvertOpToLLVMPattern<ScaledMaskedSoftmaxOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(ScaledMaskedSoftmaxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type indexType = getIndexType();
    Type f32Type = rewriter.getF32Type();

    auto inputType = cast<MemRefType>(op.getInput().getType());
    int rank = inputType.getRank();
    int64_t elemSizeBytes = inputType.getElementType().isF16() ? 2 : 4;

    SmallVector<Type> paramTypes = {ptrType,   ptrType,   ptrType,   ptrType,
                                    ptrType,   indexType, indexType, indexType,
                                    indexType, indexType, indexType, f32Type,
                                    f32Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kScaledMaskedSoftmax, paramTypes, getVoidType());
    if (failed(funcOp))
      return failure();

    MemRefDescriptor inputDesc(adaptor.getInput());
    Value cols = inputDesc.size(rewriter, loc, rank - 1);
    Value rows = inputDesc.size(rewriter, loc, rank - 2);
    Value outer = createIndexAttrConstant(rewriter, loc, indexType, 1);
    for (int i = 0; i < rank - 2; ++i)
      outer = LLVM::MulOp::create(rewriter, loc, outer,
                                  inputDesc.size(rewriter, loc, i));
    Value rowIdsLen =
        MemRefDescriptor(adaptor.getRowIds()).size(rewriter, loc, 0);
    Value colIdsLen =
        MemRefDescriptor(adaptor.getColIds()).size(rewriter, loc, 0);
    auto f32Const = [&](llvm::APFloat value) -> Value {
      return LLVM::ConstantOp::create(
          rewriter, loc, f32Type,
          rewriter.getF32FloatAttr(value.convertToFloat()));
    };

    SmallVector<Value> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getRowIds(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getColIds(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        outer,
        rows,
        cols,
        rowIdsLen,
        colIdsLen,
        createIndexAttrConstant(rewriter, loc, indexType, elemSizeBytes),
        f32Const(op.getScale()),
        f32Const(op.getFill())};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// hip.prelu(ctx, x, slope, output)
//   -> wrap_prelu(state, x, slope, output, x_shape, x_rank, slope_shape,
//                 slope_rank, out_shape, out_rank, data_type)
// slope is unidirectional-broadcastable onto x. The runtime left-pads each
// shape and uses a 0 stride on broadcast axes.
struct PReluOpLowering : public ConvertOpToLLVMPattern<PReluOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(PReluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto xType = cast<MemRefType>(op.getX().getType());
    auto slopeType = cast<MemRefType>(op.getSlope().getType());
    auto outputType = cast<MemRefType>(op.getOutput().getType());
    Type elemType = outputType.getElementType();
    if (elemType != xType.getElementType() ||
        elemType != slopeType.getElementType())
      return rewriter.notifyMatchFailure(
          op, "hip.prelu: x, slope, and output element types must match");
    if (!elemType.isF32() && !elemType.isF16() && !elemType.isBF16() &&
        !elemType.isF64())
      return rewriter.notifyMatchFailure(
          op, "hip.prelu: only f32, f16, bf16, and f64 are supported");
    if (outputType.getRank() > 8 || xType.getRank() > outputType.getRank() ||
        slopeType.getRank() > outputType.getRank())
      return rewriter.notifyMatchFailure(
          op, "hip.prelu: rank must be <= 8 and operands must not outrank "
              "the output");

    int64_t dataType = getHipdnnDataType(elemType);
    if (dataType < 0)
      return rewriter.notifyMatchFailure(op, "hip.prelu: unsupported dtype");

    Value one = LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                         rewriter.getI64IntegerAttr(1));
    auto emitShapeArray = [&](MemRefType type, Value descriptor) -> Value {
      int rank = type.getRank();
      int arrLen = std::max(rank, 1);
      auto arrType = LLVM::LLVMArrayType::get(i64Type, arrLen);
      Value arr =
          LLVM::AllocaOp::create(rewriter, loc, ptrType, arrType, one, 8);
      for (int i = 0; i < rank; ++i) {
        Value dim = getMemRefDimSize(type, i, descriptor, rewriter, loc);
        Value idx = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                             rewriter.getI32IntegerAttr(i));
        Value elemPtr =
            LLVM::GEPOp::create(rewriter, loc, ptrType, i64Type, arr, idx);
        LLVM::StoreOp::create(rewriter, loc, dim, elemPtr);
      }
      return arr;
    };

    auto createI64Const = [&](int64_t value) {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    SmallVector<Type, 11> paramTypes = {ptrType, ptrType, ptrType, ptrType,
                                        ptrType, i64Type, ptrType, i64Type,
                                        ptrType, i64Type, i64Type};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapPRelu, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 11> args = {
        adaptor.getCtx(),
        extractContiguousMemRefPtr(adaptor.getX(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getSlope(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        emitShapeArray(xType, adaptor.getX()),
        createI64Const(xType.getRank()),
        emitShapeArray(slopeType, adaptor.getSlope()),
        createI64Const(slopeType.getRank()),
        emitShapeArray(outputType, adaptor.getOutput()),
        createI64Const(outputType.getRank()),
        createI64Const(dataType)};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateActivationLoweringPatterns(const LLVMTypeConverter &converter,
                                        RewritePatternSet &patterns) {
  patterns.add<SoftplusOpLowering, GeluOpLowering, LeakyReluOpLowering,
               PReluOpLowering, LRNOpLowering, SwishOpLowering, PowOpLowering,
               PowScalarBaseOpLowering, SwigluOpLowering, GegluOpLowering,
               SiluOpLowering, MiopenSoftmaxOpLowering,
               ScaledMaskedSoftmaxOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
