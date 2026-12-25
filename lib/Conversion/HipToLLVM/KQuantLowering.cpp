/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip.quantize_q8_1, hip.skip_rms_norm_q8_1, hip.kquant_matmul,
// hip.kquant_matmul_q8_1, hip.kquant_swiglu_q8_1 and the routed
// hip.kquant_mul_mat_id_* to their runtime wrappers
// (lib/Runtime/real/kquant.cpp), hip.moe_route to moe_route.cpp's and
// hip.token_major_gqa to token_major_gqa.cpp's. Row-major operands go as bare
// pointers; the leading dimensions are folded into a batch count.

#include "HipToLLVMUtils.h"

#include "hip/Dialect/Hip/IR/HipKQuant.h"
#include "hip/moe_route_abi.h"

namespace mlir {
namespace hip {
namespace {

Value createI64(ConversionPatternRewriter &rewriter, Location loc,
                int64_t value) {
  return LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(),
                                  rewriter.getI64IntegerAttr(value));
}

Value createFormatId(ConversionPatternRewriter &rewriter, Location loc,
                     StringRef format) {
  return createI64(rewriter, loc,
                   kquant::getKernelFormatId(*kquant::parseFormat(format)));
}

/// An optional operand's data pointer, or null.
Value optionalPointer(Value operand, Value converted,
                      ConversionPatternRewriter &rewriter, Location loc) {
  if (operand)
    return extractContiguousMemRefPtr(converted, rewriter, loc);
  return LLVM::ZeroOp::create(rewriter, loc,
                              LLVM::LLVMPointerType::get(rewriter.getContext()))
      .getResult();
}

SmallVector<Value> getDimensions(MemRefType type, Value descriptor,
                                 ConversionPatternRewriter &rewriter,
                                 Location loc) {
  SmallVector<Value> dimensions;
  for (int64_t dimension : llvm::seq<int64_t>(type.getRank()))
    dimensions.push_back(
        getMemRefDimSize(type, dimension, descriptor, rewriter, loc));
  return dimensions;
}

/// The rows (dimension -2) and the product of the dimensions before them.
std::pair<Value, Value> getRowsAndBatch(MemRefType type, Value descriptor,
                                        ConversionPatternRewriter &rewriter,
                                        Location loc) {
  const int64_t rank = type.getRank();
  Value rows = getMemRefDimSize(type, rank - 2, descriptor, rewriter, loc);
  Value batch = createI64(rewriter, loc, 1);
  for (int64_t dimension : llvm::seq<int64_t>(rank - 2)) {
    batch = LLVM::MulOp::create(
        rewriter, loc, batch,
        getMemRefDimSize(type, dimension, descriptor, rewriter, loc));
  }
  return {rows, batch};
}

Value f32Constant(FloatAttr value, ConversionPatternRewriter &rewriter,
                  Location loc) {
  return LLVM::ConstantOp::create(rewriter, loc, rewriter.getF32Type(), value);
}

/// Calls `name`, which takes the runtime state, `pointers` operands' data and
/// then `scalars`; a failure leaves the graph when the module asks for it.
/// The bytes of `rows` rows of K values in `format`.
int64_t packedRowBytes(StringRef format, int64_t k, int64_t rows) {
  return *kquant::getPackedBytes(*kquant::parseFormat(format), rows, k);
}

/// The first byte of the packed weights' row `rowOffset` (a part's rows of a
/// fused projection's weight).
Value packedWeightPointer(Value descriptor, StringRef format, int64_t k,
                          int64_t rowOffset,
                          ConversionPatternRewriter &rewriter, Location loc) {
  Value pointer = extractContiguousMemRefPtr(descriptor, rewriter, loc);
  if (rowOffset == 0)
    return pointer;
  return LLVM::GEPOp::create(
      rewriter, loc, pointer.getType(), rewriter.getI8Type(), pointer,
      ArrayRef<LLVM::GEPArg>{packedRowBytes(format, k, rowOffset)});
}

/// Calls `name`(ctx, pointers..., scalars...): memref descriptors pass their
/// first element, pointers themselves.
LogicalResult callWrapper(Operation *op, StringRef name, Value ctx,
                          ValueRange pointers, ValueRange scalars,
                          ConversionPatternRewriter &rewriter) {
  Location loc = op->getLoc();
  ModuleOp module = op->getParentOfType<ModuleOp>();
  auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  SmallVector<Value> arguments = {ctx};
  SmallVector<Type> parameterTypes = {ptrType};
  // (A pointer already made, an optional operand's, goes as it is.)
  for (Value pointer : pointers) {
    arguments.push_back(
        isa<LLVM::LLVMPointerType>(pointer.getType())
            ? pointer
            : extractContiguousMemRefPtr(pointer, rewriter, loc));
    parameterTypes.push_back(ptrType);
  }
  for (Value scalar : scalars) {
    arguments.push_back(scalar);
    parameterTypes.push_back(scalar.getType());
  }
  FailureOr<LLVM::LLVMFuncOp> function = LLVM::lookupOrCreateFn(
      rewriter, module, name, parameterTypes, rewriter.getI32Type());
  if (failed(function))
    return failure();
  LLVM::CallOp::create(rewriter, loc, *function, arguments);
  rewriter.eraseOp(op);
  return success();
}

struct QuantizeQ8_1OpLowering : public ConvertOpToLLVMPattern<QuantizeQ8_1Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(QuantizeQ8_1Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto [rows, batch] =
        getRowsAndBatch(cast<MemRefType>(op.getActivation().getType()),
                        adaptor.getActivation(), rewriter, loc);
    return callWrapper(
        op, kWrapQuantizeQ8_1, adaptor.getCtx(),
        {adaptor.getActivation(), adaptor.getOutput()},
        {rows, createI64(rewriter, loc, op.getK()), batch,
         f32Constant(op.getInputScaleAttr(), rewriter, loc),
         createI64(rewriter, loc,
                   *kquant::getQuantizeActivationId(op.getInputActivation())),
         optionalPointer(op.getGate(), adaptor.getGate(), rewriter, loc),
         createI64(rewriter, loc,
                   *kquant::getQuantizeGateId(op.getGateActivation()))},
        rewriter);
  }
};

/// The output's rows and batch, K, the group width, gamma's and the input's
/// values (the wrapper checks them against each other), epsilon and the
/// optional gate.
struct RmsNormQ8_1OpLowering : public ConvertOpToLLVMPattern<RmsNormQ8_1Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(RmsNormQ8_1Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto [rows, batch] =
        getRowsAndBatch(cast<MemRefType>(op.getOutput().getType()),
                        adaptor.getOutput(), rewriter, loc);
    return callWrapper(
        op, kWrapRmsNormQ8_1, adaptor.getCtx(),
        {adaptor.getInput(), adaptor.getGamma(), adaptor.getOutput()},
        {rows, batch, createI64(rewriter, loc, op.getK()),
         createI64(rewriter, loc, op.getGroupWidth()),
         createI64(rewriter, loc,
                   cast<MemRefType>(op.getGamma().getType()).getNumElements()),
         computeNumElements(cast<MemRefType>(op.getInput().getType()),
                            adaptor.getInput(), rewriter, loc),
         f32Constant(op.getEpsilonAttr(), rewriter, loc),
         optionalPointer(op.getGate(), adaptor.getGate(), rewriter, loc)},
        rewriter);
  }
};

/// Every row of the activation, its leading extents folded.
struct QuantizeQ8_1RowScaledOpLowering
    : public ConvertOpToLLVMPattern<QuantizeQ8_1RowScaledOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(QuantizeQ8_1RowScaledOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto [rows, batch] =
        getRowsAndBatch(cast<MemRefType>(op.getActivation().getType()),
                        adaptor.getActivation(), rewriter, loc);
    Value allRows = LLVM::MulOp::create(rewriter, loc, rows, batch);
    return callWrapper(
        op, kWrapQuantizeQ8_1RowScaled, adaptor.getCtx(),
        {adaptor.getActivation(), adaptor.getOutputs()[0],
         adaptor.getOutputs()[1]},
        {allRows, createI64(rewriter, loc, op.getK()),
         f32Constant(op.getAmaxScaleAttr(), rewriter, loc),
         f32Constant(op.getLogScaleAttr(), rewriter, loc),
         f32Constant(op.getExponentMinAttr(), rewriter, loc),
         f32Constant(op.getExponentMaxAttr(), rewriter, loc),
         f32Constant(op.getExpScaleAttr(), rewriter, loc),
         optionalPointer(op.getMultipliers(), adaptor.getMultipliers(),
                         rewriter, loc)},
        rewriter);
  }
};

struct SkipRmsNormQ8_1OpLowering
    : public ConvertOpToLLVMPattern<SkipRmsNormQ8_1Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SkipRmsNormQ8_1Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    // The wrapper checks every operand's extents against each other: the
    // input's, the skip's, gamma's length, the sum's and the Q8_1 output's.
    SmallVector<Value> scalars;
    auto appendLeadingDimensions = [&](Value value, Value descriptor) {
      SmallVector<Value> dimensions = getDimensions(
          cast<MemRefType>(value.getType()), descriptor, rewriter, loc);
      scalars.append(dimensions.begin(), dimensions.begin() + 3);
    };
    appendLeadingDimensions(op.getInput(), adaptor.getInput());
    appendLeadingDimensions(op.getSkip(), adaptor.getSkip());
    scalars.push_back(
        getMemRefDimSize(cast<MemRefType>(op.getGamma().getType()), 0,
                         adaptor.getGamma(), rewriter, loc));
    appendLeadingDimensions(op.getOutputs()[0], adaptor.getOutputs()[0]);
    appendLeadingDimensions(op.getOutputs()[1], adaptor.getOutputs()[1]);
    scalars.push_back(createI64(rewriter, loc, op.getK()));
    scalars.push_back(LLVM::ConstantOp::create(
        rewriter, loc, rewriter.getF32Type(), op.getEpsilonAttr()));
    const bool normalized = op.getOutputs().size() == 3;
    scalars.push_back(optionalPointer(
        normalized ? op.getOutputs()[2] : Value(),
        normalized ? adaptor.getOutputs()[2] : Value(), rewriter, loc));
    scalars.push_back(optionalPointer(op.getSkipGamma(), adaptor.getSkipGamma(),
                                      rewriter, loc));
    scalars.push_back(f32Constant(op.getSkipEpsilonAttr(), rewriter, loc));
    return callWrapper(op, kWrapSkipRmsNormQ8_1, adaptor.getCtx(),
                       {adaptor.getInput(), adaptor.getSkip(),
                        adaptor.getGamma(), adaptor.getOutputs()[0],
                        adaptor.getOutputs()[1]},
                       scalars, rewriter);
  }
};

/// A stack array of `pointers`.
static Value pointerArray(ConversionPatternRewriter &rewriter, Location loc,
                          ArrayRef<Value> pointers) {
  auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  auto arrayType =
      LLVM::LLVMArrayType::get(ptrType, std::max<size_t>(pointers.size(), 1));
  Value array = LLVM::AllocaOp::create(rewriter, loc, ptrType, arrayType,
                                       createI64(rewriter, loc, 1),
                                       /*alignment=*/8);
  for (auto [i, pointer] : llvm::enumerate(pointers)) {
    Value slot = LLVM::GEPOp::create(rewriter, loc, ptrType, ptrType, array,
                                     ArrayRef<LLVM::GEPArg>{(int32_t)i});
    LLVM::StoreOp::create(rewriter, loc, pointer, slot);
  }
  return array;
}

/// The row pointers, vector pointers and output pointers as stack arrays,
/// the code as a constant global, the rows (the first output's leading
/// extents) and K.
/// Bit i set when the row program's rows[i] holds F16 values.
int64_t halfRowsMask(RowProgramOp op) {
  int64_t mask = 0;
  for (auto [index, row] : llvm::enumerate(op.getRows()))
    if (cast<ShapedType>(row.getType()).getElementType().isF16())
      mask |= int64_t{1} << index;
  return mask;
}

struct RowProgramOpLowering : public ConvertOpToLLVMPattern<RowProgramOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(RowProgramOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto pointers = [&](ValueRange descriptors) {
      SmallVector<Value> result;
      for (Value descriptor : descriptors)
        result.push_back(extractContiguousMemRefPtr(descriptor, rewriter, loc));
      return result;
    };
    SmallVector<Value> rows = pointers(adaptor.getRows());
    SmallVector<Value> vectors = pointers(adaptor.getVectors());
    SmallVector<Value> outputs = pointers(adaptor.getOutputs());
    std::string bytes;
    for (int32_t word : op.getCode())
      for (int shift = 0; shift < 32; shift += 8)
        bytes.push_back(static_cast<char>((word >> shift) & 0xff));
    auto module = op->getParentOfType<ModuleOp>();
    const std::string name =
        "__hip_row_program_" +
        llvm::utohexstr(llvm::hash_value(llvm::StringRef(bytes)));
    Value code;
    if (auto global = module.lookupSymbol<LLVM::GlobalOp>(name))
      code = LLVM::AddressOfOp::create(
          rewriter, loc, LLVM::LLVMPointerType::get(rewriter.getContext()),
          global.getSymNameAttr());
    else
      code = LLVM::createGlobalString(loc, rewriter, name, bytes,
                                      LLVM::Linkage::Internal);
    auto outputType = cast<MemRefType>(op.getOutputs().front().getType());
    Value rowCount = createI64(rewriter, loc, 1);
    for (int64_t dimension : llvm::seq<int64_t>(outputType.getRank() - 1))
      rowCount = LLVM::MulOp::create(
          rewriter, loc, rowCount,
          getMemRefDimSize(outputType, dimension, adaptor.getOutputs().front(),
                           rewriter, loc));
    return callWrapper(op, kWrapRowProgram, adaptor.getCtx(),
                       {pointerArray(rewriter, loc, rows),
                        pointerArray(rewriter, loc, vectors),
                        pointerArray(rewriter, loc, outputs), code},
                       {createI64(rewriter, loc, rows.size()),
                        createI64(rewriter, loc, vectors.size()),
                        createI64(rewriter, loc, outputs.size()),
                        createI64(rewriter, loc, op.getCode().size() / 4),
                        createI64(rewriter, loc, op.getRegisters()), rowCount,
                        createI64(rewriter, loc, op.getK()),
                        createI64(rewriter, loc, halfRowsMask(op))},
                       rewriter);
  }
};

struct KQuantMatmulOpLowering : public ConvertOpToLLVMPattern<KQuantMatmulOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(KQuantMatmulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto [rows, batch] =
        getRowsAndBatch(cast<MemRefType>(op.getActivation().getType()),
                        adaptor.getActivation(), rewriter, loc);
    return callWrapper(op, kWrapKQuantMatmul, adaptor.getCtx(),
                       {adaptor.getActivation(), adaptor.getPackedWeights(),
                        adaptor.getOutput()},
                       {rows, createI64(rewriter, loc, op.getN()),
                        createI64(rewriter, loc, op.getK()), batch,
                        createFormatId(rewriter, loc, op.getFormat())},
                       rewriter);
  }
};

/// A product's trailing wrapper arguments for its optional Q8_1 copy of the
/// output: its pointer (null without one) and its activation's id.
static void appendQuantizedOutput(SmallVectorImpl<Value> &scalars, Value value,
                                  Value descriptor, StringRef activation,
                                  int64_t quantizedRows,
                                  ConversionPatternRewriter &rewriter,
                                  Location loc) {
  scalars.push_back(optionalPointer(value, descriptor, rewriter, loc));
  scalars.push_back(
      createI64(rewriter, loc, *kquant::getQuantizeActivationId(activation)));
  scalars.push_back(createI64(rewriter, loc, quantizedRows));
}

struct KQuantMatmulQ8_1OpLowering
    : public ConvertOpToLLVMPattern<KQuantMatmulQ8_1Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(KQuantMatmulQ8_1Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto [rows, batch] =
        getRowsAndBatch(cast<MemRefType>(op.getQuantizedActivation().getType()),
                        adaptor.getQuantizedActivation(), rewriter, loc);
    return callWrapper(
        op, kWrapKQuantMatmulQ8_1, adaptor.getCtx(),
        {adaptor.getQuantizedActivation(),
         packedWeightPointer(adaptor.getPackedWeights(), op.getFormat(),
                             op.getK(), op.getRowOffset(), rewriter, loc),
         adaptor.getOutput()},
        [&] {
          SmallVector<Value> scalars{
              rows, createI64(rewriter, loc, op.getN()),
              createI64(rewriter, loc, op.getK()), batch,
              createFormatId(rewriter, loc, op.getFormat())};
          appendQuantizedOutput(
              scalars, op.getQuantizedOutput(), adaptor.getQuantizedOutput(),
              op.getOutputActivation(), op.getQuantizedRows(), rewriter, loc);
          // A prompt's rows from the F32 values, when there are.
          scalars.push_back(optionalPointer(op.getActivationValues(),
                                            adaptor.getActivationValues(),
                                            rewriter, loc));
          scalars.push_back(createI64(
              rewriter, loc,
              op.getActivationValues() ? kquant::kQuantizedOutputRows : 0));
          return scalars;
        }(),
        rewriter);
  }
};

/// HIP_KQUANT_MAX_PARTS parts' weights (their rows from the offset) and
/// outputs, null past the op's, then the rows, K, the batch, the format, the
/// parts and their Ns.
struct KQuantMatmulQ8_1PartsOpLowering
    : public ConvertOpToLLVMPattern<KQuantMatmulQ8_1PartsOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(KQuantMatmulQ8_1PartsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto [rows, batch] =
        getRowsAndBatch(cast<MemRefType>(op.getQuantizedActivation().getType()),
                        adaptor.getQuantizedActivation(), rewriter, loc);
    const size_t parts = op.getOutputs().size();
    Value null = LLVM::ZeroOp::create(
        rewriter, loc, LLVM::LLVMPointerType::get(rewriter.getContext()));
    SmallVector<Value> pointers{adaptor.getQuantizedActivation()};
    for (size_t p : llvm::seq<size_t>(HIP_KQUANT_MAX_PARTS))
      pointers.push_back(
          p < parts ? packedWeightPointer(adaptor.getPackedWeights()[p],
                                          op.getFormat(), op.getK(),
                                          op.getRowOffsets()[p], rewriter, loc)
                    : null);
    for (size_t p : llvm::seq<size_t>(HIP_KQUANT_MAX_PARTS))
      pointers.push_back(p < parts ? adaptor.getOutputs()[p] : null);
    SmallVector<Value> scalars{rows, createI64(rewriter, loc, op.getK()), batch,
                               createFormatId(rewriter, loc, op.getFormat()),
                               createI64(rewriter, loc, parts)};
    for (size_t p : llvm::seq<size_t>(HIP_KQUANT_MAX_PARTS))
      scalars.push_back(
          createI64(rewriter, loc, p < parts ? op.getNs()[p] : 0));
    return callWrapper(op, kWrapKQuantMatmulQ8_1Parts, adaptor.getCtx(),
                       pointers, scalars, rewriter);
  }
};

struct KQuantSwigluQ8_1OpLowering
    : public ConvertOpToLLVMPattern<KQuantSwigluQ8_1Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(KQuantSwigluQ8_1Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Value> q8Dimensions =
        getDimensions(cast<MemRefType>(op.getQuantizedActivation().getType()),
                      adaptor.getQuantizedActivation(), rewriter, loc);
    SmallVector<Value> outputDimensions =
        getDimensions(cast<MemRefType>(op.getOutput().getType()),
                      adaptor.getOutput(), rewriter, loc);
    SmallVector<Value> scalars(q8Dimensions.begin(), q8Dimensions.begin() + 3);
    // The bytes each projection reads: its rows of its weight.
    scalars.push_back(
        createI64(rewriter, loc,
                  packedRowBytes(op.getGateFormat(), op.getK(), op.getN())));
    scalars.push_back(createI64(
        rewriter, loc, packedRowBytes(op.getUpFormat(), op.getK(), op.getN())));
    scalars.append(outputDimensions.begin(), outputDimensions.begin() + 3);
    scalars.push_back(createI64(rewriter, loc, op.getK()));
    scalars.push_back(createI64(rewriter, loc, op.getN()));
    scalars.push_back(createFormatId(rewriter, loc, op.getGateFormat()));
    scalars.push_back(createFormatId(rewriter, loc, op.getUpFormat()));
    scalars.push_back(createI64(
        rewriter, loc, *kquant::getGluActivationId(op.getActivation())));
    appendQuantizedOutput(scalars, op.getQuantizedOutput(),
                          adaptor.getQuantizedOutput(), "none",
                          op.getQuantizedRows(), rewriter, loc);
    return callWrapper(
        op, kWrapKQuantSwigluQ8_1, adaptor.getCtx(),
        {adaptor.getQuantizedActivation(),
         packedWeightPointer(adaptor.getGateWeights(), op.getGateFormat(),
                             op.getK(), op.getGateRowOffset(), rewriter, loc),
         packedWeightPointer(adaptor.getUpWeights(), op.getUpFormat(),
                             op.getK(), op.getUpRowOffset(), rewriter, loc),
         adaptor.getOutput()},
        scalars, rewriter);
  }
};

/// The routed products' extents: the tokens and activation routes from the
/// Q8_1 activation [1, T, R, bytes], the selected routes from the expert ids
/// [1, 1, T, S].
SmallVector<Value> getRoutedExtents(Value activation,
                                    Value activationDescriptor, Value expertIds,
                                    Value expertIdsDescriptor,
                                    ConversionPatternRewriter &rewriter,
                                    Location loc) {
  auto activationType = cast<MemRefType>(activation.getType());
  auto idsType = cast<MemRefType>(expertIds.getType());
  return {
      getMemRefDimSize(activationType, 1, activationDescriptor, rewriter, loc),
      getMemRefDimSize(activationType, 2, activationDescriptor, rewriter, loc),
      getMemRefDimSize(idsType, 3, expertIdsDescriptor, rewriter, loc)};
}

struct KQuantMulMatIdQ8_1OpLowering
    : public ConvertOpToLLVMPattern<KQuantMulMatIdQ8_1Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(KQuantMulMatIdQ8_1Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Value> scalars = getRoutedExtents(
        op.getQuantizedActivation(), adaptor.getQuantizedActivation(),
        op.getExpertIds(), adaptor.getExpertIds(), rewriter, loc);
    scalars.append(
        {createI64(rewriter, loc, op.getExpertCount()),
         createI64(rewriter, loc, op.getN()),
         createI64(rewriter, loc, op.getK()),
         createFormatId(rewriter, loc, op.getFormat()),
         optionalPointer(op.getBias(), adaptor.getBias(), rewriter, loc)});
    appendQuantizedOutput(
        scalars, op.getQuantizedOutput(), adaptor.getQuantizedOutput(),
        op.getOutputActivation(), op.getQuantizedRows(), rewriter, loc);
    return callWrapper(op, kWrapKQuantMulMatIdQ8_1, adaptor.getCtx(),
                       {adaptor.getQuantizedActivation(),
                        adaptor.getPackedWeights(), adaptor.getExpertIds(),
                        adaptor.getOutput()},
                       scalars, rewriter);
  }
};

struct KQuantMulMatIdSwigluQ8_1OpLowering
    : public ConvertOpToLLVMPattern<KQuantMulMatIdSwigluQ8_1Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(KQuantMulMatIdSwigluQ8_1Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Value> scalars = getRoutedExtents(
        op.getQuantizedActivation(), adaptor.getQuantizedActivation(),
        op.getExpertIds(), adaptor.getExpertIds(), rewriter, loc);
    scalars.append(
        {createI64(rewriter, loc, op.getExpertCount()),
         createI64(rewriter, loc, op.getN()),
         createI64(rewriter, loc, op.getK()),
         createFormatId(rewriter, loc, op.getGateFormat()),
         createFormatId(rewriter, loc, op.getUpFormat()),
         optionalPointer(op.getGateBias(), adaptor.getGateBias(), rewriter,
                         loc),
         optionalPointer(op.getUpBias(), adaptor.getUpBias(), rewriter, loc),
         f32Constant(op.getActivationAlphaAttr(), rewriter, loc),
         f32Constant(op.getActivationBetaAttr(), rewriter, loc),
         f32Constant(op.getSwigluLimitAttr(), rewriter, loc)});
    appendQuantizedOutput(scalars, op.getQuantizedOutput(),
                          adaptor.getQuantizedOutput(), "none",
                          op.getQuantizedRows(), rewriter, loc);
    scalars.append(
        {createI64(rewriter, loc, op.getActivation() == "gelu_tanh" ? 1 : 0),
         createI64(rewriter, loc, op.getExpertRows()),
         createI64(rewriter, loc, op.getGateRowOffset()),
         createI64(rewriter, loc, op.getUpRowOffset())});
    return callWrapper(op, kWrapKQuantMulMatIdSwigluQ8_1, adaptor.getCtx(),
                       {adaptor.getQuantizedActivation(),
                        adaptor.getGateWeights(), adaptor.getUpWeights(),
                        adaptor.getExpertIds(), adaptor.getOutput()},
                       scalars, rewriter);
  }
};

struct KQuantMulMatIdWeightedSumQ8_1OpLowering
    : public ConvertOpToLLVMPattern<KQuantMulMatIdWeightedSumQ8_1Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(KQuantMulMatIdWeightedSumQ8_1Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    // A row per route: the activation's routes are the selected ones.
    auto activationType =
        cast<MemRefType>(op.getQuantizedActivation().getType());
    return callWrapper(
        op, kWrapKQuantMulMatIdWeightedSumQ8_1, adaptor.getCtx(),
        {adaptor.getQuantizedActivation(), adaptor.getPackedWeights(),
         adaptor.getExpertIds(), adaptor.getRouteWeights(),
         adaptor.getOutput()},
        {getMemRefDimSize(activationType, 1, adaptor.getQuantizedActivation(),
                          rewriter, loc),
         getMemRefDimSize(activationType, 2, adaptor.getQuantizedActivation(),
                          rewriter, loc),
         createI64(rewriter, loc, op.getExpertCount()),
         createI64(rewriter, loc, op.getN()),
         createI64(rewriter, loc, op.getK()),
         createFormatId(rewriter, loc, op.getFormat()),
         optionalPointer(op.getBias(), adaptor.getBias(), rewriter, loc),
         optionalPointer(op.getAddend(), adaptor.getAddend(), rewriter, loc),
         optionalPointer(op.getAddendGate(), adaptor.getAddendGate(), rewriter,
                         loc),
         optionalPointer(op.getSharedActivation(),
                         adaptor.getSharedActivation(), rewriter, loc),
         optionalPointer(op.getSharedWeights(), adaptor.getSharedWeights(),
                         rewriter, loc),
         createI64(rewriter, loc, op.getSharedK()),
         op.getSharedActivation()
             ? createFormatId(rewriter, loc, op.getSharedFormat())
             : createI64(rewriter, loc, -1),
         optionalPointer(op.getExpertScale(), adaptor.getExpertScale(),
                         rewriter, loc)},
        rewriter);
  }
};

/// The first byte (`offset` on), the budget, the bytes to the source's end
/// and the competing bytes (0 without them).
struct PrefetchOpLowering : public ConvertOpToLLVMPattern<PrefetchOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(PrefetchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto sourceType = cast<MemRefType>(op.getSource().getType());
    if (!sourceType.hasStaticShape() ||
        !sourceType.getElementType().isIntOrFloat())
      return rewriter.notifyMatchFailure(op, "requires a static source");
    const int64_t total =
        sourceType.getNumElements() * sourceType.getElementTypeBitWidth() / 8;
    const int64_t offset = std::min<int64_t>(op.getOffset(), total);
    Value pointer =
        extractContiguousMemRefPtr(adaptor.getSource(), rewriter, loc);
    if (offset > 0)
      pointer = LLVM::GEPOp::create(rewriter, loc, pointer.getType(),
                                    rewriter.getI8Type(), pointer,
                                    ArrayRef<LLVM::GEPArg>{offset});
    return callWrapper(
        op, kWrapPrefetch, adaptor.getCtx(), {pointer},
        {createI64(rewriter, loc, op.getBytes()),
         createI64(rewriter, loc, total - offset),
         adaptor.getCompetingBytes() ? adaptor.getCompetingBytes()
                                     : createI64(rewriter, loc, 0),
         adaptor.getRows() ? adaptor.getRows() : createI64(rewriter, loc, 1)},
        rewriter);
  }
};

/// The rows the indices hold, as many as their elements.
struct KQuantGetRowsOpLowering
    : public ConvertOpToLLVMPattern<KQuantGetRowsOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(KQuantGetRowsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto indicesType = cast<MemRefType>(op.getIndices().getType());
    Value count = createI64(rewriter, loc, 1);
    for (Value extent :
         getDimensions(indicesType, adaptor.getIndices(), rewriter, loc))
      count = LLVM::MulOp::create(rewriter, loc, count, extent);
    return callWrapper(
        op, kWrapKQuantGetRows, adaptor.getCtx(),
        {adaptor.getTable(), adaptor.getIndices(), adaptor.getOutput()},
        {count, createI64(rewriter, loc, op.getN()),
         createI64(rewriter, loc, op.getK()),
         createFormatId(rewriter, loc, op.getFormat())},
        rewriter);
  }
};

/// A gated delta rule's replay operands - pending keys, values, gates and
/// counts -, or four null pointers without one.
void appendReplay(ValueRange replay, ValueRange lowered,
                  SmallVectorImpl<Value> &pointers,
                  ConversionPatternRewriter &rewriter, Location loc) {
  if (!replay.empty()) {
    llvm::append_range(pointers, lowered);
    return;
  }
  auto pointer = LLVM::LLVMPointerType::get(rewriter.getContext());
  for (int i = 0; i < 4; ++i)
    pointers.push_back(LLVM::ZeroOp::create(rewriter, loc, pointer));
}

/// The replay's pending tokens a sequence, or zero without one.
int64_t pendingTokens(ValueRange replay) {
  return replay.empty()
             ? 0
             : cast<MemRefType>(replay.front().getType()).getDimSize(1);
}

struct GatedDeltaNetGgmlOpLowering
    : public ConvertOpToLLVMPattern<GatedDeltaNetGgmlOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GatedDeltaNetGgmlOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto valueType = cast<MemRefType>(op.getValue().getType());
    auto queryType = cast<MemRefType>(op.getQuery().getType());
    SmallVector<Value> pointers = {adaptor.getQuery(), adaptor.getKey(),
                                   adaptor.getValue(), adaptor.getGate(),
                                   adaptor.getBeta(),  adaptor.getState(),
                                   adaptor.getOutput()};
    appendReplay(op.getReplay(), adaptor.getReplay(), pointers, rewriter, loc);
    return callWrapper(
        op, kWrapGatedDeltaNetGgml, adaptor.getCtx(), pointers,
        {getMemRefDimSize(valueType, 0, adaptor.getValue(), rewriter, loc),
         getMemRefDimSize(valueType, 1, adaptor.getValue(), rewriter, loc),
         createI64(rewriter, loc, queryType.getDimSize(2)),
         createI64(rewriter, loc, valueType.getDimSize(2)),
         createI64(rewriter, loc, valueType.getDimSize(3)),
         createI64(rewriter, loc, op.getSnapshots()),
         createI64(rewriter, loc, pendingTokens(op.getReplay())),
         createI64(rewriter, loc, op.getKeepReplayed() ? 1 : 0)},
        rewriter);
  }
};

/// The same, with the cache and where in it the slots are.
struct GatedDeltaNetGgmlCacheOpLowering
    : public ConvertOpToLLVMPattern<GatedDeltaNetGgmlCacheOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GatedDeltaNetGgmlCacheOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto valueType = cast<MemRefType>(op.getValue().getType());
    auto queryType = cast<MemRefType>(op.getQuery().getType());
    Value cache =
        adaptor.getCache()
            ? adaptor.getCache()
            : LLVM::ZeroOp::create(rewriter, loc, getPtrType()).getResult();
    SmallVector<Value> pointers = {adaptor.getQuery(),
                                   adaptor.getKey(),
                                   adaptor.getValue(),
                                   adaptor.getGate(),
                                   adaptor.getBeta(),
                                   adaptor.getState(),
                                   cache,
                                   adaptor.getOutputs()[0],
                                   adaptor.getOutputs()[1]};
    appendReplay(op.getReplay(), adaptor.getReplay(), pointers, rewriter, loc);
    return callWrapper(
        op, kWrapGatedDeltaNetGgmlCache, adaptor.getCtx(), pointers,
        {getMemRefDimSize(valueType, 0, adaptor.getValue(), rewriter, loc),
         getMemRefDimSize(valueType, 1, adaptor.getValue(), rewriter, loc),
         createI64(rewriter, loc, queryType.getDimSize(2)),
         createI64(rewriter, loc, valueType.getDimSize(2)),
         createI64(rewriter, loc, valueType.getDimSize(3)),
         createI64(rewriter, loc, op.getSnapshots()),
         createI64(rewriter, loc, op.getFirstElement()),
         createI64(rewriter, loc, op.getSlotStride()),
         createI64(
             rewriter, loc,
             cast<MemRefType>(op.getOutputs()[1].getType()).getNumElements()),
         createI64(rewriter, loc, pendingTokens(op.getReplay())),
         createI64(rewriter, loc, op.getKeepReplayed() ? 1 : 0)},
        rewriter);
  }
};

/// The rows of states, the sequences and tokens, the heads and their width,
/// the groups and the state width.
struct SsmScanOpLowering : public ConvertOpToLLVMPattern<SsmScanOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SsmScanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto statesType = cast<MemRefType>(op.getStates().getType());
    auto xType = cast<MemRefType>(op.getX().getType());
    auto bType = cast<MemRefType>(op.getB().getType());
    // x, B and C as their first elements and their sequence and token
    // strides: they may be columns of one packed row.
    SmallVector<Value> scalars{
        getMemRefDimSize(statesType, 0, adaptor.getStates(), rewriter, loc),
        getMemRefDimSize(xType, 0, adaptor.getX(), rewriter, loc),
        getMemRefDimSize(xType, 1, adaptor.getX(), rewriter, loc),
        createI64(rewriter, loc, xType.getDimSize(2)),
        createI64(rewriter, loc, xType.getDimSize(3)),
        createI64(rewriter, loc, bType.getDimSize(2)),
        createI64(rewriter, loc, statesType.getDimSize(3))};
    for (auto [value, descriptor] : {std::pair{op.getX(), adaptor.getX()},
                                     {op.getB(), adaptor.getB()},
                                     {op.getC(), adaptor.getC()}}) {
      Value data =
          extractMemRefDataPtr(descriptor, cast<MemRefType>(value.getType()),
                               getTypeConverter(), rewriter, loc);
      if (!data)
        return rewriter.notifyMatchFailure(op, "unsupported element type");
      MemRefDescriptor memref(descriptor);
      scalars.push_back(data);
      scalars.push_back(memref.stride(rewriter, loc, 0));
      scalars.push_back(memref.stride(rewriter, loc, 1));
    }
    // An optional operand's pointer, or null.
    auto optional = [&](Value operand, Value converted) -> Value {
      return operand ? extractContiguousMemRefPtr(converted, rewriter, loc)
                     : LLVM::ZeroOp::create(rewriter, loc, getPtrType())
                           .getResult();
    };
    const bool finalStates = op.getOutputs().size() == 2;
    scalars.push_back(optional(op.getSkip(), adaptor.getSkip()));
    scalars.push_back(optional(op.getDtBias(), adaptor.getDtBias()));
    scalars.push_back(
        optional(finalStates ? op.getOutputs()[1] : Value(),
                 finalStates ? adaptor.getOutputs()[1] : Value()));
    return callWrapper(op, kWrapSsmScan, adaptor.getCtx(),
                       {adaptor.getStates(), adaptor.getDt(), adaptor.getA(),
                        adaptor.getIds(), adaptor.getOutputs()[0]},
                       scalars, rewriter);
  }
};

/// The tokens are x's third extent, the channels its fourth.
struct SsmConvGgmlCacheOpLowering
    : public ConvertOpToLLVMPattern<SsmConvGgmlCacheOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SsmConvGgmlCacheOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto xType = cast<MemRefType>(op.getX().getType());
    const int64_t channels = xType.getDimSize(3);
    // A window's cache rows (0 without one).
    const int64_t stateRows =
        op.getWindow()
            ? cast<MemRefType>(op.getState().getType()).getNumElements() /
                  channels
            : 0;
    return callWrapper(
        op, kWrapSsmConvGgmlCache, adaptor.getCtx(),
        {adaptor.getX(), adaptor.getWeights(), adaptor.getState(),
         adaptor.getOutputs()[0], adaptor.getOutputs()[1],
         optionalPointer(op.getWindow(), adaptor.getWindow(), rewriter, loc)},
        {getMemRefDimSize(xType, 2, adaptor.getX(), rewriter, loc),
         createI64(rewriter, loc, channels),
         createI64(rewriter, loc, op.getKernelSize()),
         createI64(rewriter, loc, op.getActivation() == "silu" ? 1 : 0),
         optionalPointer(op.getBias(), adaptor.getBias(), rewriter, loc),
         createI64(rewriter, loc, stateRows)},
        rewriter);
  }
};

/// The norm's width (0 without one), as hip.set_rows and hip.head_norm_rope
/// hand it on.
Value normWidth(Value norm, ConversionPatternRewriter &rewriter, Location loc) {
  return createI64(rewriter, loc,
                   norm ? cast<MemRefType>(norm.getType()).getNumElements()
                        : 0);
}

/// T the rows', W their width, C the state's rows; the state's and the
/// indices' element sizes, and the head transform's knobs.
struct SetRowsOpLowering : public ConvertOpToLLVMPattern<SetRowsOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SetRowsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto rowsType = cast<MemRefType>(op.getRows().getType());
    auto outputType = cast<MemRefType>(op.getOutput().getType());
    auto indicesType = cast<MemRefType>(op.getIndices().getType());
    return callWrapper(
        op, kWrapSetRows, adaptor.getCtx(),
        {adaptor.getRows(), adaptor.getIndices(), adaptor.getDestination(),
         adaptor.getOutput()},
        {getMemRefDimSize(rowsType, 0, adaptor.getRows(), rewriter, loc),
         createI64(rewriter, loc, rowsType.getDimSize(1)),
         getMemRefDimSize(outputType, 0, adaptor.getOutput(), rewriter, loc),
         createI64(rewriter, loc, outputType.getElementType().isF16() ? 2 : 4),
         createI64(rewriter, loc,
                   indicesType.getElementType().isInteger(32) ? 4 : 8),
         optionalPointer(op.getCos(), adaptor.getCos(), rewriter, loc),
         optionalPointer(op.getSin(), adaptor.getSin(), rewriter, loc),
         optionalPointer(op.getNorm(), adaptor.getNorm(), rewriter, loc),
         normWidth(op.getNorm(), rewriter, loc),
         f32Constant(op.getEpsilonAttr(), rewriter, loc),
         createI64(rewriter, loc, op.getInterleaved()),
         createI64(rewriter, loc, op.getRopeHeads()),
         createI64(rewriter, loc, op.getRotaryDim())},
        rewriter);
  }
};

struct HeadNormRopeOpLowering : public ConvertOpToLLVMPattern<HeadNormRopeOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(HeadNormRopeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto rowsType = cast<MemRefType>(op.getRows().getType());
    return callWrapper(
        op, kWrapHeadNormRope, adaptor.getCtx(),
        {adaptor.getRows(), adaptor.getOutput()},
        {getMemRefDimSize(rowsType, 0, adaptor.getRows(), rewriter, loc),
         createI64(rewriter, loc, rowsType.getDimSize(1)),
         optionalPointer(op.getCos(), adaptor.getCos(), rewriter, loc),
         optionalPointer(op.getSin(), adaptor.getSin(), rewriter, loc),
         optionalPointer(op.getNorm(), adaptor.getNorm(), rewriter, loc),
         normWidth(op.getNorm(), rewriter, loc),
         f32Constant(op.getEpsilonAttr(), rewriter, loc),
         f32Constant(op.getScaleAttr(), rewriter, loc),
         createI64(rewriter, loc, op.getInterleaved()),
         createI64(rewriter, loc, op.getRopeHeads()),
         createI64(rewriter, loc, op.getRotaryDim())},
        rewriter);
  }
};

/// The tokens are the packed rows' third extent; a replay's pointers and the
/// step's inputs' are null when they are not given.
struct GatedDeltaNetGgmlPackedOpLowering
    : public ConvertOpToLLVMPattern<GatedDeltaNetGgmlPackedOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GatedDeltaNetGgmlPackedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto qkvType = cast<MemRefType>(op.getQkv().getType());
    SmallVector<Value> pointers = {
        adaptor.getQkv(),        adaptor.getAlpha(),     adaptor.getBeta(),
        adaptor.getDtBias(),     adaptor.getA(),         adaptor.getState(),
        adaptor.getOutputs()[0], adaptor.getOutputs()[1]};
    appendReplay(op.getReplay(), adaptor.getReplay(), pointers, rewriter, loc);
    // The step's inputs, or none.
    if (op.getOutputs().size() == 6) {
      llvm::append_range(pointers, adaptor.getOutputs().drop_front(2));
    } else {
      auto pointer = LLVM::LLVMPointerType::get(rewriter.getContext());
      for (int i = 0; i < 4; ++i)
        pointers.push_back(LLVM::ZeroOp::create(rewriter, loc, pointer));
    }
    return callWrapper(
        op, kWrapGatedDeltaNetGgmlPacked, adaptor.getCtx(), pointers,
        {getMemRefDimSize(qkvType, 2, adaptor.getQkv(), rewriter, loc),
         createI64(rewriter, loc, op.getHeadsQk()),
         createI64(rewriter, loc, op.getHeadsV()),
         createI64(rewriter, loc, op.getHeadSize()),
         LLVM::ConstantOp::create(rewriter, loc, rewriter.getF32Type(),
                                  op.getNormEpsilonAttr()),
         createI64(rewriter, loc, pendingTokens(op.getReplay())),
         createI64(rewriter, loc, op.getKeepReplayed() ? 1 : 0)},
        rewriter);
  }
};

/// Rows, cells, picks, and the scores', blocks' and extra cells' extents (0
/// for an absent one).
/// The tokens are q's second extent, the keys k's; the heads and width q's
/// last two, static.
struct LightningIndexerOpLowering
    : public ConvertOpToLLVMPattern<LightningIndexerOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(LightningIndexerOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto qType = cast<MemRefType>(op.getQ().getType());
    auto kType = cast<MemRefType>(op.getK().getType());
    auto maskType = cast<MemRefType>(op.getMask().getType());
    return callWrapper(
        op, kWrapLightningIndexer, adaptor.getCtx(),
        {adaptor.getQ(), adaptor.getK(), adaptor.getWeights(),
         adaptor.getMask(), adaptor.getOutput()},
        {getMemRefDimSize(qType, 1, adaptor.getQ(), rewriter, loc),
         createI64(rewriter, loc, qType.getDimSize(2)),
         createI64(rewriter, loc, qType.getDimSize(3)),
         getMemRefDimSize(kType, 1, adaptor.getK(), rewriter, loc),
         getMemRefDimSize(maskType, 2, adaptor.getMask(), rewriter, loc),
         createI64(rewriter, loc, kType.getElementType().isF16() ? 2 : 4),
         createI64(rewriter, loc, maskType.getElementType().isF16() ? 2 : 4)},
        rewriter);
  }
};

/// The rows are the input's leading extents folded; N and k the last of the
/// input's and the output's.
struct SelectTopKOpLowering : public ConvertOpToLLVMPattern<SelectTopKOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(SelectTopKOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto inputType = cast<MemRefType>(op.getInput().getType());
    auto outputType = cast<MemRefType>(op.getOutput().getType());
    const int64_t rank = inputType.getRank();
    Value rows = createI64(rewriter, loc, 1);
    for (int64_t dimension : llvm::seq<int64_t>(rank - 1))
      rows = LLVM::MulOp::create(rewriter, loc, rows,
                                 getMemRefDimSize(inputType, dimension,
                                                  adaptor.getInput(), rewriter,
                                                  loc));
    return callWrapper(op, kWrapSelectTopK, adaptor.getCtx(),
                       {adaptor.getInput(), adaptor.getOutput()},
                       {rows,
                        getMemRefDimSize(inputType, rank - 1,
                                         adaptor.getInput(), rewriter, loc),
                        getMemRefDimSize(outputType, rank - 1,
                                         adaptor.getOutput(), rewriter, loc)},
                       rewriter);
  }
};

struct TopKMaskOpLowering : public ConvertOpToLLVMPattern<TopKMaskOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TopKMaskOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto dimension = [&](Value value, Value descriptor, int64_t index) {
      if (!value)
        return createI64(rewriter, loc, 0);
      return getMemRefDimSize(cast<MemRefType>(value.getType()), index,
                              descriptor, rewriter, loc);
    };
    auto outputType = cast<MemRefType>(op.getOutput().getType());
    return callWrapper(
        op, kWrapTopKMask, adaptor.getCtx(),
        {adaptor.getMask(), adaptor.getTopK(), adaptor.getOutput()},
        {dimension(op.getOutput(), adaptor.getOutput(), 0),
         dimension(op.getOutput(), adaptor.getOutput(), 1),
         dimension(op.getMask(), adaptor.getMask(), 0),
         dimension(op.getTopK(), adaptor.getTopK(), 1),
         optionalPointer(op.getScore(), adaptor.getScore(), rewriter, loc),
         dimension(op.getScore(), adaptor.getScore(), 1),
         optionalPointer(op.getBlocks(), adaptor.getBlocks(), rewriter, loc),
         dimension(op.getBlocks(), adaptor.getBlocks(), 0),
         dimension(op.getBlocks(), adaptor.getBlocks(), 1),
         optionalPointer(op.getExtra(), adaptor.getExtra(), rewriter, loc),
         dimension(op.getExtra(), adaptor.getExtra(), 1),
         createI64(rewriter, loc, outputType.getElementType().isF16() ? 2 : 4)},
        rewriter);
  }
};

/// The rows are the logits' leading extents folded; the experts their last.
struct MoeRouteOpLowering : public ConvertOpToLLVMPattern<MoeRouteOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(MoeRouteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto logitsType = cast<MemRefType>(op.getLogits().getType());
    const int64_t rank = logitsType.getRank();
    Value rows = createI64(rewriter, loc, 1);
    for (int64_t dimension : llvm::seq<int64_t>(rank - 1))
      rows = LLVM::MulOp::create(rewriter, loc, rows,
                                 getMemRefDimSize(logitsType, dimension,
                                                  adaptor.getLogits(), rewriter,
                                                  loc));
    auto f32 = [&](FloatAttr value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, rewriter.getF32Type(),
                                      value);
    };
    return callWrapper(
        op, kWrapMoeRoute, adaptor.getCtx(),
        {adaptor.getLogits(), adaptor.getOutputs()[0], adaptor.getOutputs()[1]},
        {rows, createI64(rewriter, loc, logitsType.getDimSize(rank - 1)),
         createI64(rewriter, loc, op.getK()),
         createI64(rewriter, loc,
                   op.getGate() == "softmax"   ? HIP_MOE_ROUTE_GATE_SOFTMAX
                   : op.getGate() == "sigmoid" ? HIP_MOE_ROUTE_GATE_SIGMOID
                                               : HIP_MOE_ROUTE_GATE_NONE),
         f32(op.getDenominatorFloorAttr()),
         createI64(rewriter, loc, op.getDelayedSoftmax() ? 1 : 0),
         f32(op.getScaleAttr()),
         createI64(rewriter, loc, op.getAdditiveFloor() ? 1 : 0),
         // (The bias is the sigmoid gate's only.)
         op.getBias()
             ? extractContiguousMemRefPtr(adaptor.getBias(), rewriter, loc)
             : LLVM::ZeroOp::create(rewriter, loc, getPtrType()).getResult()},
        rewriter);
  }
};

/// The output's extents, the offset and strides, and the elements' bytes.
struct StridedGatherOpLowering
    : public ConvertOpToLLVMPattern<StridedGatherOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(StridedGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto outputType = cast<MemRefType>(op.getOutput().getType());
    SmallVector<Value> scalars{
        createI64(rewriter, loc,
                  outputType.getElementType().getIntOrFloatBitWidth() / 8)};
    for (Value extent :
         getDimensions(outputType, adaptor.getOutput(), rewriter, loc))
      scalars.push_back(extent);
    scalars.push_back(adaptor.getOffset());
    for (Value stride : adaptor.getStrides())
      scalars.push_back(stride);
    return callWrapper(op, kWrapStridedGather, adaptor.getCtx(),
                       {adaptor.getSource(), adaptor.getOutput()}, scalars,
                       rewriter);
  }
};

// The cache shape gives C, G and D; the query B, S and H; the mask's batch is
// 1 or B. The mask's and the output's S go along for the wrapper to check
// against the query's. Without max_visible the bound is 0: none.
struct TokenMajorGqaOpLowering
    : public ConvertOpToLLVMPattern<TokenMajorGqaOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TokenMajorGqaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto queryType = cast<MemRefType>(op.getQuery().getType());
    auto keyType = cast<MemRefType>(op.getKeyCache().getType());
    auto valueType = cast<MemRefType>(op.getValueCache().getType());
    auto maskType = cast<MemRefType>(op.getMask().getType());
    auto outputType = cast<MemRefType>(op.getOutput().getType());
    Value writtenRows = op.getWrittenRows();
    Value writtenRowsPointer =
        writtenRows
            ? extractContiguousMemRefPtr(adaptor.getWrittenRows(), rewriter,
                                         loc)
            : LLVM::ZeroOp::create(rewriter, loc, getPtrType()).getResult();
    Value writtenRowCount =
        writtenRows
            ? getMemRefDimSize(cast<MemRefType>(writtenRows.getType()), 3,
                               adaptor.getWrittenRows(), rewriter, loc)
            : createI64(rewriter, loc, 0);
    Value sinksPointer =
        op.getSinks()
            ? extractContiguousMemRefPtr(adaptor.getSinks(), rewriter, loc)
            : LLVM::ZeroOp::create(rewriter, loc, getPtrType()).getResult();
    auto dim = [&](MemRefType type, unsigned dimension, Value descriptor) {
      return getMemRefDimSize(type, dimension, descriptor, rewriter, loc);
    };
    return callWrapper(
        op, kWrapTokenMajorGqa, adaptor.getCtx(),
        {adaptor.getQuery(), adaptor.getKeyCache(), adaptor.getValueCache(),
         adaptor.getMask(), adaptor.getOutput()},
        {dim(queryType, 0, adaptor.getQuery()),
         dim(queryType, 1, adaptor.getQuery()),
         dim(queryType, 2, adaptor.getQuery()),
         dim(keyType, 2, adaptor.getKeyCache()),
         dim(keyType, 1, adaptor.getKeyCache()),
         dim(queryType, 3, adaptor.getQuery()),
         dim(outputType, 3, adaptor.getOutput()),
         dim(valueType, 3, adaptor.getValueCache()),
         dim(maskType, 0, adaptor.getMask()),
         dim(maskType, 2, adaptor.getMask()),
         dim(outputType, 1, adaptor.getOutput()),
         LLVM::ConstantOp::create(rewriter, loc, rewriter.getF32Type(),
                                  op.getScaleAttr()),
         writtenRowsPointer, writtenRowCount, sinksPointer,
         op.getMaxVisible() ? adaptor.getMaxVisible()
                            : createI64(rewriter, loc, 0)},
        rewriter);
  }
};

} // namespace

void populateKQuantLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns) {
  patterns
      .add<GatedDeltaNetGgmlPackedOpLowering, LightningIndexerOpLowering,
           SelectTopKOpLowering, TopKMaskOpLowering, SsmConvGgmlCacheOpLowering,
           SetRowsOpLowering, HeadNormRopeOpLowering>(converter);
  patterns
      .add<QuantizeQ8_1OpLowering, SkipRmsNormQ8_1OpLowering,
           KQuantMatmulOpLowering, KQuantMatmulQ8_1OpLowering,
           PrefetchOpLowering, KQuantSwigluQ8_1OpLowering, MoeRouteOpLowering,
           KQuantMulMatIdQ8_1OpLowering, KQuantMulMatIdSwigluQ8_1OpLowering,
           KQuantMulMatIdWeightedSumQ8_1OpLowering, KQuantGetRowsOpLowering,
           GatedDeltaNetGgmlOpLowering, GatedDeltaNetGgmlCacheOpLowering,
           StridedGatherOpLowering, SsmScanOpLowering, TokenMajorGqaOpLowering>(
          converter);
  patterns.add<QuantizeQ8_1RowScaledOpLowering, KQuantMatmulQ8_1PartsOpLowering,
               RmsNormQ8_1OpLowering, RowProgramOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
