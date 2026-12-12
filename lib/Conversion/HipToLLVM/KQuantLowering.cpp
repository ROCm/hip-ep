/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip.quantize_q8_1, hip.skip_rms_norm_q8_1, hip.kquant_matmul,
// hip.kquant_matmul_q8_1, hip.kquant_swiglu_q8_1 and the routed
// hip.kquant_mul_mat_id_* to their runtime wrappers
// (lib/Runtime/real/kquant.cpp). Row-major operands go as bare pointers; the
// leading dimensions are folded into a batch count.

#include "HipToLLVMUtils.h"

#include "hip/Dialect/Hip/IR/HipKQuant.h"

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

/// Calls `name`, which takes the runtime state, `pointers` operands' data and
/// then `scalars`; a failure leaves the graph when the module asks for it.
LogicalResult callWrapper(Operation *op, StringRef name, Value ctx,
                          ValueRange pointers, ValueRange scalars,
                          ConversionPatternRewriter &rewriter) {
  Location loc = op->getLoc();
  ModuleOp module = op->getParentOfType<ModuleOp>();
  auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  SmallVector<Value> arguments = {ctx};
  SmallVector<Type> parameterTypes = {ptrType};
  for (Value pointer : pointers) {
    arguments.push_back(extractContiguousMemRefPtr(pointer, rewriter, loc));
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
    return callWrapper(op, kWrapQuantizeQ8_1, adaptor.getCtx(),
                       {adaptor.getActivation(), adaptor.getOutput()},
                       {rows, createI64(rewriter, loc, op.getK()), batch},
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
    return callWrapper(op, kWrapSkipRmsNormQ8_1, adaptor.getCtx(),
                       {adaptor.getInput(), adaptor.getSkip(),
                        adaptor.getGamma(), adaptor.getOutputs()[0],
                        adaptor.getOutputs()[1]},
                       scalars, rewriter);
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
    return callWrapper(op, kWrapKQuantMatmulQ8_1, adaptor.getCtx(),
                       {adaptor.getQuantizedActivation(),
                        adaptor.getPackedWeights(), adaptor.getOutput()},
                       {rows, createI64(rewriter, loc, op.getN()),
                        createI64(rewriter, loc, op.getK()), batch,
                        createFormatId(rewriter, loc, op.getFormat())},
                       rewriter);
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
    scalars.push_back(
        getMemRefDimSize(cast<MemRefType>(op.getGateWeights().getType()), 0,
                         adaptor.getGateWeights(), rewriter, loc));
    scalars.push_back(
        getMemRefDimSize(cast<MemRefType>(op.getUpWeights().getType()), 0,
                         adaptor.getUpWeights(), rewriter, loc));
    scalars.append(outputDimensions.begin(), outputDimensions.begin() + 3);
    scalars.push_back(createI64(rewriter, loc, op.getK()));
    scalars.push_back(createI64(rewriter, loc, op.getN()));
    scalars.push_back(createFormatId(rewriter, loc, op.getGateFormat()));
    scalars.push_back(createFormatId(rewriter, loc, op.getUpFormat()));
    return callWrapper(op, kWrapKQuantSwigluQ8_1, adaptor.getCtx(),
                       {adaptor.getQuantizedActivation(),
                        adaptor.getGateWeights(), adaptor.getUpWeights(),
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
    scalars.append({createI64(rewriter, loc, op.getExpertCount()),
                    createI64(rewriter, loc, op.getN()),
                    createI64(rewriter, loc, op.getK()),
                    createFormatId(rewriter, loc, op.getFormat())});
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
    scalars.append({createI64(rewriter, loc, op.getExpertCount()),
                    createI64(rewriter, loc, op.getN()),
                    createI64(rewriter, loc, op.getK()),
                    createFormatId(rewriter, loc, op.getGateFormat()),
                    createFormatId(rewriter, loc, op.getUpFormat())});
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
         createFormatId(rewriter, loc, op.getFormat())},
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
// against the query's.
struct TokenMajorGqaOpLowering
    : public ConvertOpToLLVMPattern<TokenMajorGqaOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TokenMajorGqaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto queryType = cast<MemRefType>(op.getQuery().getType());
    auto keyType = cast<MemRefType>(op.getKeyCache().getType());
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
         dim(maskType, 0, adaptor.getMask()),
         dim(maskType, 2, adaptor.getMask()),
         dim(outputType, 1, adaptor.getOutput()),
         LLVM::ConstantOp::create(rewriter, loc, rewriter.getF32Type(),
                                  op.getScaleAttr()),
         writtenRowsPointer, writtenRowCount},
        rewriter);
  }
};

} // namespace

void populateKQuantLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns) {
  patterns.add<
      QuantizeQ8_1OpLowering, SkipRmsNormQ8_1OpLowering, KQuantMatmulOpLowering,
      KQuantMatmulQ8_1OpLowering, KQuantSwigluQ8_1OpLowering,
      KQuantMulMatIdQ8_1OpLowering, KQuantMulMatIdSwigluQ8_1OpLowering,
      KQuantMulMatIdWeightedSumQ8_1OpLowering, LightningIndexerOpLowering,
      SelectTopKOpLowering, TopKMaskOpLowering, StridedGatherOpLowering,
      TokenMajorGqaOpLowering>(converter);
}

} // namespace hip
} // namespace mlir
