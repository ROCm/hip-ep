/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The gate and up K-quant projections of one Q8_1 activation feeding
// hip.swiglu, or hip.gelu and hip.mul (GEGLU), as hip.kquant_swiglu_q8_1, and
// the experts' gate and up projections of one routed activation, as
// hip.kquant_mul_mat_id_swiglu_q8_1; a projection read in column ranges as a
// projection of each range's rows, which those fusions then see.

#include "GgmlToHipUtils.h"
#include "hip/ggml_q40_runtime_abi.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace hip {
namespace {

/// Whether `value` holds whole rows of K values in `format`, rows
/// `rowOffset` to `rowOffset + n` among them.
static bool hasSupportedPackedWeight(Value value, int64_t n, int64_t k,
                                     StringRef format, int64_t rowOffset = 0) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getRank() != 1 || !type.hasStaticShape() ||
      !type.getElementType().isUnsignedInteger(8))
    return false;
  std::optional<kquant::Format> packedFormat = kquant::parseFormat(format);
  std::optional<int64_t> bytes =
      packedFormat ? kquant::getPackedBytes(*packedFormat, n, k) : std::nullopt;
  if (!bytes)
    return false;
  const int64_t rowBytes = *bytes / n;
  return rowOffset >= 0 && type.getNumElements() % rowBytes == 0 &&
         type.getNumElements() / rowBytes >= rowOffset + n;
}

/// Whether the projections' formats have a fused kernel.
static bool isSupportedFormatPair(StringRef gateFormat, StringRef upFormat) {
  std::optional<kquant::Format> gate = kquant::parseFormat(gateFormat);
  std::optional<kquant::Format> up = kquant::parseFormat(upFormat);
  return gate && up && kquant::isSwiGluFormatPair(*gate, *up);
}

static LogicalResult
collectShapeOnlyUses(Value value, Operation *consumer,
                     SmallVectorImpl<tensor::DimOp> &shapeUses,
                     unsigned consumerInputNumber, PatternRewriter &rewriter) {
  Operation *swiglu = consumer;
  for (OpOperand &use : value.getUses()) {
    if (use.getOwner() == consumer &&
        use.getOperandNumber() == consumerInputNumber)
      continue;
    auto dim = dyn_cast<tensor::DimOp>(use.getOwner());
    if (!dim || dim.getSource() != value ||
        !getConstantIntValue(dim.getIndex())) {
      return rewriter.notifyMatchFailure(
          swiglu, "projection results may have only constant-index "
                  "tensor.dim uses in addition to SwiGLU");
    }
    const int64_t dimension = *getConstantIntValue(dim.getIndex());
    if (dimension < 0 || dimension >= 4) {
      return rewriter.notifyMatchFailure(
          swiglu, "projection tensor.dim index is outside rank four");
    }
    shapeUses.push_back(dim);
  }
  return success();
}

static void retargetShapeUses(PatternRewriter &rewriter,
                              ArrayRef<tensor::DimOp> shapeUses,
                              Value quantizedActivation, int64_t n) {
  for (tensor::DimOp dim : shapeUses) {
    const int64_t dimension = *getConstantIntValue(dim.getIndex());
    if (dimension < 3) {
      rewriter.modifyOpInPlace(
          dim, [&] { dim.getSourceMutable().assign(quantizedActivation); });
      continue;
    }
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(dim);
    Value constant = arith::ConstantIndexOp::create(rewriter, dim.getLoc(), n);
    rewriter.replaceOp(dim, constant);
  }
}

/// Whether `size`, a slice's extent of `source`'s `dimension`, is all of it.
static bool spansDimension(OpFoldResult size, Value source, int64_t dimension) {
  auto type = cast<RankedTensorType>(source.getType());
  if (std::optional<int64_t> extent = getConstantIntValue(size))
    return !type.isDynamicDim(dimension) &&
           *extent == type.getDimSize(dimension);
  auto dim = dyn_cast_or_null<tensor::DimOp>(
      dyn_cast<Value>(size) ? dyn_cast<Value>(size).getDefiningOp() : nullptr);
  return dim && dim.getSource() == source &&
         getConstantIntValue(dim.getIndex()) == dimension;
}

/// Whether `product` ([D0, D1, M, n]) is read only in static column ranges
/// of whole rows, other than by its extents: `slices` those ranges.
static bool readInColumnSlices(Value product, int64_t n,
                               SmallVectorImpl<tensor::ExtractSliceOp> &slices,
                               SmallVectorImpl<tensor::DimOp> &shapeUses) {
  for (OpOperand &use : product.getUses()) {
    if (auto dim = dyn_cast<tensor::DimOp>(use.getOwner())) {
      std::optional<int64_t> index = getConstantIntValue(dim.getIndex());
      if (!index || *index < 0 || *index >= 4)
        return false;
      shapeUses.push_back(dim);
      continue;
    }
    auto slice = dyn_cast<tensor::ExtractSliceOp>(use.getOwner());
    // A slice may drop unit dimensions, but not the columns.
    if (!slice || slice.getSourceType().getRank() != 4 ||
        !slice.hasUnitStride() || slice.getDroppedDims().test(3))
      return false;
    SmallVector<OpFoldResult> offsets = slice.getMixedOffsets();
    SmallVector<OpFoldResult> sizes = slice.getMixedSizes();
    for (int64_t dimension : llvm::seq<int64_t>(3)) {
      if (getConstantIntValue(offsets[dimension]) != 0 ||
          !spansDimension(sizes[dimension], product, dimension))
        return false;
    }
    std::optional<int64_t> offset = getConstantIntValue(offsets[3]);
    std::optional<int64_t> size = getConstantIntValue(sizes[3]);
    if (!offset || !size || *offset < 0 || *size <= 0 || *offset + *size > n ||
        *size == n)
      return false;
    slices.push_back(slice);
  }
  return !slices.empty();
}

/// A packed projection of an F32 activation read only in column ranges, as a
/// projection of its Q8_1 blocks, which SliceKQuantProjection then splits.
struct PrepareSlicedKQuantProjection final : OpRewritePattern<KQuantMatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(KQuantMatmulOp matmul,
                                PatternRewriter &rewriter) const override {
    if (matmul->hasAttr(HIP_GGML_Q40_MATMUL_NBITS_ATTR))
      return failure();
    if (matmul.getResultTensors().size() != 1)
      return rewriter.notifyMatchFailure(matmul, "requires one result");
    Value result = matmul.getResultTensors().front();
    auto activationType =
        dyn_cast<RankedTensorType>(matmul.getActivation().getType());
    const int64_t k = matmul.getK();
    int64_t q8RowBytes = 0;
    SmallVector<tensor::ExtractSliceOp> slices;
    SmallVector<tensor::DimOp> shapeUses;
    if (!activationType || activationType.getRank() != 4 ||
        !activationType.getElementType().isF32() || k <= 0 ||
        k % kquant::kQ8_1BlockElements != 0 ||
        llvm::MulOverflow(k / kquant::kQ8_1BlockElements,
                          kquant::kQ8_1BlockBytes, q8RowBytes) ||
        !readInColumnSlices(result, matmul.getN(), slices, shapeUses))
      return rewriter.notifyMatchFailure(
          matmul, "requires an F32 activation and column slices of the "
                  "product");

    SmallVector<int64_t> q8Shape(activationType.getShape());
    q8Shape.back() = q8RowBytes;
    auto q8Type = RankedTensorType::get(
        q8Shape, rewriter.getIntegerType(8, /*isSigned=*/false));
    Value q8Init = createGgmlEmptyTensor(rewriter, matmul.getLoc(), q8Type,
                                         matmul.getActivation());
    if (!q8Init)
      return failure();
    Value quantized = QuantizeQ8_1Op::create(
                          rewriter, matmul.getLoc(), matmul.getCtx(),
                          matmul.getActivation(), q8Init, matmul.getKAttr())
                          .getResultTensors()
                          .front();
    auto prepared = KQuantMatmulQ8_1Op::create(
        rewriter, matmul.getLoc(), matmul.getCtx(), quantized,
        matmul.getPackedWeights(), /*activation_values=*/Value(),
        matmul.getOutput(),
        /*quantized_output=*/Value(), matmul.getKAttr(), matmul.getNAttr(),
        matmul.getFormatAttr());
    rewriter.replaceOp(matmul, prepared.getResultTensors());
    return success();
  }
};

/// A projection's product scaled by one constant and read only in column
/// ranges (Qwen4's hyper-connection down-and-inject product, scaled by the
/// streams' count) as the ranges of the product scaled: the product is then
/// read only in column ranges, which SliceKQuantProjection splits.
struct SliceScaledProjection final : OpRewritePattern<MulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(MulOp mul,
                                PatternRewriter &rewriter) const override {
    Value product = mul.getLhs();
    auto scale = mul.getRhs().getDefiningOp<ConstantOp>();
    auto scaleType = dyn_cast<RankedTensorType>(mul.getRhs().getType());
    auto productType = dyn_cast<RankedTensorType>(product.getType());
    if (!product.getDefiningOp<KQuantMatmulQ8_1Op>() || !scale || !scaleType ||
        scaleType.getNumElements() != 1 || !productType ||
        productType.getRank() != 4 || mul.getResultTensors().size() != 1 ||
        mul.getResultTensors().front().getType() != productType)
      return rewriter.notifyMatchFailure(
          mul, "requires a projection's product times one constant");
    Value scaled = mul.getResultTensors().front();
    SmallVector<tensor::ExtractSliceOp> slices;
    SmallVector<tensor::DimOp> shapeUses;
    if (!readInColumnSlices(scaled, productType.getShape().back(), slices,
                            shapeUses))
      return rewriter.notifyMatchFailure(mul, "requires column slices");

    for (tensor::ExtractSliceOp slice : slices) {
      rewriter.setInsertionPoint(slice);
      const Location loc = slice.getLoc();
      Value range = tensor::ExtractSliceOp::create(
          rewriter, loc, product, slice.getMixedOffsets(),
          slice.getMixedSizes(), slice.getMixedStrides());
      auto rangeType = cast<RankedTensorType>(range.getType());
      Value init = createGgmlEmptyTensor(rewriter, loc, rangeType, range);
      if (!init)
        return failure();
      Value part =
          MulOp::create(rewriter, loc, mul.getCtx(), range, mul.getRhs(), init)
              .getResultTensors()
              .front();
      if (slice.getType() != rangeType) {
        std::optional<SmallVector<ReassociationIndices>> reassociation =
            getReassociationIndicesForCollapse(rangeType.getShape(),
                                               slice.getType().getShape());
        if (!reassociation)
          return failure();
        part = tensor::CollapseShapeOp::create(rewriter, loc, slice.getType(),
                                               part, *reassociation);
      }
      rewriter.replaceOp(slice, part);
    }
    for (tensor::DimOp dim : shapeUses)
      rewriter.modifyOpInPlace(dim,
                               [&] { dim.getSourceMutable().assign(product); });
    rewriter.eraseOp(mul);
    return success();
  }
};

/// A packed projection read only in column ranges (a fused QKV or gate-up
/// projection's parts) as a projection of each range's weight rows: the rows
/// are the weight's bytes in order, so each part reads its slice of them in
/// place and no part of the product is copied out.
struct SliceKQuantProjection final : OpRewritePattern<KQuantMatmulQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(KQuantMatmulQ8_1Op matmul,
                                PatternRewriter &rewriter) const override {
    if (matmul.getResultTensors().size() != 1)
      return rewriter.notifyMatchFailure(matmul, "requires one result");
    Value result = matmul.getResultTensors().front();
    auto resultType = dyn_cast<RankedTensorType>(result.getType());
    auto weightType =
        dyn_cast<RankedTensorType>(matmul.getPackedWeights().getType());
    std::optional<kquant::Format> format =
        kquant::parseFormat(matmul.getFormat());
    const int64_t n = matmul.getN();
    std::optional<int64_t> rowBytes =
        format ? kquant::getPackedBytes(*format, 1, matmul.getK())
               : std::nullopt;
    if (!resultType || resultType.getRank() != 4 || !weightType ||
        weightType.getRank() != 1 || !weightType.hasStaticShape() || !rowBytes)
      return rewriter.notifyMatchFailure(
          matmul, "requires a rank-4 product of a packed weight");

    SmallVector<tensor::ExtractSliceOp> slices;
    SmallVector<tensor::DimOp> shapeUses;
    if (!readInColumnSlices(result, n, slices, shapeUses))
      return rewriter.notifyMatchFailure(
          matmul, "requires every use to be a static slice of columns");

    Value activation = matmul.getQuantizedActivation();
    for (tensor::ExtractSliceOp slice : slices) {
      const int64_t offset = *getConstantIntValue(slice.getMixedOffsets()[3]);
      const int64_t size = *getConstantIntValue(slice.getMixedSizes()[3]);
      rewriter.setInsertionPoint(slice);
      SmallVector<int64_t> partShape(resultType.getShape());
      partShape.back() = size;
      auto partType = RankedTensorType::get(partShape, rewriter.getF32Type());
      Value init =
          createGgmlEmptyTensor(rewriter, slice.getLoc(), partType, activation);
      if (!init)
        return failure();
      Value part =
          KQuantMatmulQ8_1Op::create(
              rewriter, slice.getLoc(), matmul.getCtx(), activation,
              matmul.getPackedWeights(), /*activation_values=*/Value(), init,
              /*quantized_output=*/Value(), matmul.getKAttr(),
              rewriter.getI64IntegerAttr(size), matmul.getFormatAttr(),
              rewriter.getI64IntegerAttr(matmul.getRowOffset() + offset))
              .getResultTensors()
              .front();
      if (slice.getType() != partType) {
        std::optional<SmallVector<ReassociationIndices>> reassociation =
            getReassociationIndicesForCollapse(partType.getShape(),
                                               slice.getType().getShape());
        if (!reassociation)
          return failure();
        part = tensor::CollapseShapeOp::create(
            rewriter, slice.getLoc(), slice.getType(), part, *reassociation);
      }
      rewriter.replaceOp(slice, part);
    }
    retargetShapeUses(rewriter, shapeUses, activation, n);
    rewriter.eraseOp(matmul);
    return success();
  }
};

/// Fuse two packed projections of one prepared Q8_1 activation, the gate's
/// through `activation`, into hip.kquant_swiglu_q8_1 replacing `root`. The
/// gate product feeds `gateUser` (the root, or the activation op `activated`
/// whose result the root multiplies) and the up product the root.
static LogicalResult fuseGatedProjections(
    PatternRewriter &rewriter, Operation *root, Value ctx, Value gateProduct,
    Operation *gateUser, unsigned gateUserOperand, Value upProduct,
    unsigned upOperand, Value output, StringRef activation,
    Operation *activated = nullptr, unsigned activatedOperand = 0) {
  auto gate = gateProduct.getDefiningOp<KQuantMatmulQ8_1Op>();
  auto up = upProduct.getDefiningOp<KQuantMatmulQ8_1Op>();
  if (!gate || !up || gate == up || gate.getResultTensors().size() != 1 ||
      up.getResultTensors().size() != 1) {
    return rewriter.notifyMatchFailure(
        root, "requires two distinct prepared-Q8 matmul producers");
  }
  if (gate.getCtx() != ctx || up.getCtx() != ctx ||
      gate.getQuantizedActivation() != up.getQuantizedActivation()) {
    return rewriter.notifyMatchFailure(
        root, "requires one context and prepared-Q8 value");
  }
  if (gate.getK() != up.getK() || gate.getN() != up.getN()) {
    return rewriter.notifyMatchFailure(
        root, "requires matching K and N projection dimensions");
  }

  Value gateResult = gate.getResultTensors().front();
  Value upResult = up.getResultTensors().front();
  auto q8Type =
      dyn_cast<RankedTensorType>(gate.getQuantizedActivation().getType());
  auto gateType = dyn_cast<RankedTensorType>(gateResult.getType());
  auto upType = dyn_cast<RankedTensorType>(upResult.getType());
  auto outputType = dyn_cast<RankedTensorType>(root->getResult(0).getType());
  if (!q8Type || !gateType || !upType || !outputType || q8Type.getRank() != 4 ||
      gateType.getRank() != 4 ||
      !q8Type.getElementType().isUnsignedInteger(8) ||
      !gateType.getElementType().isF32() || upType != gateType ||
      outputType != gateType ||
      (activated && activated->getResult(0).getType() != gateType)) {
    return rewriter.notifyMatchFailure(
        root, "requires matching rank-4 f32 projection and output shapes");
  }

  const int64_t k = gate.getK();
  const int64_t n = gate.getN();
  int64_t q8RowBytes = 0;
  if (k <= 0 || k % kquant::kQ8_1BlockElements != 0 || n <= 0 ||
      llvm::MulOverflow(k / kquant::kQ8_1BlockElements, kquant::kQ8_1BlockBytes,
                        q8RowBytes) ||
      q8Type.getDimSize(3) != q8RowBytes || gateType.getDimSize(3) != n) {
    return rewriter.notifyMatchFailure(
        root, "requires valid Q8_1 and projection dimensions");
  }
  for (int64_t dimension : llvm::seq<int64_t>(3)) {
    if (q8Type.getDimSize(dimension) != gateType.getDimSize(dimension)) {
      return rewriter.notifyMatchFailure(
          root, "requires matching prepared-Q8 and output prefixes");
    }
  }
  if (!isSupportedFormatPair(gate.getFormat(), up.getFormat()) ||
      !hasSupportedPackedWeight(gate.getPackedWeights(), n, k, gate.getFormat(),
                                gate.getRowOffset()) ||
      !hasSupportedPackedWeight(up.getPackedWeights(), n, k, up.getFormat(),
                                up.getRowOffset())) {
    return rewriter.notifyMatchFailure(
        root, "requires supported packed formats and exact byte counts");
  }
  if (gate.getOutput().getType() != gateType ||
      up.getOutput().getType() != upType || output.getType() != outputType ||
      output == gateResult || output == upResult ||
      (activated && output == activated->getResult(0))) {
    return rewriter.notifyMatchFailure(
        root, "requires output init types to match their results");
  }

  SmallVector<tensor::DimOp> shapeUses;
  if (failed(collectShapeOnlyUses(gateResult, gateUser, shapeUses,
                                  gateUserOperand, rewriter)) ||
      failed(collectShapeOnlyUses(upResult, root, shapeUses, upOperand,
                                  rewriter)) ||
      (activated &&
       failed(collectShapeOnlyUses(activated->getResult(0), root, shapeUses,
                                   activatedOperand, rewriter))))
    return failure();

  auto fused = KQuantSwigluQ8_1Op::create(
      rewriter, root->getLoc(), ctx, gate.getQuantizedActivation(),
      gate.getPackedWeights(), up.getPackedWeights(), output,
      /*quantized_output=*/Value(), gate.getKAttr(), gate.getNAttr(),
      gate.getFormatAttr(), up.getFormatAttr(),
      rewriter.getStringAttr(activation), gate.getRowOffsetAttr(),
      up.getRowOffsetAttr());
  for (NamedAttribute attribute : root->getAttrs()) {
    if (attribute.getName().getValue().starts_with("ggml."))
      fused->setAttr(attribute.getName(), attribute.getValue());
  }

  retargetShapeUses(rewriter, shapeUses, gate.getQuantizedActivation(), n);
  rewriter.replaceOp(root, fused.getResultTensors());
  if (activated)
    rewriter.eraseOp(activated);
  rewriter.eraseOp(gate);
  rewriter.eraseOp(up);
  return success();
}

/// Fuse two packed projections feeding a plain F32 hip.swiglu. This runs
/// after GGML conversion, when shared Q8 preparation is explicit in SSA.
struct FuseKQuantSwiGlu final : OpRewritePattern<SwigluOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SwigluOp swiglu,
                                PatternRewriter &rewriter) const override {
    if (swiglu.getResultTensors().size() != 1 || swiglu.isClamped() ||
        swiglu.getPromoteActivation())
      return rewriter.notifyMatchFailure(swiglu,
                                         "requires one plain SwiGLU result");
    return fuseGatedProjections(
        rewriter, swiglu, swiglu.getCtx(), swiglu.getGate(), swiglu,
        swiglu.getGateMutable().getOperandNumber(), swiglu.getUp(),
        swiglu.getUpMutable().getOperandNumber(), swiglu.getOutput(), "silu");
  }
};

/// GEGLU: hip.gelu's tanh form of one packed projection times another, as
/// GGML's GEGLU converts.
struct FuseKQuantGeGlu final : OpRewritePattern<hip::MulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(hip::MulOp mul,
                                PatternRewriter &rewriter) const override {
    if (mul.getResultTensors().size() != 1)
      return rewriter.notifyMatchFailure(mul, "requires one result");
    auto gelu = mul.getLhs().getDefiningOp<GeluOp>();
    if (!gelu || gelu.getResultTensors().size() != 1 ||
        gelu.getApproximate() != "tanh" || gelu.getCtx() != mul.getCtx())
      return rewriter.notifyMatchFailure(
          mul, "requires the tanh GELU of a projection as the left operand");
    return fuseGatedProjections(
        rewriter, mul, mul.getCtx(), gelu.getInput(), gelu,
        gelu.getInputMutable().getOperandNumber(), mul.getRhs(),
        mul.getRhsMutable().getOperandNumber(), mul.getOutput(), "gelu_tanh",
        gelu, mul.getLhsMutable().getOperandNumber());
  }
};

static void retargetRoutedShapeUses(PatternRewriter &rewriter,
                                    ArrayRef<tensor::DimOp> shapeUses,
                                    Value quantizedActivation, Value expertIds,
                                    int64_t n) {
  for (tensor::DimOp dim : shapeUses) {
    const int64_t dimension = *getConstantIntValue(dim.getIndex());
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(dim);
    Value replacement;
    if (dimension < 2) {
      replacement = tensor::DimOp::create(rewriter, dim.getLoc(),
                                          quantizedActivation, dimension);
    } else if (dimension == 2) {
      replacement = tensor::DimOp::create(rewriter, dim.getLoc(), expertIds, 3);
    } else {
      replacement = arith::ConstantIndexOp::create(rewriter, dim.getLoc(), n);
    }
    rewriter.replaceOp(dim, replacement);
  }
}

/// The experts' gate and up projections of one routed Q8_1 activation, by
/// the same expert ids and with their biases if any, feeding hip.swiglu,
/// plain or clamped (gpt-oss's).
struct FuseKQuantMulMatIdSwiGlu final : OpRewritePattern<SwigluOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SwigluOp swiglu,
                                PatternRewriter &rewriter) const override {
    if (swiglu.getResultTensors().size() != 1 || swiglu.getPromoteActivation())
      return rewriter.notifyMatchFailure(swiglu,
                                         "requires one unpromoted SwiGLU "
                                         "result");
    auto gate = swiglu.getGate().getDefiningOp<KQuantMulMatIdQ8_1Op>();
    auto up = swiglu.getUp().getDefiningOp<KQuantMulMatIdQ8_1Op>();
    if (!gate || !up || gate == up || gate.getResultTensors().size() != 1 ||
        up.getResultTensors().size() != 1)
      return rewriter.notifyMatchFailure(
          swiglu, "requires two distinct expert-indexed packed projections");
    if (gate.getCtx() != swiglu.getCtx() || up.getCtx() != swiglu.getCtx() ||
        gate.getQuantizedActivation() != up.getQuantizedActivation() ||
        gate.getExpertIds() != up.getExpertIds() || gate.getK() != up.getK() ||
        gate.getN() != up.getN() ||
        gate.getExpertCount() != up.getExpertCount())
      return rewriter.notifyMatchFailure(
          swiglu, "requires a shared activation, expert ids and dimensions");

    Value gateResult = gate.getResultTensors().front();
    Value upResult = up.getResultTensors().front();
    auto gateType = cast<RankedTensorType>(gateResult.getType());
    auto outputType =
        cast<RankedTensorType>(swiglu.getResultTensors().front().getType());
    const int64_t k = gate.getK();
    const int64_t n = gate.getN();
    int64_t rows = 0;
    if (upResult.getType() != gateType || outputType != gateType ||
        llvm::MulOverflow(static_cast<int64_t>(gate.getExpertCount()), n,
                          rows) ||
        !isSupportedFormatPair(gate.getFormat(), up.getFormat()) ||
        !hasSupportedPackedWeight(gate.getPackedWeights(), rows, k,
                                  gate.getFormat()) ||
        !hasSupportedPackedWeight(up.getPackedWeights(), rows, k,
                                  up.getFormat()) ||
        gate.getOutput().getType() != gateType ||
        up.getOutput().getType() != gateType ||
        swiglu.getOutput().getType() != outputType ||
        swiglu.getOutput() == gateResult || swiglu.getOutput() == upResult)
      return rewriter.notifyMatchFailure(
          swiglu, "requires supported routed packed-weight geometry");

    SmallVector<tensor::DimOp> gateShapeUses;
    SmallVector<tensor::DimOp> upShapeUses;
    if (failed(collectShapeOnlyUses(gateResult, swiglu, gateShapeUses,
                                    /*swigluInputNumber=*/1, rewriter)) ||
        failed(collectShapeOnlyUses(upResult, swiglu, upShapeUses,
                                    /*swigluInputNumber=*/2, rewriter)))
      return failure();

    auto fused = KQuantMulMatIdSwigluQ8_1Op::create(
        rewriter, swiglu.getLoc(), swiglu.getCtx(),
        gate.getQuantizedActivation(), gate.getPackedWeights(),
        up.getPackedWeights(), gate.getExpertIds(), gate.getBias(),
        up.getBias(), swiglu.getOutput(), /*quantized_output=*/Value(),
        gate.getKAttr(), gate.getNAttr(), gate.getExpertCountAttr(),
        gate.getFormatAttr(), up.getFormatAttr(),
        swiglu.getActivationAlphaAttr(), swiglu.getActivationBetaAttr(),
        swiglu.getSwigluLimitAttr());
    for (NamedAttribute attribute : swiglu->getAttrs()) {
      if (attribute.getName().getValue().starts_with("ggml."))
        fused->setAttr(attribute.getName(), attribute.getValue());
    }
    retargetRoutedShapeUses(rewriter, gateShapeUses,
                            gate.getQuantizedActivation(), gate.getExpertIds(),
                            n);
    retargetRoutedShapeUses(rewriter, upShapeUses,
                            gate.getQuantizedActivation(), gate.getExpertIds(),
                            n);
    rewriter.replaceOp(swiglu, fused.getResultTensors());
    rewriter.eraseOp(gate);
    rewriter.eraseOp(up);
    return success();
  }
};

/// A routed product's columns [offset, offset + size) of every row, as
/// `value` reads them: through the reshapes and the slice GGML's view of a
/// fused gate-up product's half makes - [1, T, S, size] of [1, T, S, N].
struct RoutedColumns {
  KQuantMulMatIdQ8_1Op product;
  int64_t offset = 0;
  int64_t size = 0;
};

static std::optional<RoutedColumns> routedColumns(Value value) {
  auto valueType = dyn_cast<RankedTensorType>(value.getType());
  if (!valueType || valueType.getRank() != 4)
    return std::nullopt;
  auto expand = value.getDefiningOp<tensor::ExpandShapeOp>();
  auto slice = expand ? expand.getSrc().getDefiningOp<tensor::ExtractSliceOp>()
                      : tensor::ExtractSliceOp{};
  if (!slice || slice.getSourceType().getRank() != 2 ||
      !slice.hasUnitStride() || slice.getType().getRank() != 2)
    return std::nullopt;
  auto rows = slice.getSource().getDefiningOp<tensor::ExpandShapeOp>();
  auto flat = rows ? rows.getSrc().getDefiningOp<tensor::CollapseShapeOp>()
                   : tensor::CollapseShapeOp{};
  auto product = flat ? flat.getSrc().getDefiningOp<KQuantMulMatIdQ8_1Op>()
                      : KQuantMulMatIdQ8_1Op{};
  if (!product || product->getNumResults() != 1 ||
      product.getQuantizedOutput() || product.getBias())
    return std::nullopt;
  auto productType = cast<RankedTensorType>(product->getResult(0).getType());
  const int64_t n = product.getN();
  // Every row ([T * S, N] of the product's values in order), the columns
  // static.
  std::optional<int64_t> rowOffset =
      getConstantIntValue(slice.getMixedOffsets()[0]);
  std::optional<int64_t> offset =
      getConstantIntValue(slice.getMixedOffsets()[1]);
  std::optional<int64_t> size = getConstantIntValue(slice.getMixedSizes()[1]);
  if (productType.getRank() != 4 || rows.getResultType().getRank() != 2 ||
      rows.getResultType().getDimSize(1) != n || rowOffset != 0 || !offset ||
      !size || *size <= 0 || *offset < 0 || *offset + *size > n ||
      valueType.getDimSize(3) != *size ||
      valueType.getDimSize(2) != productType.getDimSize(2) ||
      valueType.getDimSize(0) != 1 || productType.getDimSize(0) != 1)
    return std::nullopt;
  // The slice spans the rows: the same extent as the reshaped rows.
  OpFoldResult sliceRows = slice.getMixedSizes()[0];
  auto sliceRowsValue = dyn_cast<Value>(sliceRows);
  SmallVector<OpFoldResult> rowSizes = rows.getMixedOutputShape();
  auto rowSizesValue = dyn_cast<Value>(rowSizes[0]);
  const bool spans =
      (getConstantIntValue(sliceRows) &&
       getConstantIntValue(sliceRows) == getConstantIntValue(rowSizes[0])) ||
      (sliceRowsValue && rowSizesValue &&
       (sliceRowsValue == rowSizesValue ||
        OperationEquivalence::isEquivalentTo(
            sliceRowsValue.getDefiningOp(), rowSizesValue.getDefiningOp(),
            OperationEquivalence::exactValueMatch, nullptr,
            OperationEquivalence::IgnoreLocations)));
  if (!spans)
    return std::nullopt;
  return RoutedColumns{product, *offset, *size};
}

/// The GLU of a fused gate-up weight's routed product's halves (GGML's view
/// of each half of a GATE_UP_EXPS product): one routed GLU whose gate and up
/// rows are the weight's at their offsets.
static LogicalResult fuseRoutedHalves(PatternRewriter &rewriter,
                                      Operation *root, Value context,
                                      Value gateHalf, Value upHalf,
                                      Value output, StringRef activation,
                                      FloatAttr alpha, FloatAttr beta,
                                      FloatAttr limit) {
  std::optional<RoutedColumns> gate = routedColumns(gateHalf);
  std::optional<RoutedColumns> up = routedColumns(upHalf);
  if (!gate || !up || gate->product != up->product || gate->size != up->size ||
      gate->product.getCtx() != context ||
      output.getType() != root->getResult(0).getType())
    return rewriter.notifyMatchFailure(root, "requires a fused routed "
                                             "product's two halves");
  KQuantMulMatIdQ8_1Op product = gate->product;
  auto fused = KQuantMulMatIdSwigluQ8_1Op::create(
      rewriter, root->getLoc(), context, product.getQuantizedActivation(),
      product.getPackedWeights(), product.getPackedWeights(),
      product.getExpertIds(), /*gate_bias=*/Value(), /*up_bias=*/Value(),
      output, /*quantized_output=*/Value(), product.getKAttr(),
      rewriter.getI64IntegerAttr(gate->size), product.getExpertCountAttr(),
      product.getFormatAttr(), product.getFormatAttr(), alpha, beta, limit,
      /*quantized_rows=*/rewriter.getI64IntegerAttr(0),
      rewriter.getStringAttr(activation), product.getNAttr(),
      rewriter.getI64IntegerAttr(gate->offset),
      rewriter.getI64IntegerAttr(up->offset));
  for (NamedAttribute attribute : root->getAttrs())
    if (attribute.getName().getValue().starts_with("ggml."))
      fused->setAttr(attribute.getName(), attribute.getValue());
  // The product and its views, read by nothing else now, are left dead.
  rewriter.replaceOp(root, fused.getResultTensors());
  return success();
}

/// SwiGLU of a fused routed product's halves.
struct FuseKQuantMulMatIdFusedSwiGlu final : OpRewritePattern<SwigluOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SwigluOp swiglu,
                                PatternRewriter &rewriter) const override {
    if (swiglu.getResultTensors().size() != 1 || swiglu.getPromoteActivation())
      return failure();
    return fuseRoutedHalves(
        rewriter, swiglu, swiglu.getCtx(), swiglu.getGate(), swiglu.getUp(),
        swiglu.getOutput(), "silu", swiglu.getActivationAlphaAttr(),
        swiglu.getActivationBetaAttr(), swiglu.getSwigluLimitAttr());
  }
};

/// GEGLU (GELU's tanh form of the gate, times up) of a fused routed
/// product's halves.
struct FuseKQuantMulMatIdFusedGeGlu final : OpRewritePattern<hip::MulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(hip::MulOp mul,
                                PatternRewriter &rewriter) const override {
    auto gelu = mul.getLhs().getDefiningOp<GeluOp>();
    if (mul.getResultTensors().size() != 1 || !gelu ||
        gelu.getResultTensors().size() != 1 ||
        gelu.getApproximate() != "tanh" || !mul.getLhs().hasOneUse() ||
        mul.getLhs().getType() != mul.getRhs().getType())
      return failure();
    Builder b(mul.getContext());
    return fuseRoutedHalves(rewriter, mul, mul.getCtx(), gelu.getInput(),
                            mul.getRhs(), mul.getOutput(), "gelu_tanh",
                            b.getF32FloatAttr(1.0f), b.getF32FloatAttr(0.0f),
                            b.getF32FloatAttr(0.0f));
  }
};

} // namespace

void populateHipKQuantSwiGluFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<PrepareSlicedKQuantProjection, SliceScaledProjection,
               SliceKQuantProjection, FuseKQuantSwiGlu, FuseKQuantGeGlu,
               FuseKQuantMulMatIdSwiGlu, FuseKQuantMulMatIdFusedSwiGlu,
               FuseKQuantMulMatIdFusedGeGlu>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
