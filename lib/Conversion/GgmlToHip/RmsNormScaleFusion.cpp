/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- RmsNormScaleFusion.cpp - GGML RMS scale fusion ------------*- C++
//-*-===//

#include "GgmlToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

static bool haveEquivalentShape(Value lhs, Value rhs) {
  auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
  auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
  if (!lhsType || !rhsType || lhsType != rhsType)
    return false;

  for (int64_t dimension = 0; dimension < lhsType.getRank(); ++dimension) {
    if (!haveEquivalentGgmlDimensionExtent(lhs, dimension, rhs, dimension))
      return false;
  }
  return true;
}

/// A gamma of [1, 1, 1, H], or [1, 1, G, H] for a grouped norm whose rows
/// cycle through the G groups (Mamba-2's per-group output norm).
static bool isExactRmsGamma(Value gamma, int64_t groups, int64_t hiddenSize) {
  auto type = dyn_cast<RankedTensorType>(gamma.getType());
  return type && type.getRank() == 4 && type.getElementType().isF32() &&
         type.getDimSize(0) == 1 && type.getDimSize(1) == 1 &&
         (type.getDimSize(2) == 1 ||
          (!ShapedType::isDynamic(groups) && type.getDimSize(2) == groups)) &&
         type.getDimSize(3) == hiddenSize;
}

/// Fold the exact GGML representation
///
///   scaled = mul(rms_norm(input), gamma)
///
/// into hip.rms_norm(input, gamma). GGML RMS_NORM is unscaled, while the HIP
/// operation applies its scale in the normalization kernel. Restricting gamma
/// to [1, 1, 1, H] makes the GGML broadcast exactly the HIP per-feature scale.
struct FuseRmsNormScale final : OpRewritePattern<ggml::MulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::MulOp op,
                                PatternRewriter &rewriter) const override {
    auto lhsRms = op.getLhs().getDefiningOp<ggml::RmsNormOp>();
    auto rhsRms = op.getRhs().getDefiningOp<ggml::RmsNormOp>();
    if (static_cast<bool>(lhsRms) == static_cast<bool>(rhsRms)) {
      return rewriter.notifyMatchFailure(
          op, "requires exactly one RMS_NORM operand");
    }

    ggml::RmsNormOp rms = lhsRms ? lhsRms : rhsRms;
    Value gamma = lhsRms ? op.getRhs() : op.getLhs();
    if (!rms->hasOneUse()) {
      return rewriter.notifyMatchFailure(
          op, "requires an exclusively consumed RMS_NORM result");
    }

    auto inputType = dyn_cast<RankedTensorType>(rms.getInput().getType());
    auto normalizedType = dyn_cast<RankedTensorType>(rms.getResult().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!inputType || !normalizedType || !resultType ||
        inputType.getRank() != 4 || normalizedType.getRank() != 4 ||
        resultType.getRank() != 4 || !inputType.getElementType().isF32() ||
        !normalizedType.getElementType().isF32() ||
        !resultType.getElementType().isF32() || inputType != normalizedType ||
        normalizedType != resultType) {
      return rewriter.notifyMatchFailure(
          op, "requires matching rank-4 f32 input, normalized, and result "
              "tensors");
    }

    const int64_t hiddenSize = normalizedType.getDimSize(3);
    const int64_t groups = normalizedType.getDimSize(2);
    if (ShapedType::isDynamic(hiddenSize) || hiddenSize <= 0 ||
        !isExactRmsGamma(gamma, groups, hiddenSize)) {
      return rewriter.notifyMatchFailure(
          op, "requires exact rank-4 [1,1,1,H] or [1,1,G,H] f32 gamma");
    }
    const int64_t gammaRows =
        cast<RankedTensorType>(gamma.getType()).getDimSize(2);
    if (!haveEquivalentShape(rms.getInput(), rms.getResult()) ||
        !haveEquivalentShape(rms.getResult(), op.getResult())) {
      return rewriter.notifyMatchFailure(
          op, "requires shape-preserving GGML provenance");
    }

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();

    // A grouped gamma is hip.rms_norm's [G, H] scale, row r taking group
    // r % G.
    Value gammaVector =
        gammaRows == 1
            ? Value(tensor::CollapseShapeOp::create(
                  rewriter, op.getLoc(),
                  RankedTensorType::get({hiddenSize}, rewriter.getF32Type()),
                  gamma, SmallVector<ReassociationIndices>{{0, 1, 2, 3}}))
            : Value(tensor::CollapseShapeOp::create(
                  rewriter, op.getLoc(),
                  RankedTensorType::get({gammaRows, hiddenSize},
                                        rewriter.getF32Type()),
                  gamma, SmallVector<ReassociationIndices>{{0, 1, 2}, {3}}));
    Value init = createGgmlEmptyTensor(rewriter, op.getLoc(), resultType,
                                       rms.getInput());
    if (!init)
      return failure();

    auto fused = hip::RmsNormOp::create(
        rewriter, op.getLoc(), *context, rms.getInput(), gammaVector, init,
        rewriter.getI64IntegerAttr(-1), rms.getEpsilonAttr(),
        rewriter.getI64IntegerAttr(1));
    copyGgmlResultProvenanceAttrs(op, fused);

    rewriter.replaceOp(op, fused.getResultTensors());
    rewriter.eraseOp(rms);
    return success();
  }
};

/// An RMS norm by a constant (llama.cpp's L2 norm of a gated delta rule's
/// query and key: rms_norm(x) * 1/sqrt(n)), or by nothing: hip.rms_norm with
/// a gamma of that constant.
static LogicalResult rmsNormByConstant(Operation *op, ggml::RmsNormOp rms,
                                       float scale, PatternRewriter &rewriter) {
  auto type = dyn_cast<RankedTensorType>(rms.getResult().getType());
  if (!type || type.getRank() != 4 || !type.getElementType().isF32() ||
      rms.getInput().getType() != type || op->getResult(0).getType() != type)
    return rewriter.notifyMatchFailure(op, "requires matching rank-4 f32 "
                                           "input and result tensors");
  const int64_t hiddenSize = type.getDimSize(3);
  if (ShapedType::isDynamic(hiddenSize) || hiddenSize <= 0)
    return rewriter.notifyMatchFailure(op, "requires a static row width");
  if (!haveEquivalentShape(rms.getInput(), rms.getResult()) ||
      !haveEquivalentShape(rms.getResult(), op->getResult(0)))
    return rewriter.notifyMatchFailure(
        op, "requires shape-preserving GGML provenance");
  FailureOr<Value> context = getHipContext(op, rewriter);
  if (failed(context))
    return failure();
  const Location loc = op->getLoc();
  auto gammaType = RankedTensorType::get({hiddenSize}, rewriter.getF32Type());
  Value gamma = hip::ConstantOp::create(
      rewriter, loc, gammaType,
      DenseElementsAttr::get(gammaType, rewriter.getF32FloatAttr(scale)));
  Value init = createGgmlEmptyTensor(rewriter, loc, type, rms.getInput());
  if (!init)
    return failure();
  auto lowered = hip::RmsNormOp::create(
      rewriter, loc, *context, rms.getInput(), gamma, init,
      rewriter.getI64IntegerAttr(-1), rms.getEpsilonAttr(),
      rewriter.getI64IntegerAttr(1));
  copyGgmlResultProvenanceAttrs(op, lowered);
  rewriter.replaceOp(op, lowered.getResultTensors());
  if (op != rms.getOperation())
    rewriter.eraseOp(rms);
  return success();
}

struct FuseRmsNormConstantScale final : OpRewritePattern<ggml::ScaleOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::ScaleOp op,
                                PatternRewriter &rewriter) const override {
    auto rms = op.getInput().getDefiningOp<ggml::RmsNormOp>();
    if (!rms || !rms->hasOneUse() || op.getBias().convertToDouble() != 0.0)
      return rewriter.notifyMatchFailure(
          op, "requires an exclusively consumed RMS_NORM and no bias");
    return rmsNormByConstant(op, rms, op.getScale().convertToFloat(), rewriter);
  }
};

/// An RMS norm nothing scales.
struct RmsNormToHip final : OpRewritePattern<ggml::RmsNormOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::RmsNormOp op,
                                PatternRewriter &rewriter) const override {
    return rmsNormByConstant(op, op, 1.0f, rewriter);
  }
};

/// hip.layer_norm(input, scale[, bias]) over GGML dimension zero (the last
/// tensor axis): GGML NORM's mean and variance, then the scale and bias a
/// model applies as MUL and ADD. `scale` and `bias` are [H] f32.
static Value createLayerNorm(PatternRewriter &rewriter, Operation *op,
                             Value context, ggml::NormOp norm, Value scale,
                             Value bias, RankedTensorType resultType) {
  Value init = createGgmlEmptyTensor(rewriter, op->getLoc(), resultType,
                                     norm.getInput());
  if (!init)
    return Value();
  SmallVector<Value> operands{context, norm.getInput(), scale};
  if (bias)
    operands.push_back(bias);
  operands.push_back(init);
  // hip.layer_norm's segments: ctx, input, scale, the optional bias, outputs.
  OperationState state(op->getLoc(), hip::LayerNormOp::getOperationName());
  state.addOperands(operands);
  state.addTypes(resultType);
  state.addAttribute("axis", rewriter.getI64IntegerAttr(-1));
  state.addAttribute("epsilon", norm.getEpsilonAttr());
  state.addAttribute("stash_type", rewriter.getI64IntegerAttr(1));
  state.addAttribute("operand_segment_sizes",
                     rewriter.getDenseI32ArrayAttr({1, 1, 1, bias ? 1 : 0, 1}));
  Operation *layerNorm = rewriter.create(state);
  copyGgmlResultProvenanceAttrs(op, layerNorm);
  return layerNorm->getResult(0);
}

/// The row width of a NORM the rewrites below can fold: rank-4 f32 input and
/// result of one shape, a static row, and shape-preserving provenance.
static std::optional<int64_t> foldableNormWidth(ggml::NormOp norm,
                                                Value result) {
  auto type = dyn_cast<RankedTensorType>(norm.getResult().getType());
  if (!type || type.getRank() != 4 || !type.getElementType().isF32() ||
      norm.getInput().getType() != type || result.getType() != type)
    return std::nullopt;
  const int64_t width = type.getDimSize(3);
  if (ShapedType::isDynamic(width) || width <= 0 ||
      !haveEquivalentShape(norm.getInput(), norm.getResult()) ||
      !haveEquivalentShape(norm.getResult(), result))
    return std::nullopt;
  return width;
}

/// A [1, 1, 1, H] f32 operand of GGML's broadcast, read as hip.layer_norm's
/// [H] scale or bias; null when it is not one.
static Value perFeatureVector(PatternRewriter &rewriter, Location loc,
                              Value operand, int64_t width) {
  if (!isExactRmsGamma(operand, /*groups=*/1, width) ||
      cast<RankedTensorType>(operand.getType()).getDimSize(2) != 1)
    return Value();
  return tensor::CollapseShapeOp::create(
      rewriter, loc, RankedTensorType::get({width}, rewriter.getF32Type()),
      operand, SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
}

/// The NORM a MUL scales, and the scale: one operand is an exclusively used
/// NORM, the other a per-feature vector.
static std::optional<std::pair<ggml::NormOp, Value>>
scaledNorm(ggml::MulOp mul) {
  auto lhs = mul.getLhs().getDefiningOp<ggml::NormOp>();
  auto rhs = mul.getRhs().getDefiningOp<ggml::NormOp>();
  if (static_cast<bool>(lhs) == static_cast<bool>(rhs))
    return std::nullopt;
  ggml::NormOp norm = lhs ? lhs : rhs;
  if (!norm->hasOneUse())
    return std::nullopt;
  return std::make_pair(norm, lhs ? mul.getRhs() : mul.getLhs());
}

/// Fold GGML's affine layer norm,
///
///   add(mul(norm(x), scale), bias)
///
/// into hip.layer_norm(x, scale, bias). The scale and bias must be exact
/// [1, 1, 1, H] f32 vectors, so that GGML's broadcast is the per-feature
/// affine part; the NORM and the MUL must have no other readers.
struct FuseNormScaleBias final : OpRewritePattern<ggml::AddOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::AddOp op,
                                PatternRewriter &rewriter) const override {
    auto lhsMul = op.getLhs().getDefiningOp<ggml::MulOp>();
    auto rhsMul = op.getRhs().getDefiningOp<ggml::MulOp>();
    std::optional<std::pair<ggml::NormOp, Value>> lhs =
        lhsMul ? scaledNorm(lhsMul) : std::nullopt;
    std::optional<std::pair<ggml::NormOp, Value>> rhs =
        rhsMul ? scaledNorm(rhsMul) : std::nullopt;
    if (static_cast<bool>(lhs) == static_cast<bool>(rhs))
      return rewriter.notifyMatchFailure(
          op, "requires exactly one scaled NORM operand");
    ggml::MulOp mul = lhs ? lhsMul : rhsMul;
    auto [norm, scale] = lhs ? *lhs : *rhs;
    Value bias = lhs ? op.getRhs() : op.getLhs();
    if (!mul->hasOneUse())
      return rewriter.notifyMatchFailure(op, "requires an exclusive MUL");
    std::optional<int64_t> width = foldableNormWidth(norm, op.getResult());
    if (!width || !haveEquivalentShape(mul.getResult(), op.getResult()))
      return rewriter.notifyMatchFailure(
          op, "requires a shape-preserving rank-4 f32 NORM");
    const Location loc = op.getLoc();
    if (!isExactRmsGamma(scale, 1, *width) || !isExactRmsGamma(bias, 1, *width))
      return rewriter.notifyMatchFailure(
          op, "requires [1,1,1,H] f32 scale and bias");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    Value scaleVector = perFeatureVector(rewriter, loc, scale, *width);
    Value biasVector = perFeatureVector(rewriter, loc, bias, *width);
    Value fused =
        createLayerNorm(rewriter, op, *context, norm, scaleVector, biasVector,
                        cast<RankedTensorType>(op.getResult().getType()));
    if (!fused)
      return failure();
    rewriter.replaceOp(op, fused);
    rewriter.eraseOp(mul);
    rewriter.eraseOp(norm);
    return success();
  }
};

/// Fold mul(norm(x), scale) into hip.layer_norm(x, scale), unless an ADD of a
/// bias reads it (FuseNormScaleBias folds that one whole).
struct FuseNormScale final : OpRewritePattern<ggml::MulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::MulOp op,
                                PatternRewriter &rewriter) const override {
    std::optional<std::pair<ggml::NormOp, Value>> scaled = scaledNorm(op);
    if (!scaled)
      return rewriter.notifyMatchFailure(
          op, "requires one exclusively used NORM operand");
    auto [norm, scale] = *scaled;
    if (op->hasOneUse() && isa<ggml::AddOp>(*op->getUsers().begin()))
      return rewriter.notifyMatchFailure(
          op, "an ADD of a bias reads it: the whole affine norm folds there");
    std::optional<int64_t> width = foldableNormWidth(norm, op.getResult());
    if (!width || !isExactRmsGamma(scale, 1, *width))
      return rewriter.notifyMatchFailure(
          op, "requires a shape-preserving rank-4 f32 NORM and [1,1,1,H] "
              "f32 scale");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    Value scaleVector = perFeatureVector(rewriter, op.getLoc(), scale, *width);
    Value fused =
        createLayerNorm(rewriter, op, *context, norm, scaleVector, Value(),
                        cast<RankedTensorType>(op.getResult().getType()));
    if (!fused)
      return failure();
    rewriter.replaceOp(op, fused);
    rewriter.eraseOp(norm);
    return success();
  }
};

/// A NORM nothing scales: hip.layer_norm with a scale of ones.
struct NormToHip final : OpRewritePattern<ggml::NormOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::NormOp op,
                                PatternRewriter &rewriter) const override {
    std::optional<int64_t> width = foldableNormWidth(op, op.getResult());
    if (!width)
      return op.emitOpError("HIP lowering requires a shape-preserving rank-4 "
                            "f32 NORM with a static row");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    auto scaleType = RankedTensorType::get({*width}, rewriter.getF32Type());
    Value ones = hip::ConstantOp::create(
        rewriter, op.getLoc(), scaleType,
        DenseElementsAttr::get(scaleType, rewriter.getF32FloatAttr(1.0f)));
    Value lowered =
        createLayerNorm(rewriter, op, *context, op, ones, Value(),
                        cast<RankedTensorType>(op.getResult().getType()));
    if (!lowered)
      return failure();
    rewriter.replaceOp(op, lowered);
    return success();
  }
};

} // namespace

void populateGgmlRmsNormScaleFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseRmsNormScale, FuseRmsNormConstantScale, FuseNormScaleBias,
               FuseNormScale>(patterns.getContext());
}

void populateGgmlRmsNormConversionPatterns(RewritePatternSet &patterns) {
  patterns.add<RmsNormToHip, NormToHip>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
