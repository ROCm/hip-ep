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
static bool isExactRmsGamma(Value gamma, int64_t groups, int64_t hiddenSize,
                            Type elementType) {
  auto type = dyn_cast<RankedTensorType>(gamma.getType());
  return type && type.getRank() == 4 && type.getElementType() == elementType &&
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
        resultType.getRank() != 4 ||
        !(inputType.getElementType().isF32() ||
          inputType.getElementType().isF16()) ||
        inputType != normalizedType || normalizedType != resultType) {
      return rewriter.notifyMatchFailure(
          op, "requires matching rank-4 f32 input, normalized, and result "
              "tensors");
    }

    const int64_t hiddenSize = normalizedType.getDimSize(3);
    const int64_t groups = normalizedType.getDimSize(2);
    if (ShapedType::isDynamic(hiddenSize) || hiddenSize <= 0 ||
        !isExactRmsGamma(gamma, groups, hiddenSize,
                         inputType.getElementType())) {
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
                  RankedTensorType::get({hiddenSize},
                                        inputType.getElementType()),
                  gamma, SmallVector<ReassociationIndices>{{0, 1, 2, 3}}))
            : Value(tensor::CollapseShapeOp::create(
                  rewriter, op.getLoc(),
                  RankedTensorType::get({gammaRows, hiddenSize},
                                        inputType.getElementType()),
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
  if (!type || type.getRank() != 4 ||
      !(type.getElementType().isF32() || type.getElementType().isF16()) ||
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
  APFloat gammaValue(scale);
  if (type.getElementType().isF16()) {
    bool losesInfo = false;
    gammaValue.convert(APFloat::IEEEhalf(), APFloat::rmNearestTiesToEven,
                       &losesInfo);
    if (losesInfo)
      return rewriter.notifyMatchFailure(
          op, "scale is not exactly representable in f16");
  }
  auto gammaType = RankedTensorType::get({hiddenSize}, type.getElementType());
  Value gamma = hip::ConstantOp::create(
      rewriter, loc, gammaType,
      DenseElementsAttr::get(
          gammaType, FloatAttr::get(type.getElementType(), gammaValue)));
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

/// A row vector [1, 1, 1, H] f32 (a layer norm's scale or bias), as [H].
static Value rowVector(PatternRewriter &rewriter, Location loc, Value value,
                       int64_t width) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getRank() != 4 || !type.getElementType().isF32() ||
      type.getDimSize(0) != 1 || type.getDimSize(1) != 1 ||
      type.getDimSize(2) != 1 || type.getDimSize(3) != width)
    return {};
  return tensor::CollapseShapeOp::create(
      rewriter, loc, RankedTensorType::get({width}, rewriter.getF32Type()),
      value, SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
}

/// GGML's NORM, scaled and shifted by what follows it when that is a row
/// vector each (`scale`, `bias`, either null), as one hip.layer_norm - the
/// ONNX LayerNormalization the execution provider runs.
static LogicalResult layerNorm(Operation *op, ggml::NormOp norm, Value scale,
                               Value bias, PatternRewriter &rewriter) {
  auto type = dyn_cast<RankedTensorType>(norm.getResult().getType());
  if (!type || type.getRank() != 4 || !type.getElementType().isF32() ||
      norm.getInput().getType() != type || op->getResult(0).getType() != type)
    return rewriter.notifyMatchFailure(op, "requires matching rank-4 f32 "
                                           "input and result tensors");
  const int64_t width = type.getDimSize(3);
  if (ShapedType::isDynamic(width) || width <= 0)
    return rewriter.notifyMatchFailure(op, "requires a static row width");
  if (!haveEquivalentShape(norm.getInput(), norm.getResult()) ||
      !haveEquivalentShape(norm.getResult(), op->getResult(0)))
    return rewriter.notifyMatchFailure(
        op, "requires shape-preserving GGML provenance");
  const Location loc = op->getLoc();
  Value scaleVector = scale ? rowVector(rewriter, loc, scale, width) : Value();
  Value biasVector = bias ? rowVector(rewriter, loc, bias, width) : Value();
  if ((scale && !scaleVector) || (bias && !biasVector))
    return rewriter.notifyMatchFailure(op, "requires [1, 1, 1, H] f32 scale "
                                           "and bias");
  FailureOr<Value> context = getHipContext(op, rewriter);
  if (failed(context))
    return failure();
  if (!scaleVector) {
    auto onesType = RankedTensorType::get({width}, rewriter.getF32Type());
    scaleVector = hip::ConstantOp::create(
        rewriter, loc, onesType,
        DenseElementsAttr::get(onesType, rewriter.getF32FloatAttr(1.0f)));
  }
  Value init = createGgmlEmptyTensor(rewriter, loc, type, norm.getInput());
  if (!init)
    return failure();
  auto lowered = hip::LayerNormOp::create(
      rewriter, loc, TypeRange{type}, *context, norm.getInput(), scaleVector,
      biasVector, ValueRange{init}, rewriter.getI64IntegerAttr(-1),
      norm.getEpsilonAttr(), rewriter.getI64IntegerAttr(1),
      /*qdq_input_scale=*/nullptr, /*qdq_input_zp=*/nullptr,
      /*qdq_output_scale=*/nullptr, /*qdq_output_zp=*/nullptr);
  copyGgmlResultProvenanceAttrs(op, lowered);
  rewriter.replaceOp(op, lowered.getResultTensors());
  if (op != norm.getOperation() && norm->use_empty())
    rewriter.eraseOp(norm);
  return success();
}

/// The NORM operand of `mul` and the other one, when one alone is a NORM
/// nothing else reads.
static std::pair<ggml::NormOp, Value> scaledNorm(ggml::MulOp mul) {
  auto lhs = mul.getLhs().getDefiningOp<ggml::NormOp>();
  auto rhs = mul.getRhs().getDefiningOp<ggml::NormOp>();
  if (static_cast<bool>(lhs) == static_cast<bool>(rhs))
    return {};
  ggml::NormOp norm = lhs ? lhs : rhs;
  if (!norm->hasOneUse())
    return {};
  return {norm, lhs ? mul.getRhs() : mul.getLhs()};
}

/// add(mul(norm(x), scale), bias): one hip.layer_norm.
struct FuseLayerNormBias final : OpRewritePattern<ggml::AddOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::AddOp op,
                                PatternRewriter &rewriter) const override {
    for (auto [product, bias] : {std::pair{op.getLhs(), op.getRhs()},
                                 std::pair{op.getRhs(), op.getLhs()}}) {
      auto mul = product.getDefiningOp<ggml::MulOp>();
      if (!mul || !mul->hasOneUse())
        continue;
      auto [norm, scale] = scaledNorm(mul);
      if (!norm || failed(layerNorm(op, norm, scale, bias, rewriter)))
        continue;
      if (mul->use_empty())
        rewriter.eraseOp(mul);
      if (norm->use_empty())
        rewriter.eraseOp(norm);
      return success();
    }
    return rewriter.notifyMatchFailure(op, "is no scaled layer norm's bias");
  }
};

/// mul(norm(x), scale), unless a bias follows (FuseLayerNormBias).
struct FuseLayerNormScale final : OpRewritePattern<ggml::MulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::MulOp op,
                                PatternRewriter &rewriter) const override {
    auto [norm, scale] = scaledNorm(op);
    if (!norm)
      return rewriter.notifyMatchFailure(op, "is no scaled layer norm");
    if (op->hasOneUse() && isa<ggml::AddOp>(*op->getUsers().begin()))
      return rewriter.notifyMatchFailure(op, "a bias follows");
    return layerNorm(op, norm, scale, Value(), rewriter);
  }
};

/// A layer norm nothing scales.
struct NormToHip final : OpRewritePattern<ggml::NormOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::NormOp op,
                                PatternRewriter &rewriter) const override {
    return layerNorm(op, op, Value(), Value(), rewriter);
  }
};

} // namespace

void populateGgmlRmsNormScaleFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseRmsNormScale, FuseRmsNormConstantScale, FuseLayerNormBias,
               FuseLayerNormScale>(patterns.getContext());
}

void populateGgmlRmsNormConversionPatterns(RewritePatternSet &patterns) {
  patterns.add<RmsNormToHip, NormToHip>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
