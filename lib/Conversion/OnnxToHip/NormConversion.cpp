/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Norm conversions (ONNX -> HIP dialect).
//
// All Norm-family operators live here so they share helpers and so the file
// layout makes it obvious where to plug in future variants.
//
// Currently implemented:
//   - onnx.Custom(SimplifiedLayerNormalization)         -> hip.rms_norm
//   - onnx.RMSNormalization (standard, opset 23+)       -> hip.rms_norm
//   - onnx.Custom(BranchwiseRMSNorm, com.microsoft)     -> hip.rms_norm
//   - onnx.Custom(GatedRMSNorm, com.microsoft)          -> hip.gated_rms_norm
//   - onnx.Custom(EngramGate, com.microsoft)            -> hip.engram_gate
//   - onnx.Custom(SkipSimplifiedLayerNormalization)     -> hip.skip_rms_norm
//   - onnx.Custom(SkipLayerNormalization)               -> hip.skip_layer_norm
//                                                          (or add +
//                                                          layer_norm)
//   - onnx.Custom(EmbedLayerNormalization)              -> gather + add +
//   layer_norm
//   - onnx.LayerNormalization (standard, opset 17+)     -> hip.layer_norm
//   - onnx.InstanceNormalization                        -> hip.instance_norm
//   - onnx.BatchNormalization (inference)               -> hip.batch_norm
//   - onnx.Custom(GroupNorm, com.microsoft)             -> hip.group_norm
//   - onnx.GroupNormalization (per-channel, opset 21)   -> hip.group_norm
//   - Relu / LeakyRelu / Add over a single-use InstanceNormalization or
//     GroupNorm                                         -> hip.group_norm
//     with a fused activation and residual
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

//===----------------------------------------------------------------------===//
// Shared helpers
//===----------------------------------------------------------------------===//

/// Returns \p op's operand at \p idx if it exists and is not a NoneType,
/// otherwise nullptr. Useful for extracting ONNX optional inputs (which appear
/// either as missing operands or as values with `none` type).
inline mlir::Value getOptionalOperand(mlir::Operation *op, size_t idx) {
  if (idx >= op->getNumOperands())
    return nullptr;
  mlir::Value v = op->getOperand(idx);
  if (mlir::isa<mlir::NoneType>(v.getType()))
    return nullptr;
  return v;
}

/// Returns \p op's result at \p idx if it exists and is not a NoneType,
/// otherwise nullptr. Mirror of getOptionalOperand for results.
inline mlir::Value getOptionalResult(mlir::Operation *op, unsigned idx) {
  if (idx >= op->getNumResults())
    return nullptr;
  mlir::Value v = op->getResult(idx);
  if (mlir::isa<mlir::NoneType>(v.getType()))
    return nullptr;
  return v;
}

/// onnx.Custom(SimplifiedLayerNormalization) -> hip.rms_norm
struct SimplifiedLayerNormToHip : public mlir::RewritePattern {
  SimplifiedLayerNormToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult SimplifiedLayerNormToHip::matchAndRewrite(
    mlir::Operation *op, mlir::PatternRewriter &rewriter) const {
  // Check if this is SimplifiedLayerNormalization
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr ||
      funcNameAttr.getValue() != "SimplifiedLayerNormalization")
    return rewriter.notifyMatchFailure(
        op, "not a SimplifiedLayerNormalization operation");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();

  // Check operands (should be 2: input and scale)
  if (op->getNumOperands() != 2)
    return rewriter.notifyMatchFailure(
        op, "expected 2 operands for SimplifiedLayerNormalization");

  mlir::Value input = op->getOperand(0);
  mlir::Value scale = op->getOperand(1);

  // Extract attributes
  auto epsilonAttr = op->getAttrOfType<mlir::FloatAttr>("epsilon");
  if (!epsilonAttr)
    return rewriter.notifyMatchFailure(op, "missing epsilon attribute");

  auto axisAttr = op->getAttrOfType<mlir::IntegerAttr>("axis");
  if (!axisAttr)
    return rewriter.notifyMatchFailure(op, "missing axis attribute");

  auto stashTypeAttr = op->getAttrOfType<mlir::IntegerAttr>("stash_type");
  if (!stashTypeAttr)
    return rewriter.notifyMatchFailure(op, "missing stash_type attribute");

  // Convert axis to i64
  auto axisI64Attr = rewriter.getI64IntegerAttr(axisAttr.getSInt());
  auto stashTypeI64Attr = rewriter.getI64IntegerAttr(stashTypeAttr.getSInt());

  auto resultType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());

  // Create init tensor
  mlir::Value init = createEmptyTensor(rewriter, loc, resultType, input);

  // Result type inferred from `init` via InferTypeOpInterface — DPS contract:
  // result type == outs operand type.
  auto hipOp =
      mlir::hip::RmsNormOp::create(rewriter, loc, context, input, scale, init,
                                   axisI64Attr, epsilonAttr, stashTypeI64Attr);

  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

/// onnx.RMSNormalization -> hip.rms_norm
///
/// Standard ONNX RMSNormalization (opset 23+) is semantically identical to
/// com.microsoft SimplifiedLayerNormalization: RMS over the trailing axes
/// followed by a broadcast multiply with scale.
struct RMSNormalizationToHip : public mlir::RewritePattern {
  RMSNormalizationToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.RMSNormalization", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
RMSNormalizationToHip::matchAndRewrite(mlir::Operation *op,
                                       mlir::PatternRewriter &rewriter) const {
  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();

  if (op->getNumOperands() != 2)
    return rewriter.notifyMatchFailure(
        op, "expected 2 operands for RMSNormalization");

  mlir::Value input = op->getOperand(0);
  mlir::Value scale = op->getOperand(1);

  int64_t axis = -1;
  if (auto axisAttr = op->getAttrOfType<mlir::IntegerAttr>("axis"))
    axis = axisAttr.getSInt();

  llvm::APFloat epsValue(9.99999974E-6f);
  if (auto epsilonAttr = op->getAttrOfType<mlir::FloatAttr>("epsilon"))
    epsValue = epsilonAttr.getValue();

  int64_t stashType = 1;
  if (auto stashTypeAttr = op->getAttrOfType<mlir::IntegerAttr>("stash_type"))
    stashType = stashTypeAttr.getSInt();

  auto resultType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  mlir::Value init = createEmptyTensor(rewriter, loc, resultType, input);

  auto hipOp = mlir::hip::RmsNormOp::create(
      rewriter, loc, context, input, scale, init,
      rewriter.getI64IntegerAttr(axis),
      rewriter.getF32FloatAttr(epsValue.convertToFloat()),
      rewriter.getI64IntegerAttr(stashType));

  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

/// onnx.Custom(com.microsoft.BranchwiseRMSNorm) -> hip.rms_norm
///
/// Each of the C branches is RMS-normalized over its own H elements. With
/// num_branches = C > 0 the input is (..., C*H) and is expanded to
/// (..., C, H); with num_branches = 0 it already is (..., C, H). A (C*H) or
/// (C, H) scale is a per-branch gain, which hip.rms_norm selects by row
/// (row r uses gain r % C).
struct BranchwiseRMSNormToHip : public mlir::RewritePattern {
  BranchwiseRMSNormToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
BranchwiseRMSNormToHip::matchAndRewrite(mlir::Operation *op,
                                        mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "BranchwiseRMSNorm") {
    return rewriter.notifyMatchFailure(op, "not a BranchwiseRMSNorm operation");
  }
  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft") {
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for BranchwiseRMSNorm");
  }
  if (op->getNumResults() != 1) {
    return rewriter.notifyMatchFailure(op,
                                       "BranchwiseRMSNorm expects 1 result");
  }

  mlir::Value input = op->getOperand(0);
  // Post-order visits this norm before HyperConnectionPostMix. Leave the
  // single-user case for that fusion; any other producer still lowers here.
  if (mlir::Operation *producer = input.getDefiningOp()) {
    auto producerName =
        producer->getAttrOfType<mlir::StringAttr>("function_name");
    auto producerDomain =
        producer->getAttrOfType<mlir::StringAttr>("domain_name");
    if (producerName && producerDomain &&
        producerName.getValue() == "HyperConnectionPostMix" &&
        producerDomain.getValue() == "com.microsoft" &&
        llvm::count_if(producer->getUsers(), [](mlir::Operation *user) {
          auto name = user->getAttrOfType<mlir::StringAttr>("function_name");
          return name && name.getValue() == "BranchwiseRMSNorm";
        }) == 1) {
      return rewriter.notifyMatchFailure(
          op, "a single BranchwiseRMSNorm after HyperConnectionPostMix is "
              "fused into the post-mix");
    }
  }
  mlir::Value scale = getOptionalOperand(op, 1);
  if (!scale || op->getNumOperands() > 2) {
    return rewriter.notifyMatchFailure(
        op, "BranchwiseRMSNorm without a scale input is unsupported");
  }

  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
  auto scaleType = mlir::dyn_cast<mlir::RankedTensorType>(scale.getType());
  auto resultType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!inputType || !scaleType || !resultType || inputType != resultType) {
    return rewriter.notifyMatchFailure(
        op, "BranchwiseRMSNorm requires matching ranked input and result");
  }
  mlir::Type elemType = inputType.getElementType();
  if (!elemType.isF16() && !elemType.isF32()) {
    return rewriter.notifyMatchFailure(
        op, "BranchwiseRMSNorm supports only f16 and f32");
  }
  if (scaleType.getElementType() != elemType || !scaleType.hasStaticShape()) {
    return rewriter.notifyMatchFailure(
        op, "BranchwiseRMSNorm scale must be static and of the input type");
  }

  int64_t numBranches = 0;
  if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("num_branches")) {
    numBranches = attr.getValue().getSExtValue();
  }
  llvm::APFloat epsValue(9.99999974E-6f);
  if (auto attr = op->getAttrOfType<mlir::FloatAttr>("epsilon")) {
    epsValue = attr.getValue();
  }

  int64_t rank = inputType.getRank();
  mlir::RankedTensorType normType = inputType;
  llvm::SmallVector<mlir::ReassociationIndices> reassociation;
  if (numBranches > 0) {
    if (rank < 1 || inputType.isDynamicDim(rank - 1) ||
        inputType.getDimSize(rank - 1) % numBranches != 0) {
      return rewriter.notifyMatchFailure(
          op, "BranchwiseRMSNorm last dim must be static and divisible by "
              "num_branches");
    }
    llvm::SmallVector<int64_t> shape(inputType.getShape());
    int64_t hidden = shape.back() / numBranches;
    shape.back() = numBranches;
    shape.push_back(hidden);
    normType = mlir::RankedTensorType::get(shape, elemType);
    for (int64_t i = 0; i < rank - 1; ++i) {
      reassociation.push_back({i});
    }
    reassociation.push_back({rank - 1, rank});
  } else if (numBranches < 0 || rank < 2) {
    return rewriter.notifyMatchFailure(
        op, "BranchwiseRMSNorm needs num_branches > 0 or a rank >= 2 input");
  }

  int64_t normRank = normType.getRank();
  if (normType.isDynamicDim(normRank - 1) ||
      normType.isDynamicDim(normRank - 2)) {
    return rewriter.notifyMatchFailure(
        op, "BranchwiseRMSNorm branch count and width must be static");
  }
  int64_t branches = normType.getDimSize(normRank - 2);
  int64_t hidden = normType.getDimSize(normRank - 1);
  int64_t scaleElems = scaleType.getNumElements();
  bool scaleShapeOk =
      (scaleType.getRank() == 1 &&
       (scaleElems == hidden || scaleElems == branches * hidden)) ||
      (scaleType.getRank() == 2 && scaleType.getDimSize(0) == branches &&
       scaleType.getDimSize(1) == hidden);
  if (!scaleShapeOk) {
    return rewriter.notifyMatchFailure(
        op, "BranchwiseRMSNorm scale must have shape (H), (C*H) or (C, H)");
  }

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure)) {
    return rewriter.notifyMatchFailure(op, "missing context argument");
  }
  mlir::Value context = *ctxOrFailure;
  mlir::Location loc = op->getLoc();

  mlir::Value normInput = input;
  if (!reassociation.empty()) {
    llvm::SmallVector<mlir::OpFoldResult> outputShape;
    for (int64_t i = 0; i < normRank; ++i) {
      if (normType.isDynamicDim(i)) {
        outputShape.push_back(
            mlir::tensor::DimOp::create(rewriter, loc, input, i).getResult());
      } else {
        outputShape.push_back(rewriter.getIndexAttr(normType.getDimSize(i)));
      }
    }
    normInput = mlir::tensor::ExpandShapeOp::create(
        rewriter, loc, normType, input, reassociation, outputShape);
  }
  mlir::Value init = createEmptyTensor(rewriter, loc, normType, normInput);
  mlir::Value normalized =
      mlir::hip::RmsNormOp::create(
          rewriter, loc, context, normInput, scale, init,
          rewriter.getI64IntegerAttr(-1),
          rewriter.getF32FloatAttr(epsValue.convertToFloat()),
          rewriter.getI64IntegerAttr(1))
          ->getResult(0);
  if (!reassociation.empty()) {
    normalized = mlir::tensor::CollapseShapeOp::create(
        rewriter, loc, resultType, normalized, reassociation);
  }
  rewriter.replaceOp(op, normalized);
  return mlir::success();
}

/// onnx.Custom(com.microsoft.GatedRMSNorm) -> hip.gated_rms_norm
struct GatedRMSNormToHip : public mlir::RewritePattern {
  GatedRMSNormToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
GatedRMSNormToHip::matchAndRewrite(mlir::Operation *op,
                                   mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "GatedRMSNorm") {
    return rewriter.notifyMatchFailure(op, "not a GatedRMSNorm operation");
  }
  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft") {
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for GatedRMSNorm");
  }
  if (op->getNumOperands() != 3 || op->getNumResults() != 1) {
    return rewriter.notifyMatchFailure(
        op, "GatedRMSNorm expects 3 inputs and 1 result");
  }

  mlir::Value input = op->getOperand(0);
  mlir::Value scale = op->getOperand(1);
  mlir::Value gate = op->getOperand(2);
  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
  auto scaleType = mlir::dyn_cast<mlir::RankedTensorType>(scale.getType());
  auto gateType = mlir::dyn_cast<mlir::RankedTensorType>(gate.getType());
  auto resultType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!inputType || !scaleType || !gateType || !resultType ||
      gateType != inputType || resultType != inputType) {
    return rewriter.notifyMatchFailure(
        op, "GatedRMSNorm requires X, gate and output of one ranked type");
  }
  mlir::Type elemType = inputType.getElementType();
  if (!elemType.isF16() && !elemType.isF32()) {
    return rewriter.notifyMatchFailure(
        op, "GatedRMSNorm supports only f16 and f32");
  }
  if (scaleType.getRank() != 1 || scaleType.getElementType() != elemType) {
    return rewriter.notifyMatchFailure(
        op, "GatedRMSNorm scale must be 1-D of the input type");
  }
  if (inputType.getRank() < 1) {
    return rewriter.notifyMatchFailure(
        op, "GatedRMSNorm input must have rank >= 1");
  }
  int64_t last = inputType.getDimSize(inputType.getRank() - 1);
  int64_t groupWidth = scaleType.getDimSize(0);
  if (!mlir::ShapedType::isDynamic(groupWidth) &&
      (groupWidth <= 0 ||
       (!mlir::ShapedType::isDynamic(last) && last % groupWidth != 0))) {
    return rewriter.notifyMatchFailure(
        op, "GatedRMSNorm input last dimension must be a multiple of the "
            "scale length");
  }

  llvm::StringRef activation = "silu";
  if (auto attr = op->getAttrOfType<mlir::StringAttr>("activation")) {
    activation = attr.getValue();
  }
  if (activation == "swish") {
    activation = "silu";
  }
  if (activation != "silu" && activation != "sigmoid") {
    return rewriter.notifyMatchFailure(
        op, "GatedRMSNorm activation must be silu, swish or sigmoid");
  }
  llvm::APFloat epsValue(9.99999974E-6f);
  if (auto attr = op->getAttrOfType<mlir::FloatAttr>("epsilon")) {
    epsValue = attr.getValue();
  }

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure)) {
    return rewriter.notifyMatchFailure(op, "missing context argument");
  }
  mlir::Location loc = op->getLoc();
  mlir::Value init = createEmptyTensor(rewriter, loc, resultType, input);
  auto hipOp = mlir::hip::GatedRmsNormOp::create(
      rewriter, loc, *ctxOrFailure, input, scale, gate, init,
      rewriter.getStringAttr(activation),
      rewriter.getF32FloatAttr(epsValue.convertToFloat()));
  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

/// onnx.Custom(com.microsoft.EngramGate) -> hip.engram_gate
struct EngramGateToHip : public mlir::RewritePattern {
  EngramGateToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
EngramGateToHip::matchAndRewrite(mlir::Operation *op,
                                 mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "EngramGate") {
    return rewriter.notifyMatchFailure(op, "not an EngramGate operation");
  }
  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft") {
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for EngramGate");
  }
  size_t numOperands = op->getNumOperands();
  unsigned numResults = op->getNumResults();
  if (numOperands < 5 || numOperands > 6 || numResults < 1 || numResults > 2) {
    return rewriter.notifyMatchFailure(
        op, "EngramGate expects 5-6 inputs and 1-2 results");
  }

  mlir::Value key = op->getOperand(0);
  mlir::Value query = op->getOperand(1);
  mlir::Value value = op->getOperand(2);
  mlir::Value keyScale = op->getOperand(3);
  mlir::Value queryScale = op->getOperand(4);
  mlir::Value convScale = getOptionalOperand(op, 5);
  mlir::Value normedResult = getOptionalResult(op, 1);
  if (normedResult && !convScale) {
    return rewriter.notifyMatchFailure(
        op, "EngramGate gated_value_normed requires conv_norm_scale");
  }

  auto keyType = mlir::dyn_cast<mlir::RankedTensorType>(key.getType());
  auto valueType = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  auto outputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!keyType || !valueType || !outputType || keyType.getRank() != 4 ||
      valueType.getRank() != 3 || query.getType() != keyType ||
      outputType != keyType) {
    return rewriter.notifyMatchFailure(
        op, "EngramGate expects key/query/output (B,S,hc,H), value (B,S,H)");
  }
  mlir::Type elemType = keyType.getElementType();
  if (!elemType.isF16() && !elemType.isF32()) {
    return rewriter.notifyMatchFailure(op,
                                       "EngramGate supports only f16 and f32");
  }
  for (mlir::Value v : {value, keyScale, queryScale, convScale}) {
    if (!v) {
      continue;
    }
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    if (!t || t.getElementType() != elemType) {
      return rewriter.notifyMatchFailure(
          op, "EngramGate inputs must share one element type");
    }
  }
  if (normedResult && normedResult.getType() != keyType) {
    return rewriter.notifyMatchFailure(
        op, "EngramGate gated_value_normed must match the key type");
  }
  auto compatible = [](int64_t a, int64_t b) {
    return mlir::ShapedType::isDynamic(a) || mlir::ShapedType::isDynamic(b) ||
           a == b;
  };
  llvm::ArrayRef<int64_t> keyShape = keyType.getShape();
  llvm::ArrayRef<int64_t> valueShape = valueType.getShape();
  if (!compatible(valueShape[0], keyShape[0]) ||
      !compatible(valueShape[1], keyShape[1]) ||
      !compatible(valueShape[2], keyShape[3])) {
    return rewriter.notifyMatchFailure(
        op, "EngramGate value must be (B, S, H) of key (B, S, hc, H)");
  }
  for (mlir::Value scale : {keyScale, queryScale, convScale}) {
    if (!scale) {
      continue;
    }
    auto t = mlir::cast<mlir::RankedTensorType>(scale.getType());
    if (t.getRank() != 2 || !compatible(t.getDimSize(0), keyShape[2]) ||
        !compatible(t.getDimSize(1), keyShape[3])) {
      return rewriter.notifyMatchFailure(
          op, "EngramGate norm scales must have shape (hc, H)");
    }
  }

  llvm::APFloat epsValue(9.99999974E-6f);
  if (auto attr = op->getAttrOfType<mlir::FloatAttr>("epsilon")) {
    epsValue = attr.getValue();
  }

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure)) {
    return rewriter.notifyMatchFailure(op, "missing context argument");
  }
  mlir::Location loc = op->getLoc();

  llvm::SmallVector<mlir::Value> inits = {
      createEmptyTensor(rewriter, loc, keyType, key)};
  llvm::SmallVector<mlir::Type> resultTypes = {keyType};
  if (normedResult) {
    inits.push_back(createEmptyTensor(rewriter, loc, keyType, key));
    resultTypes.push_back(keyType);
  }
  auto hipOp = mlir::hip::EngramGateOp::create(
      rewriter, loc, resultTypes, *ctxOrFailure, key, query, value, keyScale,
      queryScale, convScale, inits,
      rewriter.getF32FloatAttr(epsValue.convertToFloat()));

  llvm::SmallVector<mlir::Value> replacements = {hipOp->getResult(0)};
  if (numResults == 2) {
    replacements.push_back(normedResult ? hipOp->getResult(1) : mlir::Value{});
  }
  rewriter.replaceOp(op, replacements);
  return mlir::success();
}

/// onnx.Custom(SkipSimplifiedLayerNormalization) -> hip.skip_rms_norm
struct SkipSimplifiedLayerNormToHip : public mlir::RewritePattern {
  SkipSimplifiedLayerNormToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult SkipSimplifiedLayerNormToHip::matchAndRewrite(
    mlir::Operation *op, mlir::PatternRewriter &rewriter) const {
  // Check if this is SkipSimplifiedLayerNormalization
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr ||
      funcNameAttr.getValue() != "SkipSimplifiedLayerNormalization")
    return rewriter.notifyMatchFailure(
        op, "not a SkipSimplifiedLayerNormalization operation");

  // Check domain is "com.microsoft"
  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft")
    return rewriter.notifyMatchFailure(
        op,
        "domain must be com.microsoft for SkipSimplifiedLayerNormalization");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();

  // MS spec: 3-4 inputs (input, skip, gamma, [bias])
  size_t numOps = op->getNumOperands();
  if (numOps < 3 || numOps > 4)
    return rewriter.notifyMatchFailure(
        op, "SkipSimplifiedLayerNormalization expects 3-4 operands");

  // Input 1-3: required
  mlir::Value input = op->getOperand(0);
  mlir::Value skip = op->getOperand(1);
  mlir::Value gamma = op->getOperand(2);

  // Input 4: bias (optional)
  mlir::Value bias = getOptionalOperand(op, 3);

  // Extract epsilon attribute
  auto epsilonAttr = op->getAttrOfType<mlir::FloatAttr>("epsilon");
  if (!epsilonAttr)
    return rewriter.notifyMatchFailure(op, "missing epsilon attribute");

  // MS spec outputs (1-4): output, [mean], [inv_std_var], [input_skip_bias_sum]
  // mean and inv_std_var are training-only; not modeled in HIP op.
  unsigned numResults = op->getNumResults();

  auto outputType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  mlir::Value outputInit = createEmptyTensor(rewriter, loc, outputType, input);

  // Find input_skip_bias_sum: it's the last non-None result (index 1 or 3)
  bool hasSkipOutput = numResults >= 2;
  unsigned skipOutIdx = hasSkipOutput ? numResults - 1 : 0;

  // Check if the last result is actually a real tensor (not None)
  bool skipOutputIsReal = false;
  mlir::RankedTensorType skipOutputType;
  if (hasSkipOutput) {
    mlir::Type lastType = op->getResult(skipOutIdx).getType();
    if (!mlir::isa<mlir::NoneType>(lastType)) {
      skipOutputIsReal = true;
      skipOutputType = mlir::cast<mlir::RankedTensorType>(lastType);
    }
  }

  mlir::Value skipOutputInit = nullptr;
  if (skipOutputIsReal)
    skipOutputInit = createEmptyTensor(rewriter, loc, skipOutputType, input);
  constexpr int64_t kCtxSize = 1;
  constexpr int64_t kInputSize = 1;
  constexpr int64_t kSkipSize = 1;
  constexpr int64_t kGammaSize = 1;
  int64_t kBiasSize = bias ? 1 : 0;
  // Variadic outputs: always output (1) + optional skip_output (0|1)
  int64_t kOutputsSize = 1 + (skipOutputIsReal ? 1 : 0);
  // Build operands list for hip.skip_rms_norm
  mlir::SmallVector<mlir::Value> operands;
  operands.push_back(context);
  operands.push_back(input);
  operands.push_back(skip);
  operands.push_back(gamma);
  if (bias)
    operands.push_back(bias);
  // DPS outs (Variadic): [output] or [output, input_skip_bias_sum]
  operands.push_back(outputInit);
  if (skipOutputInit)
    operands.push_back(skipOutputInit);

  // Build result types
  mlir::SmallVector<mlir::Type> resultTypes;
  resultTypes.push_back(outputType);
  if (skipOutputIsReal)
    resultTypes.push_back(skipOutputType);

  // Build attributes
  mlir::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("epsilon", epsilonAttr));

  // operand_segment_sizes for AttrSizedOperandSegments
  // [ctx(1), input(1), skip(1), gamma(1), bias(0|1), outputs(1|2),
  //  quant_outputs(0)]
  llvm::SmallVector<int32_t> segmentSizes;
  segmentSizes.push_back(kCtxSize);
  segmentSizes.push_back(kInputSize);
  segmentSizes.push_back(kSkipSize);
  segmentSizes.push_back(kGammaSize);
  segmentSizes.push_back(kBiasSize);
  segmentSizes.push_back(kOutputsSize);
  segmentSizes.push_back(0);

  auto state = mlir::OperationState(loc, "hip.skip_rms_norm");
  state.addOperands(operands);
  state.addAttributes(attrs);
  state.addTypes(resultTypes);
  state.addAttribute("operand_segment_sizes",
                     rewriter.getDenseI32ArrayAttr(segmentSizes));

  auto hipOp = rewriter.create(state);

  // Map HIP results back to ONNX results
  llvm::SmallVector<mlir::Value> replacements;
  replacements.push_back(hipOp->getResult(0)); // output

  if (hasSkipOutput) {
    // Fill intermediate None results (mean, inv_std_var) with empty tensors
    for (unsigned i = 1; i < skipOutIdx; ++i) {
      mlir::Type origType = op->getResult(i).getType();
      if (mlir::isa<mlir::NoneType>(origType)) {
        replacements.push_back(mlir::Value{});
        continue;
      }
      auto dummyType = mlir::cast<mlir::RankedTensorType>(origType);
      replacements.push_back(mlir::tensor::EmptyOp::create(
          rewriter, loc, dummyType.getShape(), dummyType.getElementType()));
    }
    if (skipOutputIsReal)
      replacements.push_back(hipOp->getResult(1)); // input_skip_bias_sum
    else {
      auto dummyType = mlir::RankedTensorType::get({}, rewriter.getF32Type());
      replacements.push_back(mlir::tensor::EmptyOp::create(
          rewriter, loc, dummyType.getShape(), dummyType.getElementType()));
    }
  }

  rewriter.replaceOp(op, replacements);
  return mlir::success();
}

// Helpers for hip.skip_layer_norm. A same-shape residual Add in
// front of LayerNormalization is folded later by hip-fold-layer-norm.
//===----------------------------------------------------------------------===//

/// True when hip.skip_layer_norm can take these operands: f16 or f32
/// throughout, the result typed like `input`, and gamma / beta / bias each a
/// static vector of the (static) hidden size. `skip` is typed like `input`,
/// or is a rank >= 2 block of whole rows whose last two extents match the
/// input's ([S, H] or [1, S, H] against [B, S, H], as ORT accepts). The kernel
/// reads input row r against skip row r mod skip_rows, which is ORT's
/// broadcast, and the runtime rejects a skip that does not tile the input.
static bool canUseSkipLayerNorm(mlir::Value input, mlir::Value skip,
                                mlir::Value gamma, mlir::Value beta,
                                mlir::Value bias, mlir::Type outputType) {
  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
  auto skipType = mlir::dyn_cast<mlir::RankedTensorType>(skip.getType());
  if (!inputType || !skipType || inputType.getRank() < 1 ||
      outputType != inputType)
    return false;
  mlir::Type elemType = inputType.getElementType();
  if (!elemType.isF16() && !elemType.isF32())
    return false;
  int64_t rank = inputType.getRank();
  int64_t hidden = inputType.getDimSize(rank - 1);
  if (mlir::ShapedType::isDynamic(hidden))
    return false;
  if (skipType != inputType) {
    int64_t skipRank = skipType.getRank();
    if (skipType.getElementType() != elemType || skipRank < 2 ||
        skipRank > rank || skipType.getDimSize(skipRank - 1) != hidden)
      return false;
    int64_t rows = inputType.getDimSize(rank - 2);
    int64_t skipRows = skipType.getDimSize(skipRank - 2);
    if (!mlir::ShapedType::isDynamic(rows) &&
        !mlir::ShapedType::isDynamic(skipRows) && rows != skipRows)
      return false;
    // An empty skip ([0, H] against [B, 0, H]) is left to the composed path.
    if (inputType.hasStaticShape() && skipType.hasStaticShape() &&
        (skipType.getNumElements() == 0 ||
         inputType.getNumElements() % skipType.getNumElements() != 0))
      return false;
  }
  auto isHiddenVector = [&](mlir::Value v) {
    if (!v)
      return true;
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    return t && t.hasStaticShape() && t.getElementType() == elemType &&
           t.getNumElements() == hidden;
  };
  return isHiddenVector(gamma) && isHiddenVector(beta) && isHiddenVector(bias);
}

/// Emits hip.skip_layer_norm; result 1 is input_skip_bias_sum when
/// \p withSum.
static mlir::Operation *
createSkipLayerNorm(mlir::PatternRewriter &rewriter, mlir::Location loc,
                    mlir::Value context, mlir::Value input, mlir::Value skip,
                    mlir::Value gamma, mlir::Value beta, mlir::Value bias,
                    float epsilon, bool withSum) {
  auto type = mlir::cast<mlir::RankedTensorType>(input.getType());
  llvm::SmallVector<mlir::Value> operands = {context, input, skip, gamma};
  if (beta)
    operands.push_back(beta);
  if (bias)
    operands.push_back(bias);
  operands.push_back(createEmptyTensor(rewriter, loc, type, input));
  if (withSum)
    operands.push_back(createEmptyTensor(rewriter, loc, type, input));

  mlir::OperationState state(loc, "hip.skip_layer_norm");
  state.addOperands(operands);
  state.addTypes(llvm::SmallVector<mlir::Type>(withSum ? 2 : 1, type));
  state.addAttribute("epsilon", rewriter.getF32FloatAttr(epsilon));
  // [ctx, input, skip, gamma, beta?, bias?, outputs]
  state.addAttribute(
      "operand_segment_sizes",
      rewriter.getDenseI32ArrayAttr(
          {1, 1, 1, 1, beta ? 1 : 0, bias ? 1 : 0, withSum ? 2 : 1}));
  return rewriter.create(state);
}

//===----------------------------------------------------------------------===//
// onnx.Custom(SkipLayerNormalization) -> hip.skip_layer_norm
//===----------------------------------------------------------------------===//

/// com.microsoft.SkipLayerNormalization -> hip.skip_layer_norm.
///
/// This is STANDARD (mean-subtracting) LayerNorm with a skip/residual add and
/// bias, distinct from SkipSimplifiedLayerNormalization (which is RMS norm and
/// maps to hip.skip_rms_norm). When the operands fit hip.skip_layer_norm
/// (see canUseSkipLayerNorm) the whole op is one kernel; otherwise we
/// compose, in f32 for f16 / bf16 (hip.cast around it):
///   sum    = input + skip               (hip.add)
///   sum    = sum + bias                 (hip.add, only when bias is present)
///   output = LayerNorm(sum, gamma, beta, epsilon)   (hip.layer_norm)
///   output[3] (input_skip_bias_sum) = sum           (the pre-norm residual)
///
/// MS spec (com.microsoft.SkipLayerNormalization):
///   inputs (3-5): input, skip, gamma, [beta], [bias-on-input].
///                 ORT's CPU kernel computes (input + skip) + bias in fp32,
///                 normalizes that fp32 sum, and rounds only the outputs.
///                 Both paths here do the same. Whisper uses exactly 4
///                 inputs (no bias); Stable Diffusion's text encoder uses
///                 all 5.
///   outputs (1-4): output, [mean], [inv_std_var], [input_skip_bias_sum].
///                  Whisper consumes output[0] and output[3]. mean and
///                  inv_std_var are not produced: a graph that reads them
///                  is left unconverted.
///
/// We emit hip.* ops DIRECTLY (not onnx.*): the greedy driver applies these
/// patterns with ExistingOps strictness, so a freshly-emitted onnx.* op would
/// not be revisited for lowering (see AttentionConversion.cpp:174-178 and
/// MultiHeadAttentionConversion.cpp:40 for the same gotcha).
struct SkipLayerNormToHip : public mlir::RewritePattern {
  SkipLayerNormToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
SkipLayerNormToHip::matchAndRewrite(mlir::Operation *op,
                                    mlir::PatternRewriter &rewriter) const {
  // Match com.microsoft.SkipLayerNormalization (NOT the Simplified variant,
  // which is handled separately and maps to hip.skip_rms_norm).
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "SkipLayerNormalization")
    return rewriter.notifyMatchFailure(
        op, "not a SkipLayerNormalization operation");

  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft")
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for SkipLayerNormalization");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();

  // MS spec: 3-5 inputs (input, skip, gamma, [beta], [input-bias]).
  size_t numOps = op->getNumOperands();
  if (numOps < 3 || numOps > 5)
    return rewriter.notifyMatchFailure(
        op, "SkipLayerNormalization expects 3-5 operands");

  mlir::Value input = op->getOperand(0);
  mlir::Value skip = op->getOperand(1);
  mlir::Value gamma = op->getOperand(2);
  // beta (output bias for the LayerNorm) is optional.
  mlir::Value beta = getOptionalOperand(op, 3);
  // 5th input is an optional bias added after the skip; it also feeds
  // input_skip_bias_sum. It broadcasts on the trailing axis.
  mlir::Value inputBias = getOptionalOperand(op, 4);

  // Epsilon (default 1e-12, kDefaultSkipLayerNormEpsilon in ORT's schema).
  llvm::APFloat epsValue(1e-12f);
  if (auto a = op->getAttrOfType<mlir::FloatAttr>("epsilon"))
    epsValue = a.getValue();

  auto inputType = mlir::cast<mlir::RankedTensorType>(input.getType());

  // Outputs are positional: [1] mean, [2] inv_std_var, [3] the sum.
  unsigned numResults = op->getNumResults();
  for (unsigned i = 1; i < std::min(numResults, 3u); ++i)
    if (!op->getResult(i).use_empty())
      return rewriter.notifyMatchFailure(
          op, "mean / inv_std_var outputs are not supported");
  bool withSum =
      numResults > 3 && !mlir::isa<mlir::NoneType>(op->getResult(3).getType());

  if (canUseSkipLayerNorm(input, skip, gamma, beta, inputBias,
                          op->getResult(0).getType())) {
    mlir::Operation *fused =
        createSkipLayerNorm(rewriter, loc, context, input, skip, gamma, beta,
                            inputBias, epsValue.convertToFloat(), withSum);
    llvm::SmallVector<mlir::Value> replacements(numResults, mlir::Value{});
    replacements[0] = fused->getResult(0);
    if (withSum)
      replacements[3] = fused->getResult(1);
    rewriter.replaceOp(op, replacements);
    return mlir::success();
  }

  // === 1. sum = (input + skip) + bias, in f32. ==============================
  // As ORT's CPU kernel: a narrow type is widened to f32 for both adds and
  // the norm, and only the outputs are rounded. Dynamic extents live on
  // `input`; skip and bias broadcast to it, so the adds are sized from it.
  mlir::Type elemType = inputType.getElementType();
  bool widen = elemType.isF16() || elemType.isBF16();
  int64_t narrowTo = elemType.isF16() ? /*FLOAT16=*/10 : /*BFLOAT16=*/16;
  auto f32Like = [&](mlir::RankedTensorType type) {
    return mlir::RankedTensorType::get(type.getShape(), rewriter.getF32Type());
  };
  auto toF32 = [&](mlir::Value v) {
    auto type = mlir::cast<mlir::RankedTensorType>(v.getType());
    return mlir::hip::CastOp::create(
               rewriter, loc, context, v,
               createEmptyTensor(rewriter, loc, f32Like(type), v),
               rewriter.getI64IntegerAttr(/*FLOAT=*/1))
        ->getResult(0);
  };
  mlir::RankedTensorType addType = widen ? f32Like(inputType) : inputType;
  mlir::Value lhs = widen ? toF32(input) : input;
  mlir::Value rhs = widen ? toF32(skip) : skip;
  mlir::Value sum =
      mlir::hip::AddOp::create(rewriter, loc, addType, context, lhs, rhs,
                               createEmptyTensor(rewriter, loc, addType, input))
          .getResult(0);
  if (inputBias) {
    mlir::Value bias = widen ? toF32(inputBias) : inputBias;
    sum = mlir::hip::AddOp::create(
              rewriter, loc, addType, context, sum, bias,
              createEmptyTensor(rewriter, loc, addType, input))
              .getResult(0);
  }
  auto toNarrow = [&](mlir::Value v, mlir::RankedTensorType type) {
    return mlir::hip::CastOp::create(
               rewriter, loc, context, v,
               createEmptyTensor(rewriter, loc, type, input),
               rewriter.getI64IntegerAttr(narrowTo))
        ->getResult(0);
  };

  // === 2. output = LayerNorm(sum, gamma, beta, epsilon) =====================
  auto outputType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  mlir::RankedTensorType normType = widen ? f32Like(outputType) : outputType;
  mlir::Value outputInit = createEmptyTensor(rewriter, loc, normType, input);

  // hip.layer_norm uses AttrSizedOperandSegments: [ctx, input, scale, bias?,
  // outputs*]. Whisper requests only output[0], so a single output buffer.
  llvm::SmallVector<mlir::Value> operands;
  operands.push_back(context);
  operands.push_back(sum);
  operands.push_back(widen ? toF32(gamma) : gamma);
  if (beta)
    operands.push_back(widen ? toF32(beta) : beta);
  operands.push_back(outputInit);

  llvm::SmallVector<int32_t> segmentSizes;
  segmentSizes.push_back(/*ctx=*/1);
  segmentSizes.push_back(/*input=*/1);
  segmentSizes.push_back(/*scale=*/1);
  segmentSizes.push_back(beta ? 1 : 0);
  segmentSizes.push_back(/*outputs=*/1);

  llvm::SmallVector<mlir::NamedAttribute> attrs;
  // Standard ONNX LayerNorm defaults: axis=-1, stash_type=1 (fp32 reduction).
  attrs.push_back(
      rewriter.getNamedAttr("axis", rewriter.getI64IntegerAttr(-1)));
  attrs.push_back(rewriter.getNamedAttr(
      "epsilon", rewriter.getF32FloatAttr(epsValue.convertToFloat())));
  attrs.push_back(
      rewriter.getNamedAttr("stash_type", rewriter.getI64IntegerAttr(1)));

  mlir::OperationState state(loc, "hip.layer_norm");
  state.addOperands(operands);
  state.addAttributes(attrs);
  state.addTypes(normType);
  state.addAttribute("operand_segment_sizes",
                     rewriter.getDenseI32ArrayAttr(segmentSizes));
  mlir::Operation *lnOp = rewriter.create(state);
  mlir::Value output = lnOp->getResult(0);

  // === 3. Map results: output[0] = LN output; output[1..2] (mean, inv_std)
  //        are unused; output[3] (input_skip_bias_sum) = sum. ===============
  llvm::SmallVector<mlir::Value> replacements(numResults, mlir::Value{});
  replacements[0] = widen ? toNarrow(output, outputType) : output;
  if (withSum)
    replacements[3] = widen ? toNarrow(sum, inputType) : sum;
  rewriter.replaceOp(op, replacements);
  return mlir::success();
}

//===----------------------------------------------------------------------===//
// onnx.Custom(EmbedLayerNormalization) -> gather + add + layer_norm
//===----------------------------------------------------------------------===//

/// com.microsoft.EmbedLayerNormalization -> hip.gather + hip.add +
/// hip.layer_norm.
///
/// The contrib op looks up word, position, and optional segment rows, adds
/// them, and applies standard LayerNorm. No fused hip op exists, so this
/// composes the same ops SkipLayerNormalization already lowers to. hip ops are
/// emitted directly: the greedy driver does not revisit a fresh onnx op.
///
///   word = Gather(word_embedding, input_ids, axis=0)
///   pos  = Gather(position_embedding, position_ids or [0 .. S), axis=0)
///   sum  = word + pos [+ Gather(segment_embedding, segment_ids)]
///   Y    = LayerNorm(sum, gamma, beta, epsilon)
///   mask_index[b] = number of ones in mask[b, :]   (0 when mask is absent)
///   embedding_sum = sum                            (the pre-norm add)
///
/// epsilon defaults to 1e-12, the contrib-op default. The variance is reduced
/// in f32 (stash_type 1), matching the other LayerNorm lowerings. A missing
/// position-id input is the range `0 .. sequence-1`, which needs a static
/// sequence length. mask_index matches the runtime count of ones, so a 0/1
/// attention mask's row sum is that count.
struct EmbedLayerNormToHip : public mlir::RewritePattern {
  EmbedLayerNormToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

/// True when both extents are equal, or either one is still dynamic.
static bool dimsAgree(int64_t lhs, int64_t rhs) {
  return mlir::ShapedType::isDynamic(lhs) || mlir::ShapedType::isDynamic(rhs) ||
         lhs == rhs;
}

/// Gather rows of a `[rows, hidden]` table with rank-2 i32 indices.
/// The result shape is the index shape with `hidden` appended.
static mlir::FailureOr<mlir::Value>
gatherEmbeddingRows(mlir::PatternRewriter &rewriter, mlir::Location loc,
                    mlir::Value context, mlir::Value table, mlir::Value indices,
                    mlir::Type elemType, int64_t hidden) {
  auto idxType = mlir::dyn_cast<mlir::RankedTensorType>(indices.getType());
  auto tableType = mlir::dyn_cast<mlir::RankedTensorType>(table.getType());
  if (!idxType || idxType.getRank() != 2 ||
      !idxType.getElementType().isInteger(32) || !tableType ||
      tableType.getRank() != 2 || tableType.getElementType() != elemType ||
      tableType.getDimSize(1) != hidden)
    return mlir::failure();

  llvm::SmallVector<int64_t> shape(idxType.getShape().begin(),
                                   idxType.getShape().end());
  shape.push_back(hidden);
  auto resultType = mlir::RankedTensorType::get(shape, elemType);
  llvm::SmallVector<mlir::Value> dynSizes;
  for (int64_t dim : llvm::seq<int64_t>(0, idxType.getRank())) {
    if (resultType.isDynamicDim(dim))
      dynSizes.push_back(
          mlir::tensor::DimOp::create(rewriter, loc, indices, dim));
  }
  mlir::Value init = mlir::tensor::EmptyOp::create(
      rewriter, loc, resultType.getShape(), elemType, dynSizes);
  return mlir::hip::GatherOp::create(rewriter, loc, context, table, indices,
                                     init,
                                     rewriter.getI64IntegerAttr(/*axis=*/0))
      .getResult(0);
}

mlir::LogicalResult
EmbedLayerNormToHip::matchAndRewrite(mlir::Operation *op,
                                     mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "EmbedLayerNormalization")
    return rewriter.notifyMatchFailure(
        op, "not an EmbedLayerNormalization operation");

  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft")
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for EmbedLayerNormalization");

  size_t numOps = op->getNumOperands();
  unsigned numResults = op->getNumResults();
  if (numOps < 7 || numOps > 9 || numResults < 1 || numResults > 3)
    return rewriter.notifyMatchFailure(
        op, "EmbedLayerNormalization expects 7-9 operands and 1-3 results");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;
  mlir::Location loc = op->getLoc();

  mlir::Value inputIds = getOptionalOperand(op, 0);
  mlir::Value segmentIds = getOptionalOperand(op, 1);
  mlir::Value wordEmbedding = getOptionalOperand(op, 2);
  mlir::Value positionEmbedding = getOptionalOperand(op, 3);
  mlir::Value segmentEmbedding = getOptionalOperand(op, 4);
  mlir::Value gamma = getOptionalOperand(op, 5);
  mlir::Value beta = getOptionalOperand(op, 6);
  mlir::Value mask = getOptionalOperand(op, 7);
  mlir::Value positionIds = getOptionalOperand(op, 8);
  if (!inputIds || !wordEmbedding || !positionEmbedding || !gamma || !beta)
    return rewriter.notifyMatchFailure(
        op, "EmbedLayerNormalization is missing a required input");
  if ((segmentIds && !segmentEmbedding) || (!segmentIds && segmentEmbedding))
    return rewriter.notifyMatchFailure(
        op, "segment ids and segment embedding must be provided together");

  auto idType = mlir::dyn_cast<mlir::RankedTensorType>(inputIds.getType());
  auto wordType =
      mlir::dyn_cast<mlir::RankedTensorType>(wordEmbedding.getType());
  auto outputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!idType || idType.getRank() != 2 ||
      !idType.getElementType().isInteger(32) || !wordType ||
      wordType.getRank() != 2 || !outputType || outputType.getRank() != 3)
    return rewriter.notifyMatchFailure(
        op, "EmbedLayerNormalization expects rank-2 ids and a rank-3 output");

  mlir::Type elemType = wordType.getElementType();
  if ((!elemType.isF16() && !elemType.isF32()) ||
      outputType.getElementType() != elemType)
    return rewriter.notifyMatchFailure(
        op, "EmbedLayerNormalization supports only f16 and f32");
  int64_t hidden = wordType.getDimSize(1);
  if (mlir::ShapedType::isDynamic(hidden) ||
      outputType.getDimSize(2) != hidden ||
      !dimsAgree(outputType.getDimSize(0), idType.getDimSize(0)) ||
      !dimsAgree(outputType.getDimSize(1), idType.getDimSize(1)))
    return rewriter.notifyMatchFailure(
        op, "EmbedLayerNormalization output shape does not match the ids");

  auto checkVector = [&](mlir::Value v, mlir::StringRef name) {
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    if (!t || t.getRank() != 1 || t.getElementType() != elemType ||
        (t.hasStaticShape() && t.getDimSize(0) != hidden)) {
      return rewriter.notifyMatchFailure(
          op, llvm::Twine(name) +
                  " must be a hidden-sized vector of the embedding type");
    }
    return mlir::success();
  };
  if (mlir::failed(checkVector(gamma, "gamma")) ||
      mlir::failed(checkVector(beta, "beta")))
    return mlir::failure();

  auto checkIds = [&](mlir::Value v, bool allowBroadcastBatch,
                      mlir::StringRef name) {
    if (!v)
      return mlir::success();
    auto t = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    if (!t || t.getRank() != 2 || !t.getElementType().isInteger(32) ||
        !dimsAgree(t.getDimSize(1), idType.getDimSize(1)))
      return rewriter.notifyMatchFailure(op, llvm::Twine(name) +
                                                 " must be rank-2 i32");
    int64_t batch = t.getDimSize(0);
    bool batchOk = dimsAgree(batch, idType.getDimSize(0)) ||
                   (allowBroadcastBatch && batch == 1);
    if (!batchOk)
      return rewriter.notifyMatchFailure(op, llvm::Twine(name) +
                                                 " batch does not match");
    return mlir::success();
  };
  if (mlir::failed(
          checkIds(segmentIds, /*allowBroadcastBatch=*/false, "segment ids")) ||
      mlir::failed(checkIds(mask, /*allowBroadcastBatch=*/false, "mask")) ||
      mlir::failed(
          checkIds(positionIds, /*allowBroadcastBatch=*/true, "position ids")))
    return mlir::failure();

  // Position ids default to 0 .. S-1, one shared row, when the sequence
  // length is known. A dynamic sequence has no compile-time range.
  if (!positionIds) {
    if (idType.isDynamicDim(1))
      return rewriter.notifyMatchFailure(
          op, "position ids are required when the sequence length is dynamic");
    int64_t seq = idType.getDimSize(1);
    if (!llvm::isInt<32>(seq))
      return rewriter.notifyMatchFailure(op, "sequence length exceeds i32");
    auto iotaType =
        mlir::RankedTensorType::get({1, seq}, rewriter.getI32Type());
    llvm::SmallVector<int32_t> iota(static_cast<size_t>(seq));
    for (int64_t i : llvm::seq<int64_t>(0, seq))
      iota[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    positionIds = mlir::arith::ConstantOp::create(
        rewriter, loc, iotaType,
        mlir::DenseIntElementsAttr::get(iotaType, iota));
  }

  auto wordOr = gatherEmbeddingRows(rewriter, loc, context, wordEmbedding,
                                    inputIds, elemType, hidden);
  if (mlir::failed(wordOr))
    return rewriter.notifyMatchFailure(op, "word embedding gather is invalid");
  auto posOr = gatherEmbeddingRows(rewriter, loc, context, positionEmbedding,
                                   positionIds, elemType, hidden);
  if (mlir::failed(posOr))
    return rewriter.notifyMatchFailure(op,
                                       "position embedding gather is invalid");

  auto addRows = [&](mlir::Value lhs,
                     mlir::Value rhs) -> mlir::FailureOr<mlir::Value> {
    auto initOr =
        createBroadcastEmptyTensor(rewriter, loc, outputType, {lhs, rhs});
    if (mlir::failed(initOr))
      return mlir::failure();
    return mlir::hip::AddOp::create(rewriter, loc, outputType, context, lhs,
                                    rhs, *initOr)
        .getResult(0);
  };
  auto sumOr = addRows(*wordOr, *posOr);
  if (mlir::failed(sumOr))
    return rewriter.notifyMatchFailure(
        op, "cannot add word and position embeddings");
  mlir::Value sum = *sumOr;
  if (segmentIds) {
    auto segOr = gatherEmbeddingRows(rewriter, loc, context, segmentEmbedding,
                                     segmentIds, elemType, hidden);
    if (mlir::failed(segOr))
      return rewriter.notifyMatchFailure(op,
                                         "segment embedding gather is invalid");
    auto withSeg = addRows(sum, *segOr);
    if (mlir::failed(withSeg))
      return rewriter.notifyMatchFailure(op,
                                         "cannot add the segment embedding");
    sum = *withSeg;
  }

  // Contrib default is 1e-12. stash_type 1 reduces the variance in f32.
  float epsilon = 1.0e-12f;
  if (auto epsAttr = op->getAttrOfType<mlir::FloatAttr>("epsilon"))
    epsilon = epsAttr.getValue().convertToFloat();

  mlir::Value outputInit = createEmptyTensor(rewriter, loc, outputType, sum);
  llvm::SmallVector<mlir::Value> lnOperands = {context, sum, gamma, beta,
                                               outputInit};
  llvm::SmallVector<mlir::NamedAttribute> lnAttrs = {
      rewriter.getNamedAttr("axis", rewriter.getI64IntegerAttr(-1)),
      rewriter.getNamedAttr("epsilon", rewriter.getF32FloatAttr(epsilon)),
      rewriter.getNamedAttr("stash_type", rewriter.getI64IntegerAttr(1))};
  mlir::OperationState lnState(loc, "hip.layer_norm");
  lnState.addOperands(lnOperands);
  lnState.addAttributes(lnAttrs);
  lnState.addTypes(outputType);
  // [ctx, input, scale, bias, outputs]
  lnState.addAttribute("operand_segment_sizes",
                       rewriter.getDenseI32ArrayAttr({1, 1, 1, 1, 1}));
  mlir::Value normalized = rewriter.create(lnState)->getResult(0);

  mlir::Value maskIndex;
  if (numResults > 1 &&
      !mlir::isa<mlir::NoneType>(op->getResult(1).getType())) {
    auto maskIndexType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(1).getType());
    if (!maskIndexType || maskIndexType.getRank() != 1 ||
        !maskIndexType.getElementType().isInteger(32) ||
        !dimsAgree(maskIndexType.getDimSize(0), idType.getDimSize(0)))
      return rewriter.notifyMatchFailure(
          op, "mask_index must be a rank-1 i32 tensor of the batch extent");
    if (mask) {
      auto axesType = mlir::RankedTensorType::get({1}, rewriter.getI64Type());
      mlir::Value axes = mlir::arith::ConstantOp::create(
          rewriter, loc, axesType,
          mlir::DenseIntElementsAttr::get(axesType,
                                          llvm::ArrayRef<int64_t>{1}));
      llvm::SmallVector<mlir::Value> dynSizes;
      if (maskIndexType.isDynamicDim(0))
        dynSizes.push_back(mlir::tensor::DimOp::create(rewriter, loc, mask, 0));
      mlir::Value init = mlir::tensor::EmptyOp::create(
          rewriter, loc, maskIndexType.getShape(),
          maskIndexType.getElementType(), dynSizes);
      maskIndex = mlir::hip::ReduceSumOp::create(
                      rewriter, loc, context, mask, axes, init,
                      rewriter.getI64IntegerAttr(/*keepdims=*/0),
                      rewriter.getI64IntegerAttr(/*noop_with_empty_axes=*/0),
                      getConstantReducedAxesAttr(rewriter, mask, axes,
                                                 /*noopWithEmptyAxes=*/0))
                      .getResult(0);
    } else {
      llvm::SmallVector<mlir::Value> dynSizes;
      if (maskIndexType.isDynamicDim(0))
        dynSizes.push_back(
            mlir::tensor::DimOp::create(rewriter, loc, inputIds, 0));
      mlir::Value empty = mlir::tensor::EmptyOp::create(
          rewriter, loc, maskIndexType.getShape(),
          maskIndexType.getElementType(), dynSizes);
      mlir::Value zero = mlir::arith::ConstantIntOp::create(
          rewriter, loc, rewriter.getI32Type(), 0);
      maskIndex =
          mlir::linalg::FillOp::create(rewriter, loc, mlir::ValueRange{zero},
                                       mlir::ValueRange{empty})
              .getResult(0);
    }
  }

  mlir::Value embeddingSum;
  if (numResults > 2 &&
      !mlir::isa<mlir::NoneType>(op->getResult(2).getType())) {
    auto sumType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(2).getType());
    if (!sumType || sumType != outputType)
      return rewriter.notifyMatchFailure(
          op, "embedding_sum must match the normalized output type");
    embeddingSum = sum;
  }

  llvm::SmallVector<mlir::Value> replacements;
  replacements.push_back(normalized);
  if (numResults > 1)
    replacements.push_back(maskIndex);
  if (numResults > 2)
    replacements.push_back(embeddingSum);
  rewriter.replaceOp(op, replacements);
  return mlir::success();
}

//===----------------------------------------------------------------------===//
// onnx.LayerNormalization (standard ONNX opset 17+) -> hip.layer_norm
//===----------------------------------------------------------------------===//

/// Standard ONNX LayerNormalization to hip.layer_norm.
///
/// ONNX spec (opset 17+):
///   inputs:  X (required), Scale (required), B (optional)
///   outputs: Y (required), Mean (optional), InvStdDev (optional)
///   attrs:   axis (default -1), epsilon (default 1e-5), stash_type (default 1)
///
/// Mean and InvStdDev are training-only outputs. We model them faithfully
/// (so frontends that legitimately request them keep round-tripping) but the
/// runtime is allowed to skip computing them when the corresponding output
/// tensor is omitted -- the lowering passes nullptr in that case.
struct LayerNormToHip : public mlir::RewritePattern {
  LayerNormToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.LayerNormalization", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
LayerNormToHip::matchAndRewrite(mlir::Operation *op,
                                mlir::PatternRewriter &rewriter) const {
  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();

  size_t numOps = op->getNumOperands();
  if (numOps < 2 || numOps > 3)
    return rewriter.notifyMatchFailure(
        op, "LayerNormalization expects 2 or 3 operands (X, Scale, [B])");

  // Required inputs.
  mlir::Value input = op->getOperand(0);
  mlir::Value scale = op->getOperand(1);
  // Optional bias.
  mlir::Value bias = getOptionalOperand(op, 2);

  // Attributes (all default-valued in the ONNX spec).
  int64_t axis = -1;
  if (auto a = op->getAttrOfType<mlir::IntegerAttr>("axis"))
    axis = a.getSInt();

  llvm::APFloat epsValue(9.99999974E-6f);
  if (auto a = op->getAttrOfType<mlir::FloatAttr>("epsilon"))
    epsValue = a.getValue();

  int64_t stashType = 1;
  if (auto a = op->getAttrOfType<mlir::IntegerAttr>("stash_type"))
    stashType = a.getSInt();

  // First output (Y) is required and dictates the result shape.
  auto outputType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  mlir::Value outputInit = createEmptyTensor(rewriter, loc, outputType, input);

  // Optional Mean (output 1) and InvStdDev (output 2). Each is real iff the
  // corresponding ONNX result is a non-None ranked tensor.
  mlir::Value meanResult = getOptionalResult(op, 1);
  mlir::Value invStdResult = getOptionalResult(op, 2);

  mlir::Value meanInit, invStdInit;
  mlir::RankedTensorType meanType, invStdType;
  if (meanResult) {
    meanType = mlir::cast<mlir::RankedTensorType>(meanResult.getType());
    meanInit = createEmptyTensor(rewriter, loc, meanType, input);
  }
  if (invStdResult) {
    invStdType = mlir::cast<mlir::RankedTensorType>(invStdResult.getType());
    invStdInit = createEmptyTensor(rewriter, loc, invStdType, input);
  }

  // hip.layer_norm uses AttrSizedOperandSegments for [ctx, input, scale,
  // bias?, outputs*]. The Variadic outputs region must be contiguous, so we
  // collapse [output, mean?, inv_std?] into a single trailing run.
  llvm::SmallVector<mlir::Value> hipOutputs;
  llvm::SmallVector<mlir::Type> hipResultTypes;
  hipOutputs.push_back(outputInit);
  hipResultTypes.push_back(outputType);
  if (meanInit) {
    hipOutputs.push_back(meanInit);
    hipResultTypes.push_back(meanType);
  }
  if (invStdInit) {
    hipOutputs.push_back(invStdInit);
    hipResultTypes.push_back(invStdType);
  }

  // Build operands list.
  llvm::SmallVector<mlir::Value> operands;
  operands.push_back(context);
  operands.push_back(input);
  operands.push_back(scale);
  if (bias)
    operands.push_back(bias);
  for (mlir::Value v : hipOutputs)
    operands.push_back(v);

  // Operand segment sizes for AttrSizedOperandSegments: [ctx, input, scale,
  // bias, outputs].
  llvm::SmallVector<int32_t> segmentSizes;
  segmentSizes.push_back(/*ctx=*/1);
  segmentSizes.push_back(/*input=*/1);
  segmentSizes.push_back(/*scale=*/1);
  segmentSizes.push_back(bias ? 1 : 0);
  segmentSizes.push_back(static_cast<int32_t>(hipOutputs.size()));

  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(
      rewriter.getNamedAttr("axis", rewriter.getI64IntegerAttr(axis)));
  attrs.push_back(rewriter.getNamedAttr(
      "epsilon", rewriter.getF32FloatAttr(epsValue.convertToFloat())));
  attrs.push_back(rewriter.getNamedAttr("stash_type",
                                        rewriter.getI64IntegerAttr(stashType)));

  mlir::OperationState state(loc, "hip.layer_norm");
  state.addOperands(operands);
  state.addAttributes(attrs);
  state.addTypes(hipResultTypes);
  state.addAttribute("operand_segment_sizes",
                     rewriter.getDenseI32ArrayAttr(segmentSizes));

  mlir::Operation *hipOp = rewriter.create(state);

  // Map HIP results back to the ONNX result list, preserving Mean / InvStdDev
  // None slots when they were not requested.
  llvm::SmallVector<mlir::Value> replacements;
  unsigned hipResultIdx = 0;
  replacements.push_back(hipOp->getResult(hipResultIdx++)); // Y
  if (op->getNumResults() >= 2) {
    if (meanResult)
      replacements.push_back(hipOp->getResult(hipResultIdx++));
    else
      replacements.push_back(mlir::Value{}); // None -> drop
  }
  if (op->getNumResults() >= 3) {
    if (invStdResult)
      replacements.push_back(hipOp->getResult(hipResultIdx++));
    else
      replacements.push_back(mlir::Value{}); // None -> drop
  }

  rewriter.replaceOp(op, replacements);
  return mlir::success();
}

//===----------------------------------------------------------------------===//
// onnx.InstanceNormalization -> hip.instance_norm
//===----------------------------------------------------------------------===//

/// ONNX InstanceNormalization (schema 6+ / 22):
///   inputs:  input (N,C,D1,...,Dn), scale (C), B (C)
///   attrs:   epsilon (default 1e-5)
///   output:  same shape as input
///
///   y = scale * (x - mean) / sqrt(variance + epsilon) + B
///   mean/var are per (N, C) over the spatial axes D1..Dn.
struct InstanceNormToHip : public mlir::RewritePattern {
  InstanceNormToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.InstanceNormalization", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
InstanceNormToHip::matchAndRewrite(mlir::Operation *op,
                                   mlir::PatternRewriter &rewriter) const {
  if (op->getNumOperands() != 3 || op->getNumResults() != 1)
    return rewriter.notifyMatchFailure(
        op, "InstanceNormalization expects 3 operands (X, scale, B) and 1 "
            "result");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);
  mlir::Value scale = op->getOperand(1);
  mlir::Value bias = op->getOperand(2);

  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
  if (!inputType || inputType.getRank() < 3)
    return rewriter.notifyMatchFailure(
        op, "InstanceNormalization requires ranked input of rank >= 3");

  auto scaleType = mlir::dyn_cast<mlir::RankedTensorType>(scale.getType());
  auto biasType = mlir::dyn_cast<mlir::RankedTensorType>(bias.getType());
  if (!scaleType || scaleType.getRank() != 1 || !biasType ||
      biasType.getRank() != 1)
    return rewriter.notifyMatchFailure(
        op, "InstanceNormalization scale and B must be 1-D of length C");

  llvm::APFloat epsValue(1.0e-05f);
  if (auto a = op->getAttrOfType<mlir::FloatAttr>("epsilon"))
    epsValue = a.getValue();

  auto outputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!outputType)
    return rewriter.notifyMatchFailure(
        op, "InstanceNormalization requires a ranked result");
  mlir::Value outputInit = createEmptyTensor(rewriter, loc, outputType, input);

  auto hipOp = mlir::hip::InstanceNormOp::create(
      rewriter, loc, context, input, scale, bias, outputInit,
      rewriter.getF32FloatAttr(epsValue.convertToFloat()));
  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

//===----------------------------------------------------------------------===//
// onnx.BatchNormalization (inference) -> hip.batch_norm
//===----------------------------------------------------------------------===//

/// ONNX BatchNormalization (schema 15), inference only:
///   inputs:  X (N,C,...), scale (C), B (C), input_mean (C), input_var (C)
///   attrs:   epsilon (default 1e-5); momentum is ignored
///   output:  Y, same shape as X
///
///   Y = scale * (X - input_mean) / sqrt(input_var + epsilon) + B
///
/// training_mode != 0, and the three-result training form, stay unconverted.
struct BatchNormToHip : public mlir::RewritePattern {
  BatchNormToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.BatchNormalization", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
BatchNormToHip::matchAndRewrite(mlir::Operation *op,
                                mlir::PatternRewriter &rewriter) const {
  if (auto trainingMode = op->getAttrOfType<mlir::IntegerAttr>("training_mode"))
    if (trainingMode.getValue().getSExtValue() != 0)
      return rewriter.notifyMatchFailure(
          op, "BatchNormalization training_mode is not supported");

  if (op->getNumOperands() != 5 || op->getNumResults() != 1)
    return rewriter.notifyMatchFailure(
        op, "BatchNormalization inference expects 5 operands and 1 result");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);
  mlir::Value scale = op->getOperand(1);
  mlir::Value bias = op->getOperand(2);
  mlir::Value mean = op->getOperand(3);
  mlir::Value variance = op->getOperand(4);
  if (mlir::isa<mlir::NoneType>(input.getType()) ||
      mlir::isa<mlir::NoneType>(scale.getType()) ||
      mlir::isa<mlir::NoneType>(bias.getType()) ||
      mlir::isa<mlir::NoneType>(mean.getType()) ||
      mlir::isa<mlir::NoneType>(variance.getType()))
    return rewriter.notifyMatchFailure(
        op, "BatchNormalization inference requires X, scale, B, mean, and var");

  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
  if (!inputType || inputType.getRank() < 2)
    return rewriter.notifyMatchFailure(
        op, "BatchNormalization requires ranked input of rank >= 2");

  auto channelVector = [&](mlir::Value value) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
    if (!type || type.getRank() != 1 ||
        type.getElementType() != inputType.getElementType())
      return false;
    if (type.hasStaticShape() && !inputType.isDynamicDim(1) &&
        type.getDimSize(0) != inputType.getDimSize(1))
      return false;
    return true;
  };
  if (!channelVector(scale) || !channelVector(bias) || !channelVector(mean) ||
      !channelVector(variance))
    return rewriter.notifyMatchFailure(
        op, "BatchNormalization scale, B, mean, and var must be 1-D of length "
            "C and the same element type as X");

  llvm::APFloat epsValue(1.0e-05f);
  if (auto a = op->getAttrOfType<mlir::FloatAttr>("epsilon"))
    epsValue = a.getValue();

  auto outputType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (outputType.getElementType() != inputType.getElementType())
    return rewriter.notifyMatchFailure(
        op, "BatchNormalization result element type must match X");
  mlir::Value outputInit = createEmptyTensor(rewriter, loc, outputType, input);

  auto hipOp = mlir::hip::BatchNormOp::create(
      rewriter, loc, context, input, scale, bias, mean, variance, outputInit,
      rewriter.getF32FloatAttr(epsValue.convertToFloat()));
  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

//===----------------------------------------------------------------------===//
// hip.group_norm builders shared by the GroupNorm and epilogue patterns
//===----------------------------------------------------------------------===//

/// Operands and attributes of a hip.group_norm. `residual` is null when there
/// is none.
struct GroupNormParams {
  mlir::Value input;
  mlir::Value scale;
  mlir::Value bias;
  mlir::Value residual;
  int64_t groups = 0;
  int64_t activation = 0;
  int64_t channelsLast = 0;
  float epsilon = 1.0e-05f;
  float alpha = 0.01f;
};

/// Activation codes of hip.group_norm. 2 is ReLU, which only
/// hip-fold-norm-epilogue sets (see NormEpilogueToHip).
constexpr int64_t kGroupNormActNone = 0;
constexpr int64_t kGroupNormActSilu = 1;
constexpr int64_t kGroupNormActLeakyRelu = 3;

float epsilonOf(mlir::Operation *op) {
  llvm::APFloat value(1.0e-05f);
  if (auto attr = op->getAttrOfType<mlir::FloatAttr>("epsilon"))
    value = attr.getValue();
  bool losesInfo = false;
  value.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven,
                &losesInfo);
  return value.convertToFloat();
}

mlir::Value createGroupNorm(mlir::PatternRewriter &rewriter, mlir::Location loc,
                            mlir::Value context, const GroupNormParams &p,
                            mlir::RankedTensorType outputType) {
  // gamma and beta must have X's element type (matchMsGroupNorm checked that
  // they are floating point and convertible): narrow or widen them with a cast.
  mlir::Type xElem =
      mlir::cast<mlir::RankedTensorType>(p.input.getType()).getElementType();
  auto castParam = [&](mlir::Value param) -> mlir::Value {
    auto type = mlir::cast<mlir::RankedTensorType>(param.getType());
    if (type.getElementType() == xElem)
      return param;
    int64_t dataType = xElem.isF32()    ? /*FLOAT=*/1
                       : xElem.isF16()  ? /*FLOAT16=*/10
                       : xElem.isBF16() ? /*BFLOAT16=*/16
                                        : -1;
    auto castType =
        mlir::RankedTensorType::get(type.getShape(), xElem, type.getEncoding());
    return mlir::hip::CastOp::create(
               rewriter, loc, context, param,
               createEmptyTensor(rewriter, loc, castType, param),
               rewriter.getI64IntegerAttr(dataType))
        ->getResult(0);
  };
  mlir::Value scale = castParam(p.scale);
  mlir::Value bias = castParam(p.bias);
  mlir::Value outputInit =
      createEmptyTensor(rewriter, loc, outputType, p.input);
  auto hipOp = mlir::hip::GroupNormOp::create(
      rewriter, loc, context, p.input, scale, bias, p.residual, outputInit,
      rewriter.getI64IntegerAttr(p.groups),
      rewriter.getI64IntegerAttr(p.activation),
      rewriter.getI64IntegerAttr(p.channelsLast),
      rewriter.getF32FloatAttr(p.epsilon), rewriter.getF32FloatAttr(p.alpha));
  return hipOp->getResult(0);
}

//===----------------------------------------------------------------------===//
// onnx.Custom(GroupNorm, com.microsoft) -> hip.group_norm
//===----------------------------------------------------------------------===//

/// com.microsoft GroupNorm:
///   inputs:  X, gamma (C), beta (C)
///   attrs:   groups (required), activation (required, 0 none / 1 SiLU),
///            channels_last (default 1, NHWC), epsilon (default 1e-5)
///   output:  same shape as X
///
///   y = gamma * (x - mean) / sqrt(variance + epsilon) + beta
///   mean/var are per (N, group). activation 1 applies SiLU after the affine
///   transform. channels_last 0 is NCHW (channel axis 1); 1 is NHWC (last
///   axis).
mlir::LogicalResult matchMsGroupNorm(mlir::Operation *op, GroupNormParams &p,
                                     const char *&why) {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "GroupNorm")
    return why = "not a GroupNorm operation", mlir::failure();

  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft")
    return why = "domain must be com.microsoft for GroupNorm", mlir::failure();

  if (op->getNumOperands() != 3 || op->getNumResults() != 1)
    return why = "GroupNorm expects 3 operands (X, gamma, beta) and 1 result",
           mlir::failure();

  auto groupsAttr = op->getAttrOfType<mlir::IntegerAttr>("groups");
  if (!groupsAttr)
    return why = "GroupNorm requires groups", mlir::failure();
  p.groups = groupsAttr.getValue().getSExtValue();
  if (p.groups <= 0)
    return why = "GroupNorm groups must be positive", mlir::failure();

  auto activationAttr = op->getAttrOfType<mlir::IntegerAttr>("activation");
  if (!activationAttr)
    return why = "GroupNorm requires activation", mlir::failure();
  p.activation = activationAttr.getValue().getSExtValue();
  if (p.activation != kGroupNormActNone && p.activation != kGroupNormActSilu)
    return why = "GroupNorm activation must be 0 (none) or 1 (SiLU)",
           mlir::failure();

  p.channelsLast = 1;
  if (auto channelsLastAttr =
          op->getAttrOfType<mlir::IntegerAttr>("channels_last"))
    p.channelsLast = channelsLastAttr.getValue().getSExtValue();
  if (p.channelsLast != 0 && p.channelsLast != 1)
    return why = "GroupNorm channels_last must be 0 (NCHW) or 1 (NHWC)",
           mlir::failure();

  p.input = op->getOperand(0);
  p.scale = op->getOperand(1);
  p.bias = op->getOperand(2);

  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(p.input.getType());
  if (!inputType || inputType.getRank() < 3)
    return why = "GroupNorm requires ranked input of rank >= 3",
           mlir::failure();

  auto scaleType = mlir::dyn_cast<mlir::RankedTensorType>(p.scale.getType());
  auto biasType = mlir::dyn_cast<mlir::RankedTensorType>(p.bias.getType());
  if (!scaleType || scaleType.getRank() != 1 || !biasType ||
      biasType.getRank() != 1)
    return why = "GroupNorm gamma and beta must be 1-D of length C",
           mlir::failure();

  // The com.microsoft schema keeps gamma and beta in f32 for an f16/bf16 X, but
  // wrap_group_norm reads X, gamma and beta as one data type: unconverted, the
  // kernel would reinterpret the f32 bytes as f16. createGroupNorm narrows them
  // to X's type; here only the element types that can be narrowed are accepted.
  mlir::Type xElem = inputType.getElementType();
  auto isFloat = [](mlir::Type t) {
    return t.isF16() || t.isBF16() || t.isF32() || t.isF64();
  };
  if ((scaleType.getElementType() != xElem ||
       biasType.getElementType() != xElem) &&
      !((xElem.isF32() || xElem.isF16() || xElem.isBF16()) &&
        isFloat(scaleType.getElementType()) &&
        isFloat(biasType.getElementType())))
    return why = "GroupNorm gamma and beta must be floating point and "
                 "convertible "
                 "to X's element type (f32, f16 or bf16)",
           mlir::failure();

  int64_t channelAxis = p.channelsLast ? inputType.getRank() - 1 : 1;
  if (!inputType.isDynamicDim(channelAxis)) {
    int64_t channels = inputType.getDimSize(channelAxis);
    if (channels % p.groups != 0)
      return why = "GroupNorm channel extent is not divisible by groups",
             mlir::failure();
    if (scaleType.hasStaticShape() && scaleType.getDimSize(0) != channels)
      return why = "GroupNorm gamma length must equal the channel extent",
             mlir::failure();
    if (biasType.hasStaticShape() && biasType.getDimSize(0) != channels)
      return why = "GroupNorm beta length must equal the channel extent",
             mlir::failure();
  }
  p.epsilon = epsilonOf(op);
  return mlir::success();
}

struct GroupNormToHip : public mlir::RewritePattern {
  GroupNormToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    GroupNormParams p;
    const char *why = "";
    if (mlir::failed(matchMsGroupNorm(op, p, why)))
      return rewriter.notifyMatchFailure(op, why);
    auto ctxOrFailure = getContextArg(op, rewriter);
    if (mlir::failed(ctxOrFailure))
      return rewriter.notifyMatchFailure(op, "missing context argument");
    rewriter.replaceOp(op,
                       createGroupNorm(rewriter, op->getLoc(), *ctxOrFailure, p,
                                       mlir::cast<mlir::RankedTensorType>(
                                           op->getResult(0).getType())));
    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// onnx.GroupNormalization -> hip.group_norm (NCHW, no activation)
//===----------------------------------------------------------------------===//

/// ONNX GroupNormalization (schema 21):
///   inputs:  X (N,C,D1,...,Dn), scale (C), bias (C)
///   attrs:   num_groups (required), epsilon (default 1e-5), stash_type
///   output:  same shape as X
///
///   y = scale * (x - mean) / sqrt(variance + epsilon) + bias
///   mean/var are per (N, group) over the group's channels and D1..Dn.
///
/// Schema 18 took scale and bias per group, not per channel. A scale whose
/// length is num_groups (or cannot be told apart from it) is that form and
/// is not converted here unless num_groups equals C, where both readings
/// agree; NativeGroupNormTailFusion (GroupNormDecompositionFusion.cpp)
/// takes it when the scale and bias are constants.
/// hip.group_norm reduces in fp32 for fp16/bf16 and fp64 for f64, which
/// meets or exceeds every stash_type.
mlir::LogicalResult matchGroupNormalization(mlir::Operation *op,
                                            GroupNormParams &p,
                                            const char *&why) {
  if (op->getNumOperands() != 3 || op->getNumResults() != 1)
    return why = "GroupNormalization expects 3 operands (X, scale, bias) and "
                 "1 result",
           mlir::failure();

  auto groupsAttr = op->getAttrOfType<mlir::IntegerAttr>("num_groups");
  if (!groupsAttr)
    return why = "GroupNormalization requires num_groups", mlir::failure();
  p.groups = groupsAttr.getValue().getSExtValue();
  if (p.groups <= 0)
    return why = "GroupNormalization num_groups must be positive",
           mlir::failure();

  p.input = op->getOperand(0);
  p.scale = op->getOperand(1);
  p.bias = op->getOperand(2);
  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(p.input.getType());
  if (!inputType || inputType.getRank() < 3)
    return why = "GroupNormalization requires ranked input of rank >= 3",
           mlir::failure();

  auto scaleType = mlir::dyn_cast<mlir::RankedTensorType>(p.scale.getType());
  auto biasType = mlir::dyn_cast<mlir::RankedTensorType>(p.bias.getType());
  if (!scaleType || scaleType.getRank() != 1 || !biasType ||
      biasType.getRank() != 1 ||
      scaleType.getElementType() != inputType.getElementType() ||
      biasType.getElementType() != inputType.getElementType())
    return why = "GroupNormalization scale and bias must be 1-D with X's "
                 "element type",
           mlir::failure();

  auto outputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!outputType || outputType.getElementType() != inputType.getElementType())
    return why = "GroupNormalization requires a ranked result of X's element "
                 "type",
           mlir::failure();

  // Per-channel affine (schema 21) is required: lengths must equal C. With a
  // dynamic C nothing proves that, and the kernel would read past scale and
  // bias when the runtime C is larger, so a dynamic C is rejected.
  auto isChannelLength = [&](mlir::RankedTensorType type) {
    if (type.isDynamicDim(0) || inputType.isDynamicDim(1))
      return false;
    return type.getDimSize(0) == inputType.getDimSize(1);
  };
  if (!isChannelLength(scaleType) || !isChannelLength(biasType))
    return why = "GroupNormalization scale and bias must be per channel "
                 "(schema 21); a per-group affine (schema 18) is not "
                 "supported",
           mlir::failure();
  if (!inputType.isDynamicDim(1) && inputType.getDimSize(1) % p.groups != 0)
    return why = "GroupNormalization channel extent is not divisible by "
                 "num_groups",
           mlir::failure();

  p.activation = kGroupNormActNone;
  p.channelsLast = 0;
  p.epsilon = epsilonOf(op);
  return mlir::success();
}

struct GroupNormalizationToHip : public mlir::RewritePattern {
  GroupNormalizationToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.GroupNormalization", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    GroupNormParams p;
    const char *why = "";
    if (mlir::failed(matchGroupNormalization(op, p, why)))
      return rewriter.notifyMatchFailure(op, why);
    auto ctxOrFailure = getContextArg(op, rewriter);
    if (mlir::failed(ctxOrFailure))
      return rewriter.notifyMatchFailure(op, "missing context argument");
    rewriter.replaceOp(op,
                       createGroupNorm(rewriter, op->getLoc(), *ctxOrFailure, p,
                                       mlir::cast<mlir::RankedTensorType>(
                                           op->getResult(0).getType())));
    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// Relu / LeakyRelu / Add over a norm -> hip.group_norm with an epilogue
//===----------------------------------------------------------------------===//

/// InstanceNormalization is GroupNorm with one channel per group. Only a
/// static C can become `groups`, and hip.group_norm needs at least one group,
/// so an empty channel axis stays an InstanceNormalization.
///
/// The GroupNorm kernel multiplies x - mean by scale * inv_std. The runtime
/// already sends an InstanceNormalization to that kernel when its rows are
/// large enough for the split reduction; only the one-block kernel it keeps
/// for smaller rows multiplies by inv_std and then by scale. The two orders
/// differ when scale * inv_std is outside the compute type's range, so the
/// result for such a scale depends on the row size before any fusion and is
/// not kept here.
mlir::LogicalResult matchInstanceNormAsGroupNorm(mlir::Value input,
                                                 mlir::Value scale,
                                                 mlir::Value bias,
                                                 GroupNormParams &p) {
  auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
  if (!inputType || inputType.getRank() < 3 || inputType.isDynamicDim(1) ||
      inputType.getDimSize(1) < 1)
    return mlir::failure();
  for (mlir::Value v : {scale, bias}) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    if (!type || type.getRank() != 1 ||
        type.getElementType() != inputType.getElementType() ||
        (!type.isDynamicDim(0) &&
         type.getDimSize(0) != inputType.getDimSize(1)))
      return mlir::failure();
  }
  p.input = input;
  p.scale = scale;
  p.bias = bias;
  p.groups = inputType.getDimSize(1);
  p.activation = kGroupNormActNone;
  p.channelsLast = 0;
  return mlir::success();
}

/// Reads the norm that defines \p value, in ONNX form (not yet converted) or
/// HIP form (already converted), as hip.group_norm parameters.
mlir::LogicalResult matchNormProducer(mlir::Value value, GroupNormParams &p) {
  mlir::Operation *def = value.getDefiningOp();
  if (!def || def->getNumResults() != 1)
    return mlir::failure();
  llvm::StringRef name = def->getName().getStringRef();
  const char *why = "";
  if (name == "onnx.InstanceNormalization") {
    if (def->getNumOperands() != 3 ||
        mlir::failed(matchInstanceNormAsGroupNorm(
            def->getOperand(0), def->getOperand(1), def->getOperand(2), p)))
      return mlir::failure();
    p.epsilon = epsilonOf(def);
    return mlir::success();
  }
  if (name == "onnx.GroupNormalization")
    return matchGroupNormalization(def, p, why);
  if (name == "onnx.Custom")
    return matchMsGroupNorm(def, p, why);
  if (auto in = mlir::dyn_cast<mlir::hip::InstanceNormOp>(def)) {
    if (mlir::failed(matchInstanceNormAsGroupNorm(in.getInput(), in.getScale(),
                                                  in.getBias(), p)))
      return mlir::failure();
    p.epsilon = in.getEpsilon().convertToFloat();
    return mlir::success();
  }
  if (auto gn = mlir::dyn_cast<mlir::hip::GroupNormOp>(def)) {
    if (!mlir::isa<mlir::RankedTensorType>(gn.getInput().getType()))
      return mlir::failure();
    p.input = gn.getInput();
    p.scale = gn.getScale();
    p.bias = gn.getBias();
    p.residual = gn.getResidual();
    p.groups = gn.getGroups();
    p.activation = gn.getActivation();
    p.channelsLast = gn.getChannelsLast();
    p.epsilon = gn.getEpsilon().convertToFloat();
    p.alpha = gn.getAlpha().convertToFloat();
    return mlir::success();
  }
  return mlir::failure();
}

/// Folds the elementwise consumer of an InstanceNormalization or GroupNorm
/// into the norm's apply pass, so the normalized tensor is never written and
/// re-read:
///
///   y = act(scale * (x - mean) * inv_std + bias + residual)
///
/// Roots and what they fold:
///   LeakyRelu(norm)            activation LeakyReLU(alpha)
///   Add(norm, r)               residual r (either operand order)
///   LeakyRelu(Add(norm, r))    residual r and activation LeakyReLU(alpha)
///
/// A Relu is not folded here. It converts to hip.max(norm, +0), which gives
/// +0 for a NaN norm as a HIP kernel and returns the NaN inside a rocMLIR
/// kernel. hip-fold-norm-epilogue folds the hip.max that is still a HIP op
/// once the rocMLIR fusion has taken the ones it outlines, so the norm's
/// ReLU (+0 for a NaN) only stands for a hip.max with that result.
///
/// A LeakyRelu is folded here, before the rocMLIR fusion. The norm applies
/// the f32 slope as the hip.leaky_relu kernel does, where a hip.leaky_relu
/// inside a rocMLIR kernel rounds the slope to the element type (see
/// FoldNormEpilogue.cpp).
///
/// The norm (and the Add, when folded) must have no other user, the norm must
/// not already carry an activation, and r must have exactly the norm's type,
/// which must be static (no broadcasting). hip-fold-norm-epilogue folds a
/// residual of a dynamic type. The norm may still be in ONNX form or already be
/// hip.instance_norm / hip.group_norm, because the greedy driver can visit
/// either first. InstanceNormalization becomes hip.group_norm with
/// groups = C.
///
/// hip.group_norm holds its slope as an f32, where hip.leaky_relu multiplies
/// f64 elements by an f64 slope. A LeakyRelu over f64 elements whose slope is
/// not an f32 value (the 0.01 of a missing `alpha` is one) is left to its own
/// conversion.
///
/// Before:
///   %n = "onnx.InstanceNormalization"(%x, %s, %b) {epsilon = 1e-5 : f32}
///   %a = "onnx.Add"(%n, %r)
///   %y = "onnx.LeakyRelu"(%a) {alpha = 0.2 : f32}
/// After:
///   %y = hip.group_norm(%ctx) ins(%x, %s, %b) residual(%r) outs(%init)
///          {activation = 3, alpha = 0.2, channels_last = 0, groups = C,
///           epsilon = 1e-5}
///
/// The benefit is above the plain LeakyRelu and Add conversions so this
/// pattern claims the consumer before it becomes a standalone elementwise op.
struct NormEpilogueToHip : public mlir::RewritePattern {
  NormEpilogueToHip(mlir::MLIRContext *ctx, llvm::StringRef rootName)
      : RewritePattern(rootName, /*benefit=*/2, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "expected one result");
    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "expected a ranked result");

    GroupNormParams p;
    mlir::Operation *norm = nullptr;
    // An Add between the activation and the norm, folded and erased too.
    mlir::Operation *innerAdd = nullptr;
    if (op->getName().getStringRef() == "onnx.Add") {
      norm = matchResidualAdd(op, resultType, p);
    } else {
      if (op->getNumOperands() != 1)
        return rewriter.notifyMatchFailure(op, "expected one operand");
      mlir::Value x = op->getOperand(0);
      mlir::Operation *def = x.getDefiningOp();
      if (def && def->getName().getStringRef() == "onnx.Add" && x.hasOneUse()) {
        norm = matchResidualAdd(def, resultType, p);
        if (norm)
          innerAdd = def;
      }
      if (!norm)
        norm = matchFusableNorm(x, resultType, p);
      if (norm) {
        // The slope hip.leaky_relu would get, default included.
        double slope = 0.01;
        if (auto attr = op->getAttrOfType<mlir::FloatAttr>("alpha"))
          slope = attr.getValueAsDouble();
        std::optional<float> alpha = mlir::hip::GroupNormOp::leakyReluAlpha(
            resultType.getElementType(), slope);
        if (!alpha)
          return rewriter.notifyMatchFailure(
              op, "f64 slope is not an f32, which is what hip.group_norm "
                  "holds");
        p.activation = kGroupNormActLeakyRelu;
        p.alpha = *alpha;
      }
    }
    if (!norm)
      return rewriter.notifyMatchFailure(
          op, "operand is not a single-use norm with a same-type residual");

    auto ctxOrFailure = getContextArg(op, rewriter);
    if (mlir::failed(ctxOrFailure))
      return rewriter.notifyMatchFailure(op, "missing context argument");
    mlir::Location loc = rewriter.getFusedLoc({norm->getLoc(), op->getLoc()});
    rewriter.replaceOp(
        op, createGroupNorm(rewriter, loc, *ctxOrFailure, p, resultType));
    if (innerAdd)
      rewriter.eraseOp(innerAdd);
    rewriter.eraseOp(norm);
    return mlir::success();
  }

private:
  /// The norm defining \p value if it can take an epilogue and \p value has
  /// exactly \p resultType.
  static mlir::Operation *matchFusableNorm(mlir::Value value,
                                           mlir::RankedTensorType resultType,
                                           GroupNormParams &p) {
    if (value.getType() != resultType || !value.hasOneUse())
      return nullptr;
    if (mlir::failed(matchNormProducer(value, p)) ||
        p.activation != kGroupNormActNone)
      return nullptr;
    return value.getDefiningOp();
  }

  /// Add(norm, r) or Add(r, norm) with r of the norm's static type: fills
  /// p.residual and returns the norm.
  ///
  /// The kernel reads r with the output's offsets. Equal dynamic types do not
  /// prove equal extents: [4, C, H, W] and [1, C, H, W] are both
  /// tensor<?xCx?x?>, and the Add would broadcast. A dynamic residual is
  /// left to hip-fold-norm-epilogue, which proves the extents first.
  static mlir::Operation *matchResidualAdd(mlir::Operation *add,
                                           mlir::RankedTensorType resultType,
                                           GroupNormParams &p) {
    if (add->getNumOperands() != 2 || add->getNumResults() != 1 ||
        add->getResult(0).getType() != resultType ||
        !resultType.hasStaticShape())
      return nullptr;
    for (unsigned i : {0u, 1u}) {
      mlir::Value normValue = add->getOperand(i);
      mlir::Value residual = add->getOperand(1 - i);
      if (residual.getType() != resultType)
        continue;
      GroupNormParams candidate;
      mlir::Operation *norm =
          matchFusableNorm(normValue, resultType, candidate);
      if (!norm || candidate.residual)
        continue;
      candidate.residual = residual;
      p = candidate;
      return norm;
    }
    return nullptr;
  }
};

} // namespace

void populateNormConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx) {
  patterns.add<SimplifiedLayerNormToHip, RMSNormalizationToHip,
               BranchwiseRMSNormToHip, GatedRMSNormToHip, EngramGateToHip,
               SkipSimplifiedLayerNormToHip, SkipLayerNormToHip,
               EmbedLayerNormToHip, LayerNormToHip, InstanceNormToHip,
               BatchNormToHip, GroupNormToHip, GroupNormalizationToHip>(ctx);
  for (llvm::StringRef root : {"onnx.LeakyRelu", "onnx.Add"})
    patterns.add<NormEpilogueToHip>(ctx, root);
}

} // namespace hip
} // namespace mlir
