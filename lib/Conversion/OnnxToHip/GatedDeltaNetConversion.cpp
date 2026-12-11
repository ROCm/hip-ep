/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

/// decay = Cast<f32>(Split(x)[0]), beta = Cast<f32>(Split(x)[1]) with x an
/// f16 [.., 2*Hv] tensor split in halves over its last axis -> both operands
/// become x and the op is stamped kGdnPackedGatesAttr. The kernel reads the
/// f16 halves and converts them, which is exact, instead of a strided copy
/// and a cast of each half per call (four launches per layer at decode).
struct GatedDeltaNetGateFold : public mlir::RewritePattern {
  GatedDeltaNetGateFold(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    auto fn = op->getAttrOfType<mlir::StringAttr>("function_name");
    auto domain = op->getAttrOfType<mlir::StringAttr>("domain_name");
    if (!fn || fn.getValue() != "GatedDeltaNet" || !domain ||
        domain.getValue() != "com.microsoft" ||
        op->hasAttr(kGdnPackedGatesAttr) || op->getNumOperands() < 6) {
      return rewriter.notifyMatchFailure(op, "not an unfolded GatedDeltaNet");
    }
    constexpr unsigned kDecayIdx = 4;
    constexpr unsigned kBetaIdx = 5;
    auto castSource = [](mlir::Value v) -> mlir::Value {
      mlir::Operation *def = v.getDefiningOp();
      auto out = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
      if (!def || def->getName().getStringRef() != "onnx.Cast" ||
          def->getNumOperands() != 1 || !v.hasOneUse() || !out ||
          !out.getElementType().isF32()) {
        return nullptr;
      }
      auto in =
          mlir::dyn_cast<mlir::RankedTensorType>(def->getOperand(0).getType());
      return in && in.getElementType().isF16() ? def->getOperand(0) : nullptr;
    };
    mlir::Value decayHalf = castSource(op->getOperand(kDecayIdx));
    mlir::Value betaHalf = castSource(op->getOperand(kBetaIdx));
    if (!decayHalf || !betaHalf) {
      return rewriter.notifyMatchFailure(op, "decay/beta are not f16 casts");
    }
    mlir::Operation *split = decayHalf.getDefiningOp();
    if (!split || split->getName().getStringRef() != "onnx.Split" ||
        split->getNumResults() != 2 || decayHalf != split->getResult(0) ||
        betaHalf != split->getResult(1) || !decayHalf.hasOneUse() ||
        !betaHalf.hasOneUse()) {
      return rewriter.notifyMatchFailure(op, "decay/beta are not one Split");
    }
    mlir::Value packed = split->getOperand(0);
    auto packedType = mlir::dyn_cast<mlir::RankedTensorType>(packed.getType());
    auto halfType = mlir::dyn_cast<mlir::RankedTensorType>(decayHalf.getType());
    auto otherType = mlir::dyn_cast<mlir::RankedTensorType>(betaHalf.getType());
    if (!packedType || !halfType || !otherType ||
        !packedType.getElementType().isF16() ||
        packedType.getRank() != halfType.getRank()) {
      return rewriter.notifyMatchFailure(op, "Split source is not f16");
    }
    const int64_t rank = packedType.getRank();
    int64_t axis = 0;
    if (auto attr = split->getAttrOfType<mlir::IntegerAttr>("axis")) {
      axis = attr.getValue().getSExtValue();
    }
    if (axis < 0) {
      axis += rank;
    }
    const int64_t width = halfType.getDimSize(rank - 1);
    if (axis != rank - 1 || mlir::ShapedType::isDynamic(width) ||
        otherType.getDimSize(rank - 1) != width ||
        packedType.getDimSize(rank - 1) != 2 * width) {
      return rewriter.notifyMatchFailure(
          op, "Split is not two equal halves of the last axis");
    }

    mlir::Operation *decayCast = op->getOperand(kDecayIdx).getDefiningOp();
    mlir::Operation *betaCast = op->getOperand(kBetaIdx).getDefiningOp();
    rewriter.modifyOpInPlace(op, [&] {
      op->setOperand(kDecayIdx, packed);
      op->setOperand(kBetaIdx, packed);
      op->setAttr(kGdnPackedGatesAttr, rewriter.getUnitAttr());
    });
    rewriter.eraseOp(decayCast);
    rewriter.eraseOp(betaCast);
    rewriter.eraseOp(split);
    return mlir::success();
  }
};

/// com.microsoft.GatedDeltaNet -> hip.gated_delta_net
struct GatedDeltaNetToHip : public mlir::RewritePattern {
  GatedDeltaNetToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
GatedDeltaNetToHip::matchAndRewrite(mlir::Operation *op,
                                    mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "GatedDeltaNet") {
    return rewriter.notifyMatchFailure(op, "not a GatedDeltaNet operation");
  }
  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft") {
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for GatedDeltaNet");
  }

  auto readStr = [&](llvm::StringRef name, llvm::StringRef defaultVal) {
    auto attr = op->getAttrOfType<mlir::StringAttr>(name);
    return attr ? attr.getValue() : defaultVal;
  };
  auto readInt = [&](llvm::StringRef name, int64_t defaultVal) {
    auto attr = op->getAttrOfType<mlir::IntegerAttr>(name);
    return attr ? attr.getValue().getSExtValue() : defaultVal;
  };
  if (readStr("update_rule", "gated_delta") != "gated_delta") {
    return rewriter.notifyMatchFailure(op, "update_rule must be gated_delta");
  }
  if (readStr("gate_activation", "none") != "qwen") {
    return rewriter.notifyMatchFailure(op, "gate_activation must be qwen");
  }
  if (readStr("beta_activation", "none") != "sigmoid") {
    return rewriter.notifyMatchFailure(op, "beta_activation must be sigmoid");
  }
  if (readInt("qk_l2_norm", 0) != 1) {
    return rewriter.notifyMatchFailure(op, "qk_l2_norm must be 1");
  }
  if (readInt("state_update_capacity", 0) != 0) {
    return rewriter.notifyMatchFailure(op, "state_update_capacity must be 0");
  }
  float scale = 0.0f;
  if (auto attr = op->getAttrOfType<mlir::FloatAttr>("scale")) {
    scale = static_cast<float>(attr.getValueAsDouble());
  }

  size_t numOps = op->getNumOperands();
  auto getOptionalOperand = [&](size_t idx) -> mlir::Value {
    if (idx >= numOps) {
      return nullptr;
    }
    mlir::Value val = op->getOperand(idx);
    if (mlir::isa<mlir::NoneType>(val.getType())) {
      return nullptr;
    }
    return val;
  };

  if (numOps < 9 || numOps > 11) {
    return rewriter.notifyMatchFailure(op,
                                       "GatedDeltaNet expects 9-11 operands");
  }
  if (getOptionalOperand(1) || getOptionalOperand(2)) {
    return rewriter.notifyMatchFailure(op, "only packed QKV is supported");
  }
  mlir::Value cuSeqlens = getOptionalOperand(3);
  const bool hasCuSeqlens = static_cast<bool>(cuSeqlens);
  if (getOptionalOperand(9) || getOptionalOperand(10)) {
    return rewriter.notifyMatchFailure(
        op, "capture_count / state_update_active are not supported");
  }
  mlir::Value qkv = op->getOperand(0);
  mlir::Value decay = getOptionalOperand(4);
  mlir::Value beta = getOptionalOperand(5);
  mlir::Value initialState = getOptionalOperand(6);
  mlir::Value aLog = getOptionalOperand(7);
  mlir::Value dtBias = getOptionalOperand(8);
  if (!decay || !beta || !initialState || !aLog || !dtBias) {
    return rewriter.notifyMatchFailure(
        op, "decay, beta, initial_state, a_log and dt_bias are required");
  }
  if (op->getNumResults() != 2) {
    return rewriter.notifyMatchFailure(op, "GatedDeltaNet expects 2 results");
  }

  // Ragged packing carries the request boundaries in cu_seqlens and a single
  // token axis; the uniform form keeps an explicit [B, L] pair.
  const int64_t qkvRank = hasCuSeqlens ? 2 : 3;
  auto qkvType = mlir::dyn_cast<mlir::RankedTensorType>(qkv.getType());
  if (!qkvType || qkvType.getRank() != qkvRank ||
      qkvType.isDynamicDim(qkvRank - 1)) {
    return rewriter.notifyMatchFailure(
        op, hasCuSeqlens
                ? "ragged query must be packed rank 2 with static last dim"
                : "query must be packed rank 3 with static last dim");
  }
  if (hasCuSeqlens) {
    auto cuType = mlir::dyn_cast<mlir::RankedTensorType>(cuSeqlens.getType());
    if (!cuType || cuType.getRank() != 1 ||
        !cuType.getElementType().isInteger(32)) {
      return rewriter.notifyMatchFailure(op, "cu_seqlens must be i32 rank 1");
    }
  }
  mlir::Type elem = qkvType.getElementType();
  if (!elem.isF16() && !elem.isF32()) {
    return rewriter.notifyMatchFailure(op, "query must be f16 or f32");
  }
  auto stateType =
      mlir::dyn_cast<mlir::RankedTensorType>(initialState.getType());
  if (!stateType || stateType.getRank() != 4 ||
      !stateType.getElementType().isF32()) {
    return rewriter.notifyMatchFailure(op, "initial_state must be rank 4 f32");
  }
  if (stateType.isDynamicDim(1) || stateType.isDynamicDim(2) ||
      stateType.isDynamicDim(3)) {
    return rewriter.notifyMatchFailure(op,
                                       "initial_state dims 1-3 must be static");
  }

  const int64_t packed = qkvType.getDimSize(qkvRank - 1);
  const int64_t numHeadsV = stateType.getDimSize(1);
  const int64_t headSizeV = stateType.getDimSize(2);
  const int64_t headSizeQk = stateType.getDimSize(3);
  if (headSizeQk != 32 && headSizeQk != 64 && headSizeQk != 128 &&
      headSizeQk != 256) {
    return rewriter.notifyMatchFailure(op, "dk must be 32, 64, 128 or 256");
  }
  const int64_t qkWidth = packed - numHeadsV * headSizeV;
  if (qkWidth <= 0 || qkWidth % (2 * headSizeQk) != 0) {
    return rewriter.notifyMatchFailure(
        op, "packed query width minus Hv*dv must be a positive multiple of "
            "2*dk");
  }
  if (numHeadsV % (qkWidth / (2 * headSizeQk)) != 0) {
    return rewriter.notifyMatchFailure(op, "Hv must be a multiple of Hqk");
  }

  auto matches = [](mlir::Value v, mlir::Type expectedElem,
                    llvm::ArrayRef<int64_t> expected) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    if (!type || type.getElementType() != expectedElem ||
        type.getRank() != static_cast<int64_t>(expected.size())) {
      return false;
    }
    for (auto [i, want] : llvm::enumerate(expected)) {
      int64_t got = type.getDimSize(i);
      if (want != mlir::ShapedType::kDynamic &&
          got != mlir::ShapedType::kDynamic && got != want) {
        return false;
      }
    }
    return true;
  };
  constexpr int64_t kAny = mlir::ShapedType::kDynamic;
  mlir::Type f32 = rewriter.getF32Type();
  const int64_t batch = hasCuSeqlens ? kAny : qkvType.getDimSize(0);
  const int64_t seq = qkvType.getDimSize(hasCuSeqlens ? 0 : 1);
  if (!matches(initialState, f32, {batch, kAny, kAny, kAny})) {
    return rewriter.notifyMatchFailure(op,
                                       "initial_state batch mismatches query");
  }
  // GatedDeltaNetGateFold leaves decay and beta both the f16 [.., 2*Hv]
  // projection.
  const bool packedGates = op->hasAttr(kGdnPackedGatesAttr);
  llvm::SmallVector<int64_t, 3> gateShape;
  if (!hasCuSeqlens) {
    gateShape.push_back(batch);
  }
  gateShape.push_back(seq);
  gateShape.push_back(packedGates ? 2 * numHeadsV : numHeadsV);
  mlir::Type gateElem = packedGates ? rewriter.getF16Type() : f32;
  if (packedGates && decay != beta) {
    return rewriter.notifyMatchFailure(op, "packed decay and beta differ");
  }
  if (!matches(decay, gateElem, gateShape)) {
    return rewriter.notifyMatchFailure(
        op, packedGates    ? "packed gates must be f16 [.., 2*Hv]"
            : hasCuSeqlens ? "decay must be f32 [T, Hv]"
                           : "decay must be f32 [B, L, Hv]");
  }
  if (!matches(beta, gateElem, gateShape)) {
    return rewriter.notifyMatchFailure(
        op, packedGates    ? "packed gates must be f16 [.., 2*Hv]"
            : hasCuSeqlens ? "beta must be f32 [T, Hv]"
                           : "beta must be f32 [B, L, Hv]");
  }
  if (!matches(aLog, f32, {numHeadsV})) {
    return rewriter.notifyMatchFailure(op, "a_log must be f32 [Hv]");
  }
  if (!matches(dtBias, f32, {numHeadsV})) {
    return rewriter.notifyMatchFailure(op, "dt_bias must be f32 [Hv]");
  }

  llvm::SmallVector<int64_t, 4> outputShape;
  if (!hasCuSeqlens) {
    outputShape.push_back(batch);
  }
  outputShape.push_back(seq);
  outputShape.push_back(numHeadsV);
  outputShape.push_back(headSizeV);
  auto outputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!outputType || !matches(op->getResult(0), elem, outputShape) ||
      outputType.isDynamicDim(outputType.getRank() - 1) ||
      outputType.isDynamicDim(outputType.getRank() - 2)) {
    return rewriter.notifyMatchFailure(
        op, "output must be [B, L, Hv, dv] ([T, Hv, dv] when ragged) with "
            "static Hv, dv");
  }
  auto finalType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(1).getType());
  if (!finalType ||
      !matches(op->getResult(1), f32,
               {stateType.getDimSize(0), numHeadsV, headSizeV, headSizeQk}) ||
      finalType.isDynamicDim(1) || finalType.isDynamicDim(2) ||
      finalType.isDynamicDim(3)) {
    return rewriter.notifyMatchFailure(
        op, "final_state must match initial_state shape");
  }

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure)) {
    return rewriter.notifyMatchFailure(op, "missing context argument");
  }

  mlir::Location loc = op->getLoc();
  mlir::Value outputInit = createEmptyTensor(rewriter, loc, outputType, qkv);
  mlir::Value finalInit =
      createEmptyTensor(rewriter, loc, finalType, initialState);

  auto state = mlir::OperationState(loc, "hip.gated_delta_net");
  state.addOperands({*ctxOrFailure, qkv, decay, beta});
  if (hasCuSeqlens) {
    state.addOperands(cuSeqlens);
  }
  state.addOperands({initialState, aLog, dtBias, outputInit, finalInit});
  state.addTypes({outputType, finalType});
  state.addAttribute("scale", rewriter.getF32FloatAttr(scale));
  if (packedGates) {
    state.addAttribute("packed_gates", rewriter.getUnitAttr());
  }
  mlir::Operation *hipOp = rewriter.create(state);
  rewriter.replaceOp(op, hipOp->getResults());
  return mlir::success();
}

} // namespace

void populateGatedDeltaNetConversionPatterns(RewritePatternSet &patterns,
                                             MLIRContext *ctx) {
  patterns.add<GatedDeltaNetToHip>(ctx);
}

void populateGatedDeltaNetGateFoldPatterns(RewritePatternSet &patterns,
                                           MLIRContext *ctx) {
  patterns.add<GatedDeltaNetGateFold>(ctx);
}

} // namespace hip
} // namespace mlir
