/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include <cmath>

namespace mlir {
namespace hip {
namespace {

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
  const auto capacity = readInt("state_update_capacity", 0);
  if (capacity < 0)
    return rewriter.notifyMatchFailure(op, "capture capacity must be nonnegative");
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
  if (!capacity && (getOptionalOperand(9) || getOptionalOperand(10))) {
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
  if (op->getNumResults() != (capacity ? 3u : 2u)) {
    return rewriter.notifyMatchFailure(op, "unexpected GatedDeltaNet results");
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
  llvm::SmallVector<int64_t, 3> gateShape;
  if (!hasCuSeqlens) {
    gateShape.push_back(batch);
  }
  gateShape.push_back(seq);
  gateShape.push_back(numHeadsV);
  auto decayType = mlir::dyn_cast<mlir::RankedTensorType>(decay.getType());
  if (!decayType ||
      (!decayType.getElementType().isF16() &&
       !decayType.getElementType().isF32()) ||
      !matches(decay, decayType.getElementType(), gateShape)) {
    return rewriter.notifyMatchFailure(
        op, hasCuSeqlens ? "decay must be f32 or f16 [T, Hv]"
                         : "decay must be f32 or f16 [B, L, Hv]");
  }
  if (!matches(beta, decayType.getElementType(), gateShape)) {
    return rewriter.notifyMatchFailure(
        op, hasCuSeqlens ? "beta must be [T, Hv] of decay's element type"
                         : "beta must be [B, L, Hv] of decay's element type");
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
  if (capacity) {
    auto counts = getOptionalOperand(9);
    auto activity = getOptionalOperand(10);
    const auto keyHeads = qkWidth / (2 * headSizeQk);
    auto updates = dyn_cast<RankedTensorType>(op->getResult(2).getType());
    if (!hasCuSeqlens || !elem.isF16() || headSizeQk != 128 ||
        headSizeV != 128 || numHeadsV <= 0 || numHeadsV > 65535 ||
        keyHeads <= 0 || keyHeads > numHeadsV ||
        decayType.getElementType() != f32 || !counts || !activity ||
        !matches(counts, rewriter.getI32Type(), {batch}) ||
        !matches(activity, rewriter.getI32Type(), {1}) || !updates ||
        !std::isfinite(scale) || scale < 0 ||
        readInt("chunk_size", 64) != 64)
      return op->emitError("unsupported packed gated-delta capture layout");
    const auto widthPerToken = numHeadsV + keyHeads * 128 + numHeadsV * 128;
    if (capacity > INT64_MAX / widthPerToken)
      return rewriter.notifyMatchFailure(op, "capture width overflows i64");
    const auto width = capacity * widthPerToken;
    if (!matches(op->getResult(2), f32, {batch, width}) ||
        updates.getDimSize(1) != width)
      return op->emitError("unsupported packed gated-delta capture layout");
    auto outputInit = createEmptyTensor(rewriter, loc, outputType, qkv);
    auto finalInit = createEmptyTensor(rewriter, loc, finalType, initialState);
    OperationState state(loc, "hip.varlen_gated_delta_net_updates");
    state.addOperands({*ctxOrFailure, qkv, cuSeqlens, decay, beta,
                       initialState, aLog, dtBias, counts, activity, outputInit,
                       finalInit, createEmptyTensor(rewriter, loc, updates,
                                                     initialState)});
    state.addTypes({outputType, finalType, updates});
    state.addAttribute("key_heads", rewriter.getI64IntegerAttr(keyHeads));
    state.addAttribute("value_heads", rewriter.getI64IntegerAttr(numHeadsV));
    state.addAttribute("state_update_capacity", rewriter.getI64IntegerAttr(capacity));
    state.addAttribute("scale", rewriter.getF32FloatAttr(
                                   scale == 0 ? 1.0 / std::sqrt(128.0) : scale));
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }

  auto outputInit = createEmptyTensor(rewriter, loc, outputType, qkv);
  auto finalInit = createEmptyTensor(rewriter, loc, finalType, initialState);
  auto state = mlir::OperationState(loc, "hip.gated_delta_net");
  state.addOperands({*ctxOrFailure, qkv, decay, beta});
  if (hasCuSeqlens) {
    state.addOperands(cuSeqlens);
  }
  state.addOperands({initialState, aLog, dtBias, outputInit, finalInit});
  state.addTypes({outputType, finalType});
  state.addAttribute("scale", rewriter.getF32FloatAttr(scale));
  mlir::Operation *hipOp = rewriter.create(state);
  rewriter.replaceOp(op, hipOp->getResults());
  return mlir::success();
}

struct GatedDeltaNetStateReplayToHip : RewritePattern {
  explicit GatedDeltaNetStateReplayToHip(MLIRContext *ctx)
      : RewritePattern("onnx.Custom", 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    auto name = op->getAttrOfType<StringAttr>("function_name");
    auto domain = op->getAttrOfType<StringAttr>("domain_name");
    if (!name || name.getValue() != "GatedDeltaNetStateReplay" || !domain ||
        domain.getValue() != "com.amd")
      return failure();
    if (op->getNumOperands() != 4 || op->getNumResults() != 1)
      return op->emitError("state replay requires four inputs and one output");
    for (Value value : op->getOperands().take_front(3)) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type || type.getRank() != 1 || !type.getElementType().isF32())
        return op->emitError("state replay requires flat FP32 buffers");
    }
    auto metadata = dyn_cast<RankedTensorType>(op->getOperand(3).getType());
    auto output = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    auto destination = cast<RankedTensorType>(op->getOperand(2).getType());
    if (!metadata || metadata.getRank() != 1 ||
        !metadata.getElementType().isInteger(64) ||
        metadata.getDimSize(0) != 11 || !output || output.getRank() != 1 ||
        !output.getElementType().isF32() ||
        (!output.isDynamicDim(0) && !destination.isDynamicDim(0) &&
         output.getDimSize(0) != destination.getDimSize(0)))
      return op->emitError("state replay requires int64[11] metadata and a "
                           "result matching the destination");
    auto context = getContextArg(op, rewriter);
    if (failed(context))
      return failure();
    OperationState state(op->getLoc(), "hip.gated_delta_net_state_replay");
    state.addOperands(*context);
    state.addOperands(op->getOperands());
    state.addOperands(createEmptyTensor(rewriter, op->getLoc(), output,
                                        op->getOperand(2)));
    state.addTypes(output);
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};

} // namespace

void populateGatedDeltaNetConversionPatterns(RewritePatternSet &patterns,
                                             MLIRContext *ctx) {
  patterns.add<GatedDeltaNetToHip, GatedDeltaNetStateReplayToHip>(ctx);
}

} // namespace hip
} // namespace mlir
