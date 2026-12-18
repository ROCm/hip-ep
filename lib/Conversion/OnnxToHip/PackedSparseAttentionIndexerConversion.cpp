/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include <cmath>

namespace mlir {
namespace hip {
namespace {

constexpr int64_t kHeadSize = 128;
constexpr int64_t kMaxHeads = 8;
constexpr int64_t kMaxBlockTopK = 512;
constexpr int64_t kMaxCompressRatio = 32;

// Input and output slots of com.microsoft.PackedSparseAttentionIndexer.
constexpr size_t kKeyIdx = 1;
constexpr size_t kPastKeyStateIdx = 12;
constexpr size_t kPastKvBufferIdx = 13;
constexpr size_t kPastStateLengthsIdx = 15;
constexpr size_t kMinOperands = 16;
constexpr size_t kMinResults = 6;
constexpr size_t kPresentGateBufferIdx = 4;

/// com.microsoft.PackedSparseAttentionIndexer (policy_mode = qsa)
///   -> hip.packed_sparse_attention_indexer
///
/// The csa-only inputs and outputs (gate, position_bias, head_weights,
/// position_ids, the gate buffer) and the optional state-capture / IndexShare
/// interfaces are not supported: they must be omitted.
struct PackedSparseAttentionIndexerToHip : public mlir::RewritePattern {
  PackedSparseAttentionIndexerToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult PackedSparseAttentionIndexerToHip::matchAndRewrite(
    mlir::Operation *op, mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr ||
      funcNameAttr.getValue() != "PackedSparseAttentionIndexer") {
    return rewriter.notifyMatchFailure(
        op, "not a PackedSparseAttentionIndexer operation");
  }
  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft") {
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for PackedSparseAttentionIndexer");
  }

  auto policy = op->getAttrOfType<mlir::StringAttr>("policy_mode");
  if (!policy || policy.getValue() != "qsa") {
    return rewriter.notifyMatchFailure(op, "policy_mode must be qsa");
  }
  for (llvm::StringRef name :
       {"index_topk", "head_weight_scale", "indexshare_state_policy",
        "max_output_entries"}) {
    if (op->hasAttr(name)) {
      return rewriter.notifyMatchFailure(
          op, "csa and IndexShare attributes are not supported");
    }
  }
  if (auto capacity =
          op->getAttrOfType<mlir::IntegerAttr>("state_update_capacity")) {
    if (capacity.getValue().getSExtValue() != 0) {
      return rewriter.notifyMatchFailure(op, "state_update_capacity must be 0");
    }
  }
  auto ratioAttr = op->getAttrOfType<mlir::IntegerAttr>("compress_ratio");
  auto budgetAttr = op->getAttrOfType<mlir::IntegerAttr>("token_budget");
  auto capacityAttr = op->getAttrOfType<mlir::IntegerAttr>("state_capacity");
  if (!ratioAttr || !budgetAttr || !capacityAttr) {
    return rewriter.notifyMatchFailure(
        op, "compress_ratio, token_budget and state_capacity are required");
  }
  const int64_t ratio = ratioAttr.getValue().getSExtValue();
  const int64_t budget = budgetAttr.getValue().getSExtValue();
  const int64_t stateCapacity = capacityAttr.getValue().getSExtValue();
  if (ratio <= 0 || ratio > kMaxCompressRatio || budget <= 0 ||
      budget % ratio != 0 || budget / ratio > kMaxBlockTopK) {
    return rewriter.notifyMatchFailure(
        op, "token_budget must be a positive multiple of compress_ratio "
            "(at most 32) with at most 512 blocks");
  }
  float epsilon = 1e-6f;
  if (auto attr = op->getAttrOfType<mlir::FloatAttr>("epsilon")) {
    epsilon = static_cast<float>(attr.getValueAsDouble());
  }
  if (!std::isfinite(epsilon) || epsilon < 0.0f) {
    return rewriter.notifyMatchFailure(
        op, "epsilon must be finite and non-negative");
  }
  float scale = 1.0f / std::sqrt(static_cast<float>(kHeadSize));
  if (auto attr = op->getAttrOfType<mlir::FloatAttr>("scale")) {
    scale = static_cast<float>(attr.getValueAsDouble());
  }

  const size_t numOps = op->getNumOperands();
  if (numOps < kMinOperands || numOps > 22) {
    return rewriter.notifyMatchFailure(
        op, "PackedSparseAttentionIndexer expects 16-22 operands");
  }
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
  // Operands 8-11 (gate .. position_ids), 14 (past_gate_buffer) and 16-21
  // (state capture, IndexShare) are not used by the qsa policy.
  for (size_t idx = 8; idx < numOps; ++idx) {
    if (idx != kPastKeyStateIdx && idx != kPastKvBufferIdx &&
        idx != kPastStateLengthsIdx && getOptionalOperand(idx)) {
      return rewriter.notifyMatchFailure(
          op, "csa, state capture and IndexShare inputs are not supported");
    }
  }
  const size_t numResults = op->getNumResults();
  if (numResults < kMinResults) {
    return rewriter.notifyMatchFailure(
        op, "PackedSparseAttentionIndexer expects at least 6 results");
  }
  for (size_t idx = kMinResults; idx < numResults; ++idx) {
    if (!op->getResult(idx).use_empty()) {
      return rewriter.notifyMatchFailure(
          op, "state_update, indexshare_status and state_status results are "
              "not supported");
    }
  }
  if (!op->getResult(kPresentGateBufferIdx).use_empty()) {
    return rewriter.notifyMatchFailure(
        op, "present_gate_buffer is csa only and must be unused");
  }

  mlir::Value query = op->getOperand(0);
  mlir::Value key = getOptionalOperand(kKeyIdx);
  mlir::Value queryNormWeight = getOptionalOperand(2);
  mlir::Value keyNormWeight = getOptionalOperand(3);
  mlir::Value cosCache = getOptionalOperand(4);
  mlir::Value sinCache = getOptionalOperand(5);
  mlir::Value cumulative = getOptionalOperand(6);
  mlir::Value pastLengths = getOptionalOperand(7);
  mlir::Value pastKeyState = getOptionalOperand(kPastKeyStateIdx);
  mlir::Value pastKvBuffer = getOptionalOperand(kPastKvBufferIdx);
  mlir::Value pastStateLengths = getOptionalOperand(kPastStateLengthsIdx);
  if (!queryNormWeight || !keyNormWeight || !cosCache || !sinCache ||
      !cumulative || !pastLengths || !pastKeyState || !pastKvBuffer ||
      !pastStateLengths) {
    return rewriter.notifyMatchFailure(
        op, "norm weights, rotary caches, sequence lengths and the qsa "
            "state inputs are required");
  }

  auto queryType = mlir::dyn_cast<mlir::RankedTensorType>(query.getType());
  if (!queryType || queryType.getRank() != 2 || queryType.isDynamicDim(1)) {
    return rewriter.notifyMatchFailure(
        op, "query must be rank 2 with a static width");
  }
  mlir::Type elem = queryType.getElementType();
  if (!elem.isF16() && !elem.isF32()) {
    return rewriter.notifyMatchFailure(op, "element type must be f16 or f32");
  }
  const int64_t width = queryType.getDimSize(1);
  const int64_t numHeads = key ? width / kHeadSize : width / kHeadSize - 1;
  if (width % kHeadSize != 0 || numHeads < 1 || numHeads > kMaxHeads) {
    return rewriter.notifyMatchFailure(
        op, "query must be [T, N * 128] with a key or [T, (N + 1) * 128] "
            "without one, 1 <= N <= 8");
  }

  constexpr int64_t kAny = mlir::ShapedType::kDynamic;
  auto matches = [](mlir::Type type, mlir::Type expectedElem,
                    llvm::ArrayRef<int64_t> expected) {
    auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(type);
    if (!ranked || ranked.getElementType() != expectedElem ||
        ranked.getRank() != static_cast<int64_t>(expected.size())) {
      return false;
    }
    for (auto [i, want] : llvm::enumerate(expected)) {
      int64_t got = ranked.getDimSize(i);
      if (want != mlir::ShapedType::kDynamic &&
          got != mlir::ShapedType::kDynamic && got != want) {
        return false;
      }
    }
    return true;
  };
  mlir::Type i32 = rewriter.getI32Type();
  const int64_t tokens = queryType.getDimSize(0);

  auto stateType =
      mlir::dyn_cast<mlir::RankedTensorType>(pastKeyState.getType());
  if (!stateType || stateType.getRank() != 3 || stateType.isDynamicDim(1) ||
      stateType.isDynamicDim(2) || stateType.getDimSize(1) != stateCapacity) {
    return rewriter.notifyMatchFailure(
        op, "past_key_state must be [B, state_capacity, 128] with static "
            "capacity");
  }
  const int64_t batch = stateType.getDimSize(0);
  const int64_t pending = 2 * ratio - 1;

  if ((key && !matches(key.getType(), elem, {tokens, kHeadSize})) ||
      !matches(queryNormWeight.getType(), elem, {kHeadSize}) ||
      !matches(keyNormWeight.getType(), elem, {kHeadSize})) {
    return rewriter.notifyMatchFailure(
        op, "key must be [T, 128] and the norm weights [128] of the query "
            "type");
  }
  auto cosType = mlir::dyn_cast<mlir::RankedTensorType>(cosCache.getType());
  if (!cosType || (cosType.getRank() != 2 && cosType.getRank() != 3) ||
      cosType.isDynamicDim(cosType.getRank() - 1)) {
    return rewriter.notifyMatchFailure(
        op, "cos_cache must be rank 2 or 3 with a static rotary width");
  }
  const int64_t cosRank = cosType.getRank();
  const int64_t rotary = cosType.getDimSize(cosRank - 1);
  if (rotary <= 0 || rotary % 2 != 0 || rotary > kHeadSize) {
    return rewriter.notifyMatchFailure(
        op, "rotary width must be even and in (0, 128]");
  }
  llvm::SmallVector<int64_t> cacheShape = {kAny, rotary};
  if (cosRank == 3) {
    cacheShape.insert(cacheShape.begin(), batch);
  }
  if (!matches(cosCache.getType(), elem, cacheShape) ||
      !matches(sinCache.getType(), elem, cacheShape)) {
    return rewriter.notifyMatchFailure(
        op, "cos/sin caches must be [X, R] or [B, X, R] of the query type");
  }
  const int64_t batchPlusOne =
      mlir::ShapedType::isDynamic(batch) ? kAny : batch + 1;
  if (!matches(cumulative.getType(), i32, {batchPlusOne}) ||
      !matches(pastLengths.getType(), i32, {batch}) ||
      !matches(pastStateLengths.getType(), i32, {batch, 2})) {
    return rewriter.notifyMatchFailure(
        op, "cumulative_sequence_lengths must be i32 [B + 1], "
            "past_sequence_lengths i32 [B] and past_state_lengths i32 [B, 2]");
  }
  if (!matches(pastKeyState.getType(), elem,
               {batch, stateCapacity, kHeadSize}) ||
      !matches(pastKvBuffer.getType(), elem, {batch, pending, kHeadSize})) {
    return rewriter.notifyMatchFailure(
        op, "past_key_state must be [B, capacity, 128] and past_kv_buffer "
            "[B, 2 * compress_ratio - 1, 128] of the query type");
  }

  const int64_t capacity = budget + ratio - 1;
  auto selectedType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  auto countsType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(1).getType());
  auto presentStateType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(2).getType());
  auto presentBufferType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(3).getType());
  auto presentLengthsType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(5).getType());
  if (!matches(op->getResult(0).getType(), i32, {tokens, capacity}) ||
      !matches(op->getResult(1).getType(), i32, {tokens}) ||
      !matches(op->getResult(2).getType(), elem,
               {batch, stateCapacity, kHeadSize}) ||
      !matches(op->getResult(3).getType(), elem, {batch, pending, kHeadSize}) ||
      !matches(op->getResult(5).getType(), i32, {batch, 2})) {
    return rewriter.notifyMatchFailure(
        op, "results must be selected_indices i32 [T, token_budget + r - 1], "
            "selected_counts i32 [T] and present state tensors shaped like "
            "their past inputs");
  }

  // Only the leading (token or request) dim of a result may be dynamic; the
  // inits below read just that one.
  for (auto type : {selectedType, countsType, presentStateType,
                    presentBufferType, presentLengthsType}) {
    for (int64_t i : llvm::seq<int64_t>(1, type.getRank())) {
      if (type.isDynamicDim(i)) {
        return rewriter.notifyMatchFailure(
            op, "result dims past the first must be static");
      }
    }
  }

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure)) {
    return rewriter.notifyMatchFailure(op, "missing context argument");
  }
  mlir::Location loc = op->getLoc();

  // The dynamic dims of an init, read from `source` at the same dims.
  auto emptyLike = [&](mlir::RankedTensorType type, mlir::Value source,
                       llvm::ArrayRef<int64_t> sourceDims) {
    llvm::SmallVector<mlir::Value> dims;
    for (auto [i, srcDim] : llvm::enumerate(sourceDims)) {
      if (type.isDynamicDim(i)) {
        dims.push_back(
            mlir::tensor::DimOp::create(rewriter, loc, source, srcDim));
      }
    }
    return mlir::tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                         type.getElementType(), dims)
        .getResult();
  };
  mlir::Value selectedInit = emptyLike(selectedType, query, {0});
  mlir::Value countsInit = emptyLike(countsType, query, {0});
  mlir::Value presentStateInit = emptyLike(presentStateType, pastKeyState, {0});
  mlir::Value presentBufferInit =
      emptyLike(presentBufferType, pastKvBuffer, {0});
  mlir::Value presentLengthsInit =
      emptyLike(presentLengthsType, pastStateLengths, {0});

  llvm::SmallVector<mlir::Value> operands = {*ctxOrFailure, query};
  if (key) {
    operands.push_back(key);
  }
  operands.append({queryNormWeight, keyNormWeight, cosCache, sinCache,
                   cumulative, pastLengths, pastKeyState, pastKvBuffer,
                   pastStateLengths, selectedInit, countsInit, presentStateInit,
                   presentBufferInit, presentLengthsInit});

  auto state = mlir::OperationState(loc, "hip.packed_sparse_attention_indexer");
  state.addOperands(operands);
  state.addTypes({selectedType, countsType, presentStateType, presentBufferType,
                  presentLengthsType});
  state.addAttribute("compress_ratio", rewriter.getI64IntegerAttr(ratio));
  state.addAttribute("token_budget", rewriter.getI64IntegerAttr(budget));
  state.addAttribute("epsilon", rewriter.getF32FloatAttr(epsilon));
  state.addAttribute("scale", rewriter.getF32FloatAttr(scale));
  mlir::Operation *hipOp = rewriter.create(state);

  // The csa-only gate buffer and the optional trailing results are unused;
  // any value of the hip op stands in for them.
  llvm::SmallVector<mlir::Value> replacements(numResults, hipOp->getResult(3));
  replacements[0] = hipOp->getResult(0);
  replacements[1] = hipOp->getResult(1);
  replacements[2] = hipOp->getResult(2);
  replacements[3] = hipOp->getResult(3);
  replacements[5] = hipOp->getResult(4);
  rewriter.replaceOp(op, replacements);
  return mlir::success();
}

} // namespace

void populatePackedSparseAttentionIndexerConversionPatterns(
    RewritePatternSet &patterns, MLIRContext *ctx) {
  patterns.add<PackedSparseAttentionIndexerToHip>(ctx);
}

} // namespace hip
} // namespace mlir
