/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

// Input slots of com.microsoft.SparsePagedAttention.
constexpr size_t kQuery = 0;
constexpr size_t kKey = 1;
constexpr size_t kValue = 2;
constexpr size_t kKeyCache = 3;
constexpr size_t kValueCache = 4;
constexpr size_t kCumulativeSequenceLength = 5;
constexpr size_t kPastSeqlens = 6;
constexpr size_t kBlockTable = 7;
constexpr size_t kSlotMapping = 8;
constexpr size_t kSelectedIndices = 9;
constexpr size_t kSelectedCounts = 10;
constexpr size_t kAttentionMetadata = 21;
constexpr size_t kMinOperands = 11;
constexpr size_t kMaxOperands = 22;

/// com.microsoft.SparsePagedAttention (attention_mode = selected_only,
/// selected_kv_source = main) -> hip.sparse_paged_attention
///
/// The auxiliary cache, slot_mapping, rotary and QK-norm prologue, head_sink
/// and the quantized caches are not computed: they must be omitted, or keep
/// their defaults.
struct SparsePagedAttentionToHip : public mlir::RewritePattern {
  SparsePagedAttentionToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult SparsePagedAttentionToHip::matchAndRewrite(
    mlir::Operation *op, mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "SparsePagedAttention") {
    return rewriter.notifyMatchFailure(op,
                                       "not a SparsePagedAttention operation");
  }
  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft") {
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for SparsePagedAttention");
  }

  const size_t numOps = op->getNumOperands();
  if (numOps < kMinOperands || numOps > kMaxOperands) {
    return rewriter.notifyMatchFailure(
        op, "SparsePagedAttention expects between 11 and 22 operands");
  }
  auto optionalOperand = [&](size_t idx) -> mlir::Value {
    if (idx >= numOps) {
      return nullptr;
    }
    mlir::Value val = op->getOperand(idx);
    return mlir::isa<mlir::NoneType>(val.getType()) ? mlir::Value() : val;
  };

  // Everything between the selection inputs and attention_metadata is an
  // optional feature this lowering does not compute.
  for (size_t idx = kSlotMapping; idx < kAttentionMetadata && idx < numOps;
       ++idx) {
    if (idx == kSelectedIndices || idx == kSelectedCounts) {
      continue;
    }
    if (optionalOperand(idx)) {
      return rewriter.notifyMatchFailure(
          op, "SparsePagedAttention optional input is not supported");
    }
  }
  for (size_t idx :
       {kQuery, kKey, kValue, kKeyCache, kValueCache, kCumulativeSequenceLength,
        kPastSeqlens, kBlockTable, kSelectedIndices, kSelectedCounts}) {
    if (!optionalOperand(idx)) {
      return rewriter.notifyMatchFailure(
          op, "SparsePagedAttention required input is missing");
    }
  }
  if (op->getNumResults() != 3) {
    return rewriter.notifyMatchFailure(
        op, "SparsePagedAttention requires the key_cache_out and "
            "value_cache_out results");
  }

  // Attributes the lowering does not implement are accepted only at their
  // ONNX defaults.
  auto intAttrIs = [&](const char *name, int64_t defaultVal) {
    auto attr = op->getAttrOfType<mlir::IntegerAttr>(name);
    return !attr || attr.getValue().getSExtValue() == defaultVal;
  };
  auto floatAttrIs = [&](const char *name, double defaultVal) {
    auto attr = op->getAttrOfType<mlir::FloatAttr>(name);
    return !attr || attr.getValueAsDouble() == defaultVal;
  };
  auto stringAttrIs = [&](const char *name, llvm::StringRef defaultVal) {
    auto attr = op->getAttrOfType<mlir::StringAttr>(name);
    // An empty string default reaches the compiler as a single NUL character.
    return !attr || attr.getValue().rtrim('\0') == defaultVal;
  };
  if (!stringAttrIs("attention_mode", "selected_only") ||
      !stringAttrIs("selected_kv_source", "main") ||
      !stringAttrIs("k_quant_type", "NONE") ||
      !stringAttrIs("v_quant_type", "NONE") || !intAttrIs("do_rotary", 0) ||
      !intAttrIs("is_causal", 1) || !intAttrIs("auxiliary_kv_shared", 0) ||
      !intAttrIs("local_window_size", -1) || !floatAttrIs("softcap", 0.0)) {
    return rewriter.notifyMatchFailure(
        op, "SparsePagedAttention variant is not supported");
  }

  auto numHeadsAttr = op->getAttrOfType<mlir::IntegerAttr>("num_heads");
  auto kvNumHeadsAttr = op->getAttrOfType<mlir::IntegerAttr>("kv_num_heads");
  if (!numHeadsAttr || !kvNumHeadsAttr) {
    return rewriter.notifyMatchFailure(
        op, "missing num_heads or kv_num_heads attribute");
  }

  mlir::Value query = op->getOperand(kQuery);
  mlir::Value key = op->getOperand(kKey);
  mlir::Value value = op->getOperand(kValue);
  mlir::Value keyCache = op->getOperand(kKeyCache);
  mlir::Value valueCache = op->getOperand(kValueCache);

  // The runtime ABI carries only the element size, so only f16 is accepted.
  for (mlir::Value tensor : {query, key, value, keyCache, valueCache}) {
    auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(tensor.getType());
    if (!tensorType || !tensorType.getElementType().isF16()) {
      return rewriter.notifyMatchFailure(
          op, "SparsePagedAttention supports only f16 tensors");
    }
  }
  auto outputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  auto keyCacheOutType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(1).getType());
  auto valueCacheOutType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(2).getType());
  if (!outputType || !keyCacheOutType || !valueCacheOutType) {
    return rewriter.notifyMatchFailure(
        op, "SparsePagedAttention results must be ranked tensors");
  }

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure)) {
    return rewriter.notifyMatchFailure(op, "missing context argument");
  }
  mlir::Location loc = op->getLoc();

  // scale == 0 selects 1 / sqrt(head_size); the lowering or the runtime
  // resolves it.
  auto scaleOnnx = op->getAttrOfType<mlir::FloatAttr>("scale");
  auto scaleAttr = rewriter.getF32FloatAttr(
      scaleOnnx ? static_cast<float>(scaleOnnx.getValueAsDouble()) : 0.0f);

  // The present caches are fresh graph outputs. Sharing the past buffer is
  // decided by the output allocator, as for any other present tensor.
  mlir::Value outputInit = createEmptyTensor(rewriter, loc, outputType, query);
  mlir::Value keyCacheOutInit =
      createEmptyTensor(rewriter, loc, keyCacheOutType, keyCache);
  mlir::Value valueCacheOutInit =
      createEmptyTensor(rewriter, loc, valueCacheOutType, valueCache);

  // Kept as an operand so the graph input stays live. The kernel does not
  // read it: every length is read on the device.
  mlir::Value attentionMetadata = optionalOperand(kAttentionMetadata);

  llvm::SmallVector<mlir::Value> operands = {
      *ctxOrFailure, query, key, value, keyCache, valueCache};
  for (size_t idx : {kCumulativeSequenceLength, kPastSeqlens, kBlockTable,
                     kSelectedIndices, kSelectedCounts}) {
    operands.push_back(op->getOperand(idx));
  }
  if (attentionMetadata) {
    operands.push_back(attentionMetadata);
  }
  operands.append({outputInit, keyCacheOutInit, valueCacheOutInit});

  auto state = mlir::OperationState(loc, "hip.sparse_paged_attention");
  state.addOperands(operands);
  state.addTypes({outputType, keyCacheOutType, valueCacheOutType});
  state.addAttribute("num_heads", rewriter.getI64IntegerAttr(
                                      numHeadsAttr.getValue().getSExtValue()));
  state.addAttribute(
      "kv_num_heads",
      rewriter.getI64IntegerAttr(kvNumHeadsAttr.getValue().getSExtValue()));
  state.addAttribute("scale", scaleAttr);
  mlir::Operation *hipOp = rewriter.create(state);
  rewriter.replaceOp(op, hipOp->getResults());
  return mlir::success();
}

} // namespace

void populateSparsePagedAttentionConversionPatterns(RewritePatternSet &patterns,
                                                    MLIRContext *ctx) {
  patterns.add<SparsePagedAttentionToHip>(ctx);
}

} // namespace hip
} // namespace mlir
