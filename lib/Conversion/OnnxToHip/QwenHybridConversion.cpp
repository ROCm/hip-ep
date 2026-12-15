/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include <cmath>

namespace mlir::hip {
namespace {

bool tensorMatches(Value value, Type element, ArrayRef<int64_t> shape) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getElementType() != element ||
      type.getRank() != static_cast<int64_t>(shape.size()))
    return false;
  for (auto [index, size] : llvm::enumerate(shape))
    if (size >= 0 && type.getDimSize(index) != size)
      return false;
  return true;
}

bool compatibleShape(Value lhs, Value rhs) {
  auto a = dyn_cast<RankedTensorType>(lhs.getType());
  auto b = dyn_cast<RankedTensorType>(rhs.getType());
  if (!a || !b || a.getElementType() != b.getElementType() ||
      a.getRank() != b.getRank())
    return false;
  for (int64_t i = 0; i < a.getRank(); ++i)
    if (!a.isDynamicDim(i) && !b.isDynamicDim(i) &&
        a.getDimSize(i) != b.getDimSize(i))
      return false;
  return true;
}

struct QwenHybridToHip : RewritePattern {
  explicit QwenHybridToHip(MLIRContext *ctx)
      : RewritePattern("onnx.Custom", 2, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    auto name = op->getAttrOfType<StringAttr>("function_name");
    auto domain = op->getAttrOfType<StringAttr>("domain_name");
    if (!name || !domain)
      return failure();
    StringRef kind = name.getValue();
    if (domain.getValue() == "com.amd" && kind == "GatedDeltaNetStateReplay") {
      if (op->getNumOperands() != 4 || op->getNumResults() != 1 ||
          !tensorMatches(op->getOperand(0), rewriter.getF32Type(), {-1}) ||
          !tensorMatches(op->getOperand(1), rewriter.getF32Type(), {-1}) ||
          !tensorMatches(op->getOperand(2), rewriter.getF32Type(), {-1}) ||
          !tensorMatches(op->getOperand(3), rewriter.getI64Type(), {11}) ||
          !compatibleShape(op->getResult(0), op->getOperand(2)))
        return op->emitError("HIP state replay requires FP32 flat buffers and "
                             "int64 metadata[11]");
      auto context = getContextArg(op, rewriter);
      if (failed(context))
        return op->emitError("HIP state replay requires runtime context");
      OperationState state(op->getLoc(), "hip.gated_delta_net_state_replay");
      state.addOperands(*context);
      state.addOperands(op->getOperands());
      auto type = cast<RankedTensorType>(op->getResult(0).getType());
      state.addOperands(
          createEmptyTensor(rewriter, op->getLoc(), type, op->getOperand(2)));
      state.addTypes(type);
      rewriter.replaceOp(op, rewriter.create(state)->getResults());
      return success();
    }
    if (domain.getValue() != "com.microsoft")
      return failure();
    if (kind != "VarlenCausalConvWithState" && kind != "GatedDeltaNet" &&
        kind != "GatedRMSNorm" && kind != "MRotaryEmbedding")
      return failure();
    const auto reject = [&](StringRef reason) {
      return op->emitError("HIP ") << kind << ": " << reason;
    };
    const auto integer = [&](StringRef key, int64_t fallback) {
      auto attr = op->getAttrOfType<IntegerAttr>(key);
      return attr ? attr.getInt() : fallback;
    };
    const auto floating = [&](StringRef key, double fallback) {
      auto attr = op->getAttrOfType<FloatAttr>(key);
      return attr ? attr.getValueAsDouble() : fallback;
    };
    const auto stringIs = [&](StringRef key, StringRef expected,
                              StringRef fallback) {
      auto attr = op->getAttrOfType<StringAttr>(key);
      return (attr ? attr.getValue() : fallback) == expected;
    };
    // Keep the upstream batched schemas on their existing lowering paths.
    if (kind == "MRotaryEmbedding" && integer("is_packed_batching", 0) != 1)
      return failure();
    if (kind == "GatedDeltaNet" && op->getNumOperands() > 3) {
      auto cumulative = dyn_cast<RankedTensorType>(op->getOperand(3).getType());
      if (!cumulative || !cumulative.getElementType().isInteger(32))
        return failure();
    }
    if (kind == "GatedRMSNorm" && stringIs("activation", "sigmoid", "silu"))
      return failure();
    const auto f32 = rewriter.getF32Type();
    const auto i32 = rewriter.getI32Type();
    if (op->getNumOperands() == 0)
      return reject("requires an activation input");
    auto inputType = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (kind == "GatedRMSNorm" && inputType) {
      auto weightType =
          op->getNumOperands() > 1
              ? dyn_cast<RankedTensorType>(op->getOperand(1).getType())
              : RankedTensorType{};
      if (inputType.getRank() != 2 || !weightType ||
          weightType.getRank() != 1 || weightType.getDimSize(0) != 128)
        return failure();
    }
    if (!inputType || (!inputType.getElementType().isF16() &&
                       !inputType.getElementType().isF32()))
      return reject("requires FP16 or FP32 activation tensors");
    const auto activationType = inputType.getElementType();
    SmallVector<unsigned> anchors;
    SmallVector<NamedAttribute> attributes;
    SmallVector<Value> operands(op->getOperands());
    StringRef target;
    const int64_t updateCapacity = integer("state_update_capacity", 0);
    if (updateCapacity < 0 || updateCapacity > 7)
      return reject("compact state_update_capacity must be in [0,7]");
    const bool capture = updateCapacity != 0;

    if (kind == "VarlenCausalConvWithState") {
      if (op->getNumOperands() != (capture ? 6u : 5u) ||
          op->getNumResults() != (capture ? 3u : 2u))
        return reject("requires five inputs/two outputs, or capture_count and "
                      "a third output with positive compact capacity");
      auto x = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      const int64_t channels = x && x.getRank() == 2 ? x.getDimSize(1) : 0;
      if (channels <= 0 ||
          !tensorMatches(op->getOperand(1), activationType, {channels, 1, 4}) ||
          !tensorMatches(op->getOperand(2), i32, {-1}) ||
          !tensorMatches(op->getOperand(3), activationType, {channels}) ||
          !tensorMatches(op->getOperand(4), activationType,
                         {-1, channels, 3}) ||
          !compatibleShape(op->getResult(0), op->getOperand(0)) ||
          !compatibleShape(op->getResult(1), op->getOperand(4)) ||
          !stringIs("activation", "silu", "") || integer("dilation", 1) != 1) {
        constexpr StringLiteral reason =
            "requires matching FP16/FP32 packed kernel-4 convolution, bias, "
            "SiLU, unit dilation, int32 cumulative lengths and three-element "
            "carry";
        // Let the upstream pattern handle other non-capture convolutions.
        // Capture without bias is left unconverted, as on the upstream path.
        if (!capture || isa<NoneType>(op->getOperand(3).getType()))
          return rewriter.notifyMatchFailure(op, reason);
        return reject(reason);
      }
      target = "hip.varlen_causal_conv";
      anchors = {0, 4};
      if (capture) {
        if (!tensorMatches(op->getOperand(5), i32, {-1}) ||
            !tensorMatches(op->getResult(2), activationType,
                           {-1, updateCapacity, channels}))
          return reject("compact convolution requires int32 [batch] capture "
                        "counts and matching [batch,capacity,channels] values");
        target = "hip.varlen_causal_conv_updates";
        anchors.push_back(4);
        attributes.push_back(
            rewriter.getNamedAttr("state_update_capacity",
                                  rewriter.getI64IntegerAttr(updateCapacity)));
      }
    } else if (kind == "GatedDeltaNet") {
      if (op->getNumOperands() != (capture ? 11u : 9u) ||
          op->getNumResults() != (capture ? 3u : 2u))
        return reject(
            "requires nine inputs/two outputs, or capture_count, "
            "state_update_active and a third output with positive capacity");
      auto q = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      auto v = dyn_cast<RankedTensorType>(op->getOperand(2).getType());
      bool packed = q && q.getRank() == 2 &&
                    isa<NoneType>(op->getOperand(1).getType()) &&
                    isa<NoneType>(op->getOperand(2).getType());
      int64_t kh = 0, vh = 0;
      if (packed) {
        auto state = dyn_cast<RankedTensorType>(op->getOperand(6).getType());
        if (!state || state.getRank() != 4 || state.getDimSize(1) <= 0 ||
            state.getDimSize(1) > 65535 || q.isDynamicDim(1))
          return reject("packed QKV requires static width and value heads");
        vh = state.getDimSize(1);
        const int64_t qkWidth = q.getDimSize(1) - vh * 128;
        if (qkWidth <= 0 || qkWidth % 256 != 0)
          return reject("packed QKV width must equal (2 * key_heads + "
                        "value_heads) * 128");
        kh = qkWidth / 256;
        operands[1] = operands[0];
        operands[2] = operands[0];
      } else {
        if (!q || !v || q.getRank() != 3 || v.getRank() != 3)
          return reject("requires separate rank-three Q/K/V or rank-two "
                        "packed QKV with key and value omitted");
        kh = q.getDimSize(1);
        vh = v.getDimSize(1);
      }
      const double scale = floating("scale", 0);
      if (kh <= 0 || vh <= 0 || vh > 65535 || kh > vh || vh % kh != 0 ||
          !std::isfinite(scale) || scale < 0 ||
          (!packed &&
           (!tensorMatches(op->getOperand(0), activationType, {-1, kh, 128}) ||
            !tensorMatches(op->getOperand(1), activationType, {-1, kh, 128}) ||
            !tensorMatches(op->getOperand(2), activationType,
                           {-1, vh, 128}))) ||
          !tensorMatches(op->getOperand(3), i32, {-1}) ||
          !tensorMatches(op->getOperand(4), f32, {-1, vh}) ||
          !tensorMatches(op->getOperand(5), f32, {-1, vh}) ||
          !tensorMatches(op->getOperand(6), f32, {-1, vh, 128, 128}) ||
          !tensorMatches(op->getOperand(7), f32, {vh}) ||
          !tensorMatches(op->getOperand(8), f32, {vh}) ||
          (packed
               ? !tensorMatches(op->getResult(0), activationType, {-1, vh, 128})
               : !compatibleShape(op->getResult(0), op->getOperand(2))) ||
          !compatibleShape(op->getResult(1), op->getOperand(6)) ||
          !stringIs("update_rule", "gated_delta", "gated_delta") ||
          !stringIs("gate_activation", "qwen", "none") ||
          !stringIs("beta_activation", "sigmoid", "none") ||
          integer("qk_l2_norm", 0) != 1 || integer("chunk_size", 64) != 64)
        return reject(
            "requires Qwen gated-delta, matching normalized FP16/FP32 Q/K, "
            "head size 128 and FP32 V-major recurrence");
      target = "hip.varlen_gated_delta_net";
      anchors = {packed ? 0u : 2u, 6};
      attributes = {
          rewriter.getNamedAttr("key_heads", rewriter.getI64IntegerAttr(kh)),
          rewriter.getNamedAttr("value_heads", rewriter.getI64IntegerAttr(vh)),
          rewriter.getNamedAttr("packed_qkv",
                                rewriter.getI64IntegerAttr(packed)),
          rewriter.getNamedAttr(
              "scale", rewriter.getF32FloatAttr(
                           scale == 0 ? 1.0 / std::sqrt(128.0) : scale))};
      if (capture) {
        const int64_t capsuleWidth =
            updateCapacity * (vh + kh * 128 + vh * 128);
        auto activity =
            dyn_cast<RankedTensorType>(op->getOperand(10).getType());
        const bool activityMatches =
            activity && activity.getElementType() == i32 &&
            activity.getRank() == 1 &&
            (activity.isDynamicDim(0) || activity.getDimSize(0) == 1);
        if (!tensorMatches(op->getOperand(9), i32, {-1}) || !activityMatches ||
            !tensorMatches(op->getResult(2), f32, {-1, capsuleWidth}))
          return reject(
              "compact recurrence requires int32 [batch] counts, "
              "int32 [1] activity and FP32 [batch,capsule_width] output");
        target = "hip.varlen_gated_delta_net_updates";
        anchors.push_back(6);
        attributes.push_back(
            rewriter.getNamedAttr("state_update_capacity",
                                  rewriter.getI64IntegerAttr(updateCapacity)));
      }
    } else if (kind == "GatedRMSNorm") {
      if (op->getNumOperands() != 3 || op->getNumResults() != 1)
        return reject("requires input, scale, gate and one output");
      auto x = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      double epsilon = floating("epsilon", 1e-5);
      if (!stringIs("activation", "silu", "silu") &&
          !stringIs("activation", "swish", "silu"))
        return reject("requires SiLU gating");
      if (!x || x.getRank() != 2 || x.getDimSize(1) <= 0 ||
          x.getDimSize(1) % 128 != 0 || !std::isfinite(epsilon) ||
          epsilon <= 0 ||
          !tensorMatches(op->getOperand(0), activationType,
                         {-1, x.getDimSize(1)}) ||
          !tensorMatches(op->getOperand(1), activationType, {128}) ||
          !tensorMatches(op->getOperand(2), activationType,
                         {-1, x.getDimSize(1)}) ||
          !compatibleShape(op->getOperand(0), op->getOperand(2)) ||
          !compatibleShape(op->getOperand(0), op->getResult(0)))
        return reject(
            "requires matching FP16/FP32 packed input/gate, group width 128 "
            "and positive finite epsilon");
      target = "hip.hybrid_gated_rms_norm";
      anchors = {0};
      attributes.push_back(
          rewriter.getNamedAttr("epsilon", rewriter.getF32FloatAttr(epsilon)));
    } else {
      if (op->getNumOperands() != 4 || op->getNumResults() != 1)
        return reject("requires input, positions, two caches and one output");
      int64_t heads = integer("num_heads", 0);
      if (floating("scale", 1) != 1)
        return reject("requires unit rotary scale");
      auto section = op->getAttrOfType<ArrayAttr>("mrope_section");
      bool sectionsMatch = section && section.size() == 3;
      if (sectionsMatch)
        for (auto [index, attr] : llvm::enumerate(section)) {
          auto value = dyn_cast<IntegerAttr>(attr);
          sectionsMatch &= value && value.getInt() == (index == 2 ? 10 : 11);
        }
      if (heads <= 0 || heads > 65535 ||
          !tensorMatches(op->getOperand(0), f32, {1, -1, heads * 256}) ||
          !tensorMatches(op->getOperand(1), rewriter.getI64Type(),
                         {3, 1, -1}) ||
          !tensorMatches(op->getOperand(2), f32, {-1, 32}) ||
          !tensorMatches(op->getOperand(3), f32, {-1, 32}) ||
          !compatibleShape(op->getOperand(2), op->getOperand(3)) ||
          !compatibleShape(op->getOperand(0), op->getResult(0)) ||
          !sectionsMatch || integer("interleaved", 0) != 0 ||
          integer("rotary_embedding_dim", 0) != 64 ||
          integer("mrope_layout", 0) != 1 ||
          integer("is_packed_batching", 0) != 1)
        return reject("requires packed FP32 head-256 partial MRoPE with "
                      "layout 1 and sections [11,11,10]");
      target = "hip.packed_mrotary_embedding";
      anchors = {0};
      attributes.push_back(rewriter.getNamedAttr(
          "num_heads", rewriter.getI64IntegerAttr(heads)));
    }

    auto context = getContextArg(op, rewriter);
    if (failed(context))
      return reject("missing runtime context");
    OperationState state(op->getLoc(), target);
    state.addOperands(*context);
    state.addOperands(operands);
    for (auto [result, anchor] : llvm::zip(op->getResults(), anchors)) {
      auto type = cast<RankedTensorType>(result.getType());
      state.addTypes(type);
      state.addOperands(createEmptyTensor(rewriter, op->getLoc(), type,
                                          op->getOperand(anchor)));
    }
    state.addAttributes(attributes);
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};

} // namespace

void populateQwenHybridConversionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx) {
  patterns.add<QwenHybridToHip>(ctx);
}

} // namespace mlir::hip
