/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include <cmath>

namespace mlir {
namespace hip {
namespace {

/// onnx.Custom(PagedAttention, com.microsoft) -> hip.paged_attention
struct PagedAttentionToHip : public mlir::RewritePattern {
  PagedAttentionToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
PagedAttentionToHip::matchAndRewrite(mlir::Operation *op,
                                     mlir::PatternRewriter &rewriter) const {
  auto funcNameAttr = op->getAttrOfType<mlir::StringAttr>("function_name");
  if (!funcNameAttr || funcNameAttr.getValue() != "PagedAttention")
    return rewriter.notifyMatchFailure(op, "not a PagedAttention operation");

  auto domainAttr = op->getAttrOfType<mlir::StringAttr>("domain_name");
  if (!domainAttr || domainAttr.getValue() != "com.microsoft")
    return rewriter.notifyMatchFailure(
        op, "domain must be com.microsoft for PagedAttention");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  size_t numOps = op->getNumOperands();
  // Inputs 0-7 carry the base contract, 8-9 are the rotary tables, 10-15 are
  // optional features this lowering does not compute, and 16 is
  // attention_metadata.
  if (numOps < 8 || numOps > 17)
    return rewriter.notifyMatchFailure(
        op, "PagedAttention expects between 8 and 17 operands");

  auto getOptionalOperand = [&](size_t idx) -> mlir::Value {
    if (idx >= numOps)
      return nullptr;
    mlir::Value val = op->getOperand(idx);
    if (mlir::isa<mlir::NoneType>(val.getType()))
      return nullptr;
    return val;
  };

  auto packedType = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  if (packedType && packedType.getElementType().isBF16()) {
    const auto integer = [&](StringRef name, int64_t fallback) {
      auto attr = op->getAttrOfType<IntegerAttr>(name);
      return attr ? attr.getInt() : fallback;
    };
    const auto floating = [&](StringRef name, double fallback) {
      auto attr = op->getAttrOfType<FloatAttr>(name);
      return attr ? attr.getValueAsDouble() : fallback;
    };
    const auto stringMatches = [&](StringRef name, StringRef expected) {
      auto attr = op->getAttrOfType<StringAttr>(name);
      return !attr || attr.getValue().rtrim('\0').empty() ||
             attr.getValue() == expected;
    };
    const auto typeAt = [&](unsigned index) {
      Value value = getOptionalOperand(index);
      return value ? dyn_cast<RankedTensorType>(value.getType())
                   : RankedTensorType{};
    };
    const auto matches = [](RankedTensorType type, Type element,
                            ArrayRef<int64_t> shape) {
      if (!type || type.getElementType() != element ||
          type.getRank() != static_cast<int64_t>(shape.size()))
        return false;
      for (auto [index, size] : llvm::enumerate(shape))
        if (size >= 0 && type.getDimSize(index) != size)
          return false;
      return true;
    };
    const auto heads = integer("num_heads", 0),
               kvHeads = integer("kv_num_heads", 0);
    const auto window = integer("local_window_size", -1);
    const auto scale = floating("scale", 0.08838834765);
    const auto epsilon = floating("qk_norm_epsilon", 1e-6);
    auto bf16 = packedType.getElementType();
    auto i32 = rewriter.getI32Type();
    auto cache = typeAt(3);
    if (op->getNumResults() != 3 || heads <= 0 || heads > 65535 ||
        kvHeads <= 0 || kvHeads > heads || heads + kvHeads > 65535 ||
        heads % kvHeads != 0 || window <= 0 || !std::isfinite(scale) ||
        scale < 0 || !std::isfinite(epsilon) || epsilon <= 0 ||
        integer("is_causal", 1) != 0 || integer("do_rotary", 0) != 1 ||
        integer("rotary_interleaved", 0) != 0 ||
        integer("rotary_offset", 0) != 0 ||
        integer("kv_cache_residual_bits", 0) != 0 ||
        floating("softcap", 0) != 0 ||
        (integer("v_head_size", 0) != 0 && integer("v_head_size", 0) != 128) ||
        !stringMatches("kv_cache_layout", "SEPARATE") ||
        !stringMatches("k_cache_dtype", "bfloat16") ||
        !stringMatches("v_cache_dtype", "bfloat16") ||
        !stringMatches("k_quant_type", "NONE") ||
        !stringMatches("v_quant_type", "NONE") ||
        !stringMatches("qk_rotation", "NONE") ||
        !stringMatches("v_rotation", "NONE") ||
        !matches(packedType, bf16, {-1, (heads + 2 * kvHeads) * 128}) ||
        !matches(cache, bf16, {-1, -1, kvHeads, 128}) || typeAt(4) != cache ||
        !matches(typeAt(5), i32, {-1}) || !matches(typeAt(6), i32, {-1}) ||
        !matches(typeAt(7), i32, {-1, -1}) ||
        !matches(typeAt(8), bf16, {-1, 64}) || typeAt(9) != typeAt(8) ||
        !matches(typeAt(12), bf16, {128}) || !matches(typeAt(13), bf16, {128}))
      return op->emitError("unsupported packed BF16 PagedAttention geometry");
    for (unsigned index : {1u, 2u, 10u, 11u, 14u, 15u, 16u})
      if (getOptionalOperand(index))
        return op->emitError(
            "unsupported optional packed BF16 PagedAttention input");
    auto output = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!matches(output, bf16, {-1, heads * 128}) ||
        output.getDimSize(0) != packedType.getDimSize(0) ||
        op->getResult(1).getType() != cache ||
        op->getResult(2).getType() != cache)
      return op->emitError("invalid packed BF16 PagedAttention result types");
    OperationState state(loc, "hip.paged_attention_bf16");
    state.addOperands(context);
    for (unsigned index : {0u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 12u, 13u})
      state.addOperands(op->getOperand(index));
    for (unsigned index : {0u, 3u, 4u})
      state.addOperands(createEmptyTensor(rewriter, loc, index ? cache : output,
                                          op->getOperand(index)));
    state.addTypes({output, cache, cache});
    state.addAttribute("num_heads", rewriter.getI64IntegerAttr(heads));
    state.addAttribute("kv_num_heads", rewriter.getI64IntegerAttr(kvHeads));
    state.addAttribute("local_window_size", rewriter.getI64IntegerAttr(window));
    state.addAttribute("scale", rewriter.getF32FloatAttr(scale));
    state.addAttribute("qk_norm_epsilon", rewriter.getF32FloatAttr(epsilon));
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }

  for (size_t idx = 10; idx < numOps && idx < 16; ++idx) {
    if (getOptionalOperand(idx))
      return rewriter.notifyMatchFailure(
          op, "PagedAttention optional input is not supported");
  }
  for (size_t idx : {0, 3, 4, 5, 6, 7}) {
    if (!getOptionalOperand(idx))
      return rewriter.notifyMatchFailure(
          op, "PagedAttention required input is missing");
  }

  mlir::Value query = op->getOperand(0);
  mlir::Value key = getOptionalOperand(1);
  mlir::Value value = getOptionalOperand(2);
  mlir::Value keyCache = op->getOperand(3);
  mlir::Value valueCache = op->getOperand(4);
  mlir::Value cumSeq = op->getOperand(5);
  mlir::Value pastSeqlens = op->getOperand(6);
  mlir::Value blockTable = op->getOperand(7);
  mlir::Value cosCache = getOptionalOperand(8);
  mlir::Value sinCache = getOptionalOperand(9);
  // Kept as an operand so the graph input stays live. The kernel does not read
  // it.
  mlir::Value attentionMetadata = getOptionalOperand(16);

  if (op->getNumResults() != 3)
    return rewriter.notifyMatchFailure(
        op, "PagedAttention requires the key_cache_out and value_cache_out "
            "results");

  auto outputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  auto keyCacheOutType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(1).getType());
  auto valueCacheOutType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(2).getType());
  if (!outputType || !keyCacheOutType || !valueCacheOutType)
    return rewriter.notifyMatchFailure(
        op, "PagedAttention results must be ranked tensors");

  // The runtime ABI carries only the element size, so only f16 is accepted.
  for (mlir::Value tensor : {query, keyCache, valueCache}) {
    auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(tensor.getType());
    if (!tensorType || !tensorType.getElementType().isF16())
      return rewriter.notifyMatchFailure(
          op, "PagedAttention supports only f16 tensors");
  }

  auto numHeadsAttrOnnx = op->getAttrOfType<mlir::IntegerAttr>("num_heads");
  if (!numHeadsAttrOnnx)
    return rewriter.notifyMatchFailure(op, "missing num_heads attribute");
  auto numHeadsAttr =
      rewriter.getI64IntegerAttr(numHeadsAttrOnnx.getValue().getSExtValue());

  auto kvNumHeadsAttrOnnx =
      op->getAttrOfType<mlir::IntegerAttr>("kv_num_heads");
  if (!kvNumHeadsAttrOnnx)
    return rewriter.notifyMatchFailure(op, "missing kv_num_heads attribute");
  auto kvNumHeadsAttr =
      rewriter.getI64IntegerAttr(kvNumHeadsAttrOnnx.getValue().getSExtValue());

  auto getI64Attr = [&](const char *name,
                        int64_t defaultVal) -> mlir::IntegerAttr {
    auto attr = op->getAttrOfType<mlir::IntegerAttr>(name);
    return rewriter.getI64IntegerAttr(attr ? attr.getValue().getSExtValue()
                                           : defaultVal);
  };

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
  if (!floatAttrIs("softcap", 0.0) || !intAttrIs("is_causal", 1) ||
      !stringAttrIs("k_quant_type", "NONE") ||
      !stringAttrIs("v_quant_type", "NONE") ||
      !stringAttrIs("k_cache_dtype", "") ||
      !stringAttrIs("v_cache_dtype", "") ||
      !stringAttrIs("kv_cache_layout", "SEPARATE") ||
      !intAttrIs("v_head_size", 0))
    return rewriter.notifyMatchFailure(
        op, "PagedAttention variant is not supported");

  // scale == 0 selects 1/sqrt(head_size); lowering or the runtime resolves it.
  auto scaleOnnx = op->getAttrOfType<mlir::FloatAttr>("scale");
  auto scaleAttr = rewriter.getF32FloatAttr(
      scaleOnnx ? static_cast<float>(scaleOnnx.getValueAsDouble()) : 0.0f);

  mlir::Value outputInit = createEmptyTensor(rewriter, loc, outputType, query);
  // The present caches are fresh graph outputs. Sharing the past buffer is
  // decided by the output allocator, as for any other present tensor.
  mlir::Value keyCacheOutInit =
      createEmptyTensor(rewriter, loc, keyCacheOutType, keyCache);
  mlir::Value valueCacheOutInit =
      createEmptyTensor(rewriter, loc, valueCacheOutType, valueCache);

  mlir::SmallVector<mlir::Type> resultTypes = {outputType, keyCacheOutType,
                                               valueCacheOutType};

  mlir::SmallVector<mlir::Value> operands;
  operands.push_back(context);
  operands.push_back(query);
  if (key)
    operands.push_back(key);
  if (value)
    operands.push_back(value);
  operands.push_back(keyCache);
  operands.push_back(valueCache);
  operands.push_back(cumSeq);
  operands.push_back(pastSeqlens);
  operands.push_back(blockTable);
  if (cosCache)
    operands.push_back(cosCache);
  if (sinCache)
    operands.push_back(sinCache);
  if (attentionMetadata)
    operands.push_back(attentionMetadata);
  operands.push_back(outputInit);
  operands.push_back(keyCacheOutInit);
  operands.push_back(valueCacheOutInit);

  mlir::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("num_heads", numHeadsAttr));
  attrs.push_back(rewriter.getNamedAttr("kv_num_heads", kvNumHeadsAttr));
  attrs.push_back(
      rewriter.getNamedAttr("do_rotary", getI64Attr("do_rotary", 0)));
  attrs.push_back(rewriter.getNamedAttr("rotary_interleaved",
                                        getI64Attr("rotary_interleaved", 0)));
  attrs.push_back(rewriter.getNamedAttr("local_window_size",
                                        getI64Attr("local_window_size", -1)));
  attrs.push_back(rewriter.getNamedAttr("scale", scaleAttr));

  llvm::SmallVector<int32_t> segmentSizes;
  segmentSizes.push_back(1); // ctx
  segmentSizes.push_back(1); // query
  segmentSizes.push_back(key ? 1 : 0);
  segmentSizes.push_back(value ? 1 : 0);
  segmentSizes.push_back(1); // key_cache
  segmentSizes.push_back(1); // value_cache
  segmentSizes.push_back(1); // cumulative_sequence_length
  segmentSizes.push_back(1); // past_seqlens
  segmentSizes.push_back(1); // block_table
  segmentSizes.push_back(cosCache ? 1 : 0);
  segmentSizes.push_back(sinCache ? 1 : 0);
  segmentSizes.push_back(attentionMetadata ? 1 : 0);
  segmentSizes.push_back(1); // output
  segmentSizes.push_back(1); // key_cache_out
  segmentSizes.push_back(1); // value_cache_out

  auto state = mlir::OperationState(loc, "hip.paged_attention");
  state.addOperands(operands);
  state.addAttributes(attrs);
  state.addAttribute("operand_segment_sizes",
                     rewriter.getDenseI32ArrayAttr(segmentSizes));
  state.addTypes(resultTypes);

  auto hipOp = rewriter.create(state);
  rewriter.replaceOp(op, hipOp->getResults());
  return mlir::success();
}
} // namespace

void populatePagedAttentionConversionPatterns(RewritePatternSet &patterns,
                                              MLIRContext *ctx) {
  patterns.add<PagedAttentionToHip>(ctx);
}

} // namespace hip
} // namespace mlir
