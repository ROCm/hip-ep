/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include <cmath>

namespace mlir::hip {
namespace {

struct PagedAttentionToHip : RewritePattern {
  explicit PagedAttentionToHip(MLIRContext *ctx)
      : RewritePattern("onnx.Custom", 2, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    auto name = op->getAttrOfType<StringAttr>("function_name");
    auto domain = op->getAttrOfType<StringAttr>("domain_name");
    if (!name || name.getValue() != "PagedAttention" || !domain ||
        domain.getValue() != "com.microsoft")
      return failure();

    // Leave the upstream generic f16 contract (and unsupported geometries) to
    // the lower-benefit pattern rather than diagnosing an optimized variant.
    if (op->getNumOperands() >= 8) {
      auto query = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      auto cache = dyn_cast<RankedTensorType>(op->getOperand(3).getType());
      if (query && cache && cache.getRank() == 4) {
        const bool separate =
            !isa<NoneType>(op->getOperand(1).getType()) ||
            !isa<NoneType>(op->getOperand(2).getType());
        const auto integer = [&](StringRef key, int64_t fallback) {
          auto attr = op->getAttrOfType<IntegerAttr>(key);
          return attr ? attr.getInt() : fallback;
        };
        const auto present = [&](unsigned index) {
          return index < op->getNumOperands() &&
                 !isa<NoneType>(op->getOperand(index).getType());
        };
        if (query.getElementType().isF16() &&
            ((!separate && op->getNumOperands() < 10) ||
             cache.getDimSize(3) != (separate ? 256 : 64) ||
             (separate && (present(8) || present(9))) ||
             integer("do_rotary", 0) != (separate ? 0 : 1) ||
             integer("rotary_interleaved", 0) != 0 ||
             integer("local_window_size", -1) != -1))
          return failure();
        if (query.getElementType().isBF16() && cache.getDimSize(3) != 128)
          return failure();
      }
    }

    const auto reject = [&](StringRef reason) {
      return op->emitError("HIP PagedAttention: ") << reason;
    };
    if (op->getNumOperands() < 8 || op->getNumOperands() > 17 ||
        op->getNumResults() != 3)
      return reject("expected Q/K/V, paged caches and three outputs");
    const bool separate = !isa<NoneType>(op->getOperand(1).getType()) ||
                          !isa<NoneType>(op->getOperand(2).getType());
    const auto queryType =
        dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    const bool bf16 = queryType && queryType.getElementType().isBF16();
    const auto keyCache =
        dyn_cast<RankedTensorType>(op->getOperand(3).getType());
    const bool quantized = keyCache && keyCache.getElementType().isInteger(8);
    if (quantized && cast<IntegerType>(keyCache.getElementType()).isUnsigned())
      return reject("quantized caches must be signed INT8, not UINT8");
    for (unsigned index : {10u, 11u, 12u, 13u}) {
      if (index < op->getNumOperands() &&
          !isa<NoneType>(op->getOperand(index).getType()) &&
          (index < 12 || !bf16))
        return reject("sinks and QK norm are not supported");
    }
    const auto integer = [&](StringRef key, int64_t fallback) {
      auto attr = op->getAttrOfType<IntegerAttr>(key);
      return attr ? attr.getInt() : fallback;
    };
    const auto floating = [&](StringRef key, float fallback) {
      auto attr = op->getAttrOfType<FloatAttr>(key);
      return attr ? attr.getValueAsDouble() : fallback;
    };
    const int64_t heads = integer("num_heads", 0);
    const int64_t kvHeads = integer("kv_num_heads", 0);
    const int64_t headSize = bf16 ? 128 : separate ? 256 : 64;
    const double scale = floating("scale", bf16       ? 0.08838834765f
                                           : separate ? 0.0625f
                                                      : 0.125f);
    const int64_t residualBits = integer("kv_cache_residual_bits", 0);
    const int64_t window = integer("local_window_size", -1);
    const double epsilon = floating("qk_norm_epsilon", 1e-6f);
    if ((residualBits != 0 && residualBits != 8) ||
        (residualBits != 0 && !quantized))
      return reject("residual bits must be 0, or 8 with signed INT8 caches");
    if (heads <= 0 || heads > 65535 || kvHeads <= 0 || kvHeads > heads ||
        heads % kvHeads != 0 || integer("is_causal", 1) != (bf16 ? 0 : 1) ||
        integer("do_rotary", 0) != (separate && !bf16 ? 0 : 1) ||
        integer("rotary_interleaved", 0) != 0 ||
        (bf16 ? (heads + kvHeads > 65535 || window <= 0 || window > 4096 ||
                 !std::isfinite(epsilon) || epsilon <= 0)
              : window != -1) ||
        floating("softcap", 0) != 0 || integer("rotary_offset", 0) != 0 ||
        (integer("v_head_size", 0) != 0 &&
         integer("v_head_size", 0) != headSize) ||
        !std::isfinite(scale) || scale < 0)
      return reject(
          "requires grouped heads, supported causal/window policy and "
          "supported RoPE layout");
    if (auto attr = op->getAttrOfType<StringAttr>("kv_cache_layout");
        attr && attr.getValue() != "SEPARATE")
      return reject("requires separate K/V cache storage");
    for (StringRef key : {"qk_rotation", "v_rotation"}) {
      if (auto attr = op->getAttrOfType<StringAttr>(key);
          attr && attr.getValue() != "NONE")
        return reject("cache quantization/rotation is not supported");
    }
    for (StringRef key : {"k_quant_type", "v_quant_type"}) {
      const auto attr = op->getAttrOfType<StringAttr>(key);
      if (quantized ? (!attr || attr.getValue() != "PER_CHANNEL")
                    : (attr && attr.getValue() != "NONE"))
        return reject("INT8 caches require static PER_CHANNEL scales");
    }
    for (StringRef key : {"k_cache_dtype", "v_cache_dtype"}) {
      if (auto attr = op->getAttrOfType<StringAttr>(key);
          attr && !attr.getValue().rtrim('\0').empty() &&
          attr.getValue().rtrim('\0') != (quantized ? "int8"
                                          : bf16    ? "bfloat16"
                                                    : "float16"))
        return reject(
                   "cache dtype attribute must match FP16, BF16 or signed INT8 "
                   "storage: ")
               << key << " = " << attr;
    }
    const auto typeAt = [&](unsigned index) {
      return index < op->getNumOperands()
                 ? dyn_cast<RankedTensorType>(op->getOperand(index).getType())
                 : RankedTensorType{};
    };
    const auto present = [&](unsigned index) {
      return index < op->getNumOperands() &&
             !isa<NoneType>(op->getOperand(index).getType());
    };
    const auto cacheType = typeAt(3);
    const auto valueType = typeAt(4);
    const auto cumulativeType = typeAt(5);
    const auto pastType = typeAt(6);
    const auto tableType = typeAt(7);
    const auto cosType = typeAt(8);
    const auto sinType = typeAt(9);
    if (bf16) {
      for (unsigned index : {12u, 13u}) {
        const auto type =
            index < op->getNumOperands() ? typeAt(index) : RankedTensorType{};
        if (!type || type.getRank() != 1 || !type.getElementType().isBF16() ||
            type.getDimSize(0) != headSize)
          return reject(
              "BF16 head-128 attention requires BF16 Q/K norm weights");
      }
    }
    for (unsigned index : {14u, 15u}) {
      const bool hasScale = present(index);
      if (quantized) {
        const auto type = hasScale ? typeAt(index) : RankedTensorType{};
        if (!separate || !queryType || !queryType.getElementType().isF32() ||
            !type || !type.getElementType().isF32() ||
            type.getShape() != ArrayRef<int64_t>({kvHeads, 1, 256}))
          return reject("INT8 requires separate FP32 Q/K/V and FP32 "
                        "[kv_heads,1,256] K/V scales");
      } else if (hasScale) {
        return reject("unquantized caches must not supply scales");
      }
    }
    const auto validMatrix = [&](RankedTensorType type, int64_t width) {
      return type && type.getRank() == 2 && queryType &&
             type.getElementType() == queryType.getElementType() &&
             type.getDimSize(1) == width;
    };
    if (separate && (!validMatrix(typeAt(1), kvHeads * headSize) ||
                     !validMatrix(typeAt(2), kvHeads * headSize) ||
                     (!bf16 && (present(8) || present(9)))))
      return reject(
          "separate Q/K/V requires matching head widths and BF16 fused "
          "RoPE or head-256 pre-applied RoPE");
    if (op->getNumOperands() == 17 &&
        !isa<NoneType>(op->getOperand(16).getType())) {
      auto metadata = typeAt(16);
      if (!metadata || metadata.getRank() != 1 ||
          !metadata.getElementType().isInteger(32) ||
          (metadata.getDimSize(0) != 2 && metadata.getDimSize(0) != 3))
        return reject(
            "optional attention metadata must be int32[2] or int32[3]");
    }
    if (!queryType || queryType.getRank() != 2 ||
        !(bf16 || queryType.getElementType().isF16() ||
          (separate && queryType.getElementType().isF32())) ||
        queryType.getDimSize(1) !=
            (separate ? heads : heads + 2 * kvHeads) * headSize ||
        !cacheType || cacheType.getRank() != 4 ||
        !(quantized ? cacheType.getElementType().isInteger(8)
          : bf16    ? cacheType.getElementType().isBF16()
                    : cacheType.getElementType().isF16()) ||
        cacheType.getDimSize(2) != kvHeads ||
        cacheType.getDimSize(3) != headSize * (residualBits ? 2 : 1) ||
        valueType != cacheType || !cumulativeType ||
        cumulativeType.getRank() != 1 ||
        !cumulativeType.getElementType().isInteger(32) || !pastType ||
        pastType.getRank() != 1 || !pastType.getElementType().isInteger(32) ||
        !tableType || tableType.getRank() != 2 ||
        !tableType.getElementType().isInteger(32) ||
        ((!separate || bf16) &&
         (!cosType || cosType.getRank() != 2 ||
          cosType.getElementType() != queryType.getElementType() ||
          cosType.getDimSize(1) != headSize / 2 || sinType != cosType)))
      return reject("requires FP16/BF16 QKV or separate FP32 Q/K/V, "
                    "matching static cache geometry, "
                    "supported head size/rotary "
                    "tables and int32 metadata");

    SmallVector<Type> types;
    for (unsigned i = 0; i < 3; ++i) {
      auto type = dyn_cast<RankedTensorType>(op->getResult(i).getType());
      if (!type ||
          (i == 0 && (type.getRank() != 2 ||
                      type.getElementType() != queryType.getElementType() ||
                      type.getDimSize(1) != heads * headSize ||
                      (!type.isDynamicDim(0) &&
                       (queryType.isDynamicDim(0) ||
                        type.getDimSize(0) != queryType.getDimSize(0))))) ||
          (i != 0 && type != cacheType))
        return reject("present cache shape must match past cache");
      types.push_back(type);
    }
    auto context = getContextArg(op, rewriter);
    if (failed(context))
      return reject("missing runtime context");
    SmallVector<Value> operands{*context};
    SmallVector<unsigned> inputs =
        separate ? SmallVector<unsigned>{0, 1, 2, 3, 4, 5, 6, 7}
                 : SmallVector<unsigned>{0, 3, 4, 5, 6, 7, 8, 9};
    if (separate && bf16)
      inputs.append({8, 9});
    for (unsigned index : inputs)
      operands.push_back(op->getOperand(index));
    if (quantized) {
      operands.push_back(op->getOperand(14));
      operands.push_back(op->getOperand(15));
    } else if (bf16) {
      operands.push_back(op->getOperand(12));
      operands.push_back(op->getOperand(13));
    }
    for (unsigned i = 0; i < 3; ++i)
      operands.push_back(createEmptyTensor(rewriter, op->getLoc(),
                                           cast<RankedTensorType>(types[i]),
                                           op->getOperand(i == 0 ? 0 : i + 2)));
    OperationState state(op->getLoc(),
                         bf16 && separate ? "hip.paged_attention_bf16_separate"
                         : bf16           ? "hip.paged_attention_bf16"
                         : quantized      ? "hip.paged_attention_int8"
                         : separate       ? "hip.paged_attention_separate"
                                          : "hip.paged_attention");
    state.addOperands(operands);
    state.addTypes(types);
    state.addAttribute("num_heads", rewriter.getI64IntegerAttr(heads));
    state.addAttribute("kv_num_heads", rewriter.getI64IntegerAttr(kvHeads));
    state.addAttribute("scale", rewriter.getF32FloatAttr(scale));
    if (bf16) {
      state.addAttribute("local_window_size",
                         rewriter.getI64IntegerAttr(window));
      state.addAttribute("qk_norm_epsilon", rewriter.getF32FloatAttr(epsilon));
    }
    if (quantized)
      state.addAttribute("residual_bits",
                         rewriter.getI64IntegerAttr(residualBits));
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};

/// Generic f16 PagedAttention, after the bounded optimized variants.
struct PagedAttentionGenericToHip : public mlir::RewritePattern {
  PagedAttentionGenericToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
PagedAttentionGenericToHip::matchAndRewrite(mlir::Operation *op,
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
      !intAttrIs("v_head_size", 0) ||
      !intAttrIs("kv_cache_residual_bits", 0) ||
      !intAttrIs("rotary_offset", 0) ||
      !stringAttrIs("qk_rotation", "NONE") ||
      !stringAttrIs("v_rotation", "NONE"))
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

  auto state = mlir::OperationState(loc, "hip.paged_attention_generic");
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
  patterns.add<PagedAttentionToHip, PagedAttentionGenericToHip>(ctx);
}

} // namespace mlir::hip
