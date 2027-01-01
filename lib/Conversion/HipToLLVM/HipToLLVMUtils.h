/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_CONVERSION_HIPTOLLVM_UTILS_H
#define HIP_CONVERSION_HIPTOLLVM_UTILS_H

#include "RuntimeAccess.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipQdqIo.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/datatype_abi.h"
#include "hip/debug_log.h"
#include "hip/elementwise_abi.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/Sequence.h"

namespace mlir {
namespace hip {

// True only for the flat stream-ordered copy path in MemoryLowering.cpp.
// Other layouts can use host copies and require a separate ordering proof.
bool hasFlatRuntimeCopyLowering(MemRefType source, MemRefType target);

// Prove scalar values and joint wait removal before conversion erases stores.
// Empty results keep all existing readbacks. This analysis does not change IR.
DenseMap<Operation *, Value>
collectHostScalarValues(ModuleOp module,
                        const RuntimeAccessOverrides &overrides,
                        unsigned indexBitwidth, bool report);

inline constexpr const char *kHipMalloc = "hip_device_malloc";
inline constexpr const char *kHipFree = "hip_device_free";
inline constexpr const char *kHipGetPoolBase = "hipdnn_ep_get_pool_base";
inline constexpr const char *kHipDeclarePoolBound =
    "hipdnn_ep_declare_pool_bound";
inline constexpr const char *kHipGetHostScratch =
    "hipdnn_ep_get_host_scratch_base";
inline constexpr const char *kHipAllocOutput = "hipdnn_ep_alloc_output";

inline constexpr const char *kWrapHipMemcpyAsync = "wrap_hipMemcpyAsync";
inline constexpr const char *kWrapHipMemcpy2DAsync = "wrap_hipMemcpy2DAsync";
inline constexpr const char *kWrapStridedCopy = "wrap_strided_copy";
inline constexpr const char *kWrapStridedCopyNd = "wrap_strided_copy_nd";
inline constexpr const char *kWrapConcat = "wrap_concat";

inline constexpr const char *kWrapConv = "wrap_conv";
inline constexpr const char *kWrapConvTranspose = "wrap_conv_transpose";
inline constexpr const char *kWrapHipblasltMatmul = "wrap_hipblasLtMatmul";
inline constexpr const char *kWrapMatmulI32 = "wrap_matmul_i32";
inline constexpr const char *kWrapRocMlir = "wrap_rocmlir";
inline constexpr const char *kWrapWinogradConv = "wrap_winograd_conv";
inline constexpr const char *kWrapRocMlirPrefill = "wrap_rocmlir_prefill";
inline constexpr const char *kWrapRmsNorm = "wrap_rms_norm";
inline constexpr const char *kWrapRmsNormSteps = "wrap_rms_norm_steps";
inline constexpr const char *kWrapSkipSimplifiedLayerNorm =
    "wrap_skip_simplified_layer_norm";
inline constexpr const char *kWrapSkipSimplifiedLayerNormMixed =
    "wrap_skip_simplified_layer_norm_mixed";
inline constexpr const char *kWrapLayerNormalization =
    "wrap_layer_normalization";
// The layer norm with quantized I/O: the arguments of
// wrap_layer_normalization, the type code of the codes and the four of
// appendQdqIoArgs.
inline constexpr const char *kWrapLayerNormalizationQdq =
    "wrap_layer_normalization_qdq";
inline constexpr const char *kWrapSkipLayerNorm = "wrap_skip_layer_norm";
// The residual layer norm with quantized I/O: the arguments of
// wrap_skip_layer_norm, the type code of the codes, the four of
// appendQdqIoArgs and the scale (f32) and zero point (i64) of the skip.
inline constexpr const char *kWrapSkipLayerNormQdq = "wrap_skip_layer_norm_qdq";
inline constexpr const char *kWrapInstanceNormalization =
    "wrap_instance_normalization";
inline constexpr const char *kWrapBatchNormalization =
    "wrap_batch_normalization";
inline constexpr const char *kWrapGroupNorm = "wrap_group_norm";
// Instance and group norm with quantized I/O: the arguments of the float
// entries and the four of appendQdqIoArgs.
inline constexpr const char *kWrapInstanceNormalizationQdq =
    "wrap_instance_normalization_qdq";
inline constexpr const char *kWrapGroupNormQdq = "wrap_group_norm_qdq";
inline constexpr const char *kWrapBatchNormalizationQdq =
    "wrap_batch_normalization_qdq";
inline constexpr const char *kWrapPrefetch = "wrap_prefetch";
inline constexpr const char *kWrapGatedRmsNorm = "wrap_gated_rms_norm";
inline constexpr const char *kWrapDenseWeightMatmul =
    "wrap_dense_weight_matmul";
inline constexpr const char *kWrapEngramGate = "wrap_engram_gate";
inline constexpr const char *kWrapHyperConnectionPreMixQ8_1 =
    "wrap_hyper_connection_pre_mix_q8_1";
inline constexpr const char *kWrapHyperConnectionPostMixNormQ8_1 =
    "wrap_hyper_connection_post_mix_norm_q8_1";
inline constexpr const char *kWrapHyperConnectionPreMix =
    "wrap_hyper_connection_pre_mix";
inline constexpr const char *kWrapHyperConnectionUpPreMix =
    "wrap_hyper_connection_up_pre_mix";
inline constexpr const char *kWrapHyperConnectionPostMix =
    "wrap_hyper_connection_post_mix";
inline constexpr const char *kWrapHyperConnectionPostMixNorm =
    "wrap_hyper_connection_post_mix_norm";
inline constexpr const char *kMiopenAdd = "hip_miopen_add";
inline constexpr const char *kMiopenMul = "hip_miopen_mul";
inline constexpr const char *kSoftmaxTyped = "hip_softmax_typed";
inline constexpr const char *kSoftmaxStrided = "hip_softmax_strided_typed";
inline constexpr const char *kLogSoftmaxTyped = "hip_log_softmax_typed";
// The softmax with quantized I/O: the arguments of hip_softmax_typed and
// the four of appendQdqIoArgs.
inline constexpr const char *kSoftmaxTypedQdq = "hip_softmax_typed_qdq";
inline constexpr const char *kScaledMaskedSoftmax = "hip_scaled_masked_softmax";
inline constexpr const char *kWrapTranspose = "wrap_transpose";
inline constexpr const char *kWrapGather = "wrap_gather";
inline constexpr const char *kWrapGatherFromFile = "wrap_gather_from_file";
inline constexpr const char *kWrapGatherElements = "wrap_gather_elements";
// New graphs call this. `wrap_top_k` keeps the previous signature so cached
// and EPContext bitcode still resolves.
inline constexpr const char *kWrapTopK = "wrap_top_k_kvalue";
inline constexpr const char *kWrapRandomNormalLike = "wrap_random_normal_like";
inline constexpr const char *kWrapArgMax = "wrap_arg_max";
inline constexpr const char *kWrapScatterElements = "wrap_scatter_elements";
inline constexpr const char *kWrapCompress = "wrap_compress";
inline constexpr const char *kWrapOneHot = "wrap_one_hot";
inline constexpr const char *kHipSilu = "hip_silu";
inline constexpr const char *kWrapGelu = "wrap_gelu";          // hip.gelu
inline constexpr const char *kWrapBiasGelu = "wrap_bias_gelu"; // hip.bias_gelu
inline constexpr const char *kWrapFastGelu = "wrap_fast_gelu"; // hip.fast_gelu
inline constexpr const char *kWrapLeakyRelu =
    "wrap_leaky_relu";                                    // hip.leaky_relu
inline constexpr const char *kWrapPRelu = "wrap_prelu";   // hip.prelu
inline constexpr const char *kWrapLRN = "wrap_lrn";       // hip.lrn
inline constexpr const char *kWrapTrilu = "wrap_trilu";   // hip.trilu
inline constexpr const char *kWrapSwish = "wrap_swish";   // hip.swish
inline constexpr const char *kWrapPow = "wrap_pow";       // hip.pow
inline constexpr const char *kWrapSwiglu = "wrap_swiglu"; // hip.swiglu
inline constexpr const char *kWrapSwigluPromoted = "wrap_swiglu_promoted";
inline constexpr const char *kWrapSwigluClamped = "wrap_swiglu_clamped";
inline constexpr const char *kWrapGeglu = "wrap_geglu";       // hip.geglu
inline constexpr const char *kWrapSoftplus = "wrap_softplus"; // hip.softplus
inline constexpr const char *kWrapElementwiseSub = "wrap_elementwise_sub";
inline constexpr const char *kWrapRotaryEmbedding = "wrap_rotary_embedding";
inline constexpr const char *kWrapMRotaryEmbedding = "wrap_mrotary_embedding";
inline constexpr const char *kWrapElementwise =
    "wrap_elementwise"; // legacy hip.mul/add/min/max ABI (rank <= 4)
inline constexpr const char *kWrapElementwiseND = "wrap_elementwise_nd";
inline constexpr const char *kWrapCast = "wrap_cast";
inline constexpr const char *kWrapPower = "wrap_power";
inline constexpr const char *kWrapRange = "wrap_range";
inline constexpr const char *kWrapReduceSum = "wrap_reduce_sum";
inline constexpr const char *kWrapReduceMean = "wrap_reduce_mean";
// The sum or the mean with quantized I/O: the arguments of wrap_reduce_mean,
// the reduction (i64: 0 sum, 1 mean) and the four of appendQdqIoArgs.
inline constexpr const char *kWrapReduceQdq = "wrap_reduce_qdq";
inline constexpr const char *kWrapReduceL2 = "wrap_reduce_l2";
inline constexpr const char *kWrapReduceMax = "wrap_reduce_max";
inline constexpr const char *kWrapReduceMin = "wrap_reduce_min";
inline constexpr const char *kWrapGQAHostLength =
    "wrap_group_query_attention_host_length";
inline constexpr const char *kWrapGQARingF16 =
    "wrap_group_query_attention_ring_f16";
inline constexpr const char *kWrapMlaAttention = "wrap_mla_attention";
inline constexpr const char *kWrapGqaCached = "wrap_gqa_cached";
inline constexpr const char *kWrapMultiHeadAttention =
    "wrap_multi_head_attention";
inline constexpr const char *kWrapPagedAttention = "wrap_paged_attention";
inline constexpr const char *kWrapMatMulNBits = "wrap_matmul_nbits";
inline constexpr const char *kWrapMatMulNBitsHcPreMix =
    "wrap_matmul_nbits_hc_pre_mix";
inline constexpr const char *kWrapDequantBnb4 = "wrap_dequant_bnb4";
inline constexpr const char *kWrapMatMulNBitsGroup = "wrap_matmul_nbits_group";
inline constexpr const char *kWrapQMoE = "wrap_qmoe";
inline constexpr const char *kWrapQMoEAmd = "wrap_qmoe_amd";
inline constexpr const char *kWrapGatherBlockQuantized =
    "wrap_gather_block_quantized";
inline constexpr const char *kWrapGatherBlockQuantizedFromFile =
    "wrap_gather_block_quantized_from_file";
inline constexpr const char *kWrapQuantizeLinear = "wrap_quantize_linear";
inline constexpr const char *kWrapDequantizeLinear = "wrap_dequantize_linear";
inline constexpr const char *kWrapGemm = "wrap_gemm";
inline constexpr const char *kWrapLinearAttention = "wrap_linear_attention";
inline constexpr const char *kWrapGatedDeltaNet = "wrap_gated_delta_net";
inline constexpr const char *kWrapQuantizeQ8_1 = "wrap_quantize_q8_1";
inline constexpr const char *kWrapQuantizeQ8_1RowScaled =
    "wrap_quantize_q8_1_row_scaled";
inline constexpr const char *kWrapSkipRmsNormQ8_1 = "wrap_skip_rms_norm_q8_1";
inline constexpr const char *kWrapRmsNormQ8_1 = "wrap_rms_norm_q8_1";
inline constexpr const char *kWrapRowProgram = "wrap_row_program";
inline constexpr const char *kWrapKQuantMatmul = "wrap_kquant_matmul";
inline constexpr const char *kWrapKQuantMatmulQ8_1 = "wrap_kquant_matmul_q8_1";
inline constexpr const char *kWrapKQuantMatmulQ8_1Parts =
    "wrap_kquant_matmul_q8_1_parts";
inline constexpr const char *kWrapKQuantSwigluQ8_1 = "wrap_kquant_swiglu_q8_1";
inline constexpr const char *kWrapKQuantMulMatIdQ8_1 =
    "wrap_kquant_mul_mat_id_q8_1";
inline constexpr const char *kWrapKQuantMulMatIdSwigluQ8_1 =
    "wrap_kquant_mul_mat_id_swiglu_q8_1";
inline constexpr const char *kWrapKQuantMulMatIdWeightedSumQ8_1 =
    "wrap_kquant_mul_mat_id_weighted_sum_q8_1";
inline constexpr const char *kWrapTopKMask = "wrap_top_k_mask";
inline constexpr const char *kWrapLightningIndexer = "wrap_lightning_indexer";
inline constexpr const char *kWrapSelectTopK = "wrap_select_top_k";
inline constexpr const char *kWrapGatedDeltaNetGgml =
    "wrap_gated_delta_net_ggml";
inline constexpr const char *kWrapGatedDeltaNetGgmlCache =
    "wrap_gated_delta_net_ggml_cache";
inline constexpr const char *kWrapKQuantGetRows = "wrap_kquant_get_rows";
inline constexpr const char *kWrapSsmScan = "wrap_ssm_scan";
inline constexpr const char *kWrapSetRows = "wrap_set_rows";
inline constexpr const char *kWrapHeadNormRope = "wrap_head_norm_rope";
inline constexpr const char *kWrapGatedDeltaNetGgmlPacked =
    "wrap_gated_delta_net_ggml_packed";
inline constexpr const char *kWrapSsmConvGgmlCache = "wrap_ssm_conv_ggml_cache";
inline constexpr const char *kWrapMoeRoute = "wrap_moe_route";
inline constexpr const char *kWrapStridedGather = "wrap_strided_gather";
inline constexpr const char *kWrapTokenMajorGqa = "wrap_token_major_gqa";
inline constexpr const char *kWrapDynamicSparseAttention =
    "wrap_dynamic_sparse_attention";
inline constexpr const char *kWrapSparseAttentionIndexer =
    "wrap_sparse_attention_indexer";
inline constexpr const char *kWrapPackedSparseAttentionIndexer =
    "wrap_packed_sparse_attention_indexer";
inline constexpr const char *kWrapSparsePagedAttention =
    "wrap_sparse_paged_attention";
inline constexpr const char *kHipGetConstant = "hipdnn_ep_constant_get";
inline constexpr const char *kWrapCausalConvWithState =
    "wrap_causal_conv_with_state";
inline constexpr const char *kWrapVarlenCausalConvWithState =
    "wrap_varlen_causal_conv_with_state";
inline constexpr const char *kWrapNGramHashMapping = "wrap_ngram_hash_mapping";
inline constexpr const char *kWrapWhere = "wrap_where";
inline constexpr const char *kWrapBitwise = "wrap_bitwise";
inline constexpr const char *kWrapEqual = "wrap_equal";
inline constexpr const char *kWrapOr = "wrap_or";
inline constexpr const char *kWrapAnd = "wrap_and";
inline constexpr const char *kWrapAbs = "wrap_abs";
inline constexpr const char *kWrapNeg = "wrap_neg";
inline constexpr const char *kWrapIsNaN = "wrap_isnan";
inline constexpr const char *kWrapNot = "wrap_not";
inline constexpr const char *kWrapCos = "wrap_cos";
inline constexpr const char *kWrapErf = "wrap_erf";
inline constexpr const char *kWrapSin = "wrap_sin";
inline constexpr const char *kWrapCeil = "wrap_ceil";
inline constexpr const char *kWrapRound = "wrap_round";
inline constexpr const char *kWrapAtan = "wrap_atan";
inline constexpr const char *kWrapFloor = "wrap_floor";
inline constexpr const char *kWrapExp = "wrap_exp";
inline constexpr const char *kWrapSigmoid = "wrap_sigmoid";
inline constexpr const char *kWrapTanh = "wrap_tanh";
inline constexpr const char *kWrapLog = "wrap_log";
inline constexpr const char *kWrapDiv = "wrap_div";
inline constexpr const char *kWrapCumSum = "wrap_cumsum";
inline constexpr const char *kWrapPad = "wrap_pad";
inline constexpr const char *kWrapPadStatic = "wrap_pad_static";
inline constexpr const char *kWrapTile = "wrap_tile";
inline constexpr const char *kWrapExpand = "wrap_expand";
inline constexpr const char *kWrapReduceProd = "wrap_reduce_prod";
inline constexpr const char *kWrapPool = "wrap_pool";
// The pool with quantized I/O: the arguments of wrap_pool and the four of
// appendQdqIoArgs.
inline constexpr const char *kWrapPoolQdq = "wrap_pool_qdq";
inline constexpr const char *kWrapPoolTileNhwc = "wrap_pool_tile_nhwc";
inline constexpr const char *kWrapResize = "wrap_resize";
inline constexpr const char *kWrapResizeScaled = "wrap_resize_scaled";
inline constexpr const char *kWrapGridSample = "wrap_grid_sample";
inline constexpr const char *kWrapRoiAlign = "wrap_roi_align";
inline constexpr const char *kWrapGlobalPool = "wrap_global_pool";
inline constexpr const char *kWrapLess = "wrap_less";
inline constexpr const char *kWrapGatherND = "wrap_gather_nd";
inline constexpr const char *kWrapSign = "wrap_sign";
inline constexpr const char *kWrapMod = "wrap_mod";
inline constexpr const char *kWrapSlice = "wrap_slice_typed";
inline constexpr const char *kWrapSliceStatic = "wrap_slice_static";
inline constexpr const char *kWrapScatterND = "wrap_scatter_nd";
inline constexpr const char *kWrapTensorScatter = "wrap_tensor_scatter";
inline constexpr const char *kWrapNonZero = "wrap_nonzero";
inline constexpr const char *kWrapNonMaxSuppression =
    "wrap_non_max_suppression";
inline constexpr const char *kWrapSize = "wrap_size";
inline constexpr const char *kWrapQElementwise = "wrap_qelementwise";
inline constexpr const char *kWrapReduceProduct = "wrap_reduce_product";
inline constexpr const char *kWrapSinkhornNorm = "wrap_sinkhorn_norm";
inline constexpr const char *kWrapQMatMul = "wrap_qmatmul";
inline constexpr const char *kWrapQGemm = "wrap_qgemm";
inline constexpr const char *kWrapQConv = "wrap_qconv";
inline constexpr const char *kWrapQLinearConv = "wrap_qlinear_conv";
inline constexpr const char *kWrapQLinearMatMul = "wrap_qlinear_matmul";
inline constexpr const char *kWrapQLpNormalization = "wrap_qlpnormalization";
inline constexpr const char *kWrapQSigmoid = "wrap_qsigmoid";
// Synchronize the stream and read a device i32 scalar back to the host
// (used by hip.readback_dim to materialise a data-dependent dynamic dim).
inline constexpr const char *kHipReadbackI32 = "hipdnn_ep_readback_i32";

// Synchronize the stream and copy a small device scalar of arbitrary byte
// width into a host buffer (used by hip.readback_scalar for non-i32 scalars
// such as the i64/f32/f16 operands of a data-dependent onnx.Range).
inline constexpr const char *kHipReadbackScalar = "hipdnn_ep_readback_scalar";

// Look up the session stream and wait for it (used by hip.stream_wait).
inline constexpr const char *kHipStateGetStream = "hipdnn_ep_state_get_stream";
inline constexpr const char *kHipStreamSynchronize =
    "wrap_hipStreamSynchronize";

// Compare two host extents and return a failing status when they differ
// (used by hip.check_extent).
inline constexpr const char *kWrapCheckExtent = "wrap_check_extent";

// LLVM memref descriptor struct field indices.
// Layout: { allocatedPtr, alignedPtr, offset, sizes[rank], strides[rank] }
inline constexpr int64_t kAllocPtrIdx = 0;
inline constexpr int64_t kAlignedPtrIdx = 1;
inline constexpr int64_t kOffsetIdx = 2;
inline constexpr int64_t kSizesIdx = 3;
inline constexpr int64_t kStridesIdx = 4;

// The window-pool modes (hip.pool / wrap_pool), kPoolAverage, kPoolMax and
// kPoolLp, are defined in hip/Dialect/Hip/IR/HipDialect.h.
// Global-pool reduction mode constants.
// Values must match HIPDNN_EP_GLOBAL_POOL_* in lib/Runtime/hipdnn_ep_runtime.h
// and the `mode` constants used in OnnxToHip/GlobalPoolConversion.cpp.
inline constexpr int64_t kGlobalPoolAverage = 0;
inline constexpr int64_t kGlobalPoolMax = 1;
inline constexpr int64_t kGlobalPoolLp = 2;

// Bytes one element occupies in a runtime buffer. The runtime stores a
// sub-byte element (i1 masks) as one whole byte, so the copy kernels that take
// an element size move it like ui8.
inline int64_t getElementSizeBytes(Type elemType) {
  return (elemType.getIntOrFloatBitWidth() + 7) / 8;
}

// Maps MLIR element type to the runtime data type identifier shared through
// hip/datatype_abi.h. Returns HIPDNN_EP_DATATYPE_UNSUPPORTED for types the
// runtime cannot name.
inline int64_t getHipdnnDataType(Type elemType) {
  if (elemType.isF32())
    return HIPDNN_EP_DATATYPE_FLOAT;
  if (elemType.isF16())
    return HIPDNN_EP_DATATYPE_HALF;
  if (elemType.isBF16())
    return HIPDNN_EP_DATATYPE_BFLOAT16;
  if (elemType.isInteger(32))
    return HIPDNN_EP_DATATYPE_INT32;
  if (elemType.isInteger(64))
    return HIPDNN_EP_DATATYPE_INT64;
  if (elemType.isUnsignedInteger(8) || elemType.isInteger(1))
    return HIPDNN_EP_DATATYPE_UINT8;
  if (elemType.isSignedInteger(8) || elemType.isSignlessInteger(8))
    return HIPDNN_EP_DATATYPE_INT8;
  if (elemType.isF64())
    return HIPDNN_EP_DATATYPE_DOUBLE;
  if (elemType.isUnsignedInteger(16))
    return HIPDNN_EP_DATATYPE_UINT16;
  if (elemType.isInteger(16))
    return HIPDNN_EP_DATATYPE_INT16;
  if (isa<Float8E4M3FNType>(elemType)) {
    return HIPDNN_EP_DATATYPE_FLOAT8E4M3FN;
  }
  return HIPDNN_EP_DATATYPE_UNSUPPORTED;
}

// The data type for a kernel that only copies its elements and has float types
// alone: a uint32 or uint64 is copied as the float type of the same size.
inline int64_t getCopiedDataType(Type elemType) {
  if (elemType.isUnsignedInteger(32))
    return HIPDNN_EP_DATATYPE_FLOAT;
  if (elemType.isUnsignedInteger(64))
    return HIPDNN_EP_DATATYPE_DOUBLE;
  return getHipdnnDataType(elemType);
}

/// The trailing arguments every runtime entry with quantized I/O takes
/// (`<entry>_qdq`): input scale (f32), input zero point (i64), output scale
/// (f32), output zero point (i64). Appends their types and values for `io`,
/// the qdq_* attributes of the op being lowered (HipQdqIo.h).
inline void appendQdqIoArgs(const QdqIo &io, OpBuilder &builder, Location loc,
                            SmallVectorImpl<Type> &paramTypes,
                            SmallVectorImpl<Value> &args) {
  Type f32Type = builder.getF32Type();
  Type i64Type = builder.getI64Type();
  auto scale = [&](float value) -> Value {
    return LLVM::ConstantOp::create(builder, loc, f32Type,
                                    builder.getF32FloatAttr(value));
  };
  auto zeroPoint = [&](int64_t value) -> Value {
    return LLVM::ConstantOp::create(builder, loc, i64Type,
                                    builder.getI64IntegerAttr(value));
  };
  paramTypes.append({f32Type, i64Type, f32Type, i64Type});
  args.append({scale(io.inputScale), zeroPoint(io.inputZeroPoint),
               scale(io.outputScale), zeroPoint(io.outputZeroPoint)});
}

// Tensor operation types (must match runtime enum).
// HIPDNN_EP_TENSOR_OP_* values.
enum class TensorOp : int64_t {
  Sub = 0, // Subtraction: C = A - B
  Add = 1, // Addition: C = A + B
  Mul = 2, // Multiplication: C = A * B
};

// Helper: extract the aligned data pointer from a converted memref descriptor,
// casting to address space 0 if needed.
//
// PRECONDITION: the source memref must have an identity layout (zero offset,
// contiguous strides).  The returned pointer is alignedPtr only — offset and
// strides are dropped on the floor.  Calling this on a strided/offset memref
// (e.g., the result of memref.subview) silently produces a pointer to the
// base of the parent buffer, not the slice.
//
// The --hip-promote-strided-operands pass establishes this precondition for
// DPS-input memrefs. It does not rewrite DPS inits, whose layouts must satisfy
// the precondition independently. Other callers must also establish the
// precondition; use extractMemRefDescriptor below when the ABI carries offset
// or stride metadata.
//
// Uses alignedPtr (not allocatedPtr) so that memref.view offsets into a memory
// pool are respected -- each view has the same allocatedPtr but a distinct
// alignedPtr.
inline Value extractContiguousMemRefPtr(Value memrefDesc,
                                        ConversionPatternRewriter &rewriter,
                                        Location loc) {
  Value ptr = MemRefDescriptor(memrefDesc).alignedPtr(rewriter, loc);
  auto ptrTy = cast<LLVM::LLVMPointerType>(ptr.getType());
  if (ptrTy.getAddressSpace() != 0)
    ptr = LLVM::AddrSpaceCastOp::create(
        rewriter, loc, LLVM::LLVMPointerType::get(rewriter.getContext(), 0),
        ptr);
  return ptr;
}

// First logical element: alignedPtr + offset (elements), then cast to AS 0.
// Use for HIP/MIOpen entry points when the memref may be a subview with a
// non-zero descriptor offset (same base alignedPtr as parent, distinct offset).
inline Value extractMemRefDataPtr(Value memrefDesc, MemRefType memrefType,
                                  const TypeConverter *typeConverter,
                                  ConversionPatternRewriter &rewriter,
                                  Location loc) {
  SmallVector<Type, 1> llvmElemTypes;
  if (failed(typeConverter->convertType(memrefType.getElementType(),
                                        llvmElemTypes)) ||
      llvmElemTypes.empty())
    return Value();
  Type llvmElemTy = llvmElemTypes.front();

  MemRefDescriptor desc(memrefDesc);
  Value aligned = desc.alignedPtr(rewriter, loc);
  Value offset = desc.offset(rewriter, loc);
  Type ptrTy = aligned.getType();
  Value dataPtr =
      LLVM::GEPOp::create(rewriter, loc, ptrTy, llvmElemTy, aligned,
                          ValueRange{offset}, LLVM::GEPNoWrapFlags::inbounds)
          .getResult();

  if (cast<LLVM::LLVMPointerType>(dataPtr.getType()).getAddressSpace() != 0)
    dataPtr = LLVM::AddrSpaceCastOp::create(
        rewriter, loc, LLVM::LLVMPointerType::get(rewriter.getContext(), 0),
        dataPtr);
  return dataPtr;
}

// Returns the aligned pointer for an optional memref operand, or a null
// pointer if the operand is absent.
//
// Same identity-layout precondition as extractContiguousMemRefPtr.
inline Value extractOptionalMemRefPtr(Value memrefDesc,
                                      ConversionPatternRewriter &rewriter,
                                      Location loc) {
  Value result;
  if (memrefDesc) {
    result = extractContiguousMemRefPtr(memrefDesc, rewriter, loc);
  } else {
    result = LLVM::ZeroOp::create(
        rewriter, loc, LLVM::LLVMPointerType::get(rewriter.getContext(), 0));
  }
  return result;
}

// Returns the full LLVM memref descriptor wrapper for \p memrefDesc, exposing
// allocatedPtr / alignedPtr / offset / sizes / strides via MemRefDescriptor's
// accessors.  Use this when a runtime call needs to honor the slice (offset,
// per-dim strides) instead of treating the operand as contiguous.
//
// Reserved for future per-op zero-copy lowerings (hot ops where the upstream
// promote-then-copy materialization in --hip-promote-strided-operands is
// measurably expensive and the underlying library natively accepts strides).
// No in-tree callers today.
inline MemRefDescriptor
extractMemRefDescriptor(Value memrefDesc, ConversionPatternRewriter &rewriter,
                        Location loc) {
  (void)rewriter;
  (void)loc;
  return MemRefDescriptor(memrefDesc);
}

// Read the compiler-assigned op-state slot (`hip.op_state_slot`, set by
// --assign-op-state-slots) as an i32 constant Value, passed as the second
// argument (right after RuntimeState*) of a stateful op's wrap_* runtime call.
// Returns -1 when the attribute is absent (op not stateful / pass not run),
// which the runtime treats as "no slot". See
// docs/design/op-state-slots-design.md.
inline Value getOpStateSlotValue(Operation *op,
                                 ConversionPatternRewriter &rewriter,
                                 Location loc) {
  int32_t slot = -1;
  if (auto attr = op->getAttrOfType<IntegerAttr>("hip.op_state_slot"))
    slot = static_cast<int32_t>(attr.getInt());
  return LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                  rewriter.getI32IntegerAttr(slot));
}

// Helper: get a single memref dimension as an i64 Value, using a compile-time
// constant for static dims and extracting from the descriptor for dynamic dims.
inline Value getMemRefDimSize(MemRefType type, unsigned dimIdx,
                              Value descriptor,
                              ConversionPatternRewriter &rewriter,
                              Location loc) {
  Value result;
  if (type.isDynamicDim(dimIdx)) {
    result = MemRefDescriptor(descriptor).size(rewriter, loc, dimIdx);
  } else {
    result = LLVM::ConstantOp::create(
        rewriter, loc, rewriter.getI64Type(),
        rewriter.getI64IntegerAttr(type.getDimSize(dimIdx)));
  }
  return result;
}

// Helper: compute total number of elements in a memref, handling both static
// and dynamic dimensions.
inline Value computeNumElements(MemRefType type, Value descriptor,
                                ConversionPatternRewriter &rewriter,
                                Location loc) {
  Type i64Type = rewriter.getI64Type();
  Value num = LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                       rewriter.getI64IntegerAttr(1));
  for (auto dimIdx : llvm::seq<int64_t>(type.getRank())) {
    num = LLVM::MulOp::create(
        rewriter, loc, num,
        getMemRefDimSize(type, dimIdx, descriptor, rewriter, loc));
  }
  return num;
}

// Runtime comparisons of memref dims that a verifier skipped because one side
// is dynamic, ORed into the i64 `shape_mismatch` argument (0 or 1) of a
// runtime wrapper. Dims static on both sides emit nothing. Each memref is
// passed as the op's operand (for its type) and its lowered descriptor.
class RuntimeDimCheck {
public:
  RuntimeDimCheck(ConversionPatternRewriter &rewriter, Location loc)
      : rewriter(rewriter), loc(loc) {}

  // Dim d of memref equals dim refD of ref.
  void equal(Value memref, Value desc, unsigned d, Value ref, Value refDesc,
             unsigned refD) {
    auto type = cast<MemRefType>(memref.getType());
    auto refType = cast<MemRefType>(ref.getType());
    if (!type.isDynamicDim(d) && !refType.isDynamicDim(refD))
      return;
    Value size = getMemRefDimSize(type, d, desc, rewriter, loc);
    orNe(size, getMemRefDimSize(refType, refD, refDesc, rewriter, loc));
  }

  // Dim d of memref equals want.
  void equal(Value memref, Value desc, unsigned d, int64_t want) {
    auto type = cast<MemRefType>(memref.getType());
    if (!type.isDynamicDim(d))
      return;
    Value size = getMemRefDimSize(type, d, desc, rewriter, loc);
    orNe(size, i64(want));
  }

  Value result() {
    return mismatch ? LLVM::ZExtOp::create(rewriter, loc, rewriter.getI64Type(),
                                           mismatch)
                    : i64(0);
  }

private:
  Value i64(int64_t value) {
    return LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(),
                                    rewriter.getI64IntegerAttr(value));
  }
  void orNe(Value size, Value want) {
    Value ne = LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::ne,
                                    size, want);
    mismatch = mismatch ? LLVM::OrOp::create(rewriter, loc, mismatch, ne) : ne;
  }

  ConversionPatternRewriter &rewriter;
  Location loc;
  Value mismatch;
};

// Extract the 4D shape (N, C, H, W) of a memref as LLVM i64 values.
// miopenSetNdTensorDescriptorWithLayout requires exactly 4 dimensions, so
// ranks 1-3 are left-padded with 1:
//   rank 1: [W]       -> [1, 1, 1, W]
//   rank 2: [H, W]    -> [1, 1, H, W]
//   rank 3: [C, H, W] -> [1, C, H, W]
//   rank 4: [N, C, H, W] as-is
// This preserves ONNX broadcasting semantics: a dim of 1 tells MIOpen
// to broadcast that dimension against the corresponding dim of the other
// operand.
inline SmallVector<Value, 4> extractShape4D(MemRefType type, Value descriptor,
                                            ConversionPatternRewriter &rewriter,
                                            Location loc, Type i64Type) {
  auto createConst = [&](int64_t v) {
    return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                    rewriter.getI64IntegerAttr(v));
  };
  MemRefDescriptor desc(descriptor);
  int rank = type.getRank();
  SmallVector<Value, 4> dims;
  for (int i : llvm::seq(4 - rank))
    dims.push_back(createConst(1));
  for (int i : llvm::seq(rank)) {
    if (type.isDynamicDim(i))
      dims.push_back(desc.size(rewriter, loc, i));
    else
      dims.push_back(createConst(type.getDimSize(i)));
  }
  return dims;
}

// Lower a broadcast binary op through the rank-generic elementwise runtime
// ABI. Input shapes are left-padded to the output rank at compile time.
inline LogicalResult lowerElementwiseBroadcastNd(
    Operation *op, Value context, Value lhs, Value rhs, Value output,
    Value lhsDesc, Value rhsDesc, Value outputDesc, int64_t dataType,
    int32_t binaryOp, ConversionPatternRewriter &rewriter) {
  Location loc = op->getLoc();
  auto lhsType = dyn_cast<MemRefType>(lhs.getType());
  auto rhsType = dyn_cast<MemRefType>(rhs.getType());
  auto outputType = dyn_cast<MemRefType>(output.getType());
  if (!lhsType || !rhsType || !outputType)
    return rewriter.notifyMatchFailure(op, "expected bufferized operands");

  int64_t rank = outputType.getRank();
  if (rank > HIP_ELEMENTWISE_MAX_BROADCAST_RANK || lhsType.getRank() > rank ||
      rhsType.getRank() > rank)
    return rewriter.notifyMatchFailure(
        op, "unsupported elementwise broadcast rank");
  if (!lhsType.getLayout().isIdentity() || !rhsType.getLayout().isIdentity() ||
      !outputType.getLayout().isIdentity())
    return rewriter.notifyMatchFailure(op, "expected identity memref layouts");

  Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
  Type i32Type = rewriter.getI32Type();
  Type i64Type = rewriter.getI64Type();
  auto createI64Const = [&](int64_t value) {
    return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                    rewriter.getI64IntegerAttr(value));
  };
  auto extractShapeArray = [&](MemRefType type, Value descriptor) {
    Value one = createI64Const(1);
    auto arrayType = LLVM::LLVMArrayType::get(i64Type, rank);
    Value array =
        LLVM::AllocaOp::create(rewriter, loc, ptrType, arrayType, one, 8);
    MemRefDescriptor desc(descriptor);
    int64_t padding = rank - type.getRank();
    for (int64_t dim = 0; dim < rank; ++dim) {
      Value size;
      if (dim < padding) {
        size = createI64Const(1);
      } else {
        int64_t sourceDim = dim - padding;
        size = type.isDynamicDim(sourceDim)
                   ? desc.size(rewriter, loc, sourceDim)
                   : createI64Const(type.getDimSize(sourceDim));
      }
      Value index = createI64Const(dim);
      Value slot = LLVM::GEPOp::create(rewriter, loc, ptrType, i64Type, array,
                                       ValueRange(index));
      LLVM::StoreOp::create(rewriter, loc, size, slot);
    }
    return array;
  };

  SmallVector<Type> paramTypes = {ptrType, i32Type, ptrType, ptrType,
                                  ptrType, ptrType, ptrType, ptrType,
                                  i64Type, i64Type, i64Type};
  FailureOr<LLVM::LLVMFuncOp> funcOp =
      LLVM::lookupOrCreateFn(rewriter, op->getParentOfType<ModuleOp>(),
                             kWrapElementwiseND, paramTypes, i32Type);
  if (failed(funcOp))
    return failure();

  SmallVector<Value> args = {
      context,
      getOpStateSlotValue(op, rewriter, loc),
      extractContiguousMemRefPtr(lhsDesc, rewriter, loc),
      extractContiguousMemRefPtr(rhsDesc, rewriter, loc),
      extractContiguousMemRefPtr(outputDesc, rewriter, loc),
      extractShapeArray(lhsType, lhsDesc),
      extractShapeArray(rhsType, rhsDesc),
      extractShapeArray(outputType, outputDesc),
      createI64Const(rank),
      createI64Const(dataType),
      createI64Const(binaryOp),
  };
  LLVM::CallOp::create(rewriter, loc, *funcOp, args);
  rewriter.eraseOp(op);
  return success();
}

// Must match HIPDNN_EP_QELEMENTWISE_* in lib/Runtime/hipdnn_ep_runtime.h
enum HipdnnQElementwiseKind : int64_t {
  kQElementwiseAdd = 0,
  kQElementwiseMul = 1,
};

// Must match HIPDNN_EP_TENSOR_OP_* in lib/Runtime/hipdnn_ep_runtime.h
enum HipdnnTensorOp : int64_t {
  kTensorOpMul = 0,
  kTensorOpAdd = 1,
  kTensorOpMin = 2,
  kTensorOpMax = 3,
};

// Pattern population functions (one per operator file)
void populateMemoryLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns);
void populateConvLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateConvTransposeLoweringPatterns(const LLVMTypeConverter &converter,
                                           RewritePatternSet &patterns);
void populateMatmulLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns);
void populateRocMlirLoweringPatterns(const LLVMTypeConverter &converter,
                                     RewritePatternSet &patterns);
void populateWinogradConvLoweringPatterns(const LLVMTypeConverter &converter,
                                          RewritePatternSet &patterns);
/// Fails, with an error on \p op, when it has input_guard_bytes > 0 and its
/// input is not a view of a hip.get_pool result. Run on the unconverted IR,
/// before the dialect conversion.
LogicalResult verifyWinogradConvInputGuard(WinogradConvOp op);
void populateElementwiseLoweringPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns);
void populatePowerLoweringPatterns(const LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns);
void populateActivationLoweringPatterns(const LLVMTypeConverter &converter,
                                        RewritePatternSet &patterns);
void populateBiasGeluLoweringPatterns(const LLVMTypeConverter &converter,
                                      RewritePatternSet &patterns);
void populateFastGeluLoweringPatterns(const LLVMTypeConverter &converter,
                                      RewritePatternSet &patterns);
void populateTriluLoweringPatterns(const LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns);
void populateNormLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateGatherLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns);
void populateGatherElementsLoweringPatterns(const LLVMTypeConverter &converter,
                                            RewritePatternSet &patterns);
void populateTopKLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateRandomNormalLikeLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
void populateArgMaxLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns);
void populateScatterElementsLoweringPatterns(const LLVMTypeConverter &converter,
                                             RewritePatternSet &patterns);
void populateCompressLoweringPatterns(const LLVMTypeConverter &converter,
                                      RewritePatternSet &patterns);
void populateOneHotLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns);
void populateRangeLoweringPatterns(const LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns);
void populateCastLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
// Shared lowering for hip.reduce_sum / hip.reduce_max / hip.reduce_prod.
// All three use the same wrap_reduce_{sum,max,prod} signature, so we
// template a single ReduceOpLowering and register all variants from one
// populate function.
void populateReduceLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns);
void populateTransposeLoweringPatterns(const LLVMTypeConverter &converter,
                                       RewritePatternSet &patterns);
void populateCopyOpsLoweringPatterns(const LLVMTypeConverter &converter,
                                     RewritePatternSet &patterns);
void populateRopeLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateGqaLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns,
    const DenseMap<Operation *, Value> &hostScalars);
void populateMlaAttentionLoweringPatterns(const LLVMTypeConverter &converter,
                                          RewritePatternSet &patterns);
void populateGqaCachedLoweringPatterns(const LLVMTypeConverter &converter,
                                       RewritePatternSet &patterns);
void populateMultiHeadAttentionLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
void populatePagedAttentionLoweringPatterns(const LLVMTypeConverter &converter,
                                            RewritePatternSet &patterns);
void populateMatMulNBitsLoweringPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns);
void populateDequantBnb4LoweringPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns);
void populateQMoELoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateQMoEAmdLoweringPatterns(const LLVMTypeConverter &converter,
                                     RewritePatternSet &patterns);
void populateGatherBlockQuantizedLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
void populateQdqLoweringPatterns(const LLVMTypeConverter &converter,
                                 RewritePatternSet &patterns);
void populateGraphLoweringPatterns(const LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns);
void populateCausalConvWithStateLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
void populateNGramHashMappingLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
void populateGemmLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateWhereLoweringPatterns(const LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns);
void populateBitwiseLoweringPatterns(const LLVMTypeConverter &converter,
                                     RewritePatternSet &patterns);
void populateLinearAttentionLoweringPatterns(const LLVMTypeConverter &converter,
                                             RewritePatternSet &patterns);
void populateGatedDeltaNetLoweringPatterns(const LLVMTypeConverter &converter,
                                           RewritePatternSet &patterns);
void populateKQuantLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns);
void populateDynamicSparseAttentionLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
void populateSparseAttentionIndexerLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
void populatePackedSparseAttentionIndexerLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
void populateSparsePagedAttentionLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
void populateEqualLoweringPatterns(const LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns);
void populateOrLoweringPatterns(const LLVMTypeConverter &converter,
                                RewritePatternSet &patterns);
void populateAndLoweringPatterns(const LLVMTypeConverter &converter,
                                 RewritePatternSet &patterns);
void populateDivLoweringPatterns(const LLVMTypeConverter &converter,
                                 RewritePatternSet &patterns);
void populateUnaryElementwiseLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
void populateCumSumLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns);
void populatePadLoweringPatterns(const LLVMTypeConverter &converter,
                                 RewritePatternSet &patterns);
void populateTileLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateExpandLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns);
void populateLessLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateGatherNDLoweringPatterns(const LLVMTypeConverter &converter,
                                      RewritePatternSet &patterns);
void populateModLoweringPatterns(const LLVMTypeConverter &converter,
                                 RewritePatternSet &patterns);
void populateSliceLoweringPatterns(const LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns);
void populateScatterNDLoweringPatterns(const LLVMTypeConverter &converter,
                                       RewritePatternSet &patterns);
void populateTensorScatterLoweringPatterns(const LLVMTypeConverter &converter,
                                           RewritePatternSet &patterns);
void populateNonZeroLoweringPatterns(const LLVMTypeConverter &converter,
                                     RewritePatternSet &patterns);
void populateNonMaxSuppressionLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
// Generic data-dependent-shape readback primitive (hip.readback_dim). Not tied
// to any single operator; any op that computes a runtime extent into a device
// i32 scalar can be sliced/sized via this.
void populateReadbackDimLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns,
    const DenseMap<Operation *, Value> &hostScalars);
// hip.readback_scalar: generic synchronized host-readback of a single device
// scalar of arbitrary element type (the i64/f32/f16 sibling of readback_dim).
// Also lowers hip.stream_wait, the same synchronization without a readback.
void populateReadbackScalarLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns,
    const DenseMap<Operation *, Value> &hostScalars);
// hip.check_extent: a host-side comparison whose status ends the inference.
void populateCheckExtentLoweringPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns);
void populateSizeLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateLoopLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateScanLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateIfLoweringPatterns(const LLVMTypeConverter &converter,
                                RewritePatternSet &patterns);
void populatePoolLoweringPatterns(const LLVMTypeConverter &converter,
                                  RewritePatternSet &patterns);
void populateResizeLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns);
void populateGridSampleLoweringPatterns(const LLVMTypeConverter &converter,
                                        RewritePatternSet &patterns);
void populateRoiAlignLoweringPatterns(const LLVMTypeConverter &converter,
                                      RewritePatternSet &patterns);
void populateGlobalPoolLoweringPatterns(const LLVMTypeConverter &converter,
                                        RewritePatternSet &patterns);
void populateReduceProductLoweringPatterns(const LLVMTypeConverter &converter,
                                           RewritePatternSet &patterns);
void populateSinkhornNormLoweringPatterns(const LLVMTypeConverter &converter,
                                          RewritePatternSet &patterns);
void populateQElementwiseLoweringPatterns(const LLVMTypeConverter &converter,
                                          RewritePatternSet &patterns);
void populateQMatMulLoweringPatterns(const LLVMTypeConverter &converter,
                                     RewritePatternSet &patterns);
void populateQGemmLoweringPatterns(const LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns);
void populateQConvLoweringPatterns(const LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns);
void populateQLinearConvLoweringPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns);
void populateQLinearMatMulLoweringPatterns(const LLVMTypeConverter &converter,
                                           RewritePatternSet &patterns);
void populateQLpNormalizationLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns);
void populateQSigmoidLoweringPatterns(const LLVMTypeConverter &converter,
                                      RewritePatternSet &patterns);
} // namespace hip
} // namespace mlir

#endif // HIP_CONVERSION_HIPTOLLVM_UTILS_H
