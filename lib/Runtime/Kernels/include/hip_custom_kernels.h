/*
 * Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_CUSTOM_KERNELS_H
#define HIP_CUSTOM_KERNELS_H

/*
 * Pure C interface for HIP custom kernels.
 *
 * This header declares host-side launcher functions that are implemented
 * in .hip files compiled by hipcc. The interface uses only standard C types
 * (no HIP-specific types) so it can be included by:
 *   - Clang during bitcode compilation (lib/Runtime/real/)
 *   - MSVC for any host-side C/C++ code
 *
 * The .hip implementations (compiled by hipcc) define these functions with
 * extern "C" linkage and ship in a per-arch shared library
 * (custom_kernels_<arch>.{dll,so}); see HIP_KERNEL_API below.
 */

#include <stddef.h>
#include <stdint.h>
#include "sparse_paged_attention_config.h"

// Exports each launcher from the per-arch kernel shared library
// (custom_kernels_<arch>.{dll,so}), which the model artifact resolves at load
// (JIT dlopen, or native import). Pre-dual-format the kernels were linked into
// model.dll, so no export was needed -- hence this is new. EXPORTS is defined
// only when building that library (hip_utils.cmake); consumers leave it empty.
// Guarded so this coexists with gqa_autotune.h, which defines the same macro
// (identically) to stay independent of this header in the mock build.
#ifndef HIP_KERNEL_API
#if defined(_WIN32)
  #if defined(HIP_CUSTOM_KERNELS_EXPORTS)
    #define HIP_KERNEL_API __declspec(dllexport)
  #else
    #define HIP_KERNEL_API
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define HIP_KERNEL_API __attribute__((visibility("default")))
#else
  #define HIP_KERNEL_API
#endif
#endif // HIP_KERNEL_API

#ifdef __cplusplus
extern "C" {
#endif

/* FP16 paged causal self-attention. The descriptor is host resident; every
 * tensor, metadata and workspace pointer is device accessible on stream.
 * Q/O: [T,Hq,D], new K/V: [T,Hkv,D], pools: [P,S,Hkv,D], table: [B,M].
 * cum[B+1] starts at zero and ends at T; past[B] is the length BEFORE append.
 * All inputs and metadata are readonly. K/V pools are updated in place.
 * Prefill and decode are separate calls selected explicitly by phase. Decode
 * accepts zero or one new token per request; empty requests produce no rows.
 *
 * Caller owns page allocation/COW: each appended physical slot has one writer
 * and cannot alias another request's historical read region. Readonly prefix
 * sharing is allowed. No allocator, reference counts or full-history gather.
 * O/workspace/pools are mutually disjoint and cannot overlap readonly inputs.
 * Readonly inputs may alias each other. Keep all storage and metadata stable
 * until stream completion; workspace reuse requires completion of its last call.
 *
 * Rotary is optional split-half full-D only (rotary_dim == D, interleaved=0).
 * cos/sin: [max_position,D/2], FP16, indexed by past[b]+local query position.
 * Only Q and NEW K rotate, with FP16 storage rounding; V and old K do not.
 * local_window_size <= 0 means full causal history, W>0 includes current token.
 * scale=0 selects 1/sqrt(D); finite positive scale is used unchanged.
 * softcap=0 only.
 * D: 64/96/128/256. Decode Hq/Hkv: 1/2/3/4/5/6/8/16, plus 9 at D128.
 * Prefill accepts positive integer Hq/Hkv. The public entry uses a geometry
 * heuristic; decode adapts splits on device to the effective length/window (up to 64).
 * Explicit preparation below permits online tuning outside hot submissions.
 *
 * Workspace query is CPU-only, independent of metadata values/pointers. Align
 * Q/new K/new V/pools/O need 16-byte alignment, int32 metadata needs 4-byte
 * alignment, and cos/sin need 2-byte alignment. Sizes and launch-grid products
 * must fit size_t and the internal signed 32-bit grid index. Align
 * workspace to 256 bytes. On a successful nonempty submission its first int32
 * is device status (hip_paged_attention_device_status_t). Read it by D2H AFTER
 * stream completion. Zero host return means launches submitted, not valid O.
 * Metadata is validated on device before append; error suppresses all writes
 * to O/pools. HIP execution failures still require the usual stream error check.
 * T=0 is a no-launch no-op after geometry/options validation; null storage is
 * permitted, required workspace=0, and no device-status word is written.
 */
typedef enum hip_paged_attention_phase_t {
  HIP_PAGED_ATTENTION_PREFILL = 0,
  HIP_PAGED_ATTENTION_DECODE = 1
} hip_paged_attention_phase_t;

typedef enum hip_paged_attention_status_t {
  HIP_PAGED_ATTENTION_SUCCESS = 0,
  HIP_PAGED_ATTENTION_INVALID_ARGUMENT = -1,
  HIP_PAGED_ATTENTION_UNSUPPORTED = -2,
  HIP_PAGED_ATTENTION_WORKSPACE_TOO_SMALL = -3,
  HIP_PAGED_ATTENTION_HIP_ERROR = -4
} hip_paged_attention_status_t;

typedef enum hip_paged_attention_device_status_t {
  HIP_PAGED_ATTENTION_DEVICE_SUCCESS = 0,
  HIP_PAGED_ATTENTION_BAD_CUM = 1,
  HIP_PAGED_ATTENTION_BAD_PAST = 2,
  HIP_PAGED_ATTENTION_BAD_DECODE_LENGTH = 3,
  HIP_PAGED_ATTENTION_POST_OVERFLOW = 4,
  HIP_PAGED_ATTENTION_TABLE_TOO_SMALL = 5,
  HIP_PAGED_ATTENTION_BAD_PAGE = 6,
  HIP_PAGED_ATTENTION_BAD_POSITION = 7,
  HIP_PAGED_ATTENTION_WRITE_CONFLICT = 8
} hip_paged_attention_device_status_t;

typedef struct hip_paged_attention_f16_desc {
  const void *q, *k_new, *v_new;
  void *k_pool, *v_pool, *o;
  const int32_t *block_table, *cum, *past_seqlens;
  const void *cos_cache, *sin_cache;
  int32_t batch, tokens, num_heads, kv_num_heads, head_dim;
  int32_t num_pages, page_size, table_columns, max_position;
  hip_paged_attention_phase_t phase;
  int32_t do_rotary, rotary_interleaved, rotary_dim;
  int32_t local_window_size;
  float scale, softcap;
} hip_paged_attention_f16_desc;

/* Legacy Page geometry. Decode: bkv=0, explicit power-of-two splits 1..64. Prefill:
 * splits=0, bkv=16/32/64 (D<=128), 16/32 (D256 without window).
 * Table/native IDs are never passed to the configured entry. */
typedef struct hip_paged_attention_f16_config {
    int splits;
    int bkv;
} hip_paged_attention_f16_config;
HIP_KERNEL_API int hip_paged_attention_f16_configured(
    void* stream, const hip_paged_attention_f16_desc* desc,
    void* workspace, size_t workspace_bytes,
    const hip_paged_attention_f16_config* config);

/* Versioned geometry. Decode splits=0 selects device-length adaptive dispatch;
 * positive splits retain explicit power-of-two geometry. Decode hb=0 retains
 * scalar GQA; D256 hb=1/2/3 groups that many heads and must divide Hq/Hkv.
 * Other decode geometry fields remain zero. D128 full-history Page uses the
 * shared ND2/ND4 geometry (qw=0, mt=1, bkv=16/32); D256 keeps that layout.
 * The original two-int configured ABI above
 * keeps its fixed legacy layout. Size is checked before reading this config.
 * An all-zero config selects the retained upstream generic fallback when the
 * descriptor is outside the optimized geometry. It has no tunable choices. */
typedef struct hip_paged_attention_f16_config_v2 {
    int splits, bkv, hb, qw, mt, nd;
} hip_paged_attention_f16_config_v2;
HIP_KERNEL_API int hip_paged_attention_f16_configured_v2(
    void* stream, const hip_paged_attention_f16_desc* desc,
    void* workspace, size_t workspace_bytes,
    const hip_paged_attention_f16_config_v2* config, size_t config_size);

/* Explicit online preparation. Size-checks config before reading/writing it.
 * Runs the validated append once, then tunes shared GQA attention launches on
 * these actual buffers. This call synchronizes and must stay outside hot calls
 * and graph capture. It may write valid O/pools; invalid metadata retains the
 * usual device-status/no-visible-writes contract and returns a safe default.
 * No implicit cache, metadata readback, or tuning occurs in configured_v2.
 * Caller owns the returned config and its shape/device applicability. */
HIP_KERNEL_API int hip_paged_attention_f16_prepare_v2(
    void* stream,const hip_paged_attention_f16_desc* desc,
    void* workspace,size_t workspace_bytes,
    hip_paged_attention_f16_config_v2* config,size_t config_size);

/* Read back the last successfully selected launch on this host thread. */
HIP_KERNEL_API int hip_paged_attention_f16_last_config_v2(
    hip_paged_attention_f16_config_v2* config, size_t config_size);

HIP_KERNEL_API int hip_paged_attention_f16_workspace_size(
    const hip_paged_attention_f16_desc *desc, size_t *bytes);
HIP_KERNEL_API int hip_paged_attention_f16(
    void *stream, const hip_paged_attention_f16_desc *desc,
    void *workspace, size_t workspace_bytes);

/* Compiler/runtime bridge. Metadata values are read every invocation; only
 * measured geometry is cached. The optional host/device information pair is
 * coherent mapped storage owned by RuntimeState. A null pair uses a synchronous
 * readback of the scratch information instead. No tensor data is host-mapped.
 * The session status is sticky: prior failure suppresses cache/output writes,
 * and device validation reports to the existing inference completion check.
 * Host return 0 submits work; the consumer must complete the stream and check
 * the session status, as for other asynchronous runtime operators. */
typedef struct hip_paged_attention_runtime_info {
  int32_t status, max_queries, max_kv, min_kv;
} hip_paged_attention_runtime_info;
HIP_KERNEL_API int hip_paged_attention_f16_runtime(
    void *stream, const hip_paged_attention_f16_desc *desc,
    void *workspace, size_t workspace_bytes,
    hip_paged_attention_runtime_info *host_info,
    hip_paged_attention_runtime_info *device_info, int32_t *session_status,
    const void *key_cache_source, const void *value_cache_source);
HIP_KERNEL_API int hip_paged_attention_copy_cache_checked(
    void *stream, const void *key, const void *value, void *key_out,
    void *value_out, size_t bytes, int32_t *status);
/* The current thread's last successful runtime key; valid until the next
 * runtime call on that thread. Read only for operator profiling. */
HIP_KERNEL_API const char *hip_paged_attention_runtime_last_key(void);
HIP_KERNEL_API const char *hip_paged_attention_runtime_last_source(void);
HIP_KERNEL_API int hip_paged_attention_latch_status(
    void *stream, int32_t *session_status, int code);

/* Fused packed MRoPE -> FP16 Page. The attention math/config ABI is unchanged.
 * page supplies V, pools, output, request/page metadata and attention options;
 * page.do_rotary must be 0. Its q/k_new/cos_cache/sin_cache are unused.
 * q/k_new: FP32 [T,Hq*D]/[T,Hkv*D]; cos/sin: FP32 [max_position,R/2].
 * position_ids is contiguous i64 [3,1,T] (or the same flattened [3,T]).
 * It is independent of past_seqlens: cache append uses past+local token,
 * whereas each rotary frequency uses its explicit temporal/height/width id.
 * R=rotary_dim is positive/even and <=D; sections sum to R/2. Layout 0/1
 * matches hip_mrope_forward. Out-of-cache positions retain its unrotated-copy
 * semantics. FP32 rotation completes before a single FP16 rounding boundary.
 * Only new K is rotated; history and V are never rotated. Q preparation and
 * rotary/cast/paged-KV append share one kernel before the existing attention.
 * All ordinary Page storage/status/window restrictions still apply. */
typedef struct hip_paged_attention_mrope_f16_desc {
  hip_paged_attention_f16_desc page;
  const float *q, *k_new, *cos_cache, *sin_cache;
  const int64_t *position_ids;
  int32_t rotary_dim, max_position;
  int32_t section_t, section_h, section_w, mrope_layout;
  float rotary_scale;
} hip_paged_attention_mrope_f16_desc;
/* Compiled fused entry: all compute operands are device-accessible. The
 * shared session status guards writes and is consumed at graph completion. */
HIP_KERNEL_API int hip_paged_attention_mrope_f16_runtime_workspace_size(
    const hip_paged_attention_mrope_f16_desc *desc, size_t *bytes);
HIP_KERNEL_API int hip_paged_attention_mrope_f16_runtime(
    void *stream, const hip_paged_attention_mrope_f16_desc *desc,
    void *workspace, size_t workspace_bytes,
    hip_paged_attention_runtime_info *host_info,
    hip_paged_attention_runtime_info *device_info, int32_t *session_status,
    const void *key_cache_source, const void *value_cache_source);
HIP_KERNEL_API int hip_paged_attention_mrope_f16_workspace_size(
    const hip_paged_attention_mrope_f16_desc *desc, size_t *bytes);
HIP_KERNEL_API int hip_paged_attention_mrope_f16_configured_v1(
    void *stream, const hip_paged_attention_mrope_f16_desc *desc,
    void *workspace, size_t workspace_bytes,
    const hip_paged_attention_f16_config_v2 *config, size_t config_size);
/* Explicit untimed preparation; the same ownership/synchronization contract
 * as hip_paged_attention_f16_prepare_v2. No tuning in configured_v1. */
HIP_KERNEL_API int hip_paged_attention_mrope_f16_prepare_v1(
    void *stream, const hip_paged_attention_mrope_f16_desc *desc,
    void *workspace, size_t workspace_bytes,
    hip_paged_attention_f16_config_v2 *config, size_t config_size);

// Head-aware v2 APIs accept 16 or 24 query heads. Legacy APIs select 24.
// tq4_mse_qr_v1: B1/Hq16 or 24/G4/D256, BSHD FP16 inputs, packed BNSD cache.
// Each row is 33 u32 words: FP32 norm then 32 words of centroid indices.
HIP_KERNEL_API size_t hip_tq4_decode_workspace(int valid_length);
HIP_KERNEL_API size_t hip_tq4_decode_workspace_v2(int heads, int valid_length);
HIP_KERNEL_API int
hip_tq4_encode_append(void *stream, const void *key, const void *value,
                      void *present_key, void *present_value, int count,
                      int past, int capacity, const float *rotation,
                      const float *key_centroids, const float *value_centroids);
HIP_KERNEL_API int hip_tq4_decode(void *stream, const void *query,
                                  const void *key, const void *value,
                                  void *output, int valid_length, int capacity,
                                  float scale, const float *rotation,
                                  const float *key_centroids,
                                  const float *value_centroids, void *workspace,
                                  size_t workspace_bytes);
HIP_KERNEL_API int
hip_tq4_decode_v2(int heads, void *stream, const void *query, const void *key,
                  const void *value, void *output, int valid_length,
                  int capacity, float scale, const float *rotation,
                  const float *key_centroids, const float *value_centroids,
                  void *workspace, size_t workspace_bytes);

// Append prefill: packed past plus causal FP16 BSHD new K/V; no cache writes.
HIP_KERNEL_API size_t hip_tq4_prefill_workspace(int count);
HIP_KERNEL_API size_t hip_tq4_prefill_workspace_v2(int heads, int count);
HIP_KERNEL_API int hip_tq4_prefill(
    void *stream, const void *query, const void *key, const void *value,
    const void *past_key, const void *past_value, void *output, int count,
    int past, int capacity, const float *rotation, const float *key_centroids,
    const float *value_centroids, void *workspace, size_t workspace_bytes);
HIP_KERNEL_API int
hip_tq4_prefill_v2(int heads, void *stream, const void *query, const void *key,
                   const void *value, const void *past_key,
                   const void *past_value, void *output, int count, int past,
                   int capacity, const float *rotation,
                   const float *key_centroids, const float *value_centroids,
                   void *workspace, size_t workspace_bytes);
// Internal Ring statistics helper for a bounded query chunk.
HIP_KERNEL_API int hip_gqa_ring_tq4_prefill(
    void *stream, const void *rotated_query, const void *query,
    const void *past_key, const void *past_value, const void *key,
    const void *value, float *prefix, float *suffix, float *prefix_lse,
    float *suffix_lse, int count, int start, int past, int capacity,
    const float *key_centroids, const float *value_centroids);
HIP_KERNEL_API int hip_gqa_ring_tq4_prefill_v2(
    int heads, void *stream, const void *rotated_query, const void *query,
    const void *past_key, const void *past_value, const void *key,
    const void *value, float *prefix, float *suffix, float *prefix_lse,
    float *suffix_lse, int count, int start, int past, int capacity,
    const float *key_centroids, const float *value_centroids);

/* Experimental attention-only Ring entries. Q/output: [1,Q,heads,256];
 * K/V: [1,4,capacity,256] FP16, already appended by the runtime. */
// Validated attention-core bounds; full-model capacity depends on available
// memory.
#define HIP_EP_RING_MAX_QUERY_LENGTH 262144
#define HIP_EP_RING_MAX_KV_LENGTH 262272
HIP_KERNEL_API int hip_gqa_ring_device_supported(void);
HIP_KERNEL_API size_t hip_gqa_ring_workspace(int query_length,
                                             int total_length);
HIP_KERNEL_API size_t hip_gqa_ring_workspace_v2(int heads, int query_length,
                                                int total_length);
HIP_KERNEL_API int hip_gqa_ring_attention(void *stream, const void *query,
                                          const void *key, const void *value,
                                          void *output, int query_length,
                                          int past_length, int capacity,
                                          void *workspace,
                                          size_t workspace_bytes);
HIP_KERNEL_API int hip_gqa_ring_attention_v2(int heads, void *stream, const void *query,
                                          const void *key, const void *value,
                                          void *output, int query_length,
                                          int past_length, int capacity,
                                          void *workspace,
                                          size_t workspace_bytes);

/* =========================================================================
 * Data Type Enum
 * =========================================================================
 *
 * Unambiguous type identifiers for kernels that need to dispatch on data type.
 * Unlike element_size_bytes, this distinguishes types of the same byte size
 * (e.g. int64 vs float64, int32 vs float32).
 *
 * Existing GQA/RoPE kernels continue using element_size_bytes since they only
 * support float32/float16 (no ambiguity). New kernels should prefer hip_dtype.
 */
typedef enum {
    HIP_DTYPE_FLOAT32  = 0,
    HIP_DTYPE_FLOAT16  = 1,
    HIP_DTYPE_INT64    = 2,
    HIP_DTYPE_INT32    = 3,
    HIP_DTYPE_FLOAT64  = 4,
    HIP_DTYPE_BFLOAT16 = 5,
    HIP_DTYPE_INT16    = 6,
    HIP_DTYPE_UINT8    = 7,
    HIP_DTYPE_INT8     = 8,
    HIP_DTYPE_UINT16   = 9,
    HIP_DTYPE_BOOL     = 10,
} hip_dtype_t;

/* Quantized I/O of a kernel that computes in float: the per-tensor
 * parameters of the DequantizeLinear it reads through and of the
 * QuantizeLinear it writes through. Both ends hold one 8- or 16-bit integer
 * type (the entry's hip_dtype):
 *
 *   x   = (code_in - in_zp) * in_scale
 *   out = saturate(round(y / out_scale) + out_zp)
 *
 * The device side is in hip_qdq_io.h. */
typedef struct hip_qdq_io_t {
    float   in_scale;
    int32_t in_zp;
    float   out_scale;
    int32_t out_zp;
} hip_qdq_io_t;

/* =========================================================================
 * Elementwise Subtraction
 * =========================================================================
 *
 * Computes output[i] = lhs[i] - rhs[i] for num_elements elements.
 *
 * Parameters:
 *   stream       - hipStream_t cast to void*
 *   lhs          - GPU pointer to left-hand operand
 *   rhs          - GPU pointer to right-hand operand
 *   output       - GPU pointer to output
 *   num_elements - number of elements in each tensor
 *   hip_dtype    - data type (hip_dtype_t value cast to int)
 *
 * Currently supported types: HIP_DTYPE_INT64
 * Returns: 0 on success (hipSuccess), non-zero hipError_t on failure
 */
HIP_KERNEL_API int hip_elementwise_sub(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    int64_t num_elements,
    int hip_dtype);

/* =========================================================================
 * Elementwise Where (NumPy-style multidirectional broadcasting, arbitrary rank)
 * =========================================================================
 *
 * Computes output[i] = condition[idx_cond(i)] ? x[idx_x(i)] : y[idx_y(i)]
 * for each element of the output tensor. Each operand is described by its
 * own (shape_ptr, rank) pair; operand shapes are left-padded with 1s up to
 * the output rank to implement ONNX multidirectional broadcasting. Dims of
 * size 1 are broadcast against the corresponding larger output dim.
 *
 * No fixed layout is assumed; operands may have any rank <= HIP_WHERE_MAX_RANK.
 *
 * Parameters:
 *   stream      - hipStream_t cast to void*
 *   condition   - GPU pointer to bool tensor (1 byte per element)
 *   x           - GPU pointer to X tensor (selected when condition is true)
 *   y           - GPU pointer to Y tensor (selected when condition is false)
 *   output      - GPU pointer to output tensor (broadcast shape)
 *   cond_shape  - host pointer to condition shape array (length == cond_rank)
 *   cond_rank   - rank of condition tensor
 *   x_shape     - host pointer to X shape array (length == x_rank)
 *   x_rank      - rank of X tensor
 *   y_shape     - host pointer to Y shape array (length == y_rank)
 *   y_rank      - rank of Y tensor
 *   out_shape   - host pointer to output shape array (length == out_rank)
 *   out_rank    - rank of output tensor (max of input ranks)
 *   hip_dtype   - element type of x/y/output (hip_dtype_t value cast to int)
 *
 * Currently supported types for x/y/output: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16,
 * HIP_DTYPE_BFLOAT16, HIP_DTYPE_INT32, HIP_DTYPE_INT64
 * Returns: 0 on success (hipSuccess), non-zero on failure (including rank > max)
 */
HIP_KERNEL_API int hip_elementwise_where(
    void* stream,
    const void* condition,
    const void* x,
    const void* y,
    void* output,
    const int64_t* cond_shape, int64_t cond_rank,
    const int64_t* x_shape,    int64_t x_rank,
    const int64_t* y_shape,    int64_t y_rank,
    const int64_t* out_shape,  int64_t out_rank,
    int hip_dtype);

/* Shapes are host arrays of length rank, with binary inputs left-padded
 * with ones. Kind values are defined in hip/bitwise_abi.h. */
HIP_KERNEL_API int hip_elementwise_bitwise(
    void *stream, const void *a, const void *b, void *output,
    const int64_t *a_shape, const int64_t *b_shape, const int64_t *out_shape,
    int64_t rank, int32_t element_bytes, int32_t kind);

/* =========================================================================
 * Reduction of an elementwise product
 * =========================================================================
 *
 * output = sum (mean == 0) or mean (mean != 0) of lhs * rhs over the
 * `num_axes` adjacent axes of their broadcast shape that start at
 * `first_axis`. The operands (ranks up to 8) broadcast under the NumPy
 * rules; along the reduced axes each has the broadcast extents or extent 1
 * throughout. `output` holds the remaining axes in order, row-major. `lhs`
 * and `rhs` may be one buffer.
 *
 * Supported hip_dtype: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16 (both operands
 * and the output); products are accumulated in fp32.
 * Returns: 0 on success, non-zero on failure.
 */
HIP_KERNEL_API int hip_reduce_product(
    void* stream, const void* lhs, const void* rhs, void* output,
    const int64_t* lhs_shape, int lhs_rank, const int64_t* rhs_shape,
    int rhs_rank, int first_axis, int num_axes, int mean, int hip_dtype);

/* =========================================================================
 * Repeated FP16 normalization of 4x4 matrices
 * =========================================================================
 *
 * Each matrix is laid out row-major. The kernel adds epsilon once, then
 * performs `iterations` rounds of x /= (ReduceSum(x, axis) + epsilon), with
 * the reduction axis alternating between rows (2) and columns (3).
 */
HIP_KERNEL_API int hip_sinkhorn_norm(void* stream, const void* input,
                                     void* output, int64_t matrix_count,
                                     int64_t iterations, uint16_t epsilon_bits);

/* =========================================================================
 * Quantized elementwise (Q(DQ(A) [OP] DQ(B))), OP belongs to {+,-,*,/}
 * =========================================================================
 *
 * lhs/rhs/output are integer quantized buffers of the same hip_dtype.
 * Operand shapes are left-padded with 1s to out_rank (NumPy broadcast).
 * Rank must be <= HIP_QELEMENTWISE_MAX_RANK (8).
 *
 * kind: 0 = add (HIPDNN_EP_QELEMENTWISE_ADD),
 *       1 = mul (HIPDNN_EP_QELEMENTWISE_MUL).
 *
 * Scales are folded by lowering, and how they collapse depends on kind
 * because multiplying the dequantized operands also multiplies their scales:
 *
 *   add: M_a = s_a / s_out, M_b = s_b / s_out
 *        OUT = saturate(round(M_a * (A - z_a) + M_b * (B - z_b)) + z_out)
 *   mul: M_a = s_a * s_b / s_out, M_b unused
 *        OUT = saturate(round(M_a * (A - z_a) * (B - z_b)) + z_out)
 *
 * Supported hip_dtype: HIP_DTYPE_INT8, HIP_DTYPE_UINT8, HIP_DTYPE_INT16,
 * HIP_DTYPE_UINT16, HIP_DTYPE_INT32.
 */
HIP_KERNEL_API int hip_qelementwise(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    int64_t kind,
    const int64_t* lhs_shape, int64_t lhs_rank,
    const int64_t* rhs_shape, int64_t rhs_rank,
    const int64_t* out_shape, int64_t out_rank,
    int hip_dtype,
    float M_a, int64_t lhs_zp,
    float M_b, int64_t rhs_zp,
    int64_t output_zp);

/* =========================================================================
 * Quantized batched matmul (Q(DQ(A) @ DQ(B)))
 * =========================================================================
 *
 * A: [batch x M x K], B: [K x N] (or batched when b_batch_stride == K*N),
 * Y: [batch x M x N]. trans_a / trans_b swap the trailing two extents in
 * memory; M, N, K stay logical. Y is never transposed.
 *
 * A/Y: 8- or 16-bit. B: INT8/UINT8 storage. b_bits is 8, or 4 when two values
 * share a byte (low nibble first over flattened row-major).
 *
 * B_scales NULL: per tensor; M_scale = s_a*s_b/s_y and scalar b_zp.
 * B_scales set: per column, f32[N] + B_zero_points[N]; use
 * AY_ratio * B_scales[n] with AY_ratio = s_a/s_y.
 *
 * workspace: optional split-K scratch. NULL or undersized stays single-pass;
 * query size with hip_qmatmul_workspace_bytes. Results match either way.
 */
HIP_KERNEL_API int hip_qmatmul(
    void* stream,
    const void* A,
    const void* B,
    void* Y,
    const void* B_scales,
    const void* B_zero_points,
    int64_t M, int64_t N, int64_t K,
    int64_t batch_count,
    int64_t b_batch_stride,
    int trans_a, int trans_b,
    int a_dtype, int b_dtype, int y_dtype,
    int b_bits,
    float M_scale, float AY_ratio,
    int64_t a_zp, int64_t b_zp, int64_t y_zp,
    void* workspace,
    size_t workspace_bytes);

/* Scratch hip_qmatmul wants for this shape, or 0 when the shape does not call
 * for split-K. Depends on the device's compute-unit count, so query it rather
 * than deriving it from the extents. */
HIP_KERNEL_API size_t hip_qmatmul_workspace_bytes(
    int64_t M, int64_t N, int64_t K, int64_t batch_count);

/* =========================================================================
 * Quantized Gemm (Q(alpha * DQ(A)' @ DQ(B)' + beta * DQ(C)))
 * =========================================================================
 *
 * op(A): [M, K], op(B): [K, N], Y: [M, N], all row-major and contiguous.
 * trans_a / trans_b swap the stored extents of the corresponding operand --
 * A stored as [K, M], B as [N, K] -- while M, N and K stay the logical ones.
 * Only the load stride changes; Y is never transposed.
 *
 *   acc[m, n] = sum over k of (A[m, k] - a_zp) * (B[k, n] - b_zp[n])
 *   Y[m, n]   = saturate(round(M_ab * b_scale[n] * acc[m, n]
 *                              + M_c * (C[m, n] - c_zp))
 *                        + y_zp)
 *
 * M_ab and M_c are folded by the caller, so the kernel never divides. A
 * per-output-channel B is the one factor that cannot fold: B_scales and
 * B_zero_points are then device arrays of one value per N, supplied together.
 * When both are NULL, b_zp applies to every column and b_scale is already
 * inside M_ab.
 *
 * `B` and `B_zero_points` keep an 8-bit element type and their LOGICAL element
 * counts, but at b_bits == 4 each byte holds TWO values, low nibble first over
 * the flattened row-major sequence -- the ONNX INT4/UINT4 convention shared
 * with hip_qconv. b_dtype decides how a nibble widens.
 *
 * `C` is nullable and, when present, is unidirectionally broadcast to [M, N]
 * from [c_dim0, c_dim1]: an extent of 1 repeats along that axis.
 *
 * Supported hip_dtype, independently per edge:
 *   a: HIP_DTYPE_INT8, HIP_DTYPE_UINT8, HIP_DTYPE_INT16, HIP_DTYPE_UINT16
 *   b: HIP_DTYPE_INT8, HIP_DTYPE_UINT8 (storage, b_bits 4 or 8)
 *   c: the `a` set plus HIP_DTYPE_INT32
 *   y: HIP_DTYPE_INT8, HIP_DTYPE_UINT8, HIP_DTYPE_INT16, HIP_DTYPE_UINT16
 */
HIP_KERNEL_API int hip_qgemm(
    void* stream,
    const void* A,
    const void* B,
    const void* C,
    const void* B_scales,
    const void* B_zero_points,
    void* Y,
    int64_t M, int64_t N, int64_t K,
    int trans_a, int trans_b,
    int a_dtype, int b_dtype, int c_dtype, int y_dtype,
    int b_bits,
    int64_t c_dim0, int64_t c_dim1,
    float M_ab, float M_c,
    int64_t a_zp, int64_t b_zp, int64_t c_zp, int64_t y_zp,
    void* workspace,
    size_t workspace_bytes);

/* Scratch hip_qgemm wants for this shape, or 0 when the shape does not call
 * for a grid-level k split. */
HIP_KERNEL_API size_t hip_qgemm_workspace_bytes(
    int64_t M, int64_t N, int64_t K);

/* =========================================================================
 * Quantized 1x1 convolution, W4A16 (Q(Conv(DQ(x), DQ(w))))
 * =========================================================================
 *
 * A 1x1 kernel with unit stride, unit dilation and no padding is one dot
 * product per output position down the channel axis, so this is a GEMM:
 *
 *   out[n, co, p] = sum over ci of  x[n, ci, p] * w[co, ci]
 *
 * with M = out_channels, K = in_channels, N = spatial_size (output positions).
 * There is no im2col gather and no per-axis geometry: the caller has already
 * established the degenerate form.
 *
 * Both scales come out of the sum because neither depends on ci:
 *
 *   acc[co, p] = sum over ci of (x - z_x) * (w[co, ci] - z_w[co])
 *   out        = saturate(round(M[co] * acc + bias[co] / s_out) + z_out)
 *   M[co]      = act_out_scale_ratio * weight_scales[co]
 *
 * act_out_scale_ratio (= s_x / s_out) and inv_output_scale (= 1 / s_out) are
 * folded by the caller so the kernel never divides. The per-channel factor
 * cannot be folded: weight_scales is a device array of one f32 per output
 * channel, indexed by co.
 *
 * `weights` and `weight_zero_points` keep an 8-bit element type and their
 * LOGICAL element counts (out_channels * in_channels and out_channels), but
 * when weight_bits == 4 each byte holds TWO values, low nibble first over the
 * flattened row-major sequence, so only ceil(numel/2) bytes back them.
 * weight_dtype decides how a nibble widens: HIP_DTYPE_INT8 sign-extends from
 * 4 bits, HIP_DTYPE_UINT8 zero-extends. Getting that wrong is silent.
 *
 * Supported act_dtype: HIP_DTYPE_UINT16.
 * Supported weight_dtype: HIP_DTYPE_INT8, HIP_DTYPE_UINT8 (storage), with
 * weight_bits 4 (packed) or 8 (full width).
 * `bias` is nullable and, when present, float32 with one value per output
 * channel.
 * Returns: 0 on success, non-zero on unsupported combination / launch failure.
 */
HIP_KERNEL_API int hip_qconv(
    void* stream,
    const void* input,
    const void* weights,
    const void* weight_scales,
    const void* weight_zero_points,
    const void* bias,
    void* output,
    int64_t batch,
    int64_t in_channels,
    int64_t out_channels,
    int64_t spatial_size,
    int act_dtype,
    int weight_dtype,
    int weight_bits,
    float act_out_scale_ratio, int64_t input_zp,
    float inv_output_scale, int64_t output_zp);

/* =========================================================================
 * QLinearConv (native ONNX, 8-bit grouped NCHW)
 * =========================================================================
 *
 * y = saturate(round((conv(x - x_zp, w - w_zp) + B) * x_scale * w_scale
 *                    / y_scale) + y_zp)
 *
 * Distinct from hip_qconv, which is the W4A16 1x1 fusion. Dtypes are
 * HIP_DTYPE_INT8 or HIP_DTYPE_UINT8. weight_scale_count / weight_zp_count are
 * 1 (per-tensor) or out_channels (per output channel). bias is nullable int32.
 * Returns 0 on success.
 */
HIP_KERNEL_API int hip_qlinear_conv(
    void* stream,
    const void* input,
    const void* input_scale,
    const void* input_zero_point,
    const void* weights,
    const void* weight_scale,
    const void* weight_zero_point,
    const void* output_scale,
    const void* output_zero_point,
    const void* bias,
    void* output,
    int64_t batch,
    int64_t in_channels,
    int64_t out_channels,
    int64_t height_in,
    int64_t width_in,
    int64_t height_out,
    int64_t width_out,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t dilation_h,
    int64_t dilation_w,
    int64_t group,
    int input_dtype,
    int weight_dtype,
    int output_dtype,
    int64_t weight_scale_count,
    int64_t weight_zp_count);

/* =========================================================================
 * QLinearMatMul (native ONNX, rank-2 8-bit)
 * =========================================================================
 *
 * y = saturate(round(matmul(a - a_zp, b - b_zp) * a_scale * b_scale
 *                    / y_scale) + y_zp)
 *
 * a is [M, K], b is [K, N], y is [M, N]. Distinct from hip_qmatmul, which is
 * the QDQ fusion. Dtypes are HIP_DTYPE_INT8 or HIP_DTYPE_UINT8. A's and Y's
 * scales and zero points are per-tensor. b_scale_count and b_zp_count are 1,
 * or N for one value per output column. Returns 0 on success.
 */
HIP_KERNEL_API int hip_qlinear_matmul(
    void* stream,
    const void* a,
    const void* a_scale,
    const void* a_zero_point,
    const void* b,
    const void* b_scale,
    const void* b_zero_point,
    const void* y_scale,
    const void* y_zero_point,
    void* y,
    int64_t m,
    int64_t k,
    int64_t n,
    int a_dtype,
    int b_dtype,
    int y_dtype,
    int64_t b_scale_count,
    int64_t b_zp_count);

/* =========================================================================
 * Elementwise Unary (Neg / Sign / Cos / Sin / Not)
 * =========================================================================
 *
 * Per-op launchers for the 5 ONNX unary ops added for the Qwen3.5 vision
 * model. All five share a single .hip translation unit
 * (lib/Runtime/Kernels/hip/elementwise_unary_kernel.hip).
 *
 * Supported hip_dtype (per op, may differ):
 *   Neg       : FLOAT16, BFLOAT16, INT32, INT64 (+ FLOAT32 for free);
 *               bf16 flips the sign bit (exact, NaN payload kept)
 *   Sign      : FLOAT16, INT32, INT64 (+ FLOAT32 for free)
 *   Not       : bool (i.e. 1-byte; pass element_size_bytes is unused -- the
 *               kernel reads/writes 1 byte unconditionally and ignores
 *               hip_dtype)
 * Returns: 0 on success (hipSuccess), non-zero hipError_t on failure.
 */
HIP_KERNEL_API int hip_elementwise_abs(
    void *stream, const void *input, void *output, int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_neg(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_sign(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_cos(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_erf(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_sin(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_ceil(
    void *stream, const void *input, void *output, int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_round(
    void *stream, const void *input, void *output, int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_atan(
    void *stream, const void *input, void *output, int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_floor(
    void *stream, const void *input, void *output, int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_exp(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_sigmoid(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_tanh(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_log(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_not(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements);

// Element-wise IsNaN. input is the floating-point buffer selected by
// hip_dtype (f16/bf16/f32/f64). output is one byte per element, 1 where
// the input is NaN and 0 otherwise.
HIP_KERNEL_API int hip_isnan(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

/* =========================================================================
 * Elementwise Binary (Mul / Add / Min / Max / Div / Mod / Equal / Less)
 * =========================================================================
 *
 * Same-shape binary elementwise ops. All eight share one translation unit:
 * lib/Runtime/Kernels/hip/elementwise_binary_kernel.hip.
 *
 * Mul / Add / Min / Max are reached from wrap_elementwise: the
 * int16/int32/int64 path lands in this file's flat kernels (after
 * hip_expand materialises any broadcast), while the floating-point path uses
 * the native broadcasting kernel below instead.
 *
 * Div / Mod / Equal / Less were added for the Qwen3.5 vision path. Equal and
 * Less write bool (1 byte); their hip_dtype refers to the input element type.
 * Div and Mod preserve the input dtype.
 *
 * Broadcasting is not performed in these kernels. lhs and rhs must already
 * match in shape; upstream Expand / broadcast materialization is required.
 * For Div, wrap_div (lib/Runtime/real/div.cpp) materialises broadcasts with
 * hip_expand before calling hip_elementwise_div.
 *
 * Returns: 0 on success (hipSuccess), non-zero hipError_t on failure.
 */
HIP_KERNEL_API int hip_elementwise_div(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_mul(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_add(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_min(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_max(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    int64_t num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_mod(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    int64_t num_elements,
    int hip_dtype,
    int fmod_flag);

/* Broadcasting binary elementwise (Add / Mul / Min / Max / Div), 4-D operands.
 *
 * Each operand is described by a 4-element int64 shape array (the lowering
 * left-pads ranks < 4 with leading 1s). NumPy/ONNX broadcasting is applied
 * per axis: any axis whose operand extent is 1 is broadcast against the
 * (larger) output extent. `out_shape4` is the broadcast result shape.
 *
 * Replaces MIOpen's miopenOpTensor for the float/half path, which is
 * pathologically slow on gfx1151 for vision-encoder elementwise shapes.
 *
 *   op: 0 = add, 1 = mul, 2 = min, 3 = max, 4 = div
 *
 * Supported hip_dtype: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16,
 * HIP_DTYPE_BFLOAT16, HIP_DTYPE_FLOAT64. f16/bf16 are computed in float and
 * rounded to nearest even on store; f64 is computed in double. f64 Min/Max
 * return a NaN from either operand and rhs on a tie (Min(+0, -0) = -0), as
 * the ORT CPU EP does.
 * Returns: 0 on success, -1 on unsupported dtype / launch error, -2 when the
 * output volume exceeds the 32-bit index range (caller should fall back).
 */
HIP_KERNEL_API int hip_elementwise_binary_bcast(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    const int64_t* lhs_shape4,
    const int64_t* rhs_shape4,
    const int64_t* out_shape4,
    int op,
    int hip_dtype);

/* N-D broadcast Add/Mul/Sub/Div. Shape arrays contain `rank` row-major
 * dimensions; supported rank is bounded by
 * HIP_ELEMENTWISE_MAX_BROADCAST_RANK. Op values come from
 * hip/elementwise_abi.h. */
HIP_KERNEL_API int hip_elementwise_binary_bcast_nd(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    const int64_t* lhs_shape,
    const int64_t* rhs_shape,
    const int64_t* out_shape,
    int64_t rank,
    int64_t out_num_elements,
    int op,
    int hip_dtype);

/*
 * Element-wise Equal with optional scalar broadcast.
 *
 * `lhs_num_elements` / `rhs_num_elements` may each be 1 (scalar broadcast)
 * or equal to `out_num_elements` (no broadcast). Other mismatches are
 * rejected by the host wrapper.
 *
 * Output type is always uint8 (1-byte bool).
 *
 * Supported hip_dtype: HIP_DTYPE_FLOAT16, HIP_DTYPE_FLOAT32, HIP_DTYPE_INT8,
 * HIP_DTYPE_UINT8, HIP_DTYPE_INT16, HIP_DTYPE_UINT16, HIP_DTYPE_INT32,
 * HIP_DTYPE_INT64.
 */
HIP_KERNEL_API int hip_elementwise_equal(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    int64_t lhs_num_elements,
    int64_t rhs_num_elements,
    int64_t out_num_elements,
    int hip_dtype);

HIP_KERNEL_API int hip_elementwise_less(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    int64_t num_elements,
    int hip_dtype);

/* And over bool (1-byte) tensors. No hip_dtype: bool is the only supported
 * input/output type (mirrors ORT v1.22.2 SPECIALIZED_BINARY_ELEMENTWISE_IMPL(And, bool)).
 */
HIP_KERNEL_API int hip_elementwise_or(
    void *stream, const void *lhs, const void *rhs, void *output,
    int64_t num_elements);

HIP_KERNEL_API int hip_elementwise_and(
    void* stream,
    const void* lhs,
    const void* rhs,
    void* output,
    int64_t num_elements);

/* =========================================================================
 * Elementwise reciprocal (1 / x)
 * =========================================================================
 *
 * ONNX Reciprocal over the full IEEE domain (including negative x and x=0
 * per IEEE rules). Implemented as a plain HIP kernel. MIOpen
 * miopenActivationPOWER (used for other wrap_power cases) does not match
 * ONNX 1/x for negative inputs; see lib/Runtime/real/power.cpp.
 *
 * Returns: 0 on success (hipSuccess), non-zero hipError_t on failure
 */
HIP_KERNEL_API int hip_elementwise_reciprocal(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

/* =========================================================================
 * Elementwise sqrt (ONNX Sqrt / IEEE)
 * =========================================================================
 *
 * Element-wise square root via HIP (sqrtf / promote half and bf16 to float).
 * Matches ONNX: negative inputs yield NaN; positive domain follows IEEE.
 * hip.sqrt lowers to wrap_power(0, 1, 0.5) which dispatches here instead of
 * MIOpen miopenActivationPOWER (see lib/Runtime/real/power.cpp).
 *
 * Supported hip_dtype: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16, HIP_DTYPE_BFLOAT16
 * Returns: 0 on success (hipSuccess), non-zero hipError_t on failure
 */
HIP_KERNEL_API int hip_elementwise_sqrt(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

/* =========================================================================
 * Elementwise GELU (Gaussian Error Linear Unit)
 * =========================================================================
 *
 * Element-wise GELU activation via HIP with support for exact and approximate modes.
 *
 * Approximate mode (approximate=1, tanh):
 *   Formula: GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
 *   Standard approximation used in PyTorch, TensorFlow, and ONNX.
 *
 * Exact mode (approximate=0, erf, default):
 *   Formula: GELU(x) = x * 0.5 * (1.0 + erf(x / sqrt(2.0)))
 *   Matches ONNX Gelu operator spec exactly.
 *
 * Parameters:
 *   stream       - hipStream_t cast to void*
 *   input        - GPU pointer to input
 *   output       - GPU pointer to output
 *   num_elements - number of elements
 *   hip_dtype    - data type (HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16,
 *                  HIP_DTYPE_BFLOAT16, HIP_DTYPE_FLOAT64)
 *   approximate  - 0 for exact (erf), 1 for tanh approximation
 *
 * Supported data types (per ONNX spec):
 *   - HIP_DTYPE_FLOAT32 (float32)
 *   - HIP_DTYPE_FLOAT16 (float16)
 *   - HIP_DTYPE_BFLOAT16 (bfloat16)
 *   - HIP_DTYPE_FLOAT64 (double/float64)
 *
 * Returns: 0 on success (hipSuccess), non-zero hipError_t on failure
 */
HIP_KERNEL_API int hip_elementwise_gelu(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype,
    int64_t approximate);

/* =========================================================================
 * BiasGelu (fused bias-add + erf GELU)
 * =========================================================================
 *
 * output[i] = Gelu_erf(data[i] + bias[i % bias_len])
 */
HIP_KERNEL_API int hip_bias_gelu(void *stream, const void *data, const void *bias,
                                 void *output, int64_t num_elements,
                                 int64_t bias_len, int hip_dtype);

HIP_KERNEL_API int hip_fast_gelu(void *stream, const void *data, const void *bias,
                                 void *output, int64_t num_elements,
                                 int64_t bias_len, int hip_dtype);

/* =========================================================================
 * LeakyRelu Activation
 * =========================================================================
 *
 * Applies LeakyRelu element-wise: y = x >= 0 ? x : alpha * x
 *
 * Parameters:
 *   stream       - HIP stream (cast to hipStream_t internally)
 *   input        - Device pointer to input tensor
 *   output       - Device pointer to output tensor
 *   num_elements - Total number of elements
 *   hip_dtype    - Data type enum (HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16,
 *                  HIP_DTYPE_FLOAT64)
 *   alpha        - Slope for negative values (default 0.01 per ONNX spec)
 *
 * Returns: 0 on success (hipSuccess), non-zero hipError_t on failure
 */
HIP_KERNEL_API int hip_leaky_relu(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype,
    double alpha);

/* PRelu: y = x >= 0 ? x : slope * x. slope broadcasts onto x. */
HIP_KERNEL_API int hip_prelu(void *stream, const void *x, const void *slope,
                             void *output, const int64_t *x_shape,
                             int64_t x_rank, const int64_t *slope_shape,
                             int64_t slope_rank, const int64_t *out_shape,
                             int64_t out_rank, int hip_dtype);

/* Keep the upper or lower triangle of each rows x cols matrix packed in a
 * contiguous row-major buffer. upper != 0 keeps col - row >= diagonal.
 * input_elements is num_elements, or 1 to broadcast input[0]. */
HIP_KERNEL_API int hip_trilu(
    void* stream,
    const void* input,
    void* output,
    int64_t input_elements,
    int64_t num_elements,
    int64_t rows,
    int64_t cols,
    int64_t diagonal,
    int64_t upper,
    int hip_dtype);

/* =========================================================================
 * Local Response Normalization
 * =========================================================================
 *
 * ONNX LRN across channels. n is the batch, channels is axis 1, and spatial
 * is the product of the remaining dimensions. size is the channel window.
 * Supports HIP_DTYPE_FLOAT16, HIP_DTYPE_FLOAT32, HIP_DTYPE_BFLOAT16, and
 * HIP_DTYPE_FLOAT64.
 *
 * Returns: 0 on success, non-zero hipError_t on failure.
 */
HIP_KERNEL_API int hip_lrn(void *stream, const void *input, void *output,
                           int64_t n, int64_t channels, int64_t spatial,
                           int64_t size, double alpha, double beta, double bias,
                           int hip_dtype);

/* =========================================================================
 * Swish Activation
 * =========================================================================
 *
 * Applies Swish element-wise: y = z * sigmoid(alpha * z), z = input_scale * x
 * rounded to the element type (z = x when input_scale is 1).
 * Supports HIP_DTYPE_FLOAT16, HIP_DTYPE_FLOAT32, HIP_DTYPE_BFLOAT16, and
 * HIP_DTYPE_FLOAT64.
 *
 * Returns: 0 on success (hipSuccess), non-zero hipError_t on failure.
 */
HIP_KERNEL_API int hip_swish(void *stream, const void *input, void *output,
                             int64_t num_elements, int hip_dtype, double alpha,
                             double input_scale);

/* =========================================================================
 * Element-wise power
 * =========================================================================
 *
 * y = pow(x, exponent), with exponent a host scalar. Supports
 * HIP_DTYPE_FLOAT16, HIP_DTYPE_FLOAT32, HIP_DTYPE_BFLOAT16, and
 * HIP_DTYPE_FLOAT64. A negative base with a non-integer exponent yields NaN.
 *
 * Returns: 0 on success (hipSuccess), non-zero hipError_t on failure.
 */
HIP_KERNEL_API int hip_pow(void *stream, const void *input, void *output,
                           int64_t num_elements, int hip_dtype,
                           double exponent);

/* =========================================================================
 * Fused SwiGLU Activation
 * =========================================================================
 *
 * Applies output = (gate * sigmoid(gate)) * up element-wise.
 * Supports HIP_DTYPE_FLOAT16, HIP_DTYPE_FLOAT32, HIP_DTYPE_BFLOAT16, and
 * HIP_DTYPE_FLOAT64.
 *
 * Returns: 0 on success (hipSuccess), non-zero hipError_t on failure.
 */
HIP_KERNEL_API int hip_swiglu(void *stream, const void *gate, const void *up,
                              void *output, int64_t num_elements,
                              int hip_dtype);

// Half input/output, with FP32 activation intermediates. A nonzero
// round_before_cast rounds the last product to FP32 before it converts to half,
// as an FP32 multiply followed by hip_cast does; otherwise the compiler may
// round once.
HIP_KERNEL_API int hip_swiglu_promoted(void *stream, const void *gate,
                                      const void *up, void *output,
                                      int64_t num_elements, int hip_dtype,
                                      int round_before_cast);

// Clamped SwiGLU, computed in FP32 and rounded once:
//   g = min(gate, limit), u = clamp(up, -limit, limit),
//   output = g / (1 + exp(-alpha * g)) * (u + beta).
// limit may be +inf. HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16, HIP_DTYPE_BFLOAT16.
HIP_KERNEL_API int hip_swiglu_clamped(void *stream, const void *gate,
                                      const void *up, void *output,
                                      int64_t num_elements, int hip_dtype,
                                      float alpha, float beta, float limit);

/* hip_geglu: output[r, j] = input[r, j] * gelu(input[r, half_cols + j]) with
 * the exact (erf) GELU, over a contiguous [rows, 2 * half_cols] input and a
 * [rows, half_cols] output. f16 / f32 storage, f32 math. Returns 0 on
 * success, non-zero hipError_t (or -1 for an unsupported dtype) on failure. */
HIP_KERNEL_API int hip_geglu(void *stream, const void *input, void *output,
                             int64_t rows, int64_t half_cols, int hip_dtype);

/* =========================================================================
 * Softplus activation
 * =========================================================================
 *
 * Element-wise softplus: y = log(1 + exp(x)).
 *
 * Matches MIOpen miopenActivationSOFTRELU on packed 1D tensors
 * (ActivationFunction_BNLL in MIOpenNeuron.cl / activation_functions.h).
 *
 * Supported hip_dtype: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16.
 * Returns: 0 on success, non-zero on launch/validation error.
 */
HIP_KERNEL_API int hip_softplus(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int hip_dtype);

/* =========================================================================
 * Rotary Position Embedding (RoPE)
 * =========================================================================
 *
 * Applies rotary position embeddings to the input tensor.
 *
 * For each (batch, seq_pos, head, dim_pair d):
 *   cos_val = cos_cache[pos, d]
 *   sin_val = sin_cache[pos, d]
 *
 *   Non-interleaved (half-rotated):
 *     x0 = input[..., d],  x1 = input[..., d + rotary_dim/2]
 *     output[..., d]                 = x0 * cos_val - x1 * sin_val
 *     output[..., d + rotary_dim/2]  = x0 * sin_val + x1 * cos_val
 *
 *   Interleaved:
 *     x0 = input[..., 2*d],  x1 = input[..., 2*d+1]
 *     output[..., 2*d]   = x0 * cos_val - x1 * sin_val
 *     output[..., 2*d+1] = x0 * sin_val + x1 * cos_val
 *
 * When rotary_dim < head_dim, dimensions [rotary_dim, head_dim) are passed
 * through unchanged (the half-rotated kernel writes them in the d>=rotary_dim
 * branch; the interleaved path uses a separate copy kernel).
 *
 * Parameters:
 *   stream             - hipStream_t cast to void*
 *   input              - GPU pointer; layout depends on is_bnsh:
 *                          is_bnsh=0 -> BSNH [batch, seq_len, num_heads, head_dim]
 *                                       (also the 3D [B, S, num_heads*head_dim])
 *                          is_bnsh=1 -> BNSH [batch, num_heads, seq_len, head_dim]
 *   position_ids       - GPU pointer [batch, seq_len] (int64), or NULL when
 *                        cos/sin are already position-expanded (see cos_cache)
 *   cos_cache          - GPU pointer. position_ids != NULL: 2D lookup table
 *                        [max_seq, rotary_dim/2] indexed by position_ids[b,s].
 *                        position_ids == NULL: precomputed
 *                        [batch, seq_len, rotary_dim/2] indexed by the flat
 *                        token position b*seq+s, or broadcast from
 *                        [1, seq_len, rotary_dim/2] (max_seq_len == seq_len)
 *                        or [1, 1, rotary_dim/2] (max_seq_len == 1). Any
 *                        other max_seq_len returns -1 without launching.
 *   sin_cache          - GPU pointer, same shape convention as cos_cache
 *   output             - GPU pointer (same shape/layout as input)
 *   batch_size         - batch dimension
 *   seq_len            - sequence length
 *   num_heads          - number of attention heads
 *   head_dim           - dimension per head (>= rotary_dim)
 *   rotary_dim         - number of dimensions to rotate (<= head_dim)
 *   max_seq_len        - rows in the cos/sin cache: the clamp bound with
 *                        position_ids, the broadcast form without
 *   interleaved        - 0 = half-rotated, 1 = interleaved
 *   element_size_bytes - 2 for fp16, 4 for fp32
 *   is_bnsh            - layout flag, see input above (0 = BSNH/3D, 1 = BNSH)
 *
 * Returns: 0 on success, non-zero on error
 */
HIP_KERNEL_API int hip_rope_forward(
    void* stream,
    const void* input,
    const void* position_ids,
    const void* cos_cache,
    const void* sin_cache,
    void* output,
    int64_t batch_size,
    int64_t seq_len,
    int64_t num_heads,
    int64_t head_dim,
    int64_t rotary_dim,
    int64_t max_seq_len,
    int64_t interleaved,
    int64_t element_size_bytes,
    int64_t is_bnsh);

// com.microsoft MRotaryEmbedding (hip.mrotary_embedding). A column whose
// position is outside [0, max_position) is copied unrotated.
HIP_KERNEL_API int hip_mrope_forward(
    void* stream,
    const void* input,
    const void* position_ids,
    const void* cos_cache,
    const void* sin_cache,
    void* output,
    int64_t batch_size,
    int64_t seq_len,
    int64_t num_heads,
    int64_t head_dim,
    int64_t rotary_dim,
    int64_t max_position,
    int64_t section_t,
    int64_t section_h,
    int64_t section_w,
    int64_t mrope_layout,
    float scale,
    int64_t element_size_bytes);

/* =========================================================================
 * GQA Device Kernel Launchers
 * =========================================================================
 *
 * Individual kernel launchers for the 12-step GQA pipeline (Step 0 + Steps 1-11).
 * The pure data-movement kernels (append / concat / rope / transpose / expand /
 * split) take element_size_bytes (2 = fp16, 4 = fp32) and dispatch to the
 * matching typed kernel -- this fp32-enables the decomposed GQA pipeline used
 * by the Whisper no_causal path. The fused / flash decode kernels remain FP16
 * only (Llama / gpt-oss). The orchestration (hipBLASLt GEMMs, workspace, temp
 * buffers) lives in the runtime wrapper (real/gqa.cpp).
 */

/* KV-cache element format for the fused/append/concat/decode GQA kernels. This
 * is the single ABI selector the kernels dispatch on -- callers pass ONE enum
 * instead of a per-type boolean or inferring the type from which pointers are
 * non-null. Adding a new quantized cache (INT4, FP8, ...) means: add an
 * enumerator here, add the matching kernel specialization, and add one switch
 * case in the entry -- no new parameter and no change to existing call sites'
 * shapes. Keep in sync with real/gqa.cpp::KvCacheFormat (via kv_dtype_abi). */
typedef enum {
  HIP_KV_DTYPE_FP16 = 0, /* unquantized __half cache */
  HIP_KV_DTYPE_INT8 = 1, /* symmetric per-channel int8, fp32 scale [G,d] */
} hip_kv_dtype_t;

/* KV cache append: scatter new K/V from BSHD [B,sq,G,d] into an existing
 * BNSD cache [B,G,present_seq,d] at positions [past_len .. past_len+sq).
 * present_seq is the actual sequence dimension (stride) of the present buffer,
 * which may be larger than past_len+sq if the buffer is pre-allocated.
 * Use when past and present share the same buffer (aliased / in-place).
 * seqlens_k: optional device pointer [B] int32. When non-null, past_len is
 * derived from seqlens_k[b]+1-sq (per-batch) and the host past_len is ignored.
 * Pass NULL for host-side past_len.
 * element_size_bytes: 2 = fp16, 4 = fp32 (used only by the FP16 copy path).
 * kv_dtype: hip_kv_dtype_t selecting the cache format:
 *   HIP_KV_DTYPE_FP16 -> plain elem-size copy/transpose (fp16 or fp32 cache);
 *                        scale is ignored (pass NULL).
 *   HIP_KV_DTYPE_INT8 -> symmetric per-channel INT8 quant (fp16 src, int8
 *                        cache); scale is the static fp32 per-channel table
 *                        [G,d] (no zero point), q = clamp(round(x/scale),-128,127). */
HIP_KERNEL_API int hip_gqa_kv_cache_append(
    void* stream, const void* src, void* cache,
    int batch_size, int sq, int G, int d, int present_seq, int past_len,
    const void* seqlens_k, int element_size_bytes,
    int kv_dtype, const void* scale);

/* KV cache concat: concatenate past data and new tokens into a fresh present
 * buffer.  Fills present [B,G,present_seq,d] by copying past data from
 * past [B,G,past_seq,d] at positions [0,past_len) AND transposing new tokens
 * from current BSHD [B,sq,G,d] at [past_len,past_len+sq).
 * past_seq and present_seq are the actual sequence dimensions (strides) of the
 * respective buffers.  Handles the stride mismatch (past_seq != present_seq)
 * in a single kernel launch.
 * element_size_bytes: 2 = fp16, 4 = fp32 (used only by the FP16 copy path).
 * kv_dtype / scale select the storage format exactly as in
 * hip_gqa_kv_cache_append (HIP_KV_DTYPE_FP16 -> plain copy; HIP_KV_DTYPE_INT8 ->
 * INT8 quant of the new fp16 tokens, past then read as INT8, scale = [G,d]).
 * s_lo: first present position to write. Positions [0, s_lo) are LEFT UNWRITTEN
 * -- not zeroed, not copied -- so present is only valid from s_lo onwards, and
 * the caller must not read below it. Pass 0 for a full concat. The grid shrinks
 * with s_lo, which is the point: a sliding-window layer at decode passes the
 * same lower bound it reads from, so the bytes it skips writing are exactly the
 * bytes it will not read. Clamped internally to [0, past_len] so the new tokens
 * at [past_len, past_len+sq) are always written. */
HIP_KERNEL_API int hip_gqa_kv_cache_concat(
    void* stream, const void* past, const void* current, void* present,
    int batch_size, int past_len, int sq, int G, int d,
    int past_seq, int present_seq, int element_size_bytes,
    int kv_dtype, const void* scale, int s_lo);

/* INT8 KV cache (symmetric per-channel, kv_cache_bit_width=8) dequant.
 * dequant_kv_i8_to_fp16: rebuilds an fp16 BNSD view [B,G,dst_seq,d] of the first
 * `total_seq` cache positions (x = q * scale) so the compute-bound prefill can
 * reuse the tuned fp16 kernel. `scale` is the static fp32 per-channel table
 * [G,d] (no zero point). Q stays fp16 throughout. (Append/concat quantization
 * is folded into hip_gqa_kv_cache_append/concat via their kv_dtype argument.) */
HIP_KERNEL_API int hip_gqa_dequant_kv_i8_to_fp16(
    void* stream, const void* src, void* dst, const void* scale,
    int batch_size, int total_seq, int G, int d, int src_seq, int dst_seq);

/* Internal GQA RoPE (half-rotated):
 * out[d] = in[d]*cos - in[d+half]*sin
 * out[d+half] = in[d+half]*cos + in[d]*sin
 * for d < half_rot, with cos/sin rows of width half_rot. When
 * 2*half_rot < head_dim the remaining dims are copied unrotated.
 * seqlens_k: optional device pointer [B] int32. When non-null, past_len is
 * derived from seqlens_k[b]+1-seq_len and the host past_len is ignored.
 * element_size_bytes: 2 = fp16, 4 = fp32. */
HIP_KERNEL_API int hip_gqa_rope(
    void* stream, const void* input, void* output,
    const void* cos_cache, const void* sin_cache,
    int batch_size, int seq_len, int num_heads,
    int head_dim, int half_rot, int past_len,
    const void* seqlens_k, int element_size_bytes);

/* Transpose middle two dims of 4D tensor:
 * [B, dim1, dim2, D] -> [B, dim2, dim1, D]
 * element_size_bytes: 2 = fp16, 4 = fp32. */
HIP_KERNEL_API int hip_gqa_transpose_mid_dims(
    void* stream, const void* src, void* dst,
    int batch_size, int dim1, int dim2, int D, int element_size_bytes);

/* KV group expansion: replicate G groups -> H heads.
 * For head h, copies from group g = h / heads_per_group.
 * element_size_bytes: 2 = fp16, 4 = fp32. */
HIP_KERNEL_API int hip_gqa_expand_kv(
    void* stream, const void* src, void* dst,
    int total_heads, int heads_per_group,
    int src_stride, int dst_stride, int copy_elems, int element_size_bytes);

/* Split packed QKV [B*S, (H+2*G)*d] into separate Q, K, V buffers.
 * Q: [B*S, H*d], K: [B*S, G*d], V: [B*S, G*d]
 * element_size_bytes: 2 = fp16, 4 = fp32. */
HIP_KERNEL_API int hip_gqa_split_qkv(
    void* stream, const void* packed, void* Q, void* K, void* V,
    int batch_size, int seq_len, int num_heads, int kv_num_heads, int head_dim,
    int element_size_bytes);

/* Causal mask (prefill only): S[k,q] = -inf where k > past_len + q.
 * When local_window_size > 0, also masks k < past_len + q - local_window_size + 1. */
HIP_KERNEL_API int hip_gqa_causal_mask(
    void* stream, void* S,
    int total_heads, int skv, int sq,
    int batch_stride, int past_len, int local_window_size);

/* Causal mask on fp32 Score matrix.  Same semantics as hip_gqa_causal_mask
 * but operates on float* and writes -INFINITY instead of -65504. */
HIP_KERNEL_API int hip_gqa_causal_mask_f32(
    void* stream, void* S,
    int total_heads, int skv, int sq,
    int batch_stride, int past_len, int local_window_size);

/* Add an attention bias onto the fp32 score matrix before softmax.
 * scores layout: [total_heads, sq, score_cols] row-major with batch_stride
 * = sq * score_cols per head.
 * bias layout: [bias_batch, bias_heads, bias_sq, bias_total_seq], row-major.
 * bias_batch / bias_heads may be 1 for ONNX-style broadcast.
 * `scores` may be a sub-block of the full logical score matrix on either axis,
 * so both axes carry a bias extent and an offset:
 *   sq / bias_sq / bias_row_offset -- sq is the number of query rows present,
 *     a chunk of the full range when the caller tiles the prefill.
 *   score_cols / bias_total_seq / bias_col_offset -- score_cols is the number
 *     of key columns present, just the sliding window when the caller narrowed
 *     the decode key range.
 * Pass bias_sq = sq (or 0) and bias_row_offset = 0, and bias_total_seq =
 * score_cols (or 0) and bias_col_offset = 0, for the untiled/unnarrowed case. */
HIP_KERNEL_API int hip_gqa_add_attention_bias_f32(
    void* stream, void* scores, const void* bias,
    int total_heads, int num_heads, int bias_batch, int bias_heads,
    int sq, int score_cols, int score_batch_stride, int bias_element_size_bytes,
    int bias_sq, int bias_row_offset, int bias_total_seq, int bias_col_offset);

/* Highest key position each query chunk can attend, recovered from the additive
 * mask. Writes one int per chunk to out_chunk_hi (device), as an ABSOLUTE key
 * position, so the caller's per-chunk key range is [lo, out_chunk_hi[j] + 1).
 *
 * For a bidirectional op (onnx.Attention is_causal=0) the attributes carry no
 * upper bound and every chunk otherwise scores every key. An entry whose bias
 * is at or below -65504 -- the fp16 lower bound, the "not attended" sentinel --
 * contributes exactly zero to the softmax, so excluding it is bit-exact.
 * Anything less negative counts as attended, which only narrows less.
 *
 * Chunks are the caller's uniform tiling: chunk j covers query rows
 * [j*sq_chunk, min((j+1)*sq_chunk, sq)). bias layout and the bias_batch /
 * bias_heads broadcast follow hip_gqa_add_attention_bias_f32 above. past_len
 * places query row 0 of the call at its absolute position. Only the region
 * above each chunk's last row is read; the rest is kept regardless. */
HIP_KERNEL_API int hip_gqa_bias_key_extent(
    void* stream, const void* bias, void* out_chunk_hi,
    int bias_batch, int bias_heads, int bias_sq, int bias_total_seq,
    int sq, int sq_chunk, int past_len, int num_chunks,
    int bias_element_size_bytes);

/* Column-wise softmax in-place. One threadblock per (head, query).
 * Smooth softmax is activated when head_sink is non-null OR use_smooth_softmax
 * is set.  When head_sink is non-null, uses per-head sink factors:
 *   softmax_i = exp(x_i) / (exp(head_sink[h]) + sum_j exp(x_j))
 * When head_sink is null but use_smooth_softmax is set, uses sink = 0:
 *   softmax_i = exp(x_i) / (exp(0) + sum_j exp(x_j)) */
HIP_KERNEL_API int hip_gqa_softmax_inplace(
    void* stream, void* data,
    int total_head_queries, int rows, int cols,
    int batch_stride, const void* head_sink, int num_heads,
    int use_smooth_softmax);

/* Rewrite a [K, C, 3, 3] fp16 conv filter into the Winograd F(2x2, 3x3) store
 * that the Winograd conv kernel reads, C innermost: T = G g as
 * [4, 3, K, C] (full_transform = 0) or the raw g as [3, 3, K, C]
 * (full_transform = 1). `store` holds (full_transform ? 9 : 12) * K * C
 * halves and HIP_WINOGRAD_FILTER_SLACK_BYTES more, which this sets to 0: the
 * conv kernel's last filter loads end up to that far past the halves when C
 * is not a multiple of 8. Returns the launch status.
 *
 * The store is scaled by HIP_WINOGRAD_FILTER_SCALE, and the T store holds its
 * middle column halved again, so that no stored value and no partial sum of
 * the kernel's column transform exceeds the largest weight: the transformed
 * filter is finite for every finite fp16 filter. The conv kernel scales its
 * fp32 accumulator back (winograd_f23_wmma.h, "Value range"). */
#define HIP_WINOGRAD_FILTER_SLACK_BYTES 16
#define HIP_WINOGRAD_FILTER_SCALE 0.25f
HIP_KERNEL_API int hip_winograd_f23_weight_transform_f16(void* stream, const void* weights, void* store,
                                                         int64_t K, int64_t C, int full_transform);

/* The bytes before and after its input that the Winograd conv kernel reads
 * (its input buffer descriptor is widened by that much; its edge row loads
 * reach 2 bytes before and 4 bytes after the input). The one definition: the
 * runtime static_asserts that hipdnn::abi::kWinogradInputGuardBytes (the
 * compiler's input_guard_bytes and the pool slack check) equals it. */
#define HIP_WINOGRAD_INPUT_GUARD_BYTES 16

/* Winograd F(2x2, 3x3) fp16 conv, stride 1, pad 1, NCHW: x [N, C, H, W] ->
 * y [N, K, H, W], from the filter store above. The configuration
 * (waves, fold_at_end, full_transform) picks one of the instances compiled
 * into this library; full_transform must match the store. Optional bias [K]
 * (null: none); act != 0 applies max(s, s * alpha) after the bias (alpha 0 is
 * ReLU, with ReLU of -inf 0 and a NaN kept, as ONNX). The kernel reads HIP_WINOGRAD_INPUT_GUARD_BYTES before and after x,
 * which must be readable. shape_class allows the shape-class instance of the
 * configuration (bias, even H and W, K % 8 == 0; the C16 one for
 * C % 16 == 0 where the configuration has it). It is a set of flags: bit 0
 * allows that instance; bit 1 (bias, K % 8 == 0) stores y [N, H, W, K];
 * bit 2 (the same, C % 8 == 0) reads x as [N, H, W, C]. Bits 3 and 4 (shape class, no residual, no other layout bit):
 * x is the packed source of a 2x view of the input, read in place; 8: a DepthToSpace (blocksize 2, DCR), x [N, 4 C, H / 2, W / 2];
 * 16: a nearest 2x upsample, x [N, C, H / 2, W / 2]. N, C, H, W stay the conv input's. Bit 2 with bit 3 (C % 8 == 0): the
 * DepthToSpace source is stored [N, H / 2, W / 2, 4 C].
 * Bits 1 and 2 hold for the shape class, with a residual (bit 1: the residual is stored [N, H, W, K] like y) and, without
 * one, for an odd H or W (the odd class). Bit 5 allows the odd-class instance for an odd H or W when neither
 * bit 1 nor bit 2 is set (otherwise such a conv runs the general instance).
 *
 * With a residual [N, K, H, W] (4-byte aligned, not y; [N, H, W, K] with bit 1):
 * y = act2(act1(conv + bias) * scale + residual), in fp32 and rounded to half
 * once, where act1 is max(t, t * alpha) when act and act2 max(t, t * alpha2)
 * (alpha2 1: none). It needs the shape class (-1 otherwise) and runs the
 * residual instance of the configuration, else the 4-wave one with the same
 * filter store, never an instance without the residual.
 *
 * Returns 0, the launch status, -1 for a bad argument, -2 when this library
 * has no such instance (or no Winograd code for its arch), -3 when the shape
 * is out of range. */
HIP_KERNEL_API int hip_winograd_f23_conv_f16(void* stream, const void* x, const void* store, const void* bias,
                                             const void* residual, void* y, int64_t N, int64_t C, int64_t H,
                                             int64_t W, int64_t K, int waves, int fold_at_end, int full_transform,
                                             int act, float alpha, float scale, float alpha2, int shape_class);

/* Read back the instance that the last hip_winograd_f23_conv_f16 call to
 * return 0 on this host thread launched: its waves, fold_at_end and
 * full_transform, and its kind (0 general, 1 shape class, 2 shape class with
 * C % 16 == 0, 3 residual, 4 residual with C % 16 == 0). They differ from the
 * requested configuration where the launcher falls back (see above). Returns
 * 0, -1 for a null argument or before the first such call, -2 when this
 * library has no Winograd instances. */
HIP_KERNEL_API int hip_winograd_f23_conv_f16_last_config(int* waves, int* fold_at_end, int* full_transform, int* kind);

/* Row-wise softmax over a flattened [rows, cols] row-major fp16 buffer,
 * reading `input` and writing normalized probabilities to `output`. Matches
 * ONNX Softmax semantics for axis = -1 on the flattened input. `input` may
 * equal `output`. Used by the standalone `hip_softmax_typed` runtime entry
 * point, which is destination-passing and would otherwise have to copy its
 * input over its output before running an in-place kernel. */
HIP_KERNEL_API int hip_softmax_row_2d(void* stream, const void* input, void* output, int rows, int cols);

/* fp32 and bf16 variants of the above, with the same contract. All three
 * compute in fp32; hip_softmax_typed selects one from its data_type. */
HIP_KERNEL_API int hip_softmax_row_2d_fp32(void* stream, const void* input, void* output, int rows, int cols);
HIP_KERNEL_API int hip_softmax_row_2d_bf16(void* stream, const void* input, void* output, int rows, int cols);

/* Log softmax, x - max - log(sum(exp(x - max))) per row, with the same
 * contract and types as the three softmax entry points above; used by
 * `hip_log_softmax_typed`. */
HIP_KERNEL_API int hip_log_softmax_row_2d(void* stream, const void* input, void* output, int rows, int cols);
HIP_KERNEL_API int hip_log_softmax_row_2d_fp32(void* stream, const void* input, void* output, int rows, int cols);
HIP_KERNEL_API int hip_log_softmax_row_2d_bf16(void* stream, const void* input, void* output, int rows, int cols);

/* The same softmax with quantized I/O: `input` and `output` hold codes of
 * hip_dtype (HIP_DTYPE_INT8, HIP_DTYPE_UINT8, HIP_DTYPE_INT16 or
 * HIP_DTYPE_UINT16), which the kernel dequantizes and quantizes with `io`;
 * the softmax itself is the fp32 one above. Returns -1 for another type or
 * a scale that is not positive. */
HIP_KERNEL_API int hip_softmax_row_2d_qdq(void* stream, const void* input, void* output, int rows, int cols, int hip_dtype, const hip_qdq_io_t* io);

/* Single-buffer forms of the fp16 and fp32 kernels, for callers that softmax a buffer
 * in place. Equivalent to passing `data` as both source and destination. */
HIP_KERNEL_API int hip_softmax_row_2d_inplace(void* stream, void* data, int rows, int cols);
HIP_KERNEL_API int hip_softmax_row_2d_inplace_fp32(void* stream, void* data, int rows, int cols);

/* Softmax over the middle axis of a contiguous [outer, axis_len, inner]
 * buffer: each group of axis_len values is `inner` elements apart. `input`
 * may equal `output`. inner == 1 is the row case and is routed to the
 * row kernels above. */
HIP_KERNEL_API int hip_softmax_strided_fp16(void* stream, const void* input, void* output, int64_t outer, int64_t axis_len, int64_t inner);
HIP_KERNEL_API int hip_softmax_strided_bf16(void* stream, const void* input, void* output, int64_t outer, int64_t axis_len, int64_t inner);
HIP_KERNEL_API int hip_softmax_strided_fp32(void* stream, const void* input, void* output, int64_t outer, int64_t axis_len, int64_t inner);

/* Last-axis softmax over [outer, R, C] scores with the scale and an id mask
 * applied on the way in:
 *   out[o,r,c] = softmax_c(row_ids[r] == col_ids[c] ? x[o,r,c] * scale : fill)
 * The scaled value is rounded to the element type first. An id vector of
 * length 1 broadcasts; any other length must be R (row_ids) or C (col_ids).
 * elem_size_bytes: 2 for fp16, 4 for fp32. `input` may equal `output`.
 * Returns -1 on invalid arguments. */
HIP_KERNEL_API int hip_softmax_row_scaled_masked(
    void* stream, const void* input, void* output, const int64_t* row_ids,
    int64_t row_ids_len, const int64_t* col_ids, int64_t col_ids_len,
    int64_t outer, int64_t R, int64_t C, float scale, float fill,
    int elem_size_bytes);

/* Column-wise softmax: fp32 input -> fp16 output.
 * Reads fp32 Score matrix (no fp16 overflow/inf), writes fp16 probabilities.
 * input_batch_stride is in float elements, output_batch_stride in half elements. */
HIP_KERNEL_API int hip_gqa_softmax_f32_to_f16(
    void* stream, const void* input_f32, void* output_f16,
    int total_head_queries, int rows, int cols,
    int input_batch_stride, int output_batch_stride,
    const void* head_sink, int num_heads, int use_smooth_softmax);

/* Column-wise softmax: fp32 input -> fp32 output.
 * Same as hip_gqa_softmax_f32_to_f16 but writes fp32 probabilities, feeding
 * the fp32 Value GEMM on the Whisper no_causal fp32 decomposed path.
 * input_batch_stride and output_batch_stride are both in float elements. */
HIP_KERNEL_API int hip_gqa_softmax_f32_to_f32(
    void* stream, const void* input_f32, void* output_f32,
    int total_head_queries, int rows, int cols,
    int input_batch_stride, int output_batch_stride,
    const void* head_sink, int num_heads, int use_smooth_softmax);

/* Same as hip_gqa_softmax_f32_to_f32 / _f16, with the external additive mask
 * folded into the score read so a preceding hip_gqa_add_attention_bias_f32 pass
 * over the same buffer is not needed. output_fp32 picks the probability dtype
 * (0 = fp16, feeding the fp16 Value GEMM; 1 = fp32) and
 * bias_element_size_bytes the mask dtype (2 = fp16, 4 = fp32). The bias is
 * added before the column max is taken.
 *
 * The bias is indexed on its own full extents, exactly as
 * hip_gqa_add_attention_bias_f32 does, because the score buffer can be a
 * sub-block of the logical [bias_sq, bias_total_seq] matrix: `cols` query rows
 * starting at bias_row_offset, and `rows` key columns starting at
 * bias_col_offset. Mind the axis names -- this kernel reduces along `rows`, so
 * its `rows` is the key extent and its `cols` the query count, which is the
 * transpose of the naming hip_gqa_add_attention_bias_f32 uses. */
HIP_KERNEL_API int hip_gqa_softmax_f32_to_out_biased(
    void* stream, const void* input_f32, void* output,
    int total_head_queries, int rows, int cols,
    int input_batch_stride, int output_batch_stride,
    const void* head_sink, int num_heads, int use_smooth_softmax,
    const void* bias, int bias_batch, int bias_heads,
    int bias_element_size_bytes, int output_fp32,
    int bias_sq, int bias_row_offset, int bias_total_seq, int bias_col_offset);

/* Legacy fast-path decode kernel (folded into gqa_kernel.hip with a legacy_*
 * device kernel). The production decode path uses hip_gqa_flash_decode above
 * for EVERY fp16 causal GQA/MHA decode (window + sink folded in, split count
 * autotuned). This one entry backs gqa.cpp::gqa_forward_hipblaslt -- the
 * decomposed hipBLASLt fallback -- only for the odd geometries v2 does not
 * template. It MUST be exported (HIP_KERNEL_API) so the EP resolves it out of
 * custom_kernels_<arch> at JIT link / native import (same as every other
 * launcher here).
 *
 * hip_gqa_fused_decode: one-block-per-(batch,head_q) decode, d in {64,128,256},
 * arbitrary HpG -- the general small-/odd-geometry decode used when the fused v2
 * path does not template the geometry. No sliding window / head sink (those
 * route to the decomposed pipeline). */
HIP_KERNEL_API int hip_gqa_fused_decode(
    void* stream, const void* Q, const void* Kcache, const void* Vcache,
    void* O, int B, int H, int G, int d, int skv, int max_seq,
    float scale, const void* seqlens_k);

/* Optimized fused GQA prefill (sq > 1, d in {64,96,128,256}, fp16, causal, GQA) --
 * Flash-Attention-2 with WMMA tile GEMMs and an in-register online softmax
 * over transposed scores, each staged K/V tile shared by several query heads
 * of one KV group:
 *   v6x: d == 64, 96 and 128; a block is heads x Q subtiles (4 or 8 waves).
 *   v8x: d == 256; a block is heads x waves that split the head dim.
 * The unified entry picks the kernel by head dim, self-tunes the launch config
 * on the first call per (d,sq,skv bucket,Hq,G) shape and caches the winner
 * process-wide. Layout: Q [B,sq,Hq,d]; K/V cache [B,G,max_seq,d] (post-RoPE,
 * post-append). Returns 0 on success, -1 if d is unsupported. No seqlens_k /
 * sliding-window / head-sink / smooth softmax / softcap -- caller must gate
 * those out (use hip_gqa_flash_prefill below or the decomposed path). */
HIP_KERNEL_API int hip_gqa_flash_prefill_v2(
    void* stream, const void* Q, const void* Kcache, const void* Vcache,
    void* O, int B, int Hq, int G, int sq, int skv, int d, int max_seq,
    int past_len, float scale);

/* Same as hip_gqa_flash_prefill_v2, plus attention sinks / smooth softmax and
 * a sliding window.
 * Kept as a separate symbol rather than widening v2, because v2 is redeclared
 * locally by the standalone GQA harnesses and the dispatch_bench shim header;
 * widening it in place would break those and risk a silent host/kernel ABI skew.
 *
 *   local_window_size : <= 0 for full attention. > 0 masks key k for query q
 *                       when k < past_len + q - local_window_size + 1, the same
 *                       convention causal_mask_kernel_impl uses.
 *   head_sink         : [num_heads] __half of per-head sink logits, or null.
 *   smooth_softmax    : non-zero adds a sink logit of 0, matching the
 *                       decomposed path when head_sink is null. head_sink takes
 *                       precedence when both are supplied.
 *
 *   key_bias          : [B, key_bias_stride] __half additive bias per key, or
 *                       null. Added to every query row's scaled scores, in the
 *                       units of an ONNX additive mask; key_bias_stride == 0
 *                       shares one row across the batch. Carries a key-padding
 *                       mask on top of the built-in causal and window masks.
 *
 * Sinks are implemented at d == 64 and d == 96, windows at d == 64, 96 and
 * 128, and key_bias at d == 128 (all by v6x). Returns 0 on success, -1 when
 * the request cannot be served exactly (a sink with d == 128 or 256, a window
 * with d == 256, key_bias with any d but 128), so the caller falls back to the
 * decomposed path instead of
 * silently dropping it, and the HIP error of a failed launch otherwise. A
 * request with none of them keeps v2's head-dim coverage. */
HIP_KERNEL_API int hip_gqa_flash_prefill(
    void* stream, const void* Q, const void* Kcache, const void* Vcache,
    void* O, int B, int Hq, int G, int sq, int skv, int d, int max_seq,
    int past_len, float scale, int local_window_size, const void* head_sink,
    int num_heads, int smooth_softmax, const void* key_bias,
    int key_bias_stride);

/* Lookup-only v3 variant. hb / qw / mt / bkv / nd are the explicit launch
 * config (hipdnn_ep::GqaPrefillConfig): v6x uses hb / qw / mt / bkv, v8x uses
 * nd / hb / bkv; unused fields are zero. key_bias is as for
 * hip_gqa_flash_prefill. This entry validates the tuple against the configs
 * built for the shape and never invokes an online autotuner. */
HIP_KERNEL_API int hip_gqa_flash_prefill_v3_configured(
    void* stream, const void* Q, const void* Kcache, const void* Vcache,
    void* O, int B, int Hq, int G, int sq, int skv, int d, int max_seq,
    int past_len, float scale, int local_window_size, const void* head_sink,
    int num_heads, int smooth_softmax,
    int hb, int qw, int mt, int bkv, int nd,
    const void* key_bias, int key_bias_stride);

/* Native fp32 scalar causal flash-prefill (no WMMA, no hipBLASLt).
 * Q [B, sq, Hq, d] (BSHD), Kcache/Vcache [B, G, max_seq, d] (BNSD),
 * O [B, sq, Hq, d] (BSHD), optional head_sink [num_heads] — all float.
 * Supports d in {64, 96, 128, 256}, sliding window, and smooth softmax. */
HIP_KERNEL_API int hip_gqa_flash_prefill_f32(
    void* stream, const void* Q, const void* Kcache, const void* Vcache,
    void* O, int B, int Hq, int G, int sq, int skv, int d, int max_seq,
    int past_len, float scale, int local_window_size, const void* head_sink,
    int num_heads, int smooth_softmax);

/* NB: prefill is compute-bound, so there is deliberately NO separate int8
 * prefill kernel. The runtime (real/gqa.cpp) dequantizes the int8 KV cache to an
 * fp16 scratch ONCE (hip_gqa_dequant_kv_i8_to_fp16) and reuses the tuned fp16
 * hip_gqa_flash_prefill_v2 above -- ~parity with fp16. Only the bandwidth-bound
 * decode reads int8 directly (hip_gqa_flash_decode with kv_dtype=INT8). */

/* hip_mha_flash_prefill: fused non-causal FA-2 WMMA prefill for the MS
 * MultiHeadAttention contrib op (self-attention, N_q == N_kv). Replaces the
 * decomposed hipBLASLt pipeline that materializes the fp32 score matrix
 * S[B,N,sq,skv] in DRAM (~3.4 GB for the Qwen VLM vision encoder). Keeps the
 * running (m, l, O) softmax state in registers; K streamed from global, V/P
 * staged in LDS; score/value GEMMs on the RDNA3.5 WMMA unit. Head dim d need
 * not be a multiple of 16 (padded to next multiple, tail tile masked-loaded).
 * Layout: Q [B,sq,N,d] (BSND); K/V cache [B,N,max_seq,d] (BNSD); O [B,sq,N,d].
 * fp16 only, bidirectional (non-causal), past_len == 0. Optional id mask:
 * query q keeps key k only when row_ids[q] == col_ids[k] (int64; length sq /
 * skv, or 1 to broadcast); pass null ids for no mask. Returns 0 on success,
 * -1 if the (padded) head dim is unsupported (> 256) or an id length is wrong.
 */
static inline int hip_mha_flash_prefill_supports_head_dim(int d) {
  return d > 0 && (d <= 128 || (d > 240 && d <= 256));
}

HIP_KERNEL_API int hip_mha_flash_prefill(
    void* stream, const void* Q, const void* Kcache, const void* Vcache,
    void* O, int B, int N, int sq, int skv, int d, int max_seq, float scale,
    const void* row_ids, const void* col_ids, int row_ids_len,
    int col_ids_len);

/* hip_mha_id_mask_f32: the same id mask on a materialized fp32 score matrix
 * S [heads, sq, skv]: S[h,q,k] = -inf where row_ids[q] != col_ids[k]. Used by
 * the decomposed MultiHeadAttention path. Returns 0 on success. */
HIP_KERNEL_API int hip_mha_id_mask_f32(void* stream, void* S, int heads, int sq,
                                       int skv, const void* row_ids,
                                       const void* col_ids, int row_ids_len,
                                       int col_ids_len);

/* hip_mha_flash_prefill_bsnd: the same non-causal attention with Q, K, V and
 * O all in the projections' [B, S, N, d] layout, so neither K nor V is
 * transposed first and no workspace is used. Transposed-score FA-2 (S^T = K
 * Q^T) with fp32 O accumulation; K and V^T staged in LDS per block. No id
 * mask. fp16, skv > 0, d <= 160 and a multiple of 8 (past 160 the tile does
 * not fit a wave's 256 VGPRs), scale > 0, all four pointers 16-byte aligned.
 * Returns 0 on success or an empty output (B, N, sq or d <= 0), -1 on a null
 * pointer or a launch failure, and 1 without launching when the limits above
 * do not hold. */
static inline int hip_mha_flash_prefill_bsnd_supports_head_dim(int d) {
  return d > 0 && d % 8 == 0 && d <= 160;
}

/* Everything hip_mha_flash_prefill_bsnd(_kv) checks before launching except
 * the pointer alignment, for callers that decide before preparing a launch.
 * scale > 0 also turns away a NaN scale. */
static inline int hip_mha_flash_prefill_bsnd_supports(int skv, int d,
                                                      float scale) {
  return skv > 0 && hip_mha_flash_prefill_bsnd_supports_head_dim(d) &&
         scale > 0.f;
}

HIP_KERNEL_API int hip_mha_flash_prefill_bsnd(
    void* stream, const void* Q, const void* K, const void* V, void* O,
    int B, int N, int sq, int skv, int d, float scale);

/* hip_mha_flash_prefill_bsnd_kv: hip_mha_flash_prefill_bsnd on K and V
 * transposed to [B, N, skv, d] (what hip_mha_flash_prefill takes); Q and O
 * stay [B, sq, N, d]. For long key ranges: every block of a head reads all of
 * that head's keys, which in place sit a whole position (N * d) apart. Same
 * limits and return values. */
HIP_KERNEL_API int hip_mha_flash_prefill_bsnd_kv(
    void* stream, const void* Q, const void* K, const void* V, void* O,
    int B, int N, int sq, int skv, int d, float scale);

/* hip_mha_add_bias: dst[r, c] = src[r, c] + bias[c] for a row-major fp16
 * [rows, hidden] tensor (the MultiHeadAttention input-projection bias, one
 * q / k / v slice per call). Returns 0 on success, -1 on launch failure. */
HIP_KERNEL_API int hip_mha_add_bias(void *stream, const void *src,
                                    const void *bias, void *dst, int64_t rows,
                                    int hidden);

/* hip_mha_key_padding_mask_f32: adds `fill` (the op's mask_filter_value, a
 * penalty as in ORT) to the masked scores of the fp32 matrix S[B*N, sq, skv].
 * int32 mask layouts:
 *   mask_rank 1: [B] valid key length per batch; keys j >= len[b] are masked
 *   mask_rank 2: [B, skv]     0 = masked key
 *   mask_rank 3: [B, sq, skv] 0 = masked (query, key) pair
 * Returns 0 on success, -1 on bad arguments or launch failure. */
HIP_KERNEL_API int hip_mha_key_padding_mask_f32(void *stream, void *S,
                                                const void *mask, int mask_rank,
                                                int B, int N, int sq, int skv,
                                                float fill);

/* FA-2 split-K GQA decode (sq == 1, d in {64, 96, 128, 256},
 * HPG=H/G in {1,2,3,4,5,6,8,16}, and HPG=9 at d == 128):
 * GQA-aware kernel that loads K/V tiles into LDS once and reuses them
 * across the query heads of each KV group, then a second kernel
 * merges K_SPLITS partial (m, l, O) per query head. fp16 d == 96 runs a
 * dedicated split kernel that streams K/V through registers instead.
 *
 * Depth-gated alternative to hip_gqa_fused_decode for skv >= ~256 where
 * Llama-3.x family shows large bandwidth headroom over the existing
 * one-block-per-head fused decode.
 *
 * Workspace: float scratch sized B*H*max_splits*(d+2)*sizeof(float) bytes.
 * Caller is responsible for allocating and passing it in.
 *
 * skv: current total KV length (host-known). Used only to autotune the split
 * count / impl and key the per-shape cache; the kernels read seqlens_k for the
 * exact per-batch length at runtime. Pass <= 0 to fall back to max_seq.
 *
 * max_splits: workspace capacity in splits. The launcher autotunes the actual
 * split count (8..max_splits, capped at 64) and the scalar-vs-WMMA impl on the
 * first call per (B,H,G,d, skv-bucket) shape, caches the winner in a
 * process-wide map (matmul_nbits-style), and reuses it on later calls.
 * Env overrides skip autotune: HIPDNN_GQA_DECODE_SCALAR / _WMMA (impl),
 * HIPDNN_GQA_DECODE_SPLITS=N (count), HIPDNN_GQA_DECODE_NOAUTOTUNE=1 (fixed).
 * Each override is read once, on first use in the process, and then stays
 * fixed; changing it mid-process has no effect.
 *
 * seqlens_k: optional device pointer [B] int32. When non-null, total_seq
 * = seqlens_k[b]+1 is read on-device (no host sync).
 *
 * local_window_size: when > 0, restricts each query to attend only to the
 * last `local_window_size` KV positions (sliding-window attention, e.g.
 * gpt-oss-20b's 128-token sliding layers). When <= 0, full attention.
 *
 * head_sink: optional device pointer [num_heads] fp16, attention-sink
 * (smooth-softmax) per-head bias. When non-null, the final softmax
 * denominator gains an exp(s_h - global_m) term per head (no V contribution
 * for the sink). When null and use_smooth_softmax != 0, behaves as if
 * s_h = 0 for all heads. This is the gpt-oss-20b / Mistral-style attention
 * sink. The partials are unaffected; the term is folded in by the reduce
 * kernel.
 *
 * KV-cache format is chosen by kv_dtype (hip_kv_dtype_t), so one entry serves
 * every format:
 *   HIP_KV_DTYPE_FP16 -> fp16 K/V cache (Kcache/Vcache are __half); k_scale/
 *     v_scale ignored (pass NULL).
 *   HIP_KV_DTYPE_INT8 -> symmetric per-channel INT8 K/V cache: Kcache/Vcache are
 *     INT8 [B,G,max_seq,d] (BNSD); k_scale/v_scale are fp32 [G,d] (one scale per
 *     (kv_head, head_dim) channel, no zero point; dequant x_fp16 = x_i8 *
 *     scale[g*d + c]). The int8 read is 1 byte/elem, halving the DRAM traffic on
 *     the bandwidth-bound decode. Both scales are required for INT8.
 *
 * key_bias: optional [B, key_bias_stride] __half additive bias per key, as for
 * hip_gqa_flash_prefill (key_bias_stride == 0 shares one row). */
HIP_KERNEL_API int hip_gqa_flash_decode(
    void* stream,
    const void* Q, const void* Kcache, const void* Vcache,
    void* O,
    void* partials_workspace,
    int B, int H, int G, int d, int skv, int max_seq, int max_splits,
    float scale,
    const void* seqlens_k,
    int local_window_size,
    const void* head_sink,
    int use_smooth_softmax,
    int kv_dtype,
    const void* k_scale,
    const void* v_scale,
    const void* key_bias,
    int key_bias_stride);

/* Lookup-only variant of hip_gqa_flash_decode. The caller supplies a
 * validated offline-LUT or heuristic configuration, so this entry never runs
 * the in-kernel autotuner. Environment force overrides remain available for
 * development diagnostics. */
HIP_KERNEL_API int hip_gqa_flash_decode_configured(
    void* stream,
    const void* Q, const void* Kcache, const void* Vcache,
    void* O,
    void* partials_workspace,
    int B, int H, int G, int d, int skv, int max_seq, int max_splits,
    float scale,
    const void* seqlens_k,
    int local_window_size,
    const void* head_sink,
    int use_smooth_softmax,
    int kv_dtype,
    const void* k_scale,
    const void* v_scale,
    int use_wmma,
    int splits,
    int bkv,
    const void* key_bias,
    int key_bias_stride);

// Additive configuration API. The legacy bool/LUT layout and entry retain
// their meanings. STREAM is fp16 D128/D256 BHSD; hb divides heads per group,
// bkv/use_wmma are zero, and lengths retain inclusive-final-index semantics.
// Unsupported streaming features return an error; they remain supported by
// the legacy entry. Caller owns [B,H,splits,D+2] FP32 partial workspace.
#include "gqa_decode_config.h"
#include "gqa_prefill_config.h"
// Additive FP16 D256 prefill entry. Explicit unsupported configs fail.
// Workspace is caller-owned; its size query performs no device work.
HIP_KERNEL_API int hip_gqa_prefill_workspace_size_v2(int B,int H,int d,int sq,
    int capacity,int window,size_t* bytes);
HIP_KERNEL_API int hip_gqa_flash_prefill_configured_v2(void* stream,const void* Q,
    const void* K,const void* V,void* O,void* workspace,size_t workspace_bytes,
    int B,int H,int G,int sq,int skv,int d,int capacity,int past,float scale,
    int window,const hip_gqa_prefill_config_v2* config,size_t config_size);
HIP_KERNEL_API int hip_gqa_flash_prefill_online_v2(void* stream,const void* Q,
    const void* K,const void* V,void* O,void* workspace,size_t workspace_bytes,
    int B,int H,int G,int sq,int skv,int d,int capacity,int past,float scale,
    int window,hip_gqa_prefill_config_v2* selected,size_t selected_size);
HIP_KERNEL_API int hip_gqa_flash_decode_configured_v2(
    void* stream, const void* Q, const void* K, const void* V, void* O,
    void* partial, int B, int H, int G, int d, int skv, int capacity, int max_splits,
    float scale, const void* lengths, int window, const void* sink, int smooth,
    int kv_dtype, const void* k_scale, const void* v_scale, const void* key_bias,
    int key_bias_stride, const hip_gqa_decode_config_v2* config, size_t config_size);

// Additive online selection for aligned FP16 D128/D256 without sink,
// smooth softmax, key bias or fused KV copy. Other features retain the
// established entry. The returned config describes the actual final call;
// lengths are inclusive final indices and capacity is the real BHSD stride.
HIP_KERNEL_API int hip_gqa_flash_decode_online_v2(void* stream,const void* Q,
    const void* K,const void* V,void* O,void* partial,int B,int H,int G,int d,
    int skv,int capacity,int max_splits,float scale,const void* lengths,
    int window,hip_gqa_decode_config_v2* selected,size_t selected_size);

// Device-property catalog for the explicit FP16 streaming route. A null
// output queries the count; capacity must hold all returned configurations.
HIP_KERNEL_API int hip_gqa_decode_stream_candidates(int B,int H,int G,int d,
    int effective_length,int max_splits,hip_gqa_decode_config_v2* output,int capacity);

// Flash decode (sq=1, fp16, scalar split-K) that also performs the
// separate-buffer KV concat: reads past K/V [B, G, past_seq, d] plus the new
// token [B, 1, G, d], writes present [B, G, present_seq, d] positions
// [0, past_len], and attends over those past_len + 1 keys. Reads past once
// instead of concat-then-decode reading it twice. B == 1, d 128, HpG
// 4/5/6/8, no sliding window, 16-byte-aligned buffers; returns -1 otherwise.
// partials and key_bias as for hip_gqa_flash_decode. splits <= 0 lets the
// launcher size the split count for the copy; HIPDNN_GQA_DECODE_SPLITS
// overrides either.
HIP_KERNEL_API int hip_gqa_flash_decode_fused_copy(
    void* stream, const void* Q, const void* past_k, const void* past_v,
    const void* new_k, const void* new_v, void* present_k, void* present_v,
    void* O, void* partials_workspace, int B, int H, int G, int d,
    int past_len, int past_seq, int present_seq, int max_splits, int splits,
    float scale, const void* head_sink, int use_smooth_softmax,
    const void* key_bias, int key_bias_stride);

/* Native fp32 scalar split-K flash-decode (no WMMA, no hipBLASLt).
 * Q [B, 1, H, d], Kcache/Vcache [B, G, max_seq, d], O [B, 1, H, d],
 * optional head_sink [H] — all float. partials_workspace: float
 * [B * H * max_splits * (d + 2)]. Supports d in {64, 96, 128, 256} and
 * H/G in {1, 2, 3, 4, 5, 6, 8, 16}. */
HIP_KERNEL_API int hip_gqa_flash_decode_f32(
    void* stream,
    const void* Q, const void* Kcache, const void* Vcache,
    void* O,
    void* partials_workspace,
    int B, int H, int G, int d, int skv, int max_seq, int max_splits,
    float scale,
    const void* seqlens_k,
    int local_window_size,
    const void* head_sink,
    int use_smooth_softmax);

/* =========================================================================
 * Cast (Element Type Conversion)
 * =========================================================================
 *
 * Converts each element from input_dtype to output_dtype.
 *   output[i] = (output_type)input[i]
 *
 * Parameters:
 *   stream       - hipStream_t cast to void*
 *   input        - GPU pointer to source data
 *   output       - GPU pointer to destination
 *   num_elements - number of elements to convert
 *   input_dtype  - source data type (hip_dtype_t value cast to int)
 *   output_dtype - destination data type (hip_dtype_t value cast to int)
 *
 * Supported conversions:
 *   INT64 -> INT32, UINT8; INT32 -> INT64, UINT8; UINT8 -> INT64, INT32
 *   INT8 -> INT16; INT16 -> UINT8
 *   FLOAT32 <-> FLOAT16; FLOAT32 -> INT64, INT32
 *   FLOAT16 -> INT64, INT32, UINT8; INT64/INT32/UINT8 -> FLOAT16, FLOAT32
 *   BFLOAT16 <-> FLOAT32, FLOAT16, FLOAT64, INT64, INT32, INT16, INT8, UINT8
 *   FLOAT32 <-> FLOAT64
 * bf16 conversions go through fp32: fp32 -> bf16 rounds to nearest even
 * (same as PyTorch and ONNX), bf16 -> fp32 is exact, float -> integer
 * truncates toward zero. FLOAT32 -> FLOAT64 is exact; FLOAT64 -> FLOAT32
 * rounds once to nearest even.
 * Returns: 0 on success, non-zero on failure (-1 for an unsupported pair)
 */
HIP_KERNEL_API int hip_cast(
    void* stream,
    const void* input,
    void* output,
    int64_t num_elements,
    int input_dtype,
    int output_dtype);

/* =========================================================================
 * Gather (Index-Based Element Selection)
 * =========================================================================
 *
 * Gathers slices from data along the given axis using indices.
 * For axis=0 with scalar index:
 *   output[i] = data[index * output_num_elements + i]
 *
 * Parameters:
 *   stream              - hipStream_t cast to void*
 *   data                - GPU pointer to source tensor
 *   indices             - GPU pointer to index tensor (i64 values)
 *   output               - GPU pointer to output
 *   axis                 - axis along which to gather
 *   data_num_elements    - total elements in data tensor
 *   indices_num_elements - total elements in indices tensor
 *   output_num_elements  - total elements in output tensor
 *   element_size_bytes   - byte size per element (used for raw copy)
 *
 * Generic axis support. data has logical shape [outer, axis_size, inner];
 * output has logical shape [outer, indices_num, inner]. The caller computes
 * axis_size = data.shape[axis] and inner_size = product(data.shape[axis+1:]);
 * outer_size is derived as data_num / (axis_size * inner_size).
 * Supported element sizes: 2 (f16/bf16), 4 (f32/i32), 8 (i64/f64)
 * Returns: 0 on success, non-zero on failure
 */
HIP_KERNEL_API int hip_gather(
    void* stream,
    const void* data,
    const void* indices,
    void* output,
    int64_t axis,
    int64_t data_num_elements,
    int64_t indices_num_elements,
    int64_t output_num_elements,
    int64_t axis_size,
    int64_t inner_size,
    int element_size_bytes,
    int indices_element_size_bytes);

HIP_KERNEL_API int hip_gather_elements(
    void* stream,
    const void* data,
    const void* indices,
    void* output,
    int64_t axis,
    int64_t rank,
    const int64_t* data_shape,
    const int64_t* indices_shape,
    int64_t num_elements,
    int element_size_bytes,
    int indices_element_size_bytes);

/* Scratch hip_top_k wants for this shape, or 0 when it needs none. The chunked
 * two-pass path for long last-axis rows with 2 <= k <= 32 uses it when given,
 * and otherwise takes the one-pass kernel. The full-sort path for k > 256
 * requires it. */
HIP_KERNEL_API size_t hip_top_k_workspace_bytes(int64_t axis, int64_t rank,
                                                const int64_t* x_shape,
                                                int64_t k);

/* Nonzero when hip_top_k handles this shape: any k <= 256, or a full sort of
 * a contiguous last axis (k == axis size) above that. */
HIP_KERNEL_API int hip_top_k_device_supported(int64_t axis, int64_t rank,
                                              const int64_t* x_shape,
                                              int64_t k);

/* Supported hip_dtype: HIP_DTYPE_FLOAT16, HIP_DTYPE_FLOAT32. Other dtypes
 * return -1. */
HIP_KERNEL_API int hip_top_k(void* stream, const void* data, void* values,
                             void* indices, int64_t axis, int64_t largest,
                             int64_t sorted, int64_t rank,
                             const int64_t* x_shape, int64_t k,
                             int hip_dtype, void* workspace,
                             size_t workspace_bytes);

// Fill `output` with Normal(mean, scale) samples. `shape` has `rank` dims
// (rank 0 is one element). `seed` selects the counter-hash generator.
// `hip_dtype` is f16, bf16, f32, or f64.
HIP_KERNEL_API int hip_random_normal_like(void* stream, void* output,
                                          int64_t rank, const int64_t* shape,
                                          float mean, float scale,
                                          uint64_t seed, int hip_dtype);

// Index of the maximum along `axis`. `data_shape` is the input shape (dynamic
// dims included). Indices are i64. `hip_dtype` is hip_dtype_t so i32 is not
// compared as float. Output is one index per slice, contiguous.
HIP_KERNEL_API int hip_arg_max(void* stream, const void* data, void* indices,
                               int64_t axis, int64_t select_last_index,
                               int64_t rank, const int64_t* data_shape,
                               int hip_dtype);

HIP_KERNEL_API int hip_scatter_elements(
    void* stream,
    const void* data,
    const void* indices,
    const void* updates,
    void* output,
    int64_t axis,
    int64_t reduction_id,
    int64_t rank,
    const int64_t* data_shape,
    const int64_t* indices_shape,
    int64_t num_updates,
    int element_size_bytes,
    int indices_element_size_bytes);

HIP_KERNEL_API int hip_compress(
    void* stream,
    const void* input,
    const void* condition,
    void* output,
    int64_t flatten,
    int64_t axis,
    int64_t input_rank,
    int64_t output_rank,
    const int64_t* input_shape,
    const int64_t* output_shape,
    int64_t condition_len,
    int64_t num_output_elements,
    void* workspace,
    size_t workspace_bytes,
    int element_size_bytes);

HIP_KERNEL_API int hip_one_hot(
    void* stream,
    const void* indices,
    const void* depth,
    const void* values,
    void* output,
    int64_t axis,
    int64_t indices_rank,
    int64_t output_rank,
    const int64_t* indices_shape,
    const int64_t* output_shape,
    int64_t num_indices,
    int64_t num_output_elements,
    int64_t depth_scalar,
    int element_size_bytes,
    int indices_element_size_bytes);

/* com.microsoft NGramHashMapping. T = int32 / int64 (element_size_bytes 4 /
 * 8) for every pointer except segment_ids. past_ids, head_offsets,
 * eos_token_id, segment_ids and present_ids may be null. */
HIP_KERNEL_API int hip_ngram_hash_mapping(
    void* stream,
    const void* input_ids,
    const void* multipliers,
    const void* vocab_sizes,
    const void* past_ids,
    const void* head_offsets,
    const void* eos_token_id,
    const int32_t* segment_ids,
    void* hash_ids,
    void* present_ids,
    int64_t batch,
    int64_t seq_len,
    int64_t max_ngram_size,
    int64_t n_head_per_ngram,
    int64_t pad_id,
    int64_t reset_on_eos,
    int element_size_bytes);

/* =========================================================================
 * ReduceSum (Parallel Sum Reduction)
 * =========================================================================
 *
 * Reduces input by summing over contiguous blocks.
 * reduce_size = num_input_elements / num_output_elements
 * For each output element j:
 *   output[j] = sum(input[j*reduce_size .. (j+1)*reduce_size - 1])
 *
 * Parameters:
 *   stream              - hipStream_t cast to void*
 *   data                - GPU pointer to input tensor
 *   output              - GPU pointer to output tensor
 *   num_input_elements  - total input elements
 *   num_output_elements - total output elements
 *   hip_dtype           - data type (hip_dtype_t value cast to int)
 *
 * Currently supported types: HIP_DTYPE_INT64, HIP_DTYPE_INT32, HIP_DTYPE_FLOAT16,
 * HIP_DTYPE_FLOAT32
 *   - INT32 accumulates in int64 internally to avoid overflow on large slices.
 *   - FLOAT16 accumulates in float internally to preserve precision; the
 *     final result is narrowed back to half.
 *   - FLOAT32 accumulates and stores in float; required by models that upcast
 *     to fp32 before the sum for numerical stability.
 * FLOAT16/FLOAT32 use the shape-dispatched kernels shared with
 * hip_reduce_mean, including its `scratch` contract (size it with
 * hip_reduce_scratch_bytes; null is allowed). Integer types ignore `scratch`.
 * Returns: 0 on success, non-zero on failure
 */
/* `inner_size` = product of input dims AFTER the reduced axis (1 for a
 * trailing/contiguous reduce). Enables reducing a non-trailing axis (e.g.
 * channel-axis LayerNorm2d over NCHW): reduced elements are strided by
 * `inner_size`. inner_size==1 preserves the contiguous fast path. */
HIP_KERNEL_API int hip_reduce_sum(
    void* stream,
    const void* data,
    void* output,
    int64_t num_input_elements,
    int64_t num_output_elements,
    int64_t inner_size,
    int hip_dtype,
    void* scratch,
    size_t scratch_bytes);

/* =========================================================================
 * ReduceMean (Parallel Mean Reduction)
 * =========================================================================
 *
 * Same layout convention and `inner_size` semantics as hip_reduce_sum, but
 * divides the float-accumulated sum of each `reduce_size`-element slice by
 * reduce_size = num_input / num_output before narrowing to the output type. The
 * division is performed in-kernel so the op needs no compile-time-static reduce
 * dim and tolerates a dynamic reduce axis.
 *
 * Supported types: HIP_DTYPE_FLOAT16 and HIP_DTYPE_FLOAT32 (ONNX ReduceMean is
 * float-domain; both the true-fp16 path and fp32-upcast RMSNorm-style paths
 * feed this). Both accumulate in float. Other dtypes return -1.
 *
 * The kernel is chosen from the shape (see reduce_sum_kernel.hip). For a
 * contiguous reduce (inner_size == 1) with few long rows the reduce axis is
 * split across blocks and the fp32 partial sums go through `scratch`; size it
 * with hip_reduce_scratch_bytes. `scratch` may be null (or smaller than
 * that): the launch then uses one block per row, which is correct but slower.
 * The scratch must stay valid until the stream has drained the launch.
 * Returns: 0 on success, non-zero on failure
 */
HIP_KERNEL_API int hip_reduce_mean(
    void* stream,
    const void* data,
    void* output,
    int64_t num_input_elements,
    int64_t num_output_elements,
    int64_t inner_size,
    int hip_dtype,
    void* scratch,
    size_t scratch_bytes);

/* Bytes of scratch hip_reduce_sum (FLOAT16/FLOAT32) or hip_reduce_mean can use
 * for this shape; 0 when the shape needs none. */
HIP_KERNEL_API size_t hip_reduce_scratch_bytes(
    int64_t num_input_elements,
    int64_t num_output_elements,
    int64_t inner_size);

/* =========================================================================
 * Quantized ReduceSum / ReduceMean
 * =========================================================================
 *
 * output = Q(reduce(DQ(data))) for per-tensor quantization, one kernel. The
 * codes of each slice are added as 64-bit integers (exact) and converted
 * once:
 *   sum:  round(M * (SUM - n * input_zp)) + output_zp
 *   mean: round(M * (SUM / n - input_zp)) + output_zp
 * with M = input_scale / output_scale and n the slice length, saturated to
 * the storage type. `mean` is 0 for the sum and 1 for the mean. The slice
 * layout (num_input_elements, num_output_elements, inner_size) is that of
 * hip_reduce_mean.
 *
 * Supported types: HIP_DTYPE_INT8, UINT8, INT16, UINT16. Others return -1.
 * Returns: 0 on success, non-zero on failure
 */
HIP_KERNEL_API int hip_reduce_qdq(
    void* stream,
    const void* data,
    void* output,
    int64_t num_input_elements,
    int64_t num_output_elements,
    int64_t inner_size,
    int hip_dtype,
    int mean,
    float input_scale,
    int64_t input_zp,
    float output_scale,
    int64_t output_zp);

/* =========================================================================
 * ReduceL2 (Parallel L2 Norm Reduction)
 * =========================================================================
 *
 * Same layout convention and `inner_size` semantics as hip_reduce_sum, but
 * accumulates sum(x^2) in float and writes sqrt(sum) to the output. The
 * reduction is performed in-kernel so the op needs no compile-time-static reduce
 * dim and tolerates a dynamic reduce axis.
 *
 * Supported types: HIP_DTYPE_FLOAT16 and HIP_DTYPE_FLOAT32 (ONNX ReduceL2 is
 * float-domain). Both accumulate in float. Other dtypes return -1.
 * Returns: 0 on success, non-zero on failure
 */
HIP_KERNEL_API int hip_reduce_l2(
    void* stream,
    const void* data,
    void* output,
    int64_t num_input_elements,
    int64_t num_output_elements,
    int64_t inner_size,
    int hip_dtype);

/* =========================================================================
 * Pool — MaxPool / AveragePool / LpPool (1D / 2D / 3D)
 * =========================================================================
 *
 * Generic ONNX window pooling over an `(N, C, D_1[, D_2[, D_3]])` input.
 * Lays the output `(N, C, O_1[, O_2[, O_3]])` out in row-major order matching
 * the input layout.
 *
 * `mode` selects the per-window reduction (must match HIPDNN_EP_POOL_* in
 * lib/Runtime/hipdnn_ep_runtime.h):
 *   0 (AVERAGE): Y = sum(window) / divisor
 *   1 (MAX)    : Y = max(window)
 *   2 (LP)     : Y = pow(sum(pow(|window|, p)), 1/p)
 *
 * Pad positions are never read (they fall outside the input bounds). For
 * AVERAGE, `count_include_pad` picks the divisor: 0 = number of in-bounds
 * window elements, 1 = full kernel volume (pad cells contribute 0 to the
 * sum). `p` is the LP norm exponent (>= 1); both are ignored for the modes
 * that don't use them.
 *
 * Optional `indices` (i64 buffer the same shape as the output) records the
 * row-major flat index in the *unpadded* input that each max came from —
 * MAX mode only; matches ONNX MaxPool spec for storage_order = 0. Pass NULL
 * for AVERAGE / LP.
 *
 * `spatial_rank` selects how many of the per-axis arrays are read; for
 * spatial_rank < 3 the trailing slots in `in_d`, `out_d`, `kernel`,
 * `strides`, `pads_begin`, `dilations` must be set to 1 / 0 by the caller
 * (the lowering does this).
 *
 * Supported hip_dtypes: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16,
 * HIP_DTYPE_BFLOAT16, HIP_DTYPE_FLOAT64 for every mode. HIP_DTYPE_INT8 and
 * HIP_DTYPE_UINT8 are MaxPool only (integer compare, no float cast).
 * Returns: 0 on success, non-zero on failure.
 */
HIP_KERNEL_API int hip_pool(
    void* stream,
    const void* input,
    void* output,
    void* indices,            /* int64_t* — nullable, MAX only */
    int hip_dtype,
    int mode,
    int spatial_rank,
    int64_t N, int64_t C,
    int64_t in_d0, int64_t in_d1, int64_t in_d2,
    int64_t out_d0, int64_t out_d1, int64_t out_d2,
    int64_t k0, int64_t k1, int64_t k2,
    int64_t s0, int64_t s1, int64_t s2,
    int64_t p0, int64_t p1, int64_t p2,
    int64_t dil0, int64_t dil1, int64_t dil2,
    int count_include_pad,
    int p);

/*
 * Channels-last tiling pool: AVERAGE or MAX (the `mode` values of hip_pool) over K x K windows with stride K, no padding and no
 * dilation, K 2 or 4, on input [N, H, W, C] (H and W multiples of K) into output [N, H / K, W / K, C]. The values are those of
 * hip_pool on the channels-first tensor. Supported hip_dtypes: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16, HIP_DTYPE_BFLOAT16.
 * Returns: 0 on success, non-zero on failure.
 */
HIP_KERNEL_API int hip_pool_tile_nhwc(void* stream, const void* input, void* output, int hip_dtype, int mode,
                                      int64_t N, int64_t H, int64_t W, int64_t C, int64_t K);

/* hip_pool with quantized I/O: `input` and `output` hold codes of hip_dtype
 * (HIP_DTYPE_INT8, HIP_DTYPE_UINT8, HIP_DTYPE_INT16 or HIP_DTYPE_UINT16),
 * which the kernel dequantizes and quantizes with `io` around the float
 * reduction of hip_pool. Every mode; no argmax indices. */
HIP_KERNEL_API int hip_pool_qdq(
    void* stream, const void* input, void* output, int hip_dtype, int mode,
    int spatial_rank, int64_t N, int64_t C,
    int64_t in_d0, int64_t in_d1, int64_t in_d2,
    int64_t out_d0, int64_t out_d1, int64_t out_d2,
    int64_t k0, int64_t k1, int64_t k2,
    int64_t s0, int64_t s1, int64_t s2,
    int64_t p0, int64_t p1, int64_t p2,
    int64_t dil0, int64_t dil1, int64_t dil2,
    int count_include_pad, int p, const hip_qdq_io_t* io);


 /* =========================================================================
 * Resize (1D / 2D / 3D spatial)
 * =========================================================================
 *
 * Resamples the trailing spatial axes of an `(N, C, D_1, ..., D_k)` input
 * onto an `(N, C, O_1, ..., O_k)` output grid.  Per-axis scale is computed
 * inside the kernel as `scale = in_dim / out_dim` (hip_resize_scaled below
 * takes the ONNX scales instead).  The (N, C) prefix is pass-through.
 *
 *  mode:               0 = nearest, 1 = linear (N-linear)
 *  coord_transform:    0 = half_pixel, 1 = asymmetric, 2 = align_corners,
 *                      3 = pytorch_half_pixel
 *  nearest_mode:       0 = round_prefer_floor (only used when mode=nearest)
 *
 * Supported hip_dtypes: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16,
 * HIP_DTYPE_BFLOAT16, HIP_DTYPE_FLOAT64, HIP_DTYPE_INT8, and
 * HIP_DTYPE_UINT8 for every mode. Integer linear interpolates the stored
 * codes in float and truncates toward zero on the store. Nearest copies
 * one sample.
 * Linear rounds each product and sum to f32 (no FMA contraction).
 * Returns: 0 on success, non-zero on failure, including a window extent
 * above 2^24 (a float coordinate cannot address every index beyond it) or
 * an output row count (N * C * all output axes but the last) above INT32_MAX.
 */
HIP_KERNEL_API int hip_resize(
    void* stream,
    const void* input,
    void* output,
    int hip_dtype,
    int spatial_rank,
    int64_t N, int64_t C,
    int64_t in_d0, int64_t in_d1, int64_t in_d2,
    int64_t out_d0, int64_t out_d1, int64_t out_d2,
    int mode,
    int coord_transform,
    int nearest_mode);

/* hip_resize, but window axis i samples with ONNX scale `scale<i>`
 * (output / input) when it is > 0.  ONNX uses the supplied scale, which
 * differs from out_dim / in_dim when floor(in_dim * scale) rounds.
 * align_corners ignores the scales.
 */
HIP_KERNEL_API int hip_resize_scaled(
    void* stream,
    const void* input,
    void* output,
    int hip_dtype,
    int spatial_rank,
    int64_t N, int64_t C,
    int64_t in_d0, int64_t in_d1, int64_t in_d2,
    int64_t out_d0, int64_t out_d1, int64_t out_d2,
    int mode,
    int coord_transform,
    int nearest_mode,
    float scale0, float scale1, float scale2);

/* =========================================================================
 * GridSample (ONNX 4-D NCHW)
 * =========================================================================
 *
 * Samples input (N, C, H_in, W_in) at normalized (x, y) locations from
 * grid (N, H_out, W_out, 2). Output is (N, C, H_out, W_out).
 *
 *  mode:           0 = nearest, 1 = bilinear
 *  padding_mode:   0 = zeros, 1 = border, 2 = reflection
 *  align_corners:  0 or 1
 *
 * Supported hip_dtypes: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16,
 * HIP_DTYPE_BFLOAT16, HIP_DTYPE_FLOAT64.
 * Returns: 0 on success, non-zero on failure.
 */
HIP_KERNEL_API int hip_grid_sample(
    void* stream,
    const void* input,
    const void* grid,
    void* output,
    int64_t n, int64_t c,
    int64_t in_h, int64_t in_w,
    int64_t out_h, int64_t out_w,
    int mode,
    int padding_mode,
    int align_corners,
    int hip_dtype);

/* =========================================================================
 * RoiAlign (ONNX 4-D NCHW)
 * =========================================================================
 *
 * Pools each region of input (N, C, H, W) into (out_h, out_w) bins by
 * bilinear sampling. rois is (num_rois, 4) as (x1, y1, x2, y2) in the input
 * element type; batch_indices is (num_rois) int64. Output is
 * (num_rois, C, out_h, out_w). Regions whose batch index is out of range
 * produce zeros.
 *
 *  sampling_ratio: samples per bin per axis; 0 = ceil(roi_extent / out)
 *  half_pixel:     1 = shift corners by -0.5 ("half_pixel"),
 *                  0 = no shift, extents clamped to >= 1
 *                      ("output_half_pixel")
 *  mode:           0 = avg, 1 = max (ONNX Runtime semantics: max over
 *                  samples of the largest weighted bilinear tap)
 *
 * Supported hip_dtypes: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16,
 * HIP_DTYPE_BFLOAT16, HIP_DTYPE_FLOAT64.
 * Returns: 0 on success, non-zero on failure.
 */
HIP_KERNEL_API int hip_roi_align(
    void* stream,
    const void* input,
    const void* rois,
    const void* batch_indices,
    void* output,
    int64_t n, int64_t c,
    int64_t in_h, int64_t in_w,
    int64_t num_rois,
    int64_t out_h, int64_t out_w,
    int sampling_ratio,
    float spatial_scale,
    int half_pixel,
    int mode,
    int hip_dtype);

/* =========================================================================
 * Global pool (avg / max / lp)
 * =========================================================================
 *
 * Reduces each contiguous `reduce_size`-element slice into a single value.
 * Data is viewed as `[outer, reduce_size]` where
 *   outer       = N * C
 *   reduce_size = D_1 * D_2 * ... * D_k   (product of all spatial dims)
 *
 * `mode` selects the reduction (must match HIPDNN_EP_GLOBAL_POOL_* in
 * lib/Runtime/hipdnn_ep_runtime.h):
 *   0 (AVERAGE): Y = mean(slice)
 *   1 (MAX)    : Y = max(slice)
 *   2 (LP)     : Y = pow(sum(pow(|slice|, p)), 1/p)
 *
 * `p` is the LP-norm exponent; ignored for AVG / MAX. Caller must guarantee
 * `p >= 1` for LP (the runtime wrapper rejects values below that).
 *
 * One reduction block per output element (per (n, c) slice). Accumulation
 * happens in float (regardless of input dtype) to keep precision on long
 * spatial reductions of fp16 / bf16 inputs.
 *
 * Supported hip_dtypes: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16,
 * HIP_DTYPE_BFLOAT16, HIP_DTYPE_FLOAT64.
 * Returns: 0 on success, non-zero on failure
 */
HIP_KERNEL_API int hip_global_pool(
    void* stream,
    const void* data,
    void* output,
    int64_t outer,
    int64_t reduce_size,
    int hip_dtype,
    int mode,
    int p);

/* =========================================================================
 * Block reductions (Max / Prod) -- same layout convention as hip_reduce_sum.
 * =========================================================================
 *
 * Both share the structure: one block reduces `reduce_size = num_input /
 * num_output` consecutive input elements into a single output. The reduce
 * axes must already be collapsed into the trailing dimension of `data`
 * (the upstream lowering arranges this for us).
 *
 * - hip_reduce_max  : Max op, init = -INF (FP) / TYPE_MIN (INT). NaN propagating
 *                     on the FP path (matches ORT _Max<float>).
 * - hip_reduce_min  : Min op, init = +INF (FP) / TYPE_MAX (INT). NaN propagating
 *                     on the FP path (matches ORT _Min<float>).
 * - hip_reduce_prod : Mul op, init = 1.
 *
 * Supported hip_dtypes: HIP_DTYPE_INT32, HIP_DTYPE_INT64, HIP_DTYPE_FLOAT32,
 * HIP_DTYPE_FLOAT16 (FP16 accumulates in float, narrows on write).
 */
/* `inner_size`: see hip_reduce_sum (strided non-trailing-axis support). */
HIP_KERNEL_API int hip_reduce_max(
    void* stream,
    const void* data,
    void* output,
    int64_t num_input_elements,
    int64_t num_output_elements,
    int64_t inner_size,
    int hip_dtype);

HIP_KERNEL_API int hip_reduce_min(
    void* stream,
    const void* data,
    void* output,
    int64_t num_input_elements,
    int64_t num_output_elements,
    int64_t inner_size,
    int hip_dtype);

HIP_KERNEL_API int hip_reduce_prod(
    void* stream,
    const void* data,
    void* output,
    int64_t num_input_elements,
    int64_t num_output_elements,
    int64_t inner_size,
    int hip_dtype);

/* =========================================================================
 * Tile / Expand (shape replication)
 * =========================================================================
 *
 * Both ops copy `input` into a larger `output`. Shapes are passed as
 * host-side int64 arrays from the lowering, so neither op needs to D2H
 * the GPU-side shape / repeats tensors.
 *
 * - Tile  : output_shape[d] = input_shape[d] * repeats[d].
 *           in_coord[d] = out_coord[d] % input_shape[d].
 * - Expand: output_shape[d] is the broadcast result; any input dim that is 1
 *           is replicated. in_coord[d] = (in_shape[d] == 1) ? 0
 *                                       : out_coord[d - rank_diff].
 *
 * Both kernels are bounded to kTileMaxRank = 8 input/output dimensions
 * (matches ORT's TArray<int64, 8> default).
 *
 * hip_expand dtypes: FLOAT16, BFLOAT16, FLOAT32, INT8, UINT8, INT16, UINT16,
 * INT32, INT64. Pure copy, so UINT8 and UINT16 reuse the INT8 and INT16
 * instantiations.
 */
HIP_KERNEL_API int hip_tile(
    void* stream,
    const void* input,
    void* output,
    const int64_t* input_shape_host,
    const int64_t* output_shape_host,
    int rank,
    int hip_dtype);

HIP_KERNEL_API int hip_expand(
    void* stream,
    const void* input,
    void* output,
    const int64_t* input_shape_host,
    int input_rank,
    const int64_t* output_shape_host,
    int output_rank,
    int hip_dtype);

/* =========================================================================
 * GatherND
 * =========================================================================
 *
 * Pick slices of `data` along the first K = indices.shape[-1] dims (after
 * `batch_dims`), one slice per row of `indices`. INT64 indices only.
 *
 * Shapes pass as host int64 arrays (no GPU shape D2H). K and the rank
 * decomposition are computed on the host; the kernel runs one thread per
 * output element and reads K indices inline (no scratch buffer).
 */
HIP_KERNEL_API int hip_gather_nd(
    void* stream,
    const void* input,
    const void* indices,
    void* output,
    const int64_t* data_shape_host,
    int data_rank,
    const int64_t* indices_shape_host,
    int indices_rank,
    int batch_dims,
    int hip_dtype);

/* =========================================================================
 * Slice (ONNX-13+ — non-constant indices / negative-step fallback)
 * =========================================================================
 *
 * The compile-time-constant + positive-stride case is folded to
 * `tensor.extract_slice` upstream of the runtime, so this kernel only
 * services slices whose `starts` / `ends` / `axes` / `steps` are NOT
 * graph-constant (or have negative steps).
 *
 * The host wrapper D2Hs the (typically tiny) index tensors and resolves
 * them into per-axis `(start, step)` pairs in INPUT-space, one entry per
 * data dimension. Axes not listed default to `(0, 1)`. The kernel runs
 * one thread per output element and computes:
 *
 *     in_offset = sum_d ( start[d] + out_coord[d] * step[d] ) * input_stride[d]
 *     output[out_idx] = input[in_offset]
 *
 * `step[d]` may be negative; correctness relies on the host wrapper
 * having already resolved start / end to absolute positions per ONNX's
 * negative-index and clamping rules (see lib/Runtime/real/slice.cpp).
 *
 * Bounded to rank <= 8 (matches kPadMaxRank / kGatherNDMaxRank).
 *
 * Supported dtypes: every 1, 2, 4 and 8 byte dtype (u8, i8, bool, f16, bf16,
 * i16, u16, f32, i32, i64, f64). A slice only moves elements, so each size
 * runs one unsigned instantiation.
 */
HIP_KERNEL_API int hip_slice(
    void* stream,
    const void* input,
    void* output,
    const int64_t* input_shape_host,
    const int64_t* output_shape_host,     /* physical alloc shape       */
    const int64_t* logical_extent_host,   /* per-axis actual slice extent;
                                             may be NULL, in which case the
                                             kernel treats it as identical to
                                             output_shape_host (i.e. no
                                             over-alloc; entire physical
                                             buffer is filled by the slice).
                                             When set and logical[d] <
                                             output_shape[d] for some d,
                                             positions in the over-allocated
                                             tail are filled with zero — the
                                             host wrapper does not need to
                                             pre-memset the buffer.        */
    const int64_t* starts_per_axis_host,  /* length = rank */
    const int64_t* steps_per_axis_host,   /* length = rank */
    int rank,
    int hip_dtype);

/* Single-index dynamic Slice fast path. Supports ranks 1-8, FP16/FP32/INT32/
 * INT64 data, and INT32/INT64 indices. The kernel reads starts/ends and
 * optional axes/steps directly from device memory, resolves ONNX clamping and
 * logical output extent on device, and zero-fills any over-allocated tail. */
HIP_KERNEL_API int hip_slice_dynamic_k1(
    void* stream, const void* input, const void* starts, const void* ends,
    const void* axes, const void* steps, void* output,
    const int64_t* input_shape_host, const int64_t* output_shape_host,
    int rank, int axes_num_elements, int steps_num_elements,
    int data_hip_dtype, int index_hip_dtype);

/* =========================================================================
 * ScatterND (ONNX-13+ with optional `reduction`)
 * =========================================================================
 *
 * Produces an output tensor with the shape of `data` whose values are
 * `data` copied, then `updates` overwritten / reduced into at positions
 * specified by `indices`.
 *
 * The host wrapper does the data->output D2D copy first (one
 * hipMemcpyAsync). The kernel then runs one thread per (updates_slice,
 * inner) pair = num_updates_slices * slice_size threads total. Each
 * thread reads K = indices.shape[-1] int64 indices inline and writes
 * one element into output.
 *
 *   num_updates_slices = product(indices.shape[:-1])
 *                      = product(updates.shape[:indices_rank-1])
 *   slice_size         = product(data.shape[K:])
 *
 * `reduction_id`:
 *   0 = none ("replace")  — last-writer-wins for duplicate indices,
 *                           matching ONNX's "undefined" guarantee.
 *   1 = add               — atomicAdd (or CAS-emulation for fp16).
 *   2 = mul               — CAS-emulated atomic multiply.
 *   3 = min               — CAS-emulated atomic min.
 *   4 = max               — CAS-emulated atomic max.
 *
 * Bounded to rank <= 8.
 *
 * Supported dtypes: f16, f32, i32, i64. INT64 indices only.
 */
HIP_KERNEL_API int hip_scatter_nd(
    void* stream,
    const void* data,
    const void* indices,
    const void* updates,
    void* output,
    const int32_t* count_ptr,
    const int64_t* data_shape_host,
    int data_rank,
    const int64_t* indices_shape_host,
    int indices_rank,
    int reduction_id,
    int hip_dtype);

/* =========================================================================
 * NonZero
 * =========================================================================
 *
 * Single-block cooperative ordered scan: each thread counts the non-zeros in
 * its chunk, thread 0 exclusive-scans the per-chunk counts, then each thread
 * re-walks its chunk and writes coordinates into output[rank, capacity] at
 * stride = capacity, in row-major (ONNX-spec) order. Columns beyond the true
 * count are left undefined (the launcher zero-fills them defensively).
 *
 * After completion, *count_ptr (device i32) holds the actual number of
 * non-zero elements. The host reads it back via hipdnn_ep_readback_i32
 * (lowered from hip.readback_dim) and slices the output to its true extent, so
 * downstream ops and the ORT-reported shape use the count rather than the
 * worst-case capacity.
 *
 * input_dims_host: host pointer to int64_t[rank] holding the input
 * shape (copied to device internally before the kernel launch).
 *
 * Supported dtypes: f16, f32, i32, i64, i8, u8.
 * Bounded to rank <= 8.
 */
HIP_KERNEL_API int hip_nonzero(
    void* stream,
    const void* input,
    void* output,
    int* count_ptr,
    int64_t input_num_elements,
    int64_t input_rank,
    const int64_t* input_dims_host,
    int64_t output_capacity,
    int hip_dtype);

/* =========================================================================
 * CumSum
 * =========================================================================
 *
 * One thread per (outer, inner) slice; each thread sequentially scans
 * `axis_size` elements with stride `inner`. The host wrapper decomposes
 *   outer = product(shape[:axis]); axis_size = shape[axis];
 *   inner = product(shape[axis+1:])
 * and synchronously D2H-reads the axis scalar.
 *
 * FP16 accumulates in float to avoid precision loss for long axes.
 */
HIP_KERNEL_API int hip_cumsum(
    void* stream,
    const void* x,
    void* y,
    int64_t outer,
    int64_t axis_size,
    int64_t inner,
    int hip_dtype,
    int exclusive,
    int reverse);

/* =========================================================================
 * Pad (constant / reflect / edge / wrap)
 * =========================================================================
 *
 * One thread per output element. For each output coord, walk the dims and
 * either copy input or fill from the pad_value depending on mode.
 *
 * `pad_mode`:    0 = Constant, 1 = Reflect, 2 = Edge, 3 = Wrap.
 * `lower_pads_host`: per-dim begin pad (length = rank), already filtered
 *                    by the `axes` attribute (defaults to 0 for unaffected
 *                    dims). Upper bound implied by output_shape.
 * `pad_value_host` : host pointer to a scalar of the data type (used only
 *                    when pad_mode == Constant). May be null -> default 0.
 */
HIP_KERNEL_API int hip_pad(
    void* stream,
    const void* input,
    void* output,
    const int64_t* input_shape_host,
    const int64_t* output_shape_host,
    const int64_t* lower_pads_host,
    int rank,
    int hip_dtype,
    int pad_mode,
    const void* pad_value_host);

/* =========================================================================
 * LayerNormalization (ONNX-17)
 * =========================================================================
 *
 *   y = (x - mean) * rsqrt(var + epsilon) * scale + bias
 *
 * Per-row reduction with FP32 accumulators. Bias and the optional `mean` /
 * `inv_std` outputs may be null.
 *
 * `hip_dtype`   : I/O type for input/scale/bias/output -- FLOAT16 or FLOAT32.
 * `mean_dtype`  : type of mean/inv_std output buffers -- FLOAT16 or FLOAT32.
 */
HIP_KERNEL_API int hip_layer_norm(
    void* stream,
    const void* input,
    const void* scale,
    const void* bias,         // optional
    void* output,
    void* mean_out,           // optional
    void* inv_std_out,        // optional
    int64_t outer,
    int64_t norm_size,
    float epsilon,
    int hip_dtype,
    int mean_dtype);

/* hip_layer_norm with quantized I/O: `input` and `output` hold codes of
 * hip_dtype (HIP_DTYPE_INT8, HIP_DTYPE_UINT8, HIP_DTYPE_INT16 or
 * HIP_DTYPE_UINT16), which the kernel dequantizes and quantizes with `io`;
 * `scale` and `bias` (may be NULL) are fp32. No mean / inv_std outputs. */
HIP_KERNEL_API int hip_layer_norm_qdq(
    void* stream, const void* input, const void* scale, const void* bias,
    void* output, int64_t outer, int64_t norm_size, float epsilon,
    int hip_dtype, const hip_qdq_io_t* io);

/* hip_skip_layer_norm with quantized I/O: `input`, `skip` and `output` hold
 * codes of hip_dtype. The input is dequantized with io->in_*, the skip with
 * skip_scale / skip_zp, and they are added in fp32; the normalized rows are
 * quantized with io->out_*. gamma, beta and bias (the last two may be NULL)
 * are fp32. No sum output. */
HIP_KERNEL_API int hip_skip_layer_norm_qdq(
    void* stream, const void* input, const void* skip, const void* gamma,
    const void* beta, const void* bias, void* output, int64_t outer,
    int64_t skip_rows, int64_t norm_size, float epsilon, int hip_dtype,
    const hip_qdq_io_t* io, float skip_scale, int skip_zp);

/* Residual add fused with LayerNormalization over the last axis:
 *
 *   sum = input + skip [+ bias]       (fp32)
 *   y   = (sum - mean) * rsqrt(var + epsilon) * gamma [+ beta]
 *
 * `beta`, `bias` and `input_skip_bias_sum` may be null. All tensors share
 * `hip_dtype` (FLOAT16 or FLOAT32). `skip` holds `skip_rows` rows; input
 * row r adds skip row r % skip_rows. When `round_sum` is non-zero the sum
 * is rounded to hip_dtype before it is normalized.
 */
HIP_KERNEL_API int hip_skip_layer_norm(
    void* stream,
    const void* input,
    const void* skip,
    const void* gamma,
    const void* beta,                 // optional
    const void* bias,                 // optional
    void* output,
    void* input_skip_bias_sum,        // optional
    int64_t outer,
    int64_t skip_rows,
    int64_t norm_size,
    float epsilon,
    int round_sum,
    int hip_dtype);

/* =========================================================================
 * InstanceNormalization
 * =========================================================================
 *
 *   y = scale[c] * (x - mean) * rsqrt(var + epsilon) + bias[c]
 *
 * Mean/var over the spatial axes of each (N, C) slice. Input is
 * (N, C, spatial) in row-major layout. Scale and bias are length C.
 *
 * `hip_dtype`: FLOAT16, BFLOAT16, FLOAT32, or FLOAT64.
 */
HIP_KERNEL_API int hip_instance_norm(
    void* stream,
    const void* input,
    const void* scale,
    const void* bias,
    void* output,
    int64_t n,
    int64_t c,
    int64_t spatial,
    float epsilon,
    int hip_dtype);

/* hip_instance_norm with quantized I/O: codes of hip_dtype in `input` and
 * `output`, fp32 `scale` and `bias`. */
HIP_KERNEL_API int hip_instance_norm_qdq(
    void* stream, const void* input, const void* scale, const void* bias,
    void* output, int64_t n, int64_t c, int64_t spatial, float epsilon,
    int hip_dtype, const hip_qdq_io_t* io);

/* =========================================================================
 * BatchNormalization (inference)
 * =========================================================================
 *
 *   y = scale[c] * (x - mean[c]) * rsqrt(var[c] + epsilon) + bias[c]
 *
 * Mean and variance are the supplied per-channel vectors. Input is
 * (N, C, spatial) in row-major layout. Scale, bias, mean, and variance
 * are length C.
 *
 * `hip_dtype`: FLOAT16, BFLOAT16, FLOAT32, or FLOAT64.
 */
HIP_KERNEL_API int hip_batch_norm(
    void* stream,
    const void* input,
    const void* scale,
    const void* bias,
    const void* mean,
    const void* variance,
    void* output,
    int64_t n,
    int64_t c,
    int64_t spatial,
    float epsilon,
    int hip_dtype);

/* hip_batch_norm with quantized I/O: codes of hip_dtype in `input` and
 * `output`; fp32 scale, bias, mean and variance. */
HIP_KERNEL_API int hip_batch_norm_qdq(
    void* stream, const void* input, const void* scale, const void* bias,
    const void* mean, const void* variance, void* output, int64_t n,
    int64_t c, int64_t spatial, float epsilon, int hip_dtype,
    const hip_qdq_io_t* io);

/* =========================================================================
 * GroupNorm (com.microsoft)
 * =========================================================================
 *
 *   y = scale[c] * (x - mean) * rsqrt(var + epsilon) + bias[c]
 *
 * Mean/var over each (N, group). channels_last 0 is NCHW, 1 is NHWC.
 * activation 1 applies SiLU after the affine transform.
 * `hip_dtype`: FLOAT16, BFLOAT16, FLOAT32, or FLOAT64.
 *
 * Large groups use a split reduction whose partials live in `workspace`
 * (device memory, 256-byte aligned). Query the size with
 * hip_group_norm_workspace_bytes for the current device. A null or smaller
 * workspace is valid: the kernel shrinks the split or uses a slower
 * one-block-per-group path.
 *
 * hip_group_norm_ex adds an epilogue:
 *   y = act(scale[c] * (x - mean) * rsqrt(var + epsilon) + bias[c] + r)
 * where r is `residual` (same shape and layout as input; null for none) and
 * act is HIP_GROUP_NORM_ACT_*; `alpha` is the LeakyReLU slope. The residual
 * and the LeakyReLU stand for a separate Add and LeakyRelu over stored
 * tensors, so for FLOAT16 and BFLOAT16 the norm is rounded to that type
 * before r is added, and the sum before the LeakyReLU slope.
 * ReLU keeps the sum only where it is greater than zero, so a NaN or -0 sum
 * gives +0, as the elementwise max against +0 does. `alpha` is an fp32 for
 * every dtype, FLOAT64 included.
 */
#define HIP_GROUP_NORM_ACT_NONE 0
#define HIP_GROUP_NORM_ACT_SILU 1
#define HIP_GROUP_NORM_ACT_RELU 2
#define HIP_GROUP_NORM_ACT_LEAKY_RELU 3
HIP_KERNEL_API size_t hip_group_norm_workspace_bytes(
    int64_t n,
    int64_t c,
    int64_t spatial,
    int64_t groups,
    int channels_last,
    int hip_dtype);

HIP_KERNEL_API int hip_group_norm(
    void* stream,
    const void* input,
    const void* scale,
    const void* bias,
    void* output,
    int64_t n,
    int64_t c,
    int64_t spatial,
    int64_t groups,
    int channels_last,
    int activation,
    float epsilon,
    void* workspace,
    size_t workspace_bytes,
    int hip_dtype);

HIP_KERNEL_API int hip_group_norm_ex(
    void* stream,
    const void* input,
    const void* scale,
    const void* bias,
    const void* residual,
    void* output,
    int64_t n,
    int64_t c,
    int64_t spatial,
    int64_t groups,
    int channels_last,
    int activation,
    float alpha,
    float epsilon,
    void* workspace,
    size_t workspace_bytes,
    int hip_dtype);

/* hip_group_norm with quantized I/O: `input` and `output` hold codes of
 * hip_dtype (HIP_DTYPE_INT8, HIP_DTYPE_UINT8, HIP_DTYPE_INT16 or
 * HIP_DTYPE_UINT16), which the kernels dequantize and quantize with `io`;
 * `scale` and `bias` are fp32. The workspace is the one
 * hip_group_norm_workspace_bytes gives for hip_dtype. */
HIP_KERNEL_API int hip_group_norm_qdq(
    void* stream, const void* input, const void* scale, const void* bias,
    void* output, int64_t n, int64_t c, int64_t spatial, int64_t groups,
    int channels_last, int activation, float epsilon, void* workspace,
    size_t workspace_bytes, int hip_dtype, const hip_qdq_io_t* io);

/* =========================================================================
 * RMS Normalization (ONNX RMSNormalization / SimplifiedLayerNormalization)
 * =========================================================================
 *
 *   y = x * rsqrt(mean(x^2) + epsilon) * scale
 *
 * Per-row reduction with FP32 accumulators, regardless of I/O dtype. Unlike
 * LayerNormalization there is no mean subtraction and no bias term.
 *
 * `outer` / `norm_size`: input viewed as [outer, norm_size], where norm_size is
 *                        the ONNX reduction width (product of the input dims
 *                        from `axis` on) -- NOT the scale element count.
 * `scale_rows`         : number of gain vectors packed in `scale`
 *                        (scale_num_elements / norm_size). Row r uses group
 *                        r % scale_rows; 1 is the ordinary shared-gain case,
 *                        >1 is a grouped norm such as scale [G, D] applied to
 *                        input [N, G, D] with axis = -1.
 * `input_dtype`, `scale_dtype`, `output_dtype`: each FLOAT16 or FLOAT32. The
 *                        math is FP32 and the result is rounded once to the
 *                        output type, so an fp16 input can take an fp32 scale
 *                        into an fp16 output (Casts folded into the norm).
 *
 * When all three dtypes are FLOAT16 it automatically uses a packed __half2
 * body when norm_size is even and all three pointers are 4-byte aligned;
 * otherwise it falls back to scalar. Mixed dtypes take the scalar body.
 */
HIP_KERNEL_API int hip_rms_norm(
    void* stream,
    const void* input,
    const void* scale,
    void* output,
    int64_t outer,
    int64_t norm_size,
    int64_t scale_rows,
    float epsilon,
    int input_dtype,
    int scale_dtype,
    int output_dtype);

/* hip_rms_norm with the bits of the fp32 op chain it replaces (x * x,
 * hip.reduce_mean, + epsilon, sqrt, reciprocal, x * inv): each step rounds to
 * FP32 and the squares add in hip_reduce_mean's order. norm_size must lie
 * strictly between the two bounds, where that order does not depend on
 * `outer`; anything else returns -1. */
#define HIP_RMS_NORM_STEPS_MIN_EXCLUSIVE 32
#define HIP_RMS_NORM_STEPS_MAX_EXCLUSIVE 8192
HIP_KERNEL_API int hip_rms_norm_steps(
    void* stream,
    const void* input,
    const void* scale,
    void* output,
    int64_t outer,
    int64_t norm_size,
    int64_t scale_rows,
    float epsilon,
    int input_dtype,
    int scale_dtype,
    int output_dtype);

/* =========================================================================
 * Gated RMS Normalization (com.microsoft GatedRMSNorm)
 * =========================================================================
 *
 *   y = x * rsqrt(mean(x^2) + epsilon) * scale * act(gate)
 *
 * input / gate / output are [outer, norm_size]; scale is [norm_size].
 * `activation`: 0 = sigmoid(z), 1 = SiLU z * sigmoid(z). FP32 math, one
 * rounding to the output type. The input, scale, gate and output dtypes are
 * each FLOAT16 or FLOAT32.
 */
HIP_KERNEL_API int hip_gated_rms_norm(
    void* stream,
    const void* input,
    const void* scale,
    const void* gate,
    void* output,
    int64_t outer,
    int64_t norm_size,
    int activation,
    float epsilon,
    int input_dtype,
    int scale_dtype,
    int gate_dtype,
    int output_dtype);

/* =========================================================================
 * Engram gate (com.microsoft EngramGate)
 * =========================================================================
 *
 * key / query / output / normed: [rows, hidden] with rows = B * S * hc;
 * value: [rows / hc, hidden]; scales: [hc, hidden]. Row r uses scale row
 * r % hc and value row r / hc. conv_scale and normed may both be null.
 * `hip_dtype`: FLOAT16 or FLOAT32.
 */
HIP_KERNEL_API int hip_engram_gate(
    void* stream,
    const void* key,
    const void* query,
    const void* value,
    const void* key_scale,
    const void* query_scale,
    const void* conv_scale,
    void* output,
    void* normed,
    int64_t rows,
    int64_t hc,
    int64_t hidden,
    float epsilon,
    int hip_dtype);

/* =========================================================================
 * Hyper-connection mix (com.microsoft HyperConnectionPreMix / PostMix)
 * =========================================================================
 *
 * streams are [rows, branches, hidden]. feature_gate 0 indexes the gate as
 * [rows, branches]; 1 indexes it as [rows, branches, hidden]. Pre-mix
 * multiplies by reduction_scale. Post-mix adds post_mix * block_output;
 * stream_mix null keeps the original stream. Pre-mix and post-mix use FP32
 * math and one rounding. hip_dtype: FLOAT16 or FLOAT32.
 */
HIP_KERNEL_API int hip_hyper_connection_pre_mix(
    void* stream,
    const void* streams,
    const void* pre_mix,
    void* output,
    int64_t rows,
    int64_t branches,
    int64_t hidden,
    int feature_gate,
    int gate_sigmoid,
    float reduction_scale,
    int hip_dtype);

HIP_KERNEL_API int hip_hyper_connection_post_mix(
    void* stream,
    const void* streams,
    const void* block_output,
    const void* post_mix,
    const void* stream_mix,
    void* output,
    int64_t rows,
    int64_t branches,
    int64_t hidden,
    int feature_gate,
    int hip_dtype);

/* Gate chain and residual each round to the element type before the norm. */
HIP_KERNEL_API int hip_hyper_connection_post_mix_norm(
    void* stream,
    const void* streams,
    const void* block_output,
    const void* gate,
    const void* stream_mix,
    const void* scale,
    void* residual,
    void* normed,
    int64_t rows,
    int64_t branches,
    int64_t hidden,
    int feature_gate,
    int gate_activation,
    float epsilon,
    int hip_dtype);

/*
 * fp16 hip_hyper_connection_pre_mix / hip_hyper_connection_post_mix_norm that
 * also write `output` / `normed` quantized per 32-element group, in the layout
 * and with the rounding of hip_matmul_nbits_quant_act_i8 (bit-identical to
 * running it on the fp16 result). a_quant receives the row's int8 values,
 * a_scale one float per 32. Require hip_norm_quant_supported(rows, K, 32) with
 * K = hidden (pre-mix) or branches * hidden (post-mix norm, whose normed row
 * is the flattened branches).
 */
HIP_KERNEL_API int hip_hyper_connection_pre_mix_quant(
    void* stream,
    const void* streams,
    const void* pre_mix,
    void* output,
    int64_t rows,
    int64_t branches,
    int64_t hidden,
    int feature_gate,
    int gate_sigmoid,
    float reduction_scale,
    void* a_quant,
    void* a_scale);

HIP_KERNEL_API int hip_hyper_connection_post_mix_norm_quant(
    void* stream,
    const void* streams,
    const void* block_output,
    const void* gate,
    const void* stream_mix,
    const void* scale,
    void* residual,
    void* normed,
    int64_t rows,
    int64_t branches,
    int64_t hidden,
    int feature_gate,
    int gate_activation,
    float epsilon,
    void* a_quant,
    void* a_scale);

/* Attention heads' rows made ready in one pass. Each row of F32 `rows`
 * [tokens, width] is taken head by head: with `norm` (F32 [norm_width]) the
 * head of norm_width values is RMS-normalized (epsilon) and multiplied by it;
 * with `cos` and `sin` [tokens, rotary_dim / 2] each of `rope_heads` heads is
 * rotated as hip_rope_forward rotates - its first rotary_dim values paired,
 * adjacent when `interleaved`, rotary_dim / 2 apart otherwise (a rotated
 * head is the normalized one). hip_ggml_set_rows (GGML's SET_ROWS) writes
 * row t into row indices[t] (i32 or i64 by `index_bytes`) of the f16 or f32
 * (`state_bytes`) state `output` [capacity, width], an index out of
 * [0, capacity) writing nothing; hip_ggml_head_norm_rope writes F32 rows
 * [tokens, width] times `scale`. */
HIP_KERNEL_API int hip_ggml_set_rows(void *stream, const float *rows,
                                     const void *indices, int index_bytes,
                                     const float *cos, const float *sin,
                                     const float *norm, int64_t norm_width,
                                     float epsilon, void *output,
                                     int state_bytes, int64_t tokens,
                                     int64_t width, int64_t capacity,
                                     int interleaved, int64_t rope_heads,
                                     int64_t rotary_dim);
HIP_KERNEL_API int hip_ggml_head_norm_rope(void *stream, const float *rows,
                                           const float *cos, const float *sin,
                                           const float *norm,
                                           int64_t norm_width, float epsilon,
                                           float scale, float *output,
                                           int64_t tokens, int64_t width,
                                           int interleaved, int64_t rope_heads,
                                           int64_t rotary_dim);

/*
 * 1 to 4 fp16 rows of hip.hyper_connection_up_pre_mix in a single launch:
 *   gate   = MatMulNBits(ScaledSiLU(x))   int4, symmetric (zero point 8)
 *   output = HyperConnectionPreMix(streams, gate), feature gate
 *   x       : fp16 [rows, K]
 *   weights : packed int4 [branches * hidden, K/2]
 *   scales  : fp16 [branches * hidden, ceil(K / block_size)]
 *   bias    : fp16 [branches * hidden] or nullptr
 *   streams : fp16 [rows, branches, hidden]
 *   output  : fp16 [rows, hidden]
 *   a_quant, a_scale : output quantized per 32 as
 *                      hip_hyper_connection_pre_mix_quant writes it, or both
 *                      nullptr
 * Each row is bit-identical to hip_swish, hip_matmul_nbits_m1_smallk and
 * hip_hyper_connection_pre_mix(_quant) run in turn on that row. Returns
 * hipErrorInvalidValue unless 1 <= rows <= 4, K % 32 == 0, K <= 512,
 * hidden % 32 == 0, branches <= 16, branches * K <= 2048 and block_size is a
 * power of two >= 32 that divides K.
 */
HIP_KERNEL_API int hip_hyper_connection_up_pre_mix(
    void* stream,
    const void* x,
    const void* weights,
    const void* scales,
    const void* bias,
    const void* streams,
    void* output,
    void* a_quant,
    void* a_scale,
    int64_t rows,
    int64_t K,
    int64_t branches,
    int64_t hidden,
    int64_t block_size,
    double silu_alpha,
    double silu_scale,
    int gate_sigmoid,
    float reduction_scale);

/* =========================================================================
 * Skip RMS Normalization (com.microsoft SkipSimplifiedLayerNormalization)
 * =========================================================================
 *
 *   sum = input + skip [+ bias]
 *   y   = sum * rsqrt(mean(sum^2) + epsilon) * gamma
 *
 * Fuses what would otherwise be two elementwise adds plus a norm into a
 * single pass. `sum` is recomputed in the second pass rather than staged in
 * scratch, so this kernel needs no workspace.
 *
 * `bias`                : optional, broadcast over rows -- indexed within the
 *                         row as bias[i], length norm_size.
 * `input_skip_bias_sum` : optional second output; when non-null it receives
 *                         `sum`. Skipped entirely when null.
 * `hip_dtype`           : FLOAT16 or FLOAT32.
 */
HIP_KERNEL_API int hip_skip_rms_norm(
    void* stream,
    const void* input,
    const void* skip,
    const void* gamma,
    const void* bias,              // optional
    void* output,
    void* input_skip_bias_sum,     // optional
    int64_t outer,
    int64_t norm_size,
    float epsilon,
    int hip_dtype);

/* hip_skip_rms_norm with a dtype per tensor (bias shares skip's). Besides the
 * all-equal case, which forwards to hip_skip_rms_norm, the supported
 * combinations are
 *   - input FLOAT32, skip/gamma/output FLOAT16, sum FLOAT32: an fp32 residual
 *     stream in an fp16 model, with the Casts on skip, gamma and output
 *     folded in;
 *   - input/skip/output/sum FLOAT16, gamma FLOAT32: an fp16 residual stream
 *     normalized with an fp32 scale.
 * Pass sum_dtype = input_dtype when input_skip_bias_sum is null. A non-zero
 * round_sum forwards to hip_add_rms_norm. Returns -1 for any other
 * combination. */
HIP_KERNEL_API int hip_skip_rms_norm_mixed(
    void* stream,
    const void* input,
    const void* skip,
    const void* gamma,
    const void* bias,              // optional
    void* output,
    void* input_skip_bias_sum,     // optional
    int64_t outer,
    int64_t norm_size,
    float epsilon,
    int input_dtype,
    int skip_dtype,
    int gamma_dtype,
    int output_dtype,
    int sum_dtype,
    int round_sum);

/* A separate Add followed by hip_rms_norm, in one launch and with the bits of
 * the two: the sum is rounded to sum_dtype before the norm reads it, and the
 * norm adds the squares in hip_rms_norm's order, not in hip_skip_rms_norm's.
 * Arguments and dtype combinations are hip_skip_rms_norm_mixed's. */
HIP_KERNEL_API int hip_add_rms_norm(
    void* stream,
    const void* input,
    const void* skip,
    const void* scale,
    const void* bias,              // optional
    void* output,
    void* sum_out,                 // optional
    int64_t outer,
    int64_t norm_size,
    float epsilon,
    int input_dtype,
    int skip_dtype,
    int scale_dtype,
    int output_dtype,
    int sum_dtype);

/* Most rows a producer quantizes for hip.matmul_nbits_group: a decode row or
 * the rows of a speculative verify call. */
#define HIP_NORM_QUANT_MAX_ROWS 8

/**
 * Shapes for which hip_skip_rms_norm_quant writes its quantized copy: 1 to
 * HIP_NORM_QUANT_MAX_ROWS fp16 rows, 32-element groups, each row laid out as
 * hip_matmul_nbits_quant_act_i8 lays out the rows it quantizes.
 * hip.matmul_nbits_group reads the copy only when this holds, so producer and
 * consumer agree without a flag between them.
 */
static inline int hip_norm_quant_supported(int64_t rows, int64_t norm_size,
                                           int64_t block_size) {
    return rows >= 1 && rows <= HIP_NORM_QUANT_MAX_ROWS && block_size == 32 &&
           norm_size > 0 && norm_size % 32 == 0;
}

/**
 * hip_skip_rms_norm (fp16) that also writes `output` quantized per 32-element
 * group in the layout hip_matmul_nbits_quant_act_i8 produces: a_quant
 * receives norm_size int8 values, a_scale norm_size / 32 floats. The values
 * quantized are the fp16-rounded outputs, so the copy is bit-identical to
 * running hip_matmul_nbits_quant_act_i8 on `output`, and `output` itself is
 * what hip_skip_rms_norm writes for the same row. Requires
 * hip_norm_quant_supported(outer, norm_size, 32).
 */
HIP_KERNEL_API int hip_skip_rms_norm_quant(
    void* stream,
    const void* input,
    const void* skip,
    const void* gamma,
    const void* bias,              // optional
    void* output,
    void* input_skip_bias_sum,     // optional
    int64_t outer,
    int64_t norm_size,
    float epsilon,
    void* a_quant,
    void* a_scale);

/* =========================================================================
 * Range (1-D sequence generation)
 * =========================================================================
 *
 * Writes output[i] = start + i * delta for i in [0, output_num_elements).
 *
 * start, limit, delta are scalar pointers in device memory (limit is accepted
 * for interface symmetry and runtime validation; the kernel only needs start
 * and delta once output_num_elements is known).
 *
 * Parameters:
 *   stream              - hipStream_t cast to void*
 *   start               - GPU pointer to scalar start
 *   limit               - GPU pointer to scalar limit
 *   delta               - GPU pointer to scalar delta
 *   output              - GPU pointer to output tensor
 *   output_num_elements - total output elements
 *   hip_dtype           - element type (hip_dtype_t value)
 *   device_error_flag   - GPU pointer to int error flag (nullable)
 *
 * Supported types: HIP_DTYPE_INT16, HIP_DTYPE_INT32, HIP_DTYPE_INT64,
 *                  HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT64
 * Returns: 0 on success, non-zero on failure
 */
HIP_KERNEL_API int hip_range(
    void* stream,
    const void* start,
    const void* limit,
    const void* delta,
    void* output,
    int64_t output_num_elements,
    int64_t hip_dtype,
    void* device_error_flag);

/* =========================================================================
 * Transpose (Generic N-D Permutation)
 * =========================================================================
 *
 * Permutes the dimensions of `input` according to `perm` and writes the
 * result to `output`.  Implements full ONNX Transpose semantics: any valid
 * permutation of [0, rank) is supported.  For each output linear index i:
 *   - decompose i into output coordinates using output shape derived from
 *     input_shape[perm[k]];
 *   - map to input coordinates via the supplied `perm`;
 *   - linearize using the row-major strides of input_shape and copy.
 *
 * Parameters:
 *   stream             - hipStream_t cast to void*
 *   input              - GPU pointer to source tensor (contiguous, row-major)
 *   output             - GPU pointer to destination tensor (contiguous,
 *                        row-major after permutation)
 *   rank               - number of dimensions (must be in [1, 8])
 *   input_shape        - host pointer to int64_t[rank] with the input shape
 *   perm               - host pointer to int64_t[rank] permutation; output
 *                        dim i corresponds to input dim perm[i]
 *   num_elements       - total elements in the tensor (product of input_shape)
 *   element_size_bytes - 1, 2, 4, or 8 (selects the typed memcpy kernel)
 *
 * Returns: 0 on success, non-zero hipError_t / -1 on failure.
 */
HIP_KERNEL_API int hip_transpose(
    void* stream,
    const void* input,
    void* output,
    int64_t rank,
    const int64_t* input_shape,
    const int64_t* perm,
    int64_t num_elements,
    int element_size_bytes);

/*
 * hip_transpose_2d_tiled: coalesced LDS-tiled fast path for a *batched
 * last-two-dim* transpose of 1/2/4/8-byte elements (transpose is pure data
 * movement, so it is dtype-agnostic given the element width). Each of `batch`
 * slices transposes a row-major [rows x cols] matrix into [cols x rows].
 *
 * Returns 0 on success, 1 if the config is declined -- unsupported element
 * width or batch > gridDim.z limit -- (caller falls back to the generic
 * hip_transpose), or a hipError_t / -1 on failure.
 */
HIP_KERNEL_API int hip_transpose_2d_tiled(
    void* stream,
    const void* input,
    void* output,
    int64_t batch,
    int64_t rows,
    int64_t cols,
    int element_size_bytes);

/* =========================================================================
 * MatMulNBits (Fused Dequant + MatMul)
 * =========================================================================
 *
 * Computes Y = A @ dequant(B)^T + bias, where B holds packed quantized
 * weights.  Supports bits=4 (packed nibbles), bits=8 (1 byte per weight),
 * bits=3 (custom continuous-bitstream packing, exploratory), and bits=2
 * (4 values per byte, LSB-first — same layout as ONNX MatMulNBits since 2
 * divides 8 evenly); other widths return an error.
 *
 * Dequantization (per-block): dequant = (quant_val - zero_point) * scale
 * For 4-bit: lower nibble = first value, upper nibble = second.
 *            Default zero_point = 8 (when zero_points is NULL).
 * For 8-bit: B is unpacked uint8 of shape [N, K]; zero_points (when
 *            provided) is uint8 [N, k_blocks]; default zero_point = 128.
 * For 2-bit: 4 values per byte, LSB-first (value k occupies bits [2k, 2k+2)
 *            of row n's byte stream), [N, ceil(K*2/8)] bytes. Because 2
 *            divides 8, this equals the ONNX MatMulNBits blockwise layout.
 *            zero_points (when provided) is uint8 [N, k_blocks] (not
 *            bit-packed); default zero_point = 2. Same three dispatch paths
 *            as bits=3.
 * For 3-bit: NOT an ONNX MatMulNBits convention — B is a continuous
 *            per-row 3-bit bitstream, [N, ceil(K*3/8)] bytes; value k
 *            occupies bits [3k, 3k+3) of row n, LSB-first. zero_points
 *            (when provided) is uint8 [N, k_blocks] (not bit-packed);
 *            default zero_point = 4. Three dispatch paths (mirrors
 *            bits=8): an autotuned WMMA fast path for M >= 16 (batch=1,
 *            K % 32 == 0, block_size % 32 == 0 and >= 32) with the 3-bit
 *            stream decoded inline in the K-loop (no separate dequant
 *            buffer — every 8-value chunk packs into exactly 3 bytes, so
 *            the decode never crosses a byte boundary); an autotuned GEMV
 *            for decode/small-M (block_size a power of two >= 32, K % 32
 *            == 0); and a naive per-element fallback for anything else.
 *
 * Parameters:
 *   stream             - hipStream_t cast to void*
 *   A                  - GPU [batch, M, K]
 *   B                  - GPU packed weights:
 *                          bits=4: [N, k_blocks, blob_size] uint8 packed int4
 *                          bits=8: [N, K] uint8 (no packing)
 *                          bits=3: [N, ceil(K*3/8)] uint8, continuous 3-bit
 *                                  bitstream per row (see above)
 *   scales             - GPU [N, k_blocks] (same type as A)
 *   zero_points        - GPU [N, k_blocks] uint8 (nullable; default zp=8
 *                        for bits=4, zp=128 for bits=8, zp=4 for bits=3)
 *   bias               - GPU [N] (nullable, same type as A)
 *   output             - GPU [batch, M, N]
 *   M                  - rows per batch
 *   N                  - output columns
 *   K                  - inner dimension
 *   batch_count        - number of batches
 *   bits               - quantization bit-width (2, 3, 4, or 8)
 *   block_size         - quantization block size (e.g. 32)
 *   element_size_bytes - 2 for fp16, 4 for fp32
 *
 * Returns: 0 on success, non-zero on failure
 */
HIP_KERNEL_API int hip_matmul_nbits(
    void* stream,
    const void* A,
    const void* B,
    const void* scales,
    const void* zero_points,
    const void* bias,
    void* output,
    int64_t M, int64_t N, int64_t K,
    int64_t batch_count,
    int64_t bits,
    int64_t block_size,
    int64_t element_size_bytes,
    int64_t zp_elem_size,    // 1=uint8 packed nibbles, 2=fp16
    // Optional pre-unpacked zero_points buffers (matmul_nbits.cpp pointer-keyed
    // cache). When non-null, the kernel skips its own unpack/convert kernel
    // launches and reads from these directly. zp_u8 must be valid whenever
    // zero_points is non-null and zp_elem_size==1; zp_fp16 is only consumed
    // by the WMMA / col-major-GEMV (M>1) paths and may be null otherwise.
    const void* pre_unpacked_zp_u8,
    const void* pre_unpacked_zp_fp16);

typedef struct {
    void* context;
    void* (*acquire)(void* context, size_t bytes, int required);
} HipMatmulNbitsWorkspace;

// Tuning and dispatch share one dequant buffer. The callback is used only
// during this call. Tuning can skip candidates when optional scratch is absent.
HIP_KERNEL_API int hip_matmul_nbits_with_workspace(
    void* stream, const void* A, const void* B, const void* scales,
    const void* zero_points, const void* bias, void* output,
    int64_t M, int64_t N, int64_t K, int64_t batch_count, int64_t bits,
    int64_t block_size, int64_t element_size_bytes, int64_t zp_elem_size,
    const void* pre_unpacked_zp_u8, const void* pre_unpacked_zp_fp16,
    const HipMatmulNbitsWorkspace* workspace);

// Bitsandbytes FP4/NF4 dequant. Writes row-major [N, K] f32.
// quant_type 0 is FP4 and 1 is NF4. Even indices read the high nibble.
HIP_KERNEL_API int hip_dequant_bnb4(
    void* stream,
    const void* packed,
    const void* absmax,
    void* output,
    int64_t n,
    int64_t k,
    int64_t block_size,
    int64_t quant_type);

/* Hands the session's matmul_autotune_mode option ("lookup" resolves the
 * offline LUT, "online" always sweeps; null when absent) to the autotune.
 * Precedence is HIPDNN_MATMUL_AUTOTUNE_MODE > provider_mode > lookup. The mode
 * is process-wide and latched by the first call, so a later session gets the
 * one in force; calling this at all is optional. */
HIP_KERNEL_API void hip_matmul_nbits_autotune_set_mode(const char* provider_mode);

/* Ragged expert-batch int4 WMMA for QMoE prefill.
 *
 * A/output store the expert slices back-to-back in routing order, so slice e
 * starts at row expert_row_offsets[e] and holds expert_counts[e] valid rows.
 * That keeps the buffers at valid_rows rows instead of num_experts*max_m.
 * B/scales are contiguous expert-major tensors. One launch covers every expert
 * and skips empty/invalid row tiles on device; max_m is only the host-side
 * upper bound on any single expert_counts entry and sizes grid.y. The tile
 * comes from the shape alone: wide-N (FC1) takes 32x64, while dense or long-K
 * slices take 64x64 where K and N divide it. valid_rows is the sum of
 * expert_counts and lets the selector account for ragged density.
 */
HIP_KERNEL_API int hip_matmul_nbits_grouped_wmma(
    void* stream,
    const void* A,
    const void* B,
    const void* scales,
    const void* expert_counts,
    const void* expert_row_offsets,
    void* output,
    int64_t max_m,
    int64_t valid_rows,
    int64_t num_experts,
    int64_t N,
    int64_t K,
    int64_t bits,
    int64_t block_size,
    int64_t element_size_bytes);

/* int4 x fp16 GEMM over a ragged batch of expert row slices (MoE prefill),
 * fp16 activations and fp32 accumulation. Streams each weight once straight
 * into WMMA fragments instead of staging it through LDS, which is what bounds
 * the general WMMA tile at small M. One launch covers every expert, driven by
 * a device-side row-tile list so nothing is read back.
 *   A / output         : fp16 rows packed back-to-back in expert order; expert
 *                        e's rows start at expert_row_offsets[e] (int32,
 *                        device). A is [rows, K], output [rows, N].
 *   a_row_ids          : nullptr, or int32 [rows] (device): grouped row r then
 *                        reads row a_row_ids[r] of A, so the expert rows are
 *                        gathered from A (e.g. the token rows of a MoE input)
 *                        without staging them.
 *   B, scales          : expert-major MatMulNBits layout
 *                        ([E, N, ceil(K/2)] packed, fp16 [E, N, ceil(K/bs)])
 *   zero_points        : nullptr for symmetric (zp = 8); with zp_packed_u4 != 0
 *                        the packed uint8 tensor [E, N, ceil(ceil(K/bs)/2)],
 *                        otherwise fp16 [E, N, ceil(K/bs)]. Both give
 *                        bit-identical results.
 *   bias               : fp16 [E, N] or nullptr
 *   row_tiles          : int32 [max_row_tiles][3] = (expert, row0, rows) with
 *                        rows <= tile_rows (hip_qmoe_build_row_tile_classes)
 *   num_row_tiles      : int32 device scalar, valid entries of row_tiles
 *   max_row_tiles      : host-side upper bound on *num_row_tiles (grid size)
 *   tile_rows          : tile height the list was built with; cfg < 0 picks
 *                        the default config for it, and a cfg whose row tile
 *                        is shorter returns -1.
 * Requires wave32 WMMA, bits == 4, fp16, K % 32 == 0, power-of-two
 * block_size >= 32 and K small enough for one workgroup per column tile
 * (default configs: K <= 9216 for tile_rows <= 32, K <= 5120 above); returns
 * -1 otherwise. */
HIP_KERNEL_API int hip_matmul_nbits_wmma_smallm_grouped(
    void* stream, int cfg, const void* A, const void* a_row_ids,
    const void* B, const void* scales, const void* zero_points,
    int zp_packed_u4, const void* bias, const void* expert_row_offsets,
    const void* row_tiles, const void* num_row_tiles, void* output,
    int64_t max_row_tiles, int64_t tile_rows, int64_t N, int64_t K,
    int64_t bits, int64_t block_size, int64_t element_size_bytes);

/* 1 when hip_matmul_nbits_wmma_smallm_grouped accepts this shape and tile
 * height (same cfg rule), else 0. Lets a caller commit to the device-side
 * grouped flow before issuing any of it. */
HIP_KERNEL_API int hip_matmul_nbits_wmma_smallm_grouped_supported(
    int cfg, int64_t tile_rows, int64_t N, int64_t K, int64_t bits,
    int64_t block_size, int64_t element_size_bytes);

/* Dense int4 MatMulNBits of a few rows on the direct-B WMMA core of
 * hip_matmul_nbits_wmma_smallm_grouped: C[M, N] = A[M, K] @ dequant(B)^T
 * (+ bias[N]), fp16, every row tile reading the weight once.
 *   B           : packed uint4 [N, num_groups_k * (block_size / 2)] bytes
 *   scales      : fp16 [N, num_groups_k]
 *   zero_points : nullptr (symmetric 8), fp16 [N, num_groups_k], or with
 *                 zp_packed_u4 the MatMulNBits nibble layout
 *                 [N, ceil(num_groups_k / 2)] bytes
 * cfg < 0 takes the built-in choice for this shape. K % 32 == 0, power-of-two
 * block_size >= 32, wave32. Returns 0, a hipError_t, or -1 when the shape or
 * config cannot run here. */
HIP_KERNEL_API int hip_matmul_nbits_wmma_smallm(
    void* stream, int cfg, const void* A, const void* B, const void* scales,
    const void* zero_points, int zp_packed_u4, const void* bias, void* C,
    int64_t M, int64_t N, int64_t K, int64_t block_size);

/* Number of configs hip_matmul_nbits_wmma_smallm accepts (0 <= cfg < count). */
HIP_KERNEL_API int hip_matmul_nbits_wmma_smallm_config_count(void);

/* 1 when hip_matmul_nbits serves this int4 shape with
 * hip_matmul_nbits_wmma_smallm (row window and HIPDNN_EP_MATMUL_WMMA_SMALLM*
 * switches included), else 0. 0 as well while HIPDNN_MATMUL_NBITS_WMMA_CFG
 * pins an LDS-staged WMMA config. */
HIP_KERNEL_API int hip_matmul_nbits_wmma_smallm_claims(
    int64_t M, int64_t N, int64_t K, int64_t bits, int64_t block_size,
    int64_t element_size_bytes);

/* Row tile height of hip_matmul_nbits_wmma_tiled_grouped. */
#define HIP_MATMUL_NBITS_TILED_GROUPED_ROWS 128

/* Same contract as hip_matmul_nbits_wmma_smallm_grouped, for tall row tiles of
 * symmetric (zp = 8) weights: each tile slot runs the LDS-staged MatMulNBits
 * WMMA tile, which reads an expert's weights once per
 * HIP_MATMUL_NBITS_TILED_GROUPED_ROWS rows at full Matrix Core rate. Use it
 * for experts with many rows; the direct-B kernel wins below that.
 *   row_tiles : built with HIP_MATMUL_NBITS_TILED_GROUPED_ROWS-row tiles
 * Requires wave32 WMMA, bits == 4, fp16, K % 32 == 0 and a power-of-two
 * block_size >= 32; returns -1 otherwise. */
HIP_KERNEL_API int hip_matmul_nbits_wmma_tiled_grouped(
    void* stream, const void* A, const void* a_row_ids, const void* B,
    const void* scales, const void* bias, const void* expert_row_offsets,
    const void* row_tiles, const void* num_row_tiles, void* output,
    int64_t max_row_tiles, int64_t N,
    int64_t K, int64_t bits, int64_t block_size, int64_t element_size_bytes);

/* 1 when hip_matmul_nbits_wmma_tiled_grouped accepts this shape, else 0. */
HIP_KERNEL_API int hip_matmul_nbits_wmma_tiled_grouped_supported(
    int64_t N, int64_t K, int64_t bits, int64_t block_size,
    int64_t element_size_bytes);

/* W4A8 integer-dot-product (dp4a) GEMV for a single decode row (M==1).
 * Dynamically quantizes the fp16 activation row to per-group int8 (into
 * caller-owned scratch) and runs a `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`)
 * GEMV, replacing the dequant-ALU-bound fp path. Requires bits==4, K%32==0.
 * M > 1 blocks rows so the packed weight is read (and unpacked) once for the
 * whole tile, which is what a speculative verify pass needs.
 *   A          : fp16 activations [M, K]  (batch==1, row-major)
 *   B          : packed int4 weights  [N, K/2]
 *   scales     : fp16 [N, ceil(K/block_size)]
 *   zp_u8      : pre-unpacked uint8 zero points [N, ceil(K/block_size)] or
 *                nullptr for the symmetric (default zp=8) path
 *   out        : fp16 [M, N]
 *   a_qb_scratch    : >= M*K bytes (int8), caller/session-owned
 *   a_scale_scratch : >= M*ceil(K/block_size) floats, caller/session-owned
 * Returns a hipError_t (hipSuccess on success); hipErrorInvalidValue if K%32.
 */
HIP_KERNEL_API int hip_matmul_nbits_dp4a(
    void* stream,
    const void* A, const void* B, const void* scales, const void* zp_u8,
    const void* bias, void* out,
    int64_t M, int64_t N, int64_t K, int64_t block_size,
    void* a_qb_scratch, void* a_scale_scratch);

/** Same as hip_matmul_nbits_dp4a with fp16 zero points [N, ceil(K/block_size)]. */
HIP_KERNEL_API int hip_matmul_nbits_dp4a_f16zp(
    void* stream,
    const void* A, const void* B, const void* scales, const void* zp_fp16,
    const void* bias, void* out,
    int64_t M, int64_t N, int64_t K, int64_t block_size,
    void* a_qb_scratch, void* a_scale_scratch);

/**
 * Single-row (M == 1) fp16 int4 GEMV for short K, without activation
 * quantization.
 *   A      : fp16 activations [K]
 *   B      : packed int4 weights [N, K/2]
 *   scales : fp16 [N, ceil(K / block_size)]
 *   zp_u8  : pre-unpacked uint8 zero points [N, ceil(K / block_size)] or
 *            nullptr (symmetric, zero point 8)
 *   bias   : fp16 [N] or nullptr
 *   out    : fp16 [N]
 * Returns hipSuccess, hipErrorInvalidValue when the shape is not served
 * (K % 32 != 0, K > 512, block_size not a power of two >= 32 dividing K), or
 * hipErrorNotSupported when disabled with HIPDNN_EP_MATMUL_M1_SMALLK=0.
 */
HIP_KERNEL_API int hip_matmul_nbits_m1_smallk(
    void* stream,
    const void* A, const void* B, const void* scales, const void* zp_u8,
    const void* bias, void* out,
    int64_t N, int64_t K, int64_t block_size);

/**
 * hip_matmul_nbits_m1_smallk over heads * n output columns where each head's
 * n columns read their own activation row (MLA's per-head v_b projection).
 *   A      : fp16, head h's row of K at A + h * lda
 *   B      : packed int4 weights [heads * n, K/2]
 *   scales : fp16 [heads * n, K / block_size]
 *   zp_u8  : unpacked uint8 zero points of the same shape, or nullptr (8)
 *   out    : fp16 [heads * n]
 * Same K and block_size limits as hip_matmul_nbits_m1_smallk, and n must be a
 * multiple of 16. Ignores HIPDNN_EP_MATMUL_M1_SMALLK. Returns hipSuccess or
 * hipErrorInvalidValue when the shape is not served.
 */
HIP_KERNEL_API int hip_matmul_nbits_m1_smallk_heads(
    void* stream,
    const void* A, int64_t lda, const void* B, const void* scales,
    const void* zp_u8, void* out,
    int64_t heads, int64_t n, int64_t K, int64_t block_size);

/**
 * MLA query absorb on an int4 MatMulNBits weight: for each head h,
 *   out[h, :K]      = x[h, :rows] @ W[h * rows : (h + 1) * rows, :]
 *   out[h, K : K+R] = x[h, rows : rows + R]
 * The product runs over W's rows, across its quantization blocks.
 *   x      : fp16, head h's rows + R values at x + h * ldx
 *   W      : packed int4 [heads * rows, K/2], blocks along K
 *   scales : fp16 [heads * rows, K / block_size]
 *   zp_u8  : unpacked uint8 zero points of the same shape, or nullptr (8)
 *   out    : fp16, head h's K + R values at out + h * ldo
 * Needs rows <= 512, K % 32 == 0 and a power-of-two block_size >= 32 that
 * divides K. Returns hipSuccess or hipErrorInvalidValue when the shape is not
 * served.
 */
HIP_KERNEL_API int hip_mla_absorb_q_int4(
    void* stream,
    const void* x, int64_t ldx, const void* W, const void* scales,
    const void* zp_u8, void* out, int64_t ldo,
    int64_t heads, int64_t rows, int64_t K, int64_t R, int64_t block_size);

/**
 * Per-group int8 quantization of fp16 activations into the deinterleaved
 * layout hip_matmul_nbits_dp4a and hip_matmul_nbits_dp4a_group consume.
 *   A : fp16 [M, K], K % 32 == 0
 *   a_qb_scratch    : >= M*K bytes
 *   a_scale_scratch : >= M*ceil(K/block_size) floats
 */
HIP_KERNEL_API int hip_matmul_nbits_quant_act_i8(
    void* stream, const void* A, int64_t M, int64_t K, int64_t block_size,
    void* a_qb_scratch, void* a_scale_scratch);

#define HIP_MATMUL_GROUP_MAX_SEGMENTS 4
/* out[s] = A @ W_s^T for every segment. */
#define HIP_MATMUL_GROUP_EPI_CONCAT 0
/* Two equal-N segments (gate, up): out[0] = silu(A @ W_0^T) * (A @ W_1^T). */
#define HIP_MATMUL_GROUP_EPI_SILU_MUL 1

/**
 * Grouped W4A8 dp4a GEMV for one activation row (M == 1): up to
 * HIP_MATMUL_GROUP_MAX_SEGMENTS int4 weights (no bias) that share A, in one
 * launch. With quantize_a != 0 the row is quantized into the scratch first;
 * with quantize_a == 0 the scratch must already hold
 * hip_matmul_nbits_quant_act_i8's output for A.
 *   B[s]      : packed int4 [N[s], K/2]
 *   scales[s] : fp16 [N[s], ceil(K/block_size)]
 *   zp_u8     : nullptr (symmetric, zero point 8), or per segment the
 *               unpacked uint8 zero points [N[s], ceil(K/block_size)]; every
 *               segment must then have one
 *   out[s]    : fp16 [N[s]] (SiLU epilogue: out[0] only)
 *   block_size: a power of two >= 32 that divides K
 * Returns a hipError_t; hipErrorInvalidValue for an unsupported group.
 */
HIP_KERNEL_API int hip_matmul_nbits_dp4a_group(
    void* stream, const void* A, int nseg, const void* const* B,
    const void* const* scales, const void* const* zp_u8, void* const* out,
    const int64_t* N, int64_t K, int64_t block_size, int epilogue,
    int quantize_a, void* a_qb_scratch, void* a_scale_scratch);

/** Same as hip_matmul_nbits_dp4a_group with fp16 zero points [N[s], ceil(K/block_size)]. */
HIP_KERNEL_API int hip_matmul_nbits_dp4a_group_f16zp(
    void* stream, const void* A, int nseg, const void* const* B,
    const void* const* scales, const void* const* zp_fp16, void* const* out,
    const int64_t* N, int64_t K, int64_t block_size, int epilogue,
    int quantize_a, void* a_qb_scratch, void* a_scale_scratch);

/**
 * hip_matmul_nbits_dp4a_group for 2..8 activation rows, the rows of a
 * speculative verify call: one quantization of the M rows into the scratch
 * and one launch for every segment. In lookup mode a segment's output is bit
 * for bit what hip_matmul_nbits_dp4a gives for it alone (the same block size,
 * so the same summation order); with HIP_MATMUL_GROUP_EPI_SILU_MUL out[0] is
 * hip_matmul_nbits_silu_mul of those two outputs.
 *   A         : fp16 [M, K]
 *   out[s]    : fp16 [M, N[s]] (SiLU epilogue: out[0] only)
 *   epilogue  : as for hip_matmul_nbits_dp4a_group
 *   a_qb_scratch    : >= M*K bytes
 *   a_scale_scratch : >= M*K/block_size floats
 * With quantize_a == 0 the scratch must already hold
 * hip_matmul_nbits_quant_act_i8's output for the M rows of A.
 * B, scales, zp_u8, N, K and block_size as for hip_matmul_nbits_dp4a_group.
 * Returns a hipError_t; hipErrorInvalidValue for a group
 * hip_matmul_nbits_dp4a_group_rows_supported refuses.
 */
HIP_KERNEL_API int hip_matmul_nbits_dp4a_group_rows(
    void* stream, const void* A, int64_t M, int nseg, const void* const* B,
    const void* const* scales, const void* const* zp_u8, void* const* out,
    const int64_t* N, int64_t K, int64_t block_size, int epilogue,
    int quantize_a, void* a_qb_scratch, void* a_scale_scratch);

/** Same as hip_matmul_nbits_dp4a_group_rows with fp16 zero points [N[s], ceil(K/block_size)]. */
HIP_KERNEL_API int hip_matmul_nbits_dp4a_group_rows_f16zp(
    void* stream, const void* A, int64_t M, int nseg, const void* const* B,
    const void* const* scales, const void* const* zp_fp16, void* const* out,
    const int64_t* N, int64_t K, int64_t block_size, int epilogue,
    int quantize_a, void* a_qb_scratch, void* a_scale_scratch);

/* 1 when hip_matmul_nbits_dp4a_group_rows takes this shape, else 0: 2..8
 * rows, K a multiple of 32 and of a power-of-two block_size >= 32, and K past
 * the range where hip_matmul_nbits_dp4a runs its column-per-thread kernel. */
HIP_KERNEL_API int hip_matmul_nbits_dp4a_group_rows_supported(
    int64_t M, int64_t K, int64_t block_size);

/** out[i] = silu(gate[i]) * up[i], fp16, n elements. `out` may be `gate`. */
HIP_KERNEL_API int hip_matmul_nbits_silu_mul(void* stream, const void* gate,
                                             const void* up, void* out,
                                             int64_t n);

/* Stand-alone launchers for the zero_points unpack/convert kernels, used by
 * the asym matmul_nbits cache in lib/Runtime/real/matmul_nbits.cpp.
 *
 *   zp_packed: GPU [N, ceil(K/block_size/2)] packed nibbles
 *   dst_*:     GPU output buffer, caller-allocated
 *   N:         output rows
 *   groups_k:  K / block_size (round-up)
 */
HIP_KERNEL_API void hip_matmul_nbits_unpack_zp_u8(
    void* stream, const void* zp_packed, void* dst_u8, int N, int groups_k);
/* Same as above but for the bits=2 packing (4 group zero_points per byte,
 * [N, ceil(groups_k/4)] packed input). */
HIP_KERNEL_API void hip_matmul_nbits_unpack_zp_u8_2bit(
    void* stream, const void* zp_packed, void* dst_u8, int N, int groups_k);
/* Same as above but for the bits=3 packing (continuous per-row 3-bit stream,
 * [N, ceil(groups_k*3/8)] packed input). */
HIP_KERNEL_API void hip_matmul_nbits_unpack_zp_u8_3bit(
    void* stream, const void* zp_packed, void* dst_u8, int N, int groups_k);
HIP_KERNEL_API void hip_matmul_nbits_convert_zp_fp16(
    void* stream, const void* zp_packed, void* dst_fp16, int N, int groups_k);

/* Flat fp32 -> fp16 cast for a MatMulNBits `scales` buffer ([N, num_groups_k],
 * n_elems = N * num_groups_k). Every dequant path reads `scales` as raw fp16;
 * a fp32 scales buffer (ONNX MatMulNBits allows either dtype) must be
 * converted once before use -- see lib/Runtime/real/matmul_nbits.cpp's
 * lookup_or_convert_scale_fp16. */
HIP_KERNEL_API void hip_matmul_nbits_convert_scale_fp32_to_fp16(
    void* stream, const void* scale_fp32, void* scale_fp16_out,
    int64_t n_elems);

/* Dequantize a full packed int4 weight matrix into row-major fp16 [N, K].
 * Used by the CDNA/wave64 prefill fast path (no WMMA): dequantize B once
 * (weights are constant) then run a hipBLASLt fp16 GEMM. scales_fp16 and
 * zeros_fp16 are fp16 [N, ceil(K/group_size)]; zeros_fp16 may be null (ONNX
 * 4-bit default zero-point 8). */
HIP_KERNEL_API void hip_matmul_nbits_dequant_b_fp16(
    void* stream, const void* B_packed, const void* scales_fp16,
    const void* zeros_fp16, void* B_fp16_out, int N, int K, int group_size);

/* -------------------------------------------------------------------------
 * int4 row-stride padding and stride-aware WMMA dispatch.
 *
 * hip_matmul_nbits_u4_padrow_bytes: allocation size for the padded weight
 *   buffer (N rows of K/2 + 128 bytes).
 *
 * hip_matmul_nbits_u4_prepack_padrow: copy B into dst with the padded stride.
 *   Source row stride is K/2, so the caller must have established that
 *   group_size divides K; dst needs padrow_bytes(N, K) bytes.
 *
 * hip_matmul_nbits_u4_wmma_stride: fused int4 WMMA prefill against a B whose
 *   row stride may be padded. b_row_bytes == 0 means the arrival stride.
 *   Non-zero restricts the autotune to fused configs (the separate-dequant
 *   pass has no stride argument) and keys the cache with the stride, so the
 *   winner reflects the layout actually in use. Returns -1 when no fused
 *   config is eligible, leaving the caller to use the arrival-layout path.
 * ------------------------------------------------------------------------- */
HIP_KERNEL_API size_t hip_matmul_nbits_u4_padrow_bytes(int N, int K);

HIP_KERNEL_API int hip_matmul_nbits_u4_prepack_padrow(
    void* stream, const void* B, void* dst, int N, int K);

HIP_KERNEL_API int hip_matmul_nbits_u4_wmma_stride(
    void* stream, int cfg, int M, int N, int K, int group_size,
    const void* A, int lda, const void* B, const void* scales,
    const void* zeros, void* C, int ldc, int b_row_bytes);

/* The WMMA config table (kWmmaConfigs) as forced-config tests and offline
 * measurements see it. hip_matmul_nbits_u4_wmma_config_desc fills `out` for
 * config `cfg` (0 <= cfg < hip_matmul_nbits_u4_wmma_config_count()) and
 * returns 0, else -1. hip_matmul_nbits_u4_wmma_run_config is
 * hip_matmul_nbits_u4_wmma_stride with config `cfg` and no other: it returns
 * -2 and launches nothing when `cfg` is not a fused config that serves this
 * N, K and group_size, or the device is not gfx1151 or gfx1201, instead of
 * substituting the tuned one. hip_matmul_nbits_u4_wmma_ext_device returns 1
 * when the current device runs the extended entries (gfx1151 and gfx1201,
 * where they were measured), else 0; elsewhere no path selects or launches
 * one. */
typedef struct HipMatmulNBitsWmmaConfigDesc {
    int bm, bn, wt_m, wt_n, bk, swizzle_n;
    int fused;   /* 1: dequant fused into the WMMA kernel */
    int ext;     /* 1: a WMMA_EXT_CONFIGS entry */
    int variant; /* its pipeline options (WmmaConfig::variant) */
} HipMatmulNBitsWmmaConfigDesc;

HIP_KERNEL_API int hip_matmul_nbits_u4_wmma_config_count(void);
HIP_KERNEL_API int hip_matmul_nbits_u4_wmma_config_desc(
    int cfg, HipMatmulNBitsWmmaConfigDesc* out);
HIP_KERNEL_API int hip_matmul_nbits_u4_wmma_ext_device(void);
/* Offline LUT sweeps only: a nonzero `enable` makes the WMMA tuner time the
 * extended entries even though the linked table names none, which is how their
 * rows are measured. It has no effect on a device other than gfx1151.
 * Production dispatch never calls it. */
HIP_KERNEL_API void hip_matmul_nbits_u4_wmma_sweep_extended(int enable);
HIP_KERNEL_API int hip_matmul_nbits_u4_wmma_run_config(
    void* stream, int cfg, int M, int N, int K, int group_size,
    const void* A, int lda, const void* B, const void* scales,
    const void* zeros, void* C, int ldc, int b_row_bytes);

/* hip_matmul_nbits_u4_wmma_padrow: fused int4 WMMA prefill against a row-padded
 *   B, repacking B into a single shared scratch on each call. Bounds padded-B
 *   memory to the largest single layer instead of a persistent per-weight copy.
 *   Takes the packed arrival-layout B directly; no caller-side buffer needed.
 *   Returns -1 (use the arrival-layout path) on failure or no fused config. */
HIP_KERNEL_API int hip_matmul_nbits_u4_wmma_padrow(
    void* stream, int cfg, int M, int N, int K, int group_size,
    const void* A, int lda, const void* B, const void* scales,
    const void* zeros, void* C, int ldc);

/* hip_matmul_nbits_u4_hc_pre_mix: int4 MatMulNBits without zero points whose
 *   [M, 4 * hidden] output is the feature gate of a HyperConnectionPreMix,
 *   fused into one WMMA kernel. Writes
 *     output[m, h] = reduction_scale *
 *                    sum_c streams[m, c, h] * sigmoid(A @ W^T)[m, c*hidden + h]
 *   for c in 0..3, with the gate and the sigmoid rounded to fp16 as the
 *   unfused pair stores them. A [M, K], streams [M, 4 * hidden] and output
 *   [M, hidden] are contiguous fp16; B / scales are the MatMulNBits weight,
 *   dequantized into the shared dq+GEMM scratch before the GEMM.
 *   Returns -1 without launching when the shape or device does not fit (wave64,
 *   K % 32 != 0, group_size % 8 != 0, 4 * hidden above the dequant grid limit)
 *   or dequant_scratch is null. After launch, returns 0 on success or the
 *   positive HIP error from the first failed launch. */
HIP_KERNEL_API int hip_matmul_nbits_u4_hc_pre_mix(
    void* stream, int M, int hidden, int K, int group_size, const void* A,
    const void* B, const void* scales, const void* streams, void* output,
    float reduction_scale, void* dequant_scratch);

/* =========================================================================
 * GatherBlockQuantized (com.microsoft)
 * =========================================================================
 *
 * Combined gather + block-wise dequantize. Equivalent to
 *   tmp        = Gather(data, indices, axis=gather_axis)   // raw quantized
 *   output[..] = (decode(tmp[..]) - zp_block[..]) * scale_block[..]
 * computed in one fused kernel: one thread per output element.
 *
 * Storage / packing:
 *   data         - packed quantized weights (uint8 storage). For bits==4,
 *                  two nibbles per byte: low nibble first, high nibble
 *                  second (matches MatMulNBits convention).
 *   bits == 4 + is_signed_data == 1  -> int4   (sign-extend the nibble)
 *   bits == 4 + is_signed_data == 0  -> uint4  (raw nibble in [0,15])
 *   bits == 8 + is_signed_data == 0  -> uint8  (raw byte  in [0,255])
 *   bits == 8 + is_signed_data == 1  -> int8   (signed byte in [-128,127])
 *   is_float8_data == 1              -> float8 e4m3fn, dequantized as
 *                                       decode * scale (zp not applied)
 *
 * scales       - one per (data block) along quantize_axis: same shape as
 *                data except dim quantize_axis is data.shape[qa]/block_size.
 *                A dim of 1 on any other axis broadcasts along that axis.
 *                Type: T2 in {fp32, fp16, bf16}, matches output.
 * zero_points  - same logical shape as scales; same packing as data
 *                (sub-byte for bits==4). May be null; default zp is then
 *                applied to every block (caller-supplied via default_zp).
 *
 * gather_axis / quantize_axis must be normalized to [0, data_rank) by the
 * caller (negatives resolved). For uint8 data the spec requires
 * gather_axis == 0; that constraint is enforced by the host wrapper, not
 * by the kernel.
 *
 * Output rank = indices_rank + (data_rank - 1). Output shape =
 *   data.shape[0:gather_axis] ++ indices.shape ++ data.shape[gather_axis+1:]
 * out_dtype is the element type of `scales` and `output`.
 *
 * Returns: 0 on success, non-zero hipError_t on failure (incl. rank > max).
 */
HIP_KERNEL_API int hip_gather_block_quantized(
    void* stream,
    const void* data,            // packed quantized
    const void* indices,         // int32 or int64
    const void* scales,          // T2 per block
    const void* zero_points,     // packed (nullable)
    void* output,                // T2 dequantized
    const int64_t* data_shape,    int data_rank,
    const int64_t* indices_shape, int indices_rank,
    const int64_t* scales_shape,  int scales_rank,
    const int64_t* output_shape,  int output_rank,
    int bits,                    // 4 or 8
    int block_size,              // power of 2, >= 16
    int gather_axis,             // normalized
    int quantize_axis,           // normalized
    int default_zp,              // applied when zero_points == null
    int is_signed_data,          // 1 if int4 / int8, 0 if uint4 / uint8
    int is_float8_data,          // 1 if float8 e4m3fn
    int indices_is_int64,        // 1 = i64, 0 = i32
    int compact_rows,            // see below
    int out_dtype);              // hip_dtype_t (FLOAT16 / FLOAT32 / BFLOAT16)

/* compact_rows == 1 (gather_axis must be 0): `data` holds only the gathered
 * rows, row k being the row of the k-th index in row-major `indices` order.
 * `data_shape[0]` stays the full table extent, against which indices are
 * range-checked; scales / zero_points are still addressed by the index. */

/* =========================================================================
 * QuantizeLinear / DequantizeLinear
 * =========================================================================
 *
 * quantize:   output = saturate(round(input / scale) + zero_point)
 * dequantize: output = (input - zero_point) * scale
 *
 * output is elementwise the same shape as input, so only input_shape is
 * passed. Granularity is derived from scale_shape together with axis and
 * block_size:
 *   scale_rank == 0, or a single element ..... per-tensor
 *   scale_rank == 1 .......................... per-axis along `axis`
 *   block_size > 0 ........................... blocked along `axis`
 *
 * zero_point is nullable; a null pointer means a zero point of 0 for every
 * block. Its element type is out_dtype for quantize and in_dtype for
 * dequantize.
 *
 * axis must be normalized to [0, input_rank) by the caller.
 *
 * out_dtype fully determines the quantized storage type, including its
 * signedness: the compiler derives it from a MLIR element type that the
 * ONNX importer maps one-to-one (UINT8 -> ui8, INT8 -> i8, UINT16 -> ui16,
 * INT16 -> i16). The ONNX output_dtype attribute is therefore not passed
 * down. A float8 output would break that one-to-one mapping.
 *
 * INT4 / UINT4 breaks it too, since both import as an 8-bit type. Each entry
 * point therefore takes an explicit bit width for its quantized end:
 * out_bits for quantize, in_bits for dequantize.
 *
 * precision exists only on QuantizeLinear per the ONNX spec. The ONNX
 * `saturate` attribute is carried all the way to wrap_quantize_linear but
 * stops there: it only affects float8 targets, and the range clamp for every
 * integer target supported here is unconditional. It would have to be
 * forwarded again if float8 support is added.
 */
HIP_KERNEL_API int hip_qlpnormalization_prepare_params(
    void* stream,
    void* rms_scale,
    int64_t norm_num_elements,
    float norm_scale,
    void* input_scale_device,
    float input_scale,
    void* output_scale_device,
    float output_scale,
    void* input_zp_device,
    uint16_t input_zp,
    void* output_zp_device,
    uint16_t output_zp);

HIP_KERNEL_API int hip_qsigmoid_prepare_params(
    void* stream,
    void* input_scale_device,
    float input_scale,
    void* output_scale_device,
    float output_scale,
    void* input_zp_device,
    uint16_t input_zp,
    void* output_zp_device,
    uint16_t output_zp);

HIP_KERNEL_API int hip_quantize_linear(
    void* stream,
    const void* input,           // high precision
    const void* scale,
    const void* zero_point,      // nullable, same type as output
    void* output,                // quantized; packed when out_bits == 4
    const int64_t* input_shape,  int input_rank,
    const int64_t* scale_shape,  int scale_rank,
    int axis,                    // normalized
    int block_size,              // 0 = not blocked
    int precision,               // TensorProto enum; only 0 (unset) or 1 (FLOAT)
    int in_dtype,                // hip_dtype_t
    int scale_dtype,
    int out_dtype,
    // Value width of output and zero_point: 8 or 16 to agree with out_dtype,
    // or 4 for ONNX INT4/UINT4. At 4 out_dtype supplies only the signedness,
    // zero_point is packed, and only the first ceil(numel/2) bytes of output
    // are written -- two values per byte, low nibble first. input_shape stays
    // logical.
    int out_bits);

HIP_KERNEL_API int hip_dequantize_linear(
    void* stream,
    const void* input,           // quantized; packed when in_bits == 4
    const void* scale,
    const void* zero_point,      // nullable, same type as input
    void* output,                // high precision
    const int64_t* input_shape,  int input_rank,
    const int64_t* scale_shape,  int scale_rank,
    int axis,                    // normalized
    int block_size,              // 0 = not blocked
    int in_dtype,                // hip_dtype_t
    int scale_dtype,
    int out_dtype,
    // Value width of input and zero_point: 8, 16, or 32 to agree with
    // in_dtype, or 4 for ONNX INT4/UINT4. 32 is signed only and has no
    // quantize counterpart, matching ONNX giving DequantizeLinear an int32
    // input but QuantizeLinear no int32 output; it carries a conv or gemm bias
    // quantized at input_scale * weight_scale. At 4 in_dtype supplies only the
    // signedness and both buffers hold ceil(numel/2) bytes, two values per
    // byte, low nibble first, over the flattened row-major sequence.
    // input_shape stays logical.
    int in_bits);

/* =========================================================================
 * QMoE Sub-Kernels
 * =========================================================================
 *
 * Individual kernel launchers for QMoE (Quantized Mixture-of-Experts).
 * These only launch GPU kernels — no memory allocation, no stream sync.
 * The runtime wrapper (wrap_qmoe) orchestrates the expert loop.
 *
 * All functions take element_size_bytes: 2 for fp16, 4 for fp32.
 */

/* Top-k routing: find top-k experts per token from router_probs.
 *   router_probs   - GPU [num_tokens, num_experts]
 *   router_weights - GPU [num_tokens, num_experts] or NULL. When set, the
 *                    selected experts' weights are gathered from it instead
 *                    of the softmax of router_probs.
 *   expert_indices - GPU [num_tokens, k] int32 (output)
 *   expert_weights - GPU [num_tokens, k] (output, same type as probs)
 *   normalize      - 1 to normalize selected weights (sum-to-one)
 */
HIP_KERNEL_API int hip_qmoe_topk_routing(
    void* stream,
    const void* router_probs,
    const void* router_weights,
    void* expert_indices,
    void* expert_weights,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t k,
    int64_t normalize,
    int64_t element_size_bytes);

/* Sigmoid + correction-bias top-k routing.
 *   logits          - GPU [num_tokens, num_experts] fp32 router logits
 *   correction_bias - GPU [num_experts] fp32; selection only
 *   expert_indices  - GPU [num_tokens, k] int32 (output), in descending
 *                     sigmoid + bias order, ties to the lower expert index
 *   expert_weights  - GPU [num_tokens, k] fp16 (output):
 *                     s / (sum_k(s) + norm_eps) * scale (no sum when
 *                     normalize == 0), s = sigmoid(logit) of the selected
 *                     expert
 * Same output layout as hip_qmoe_topk_routing. element_size_bytes is that
 * of expert_weights; only fp16 is supported.
 */
HIP_KERNEL_API int hip_qmoe_sigmoid_bias_routing(
    void* stream,
    const void* logits,
    const void* correction_bias,
    void* expert_indices,
    void* expert_weights,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t k,
    int64_t normalize,
    float scale,
    float norm_eps,
    int64_t element_size_bytes);

/* Gather rows: gathered[i,:] = input[token_ids[i],:]
 *   token_ids - GPU [count] int32
 */
HIP_KERNEL_API int hip_qmoe_gather_tokens(
    void* stream,
    const void* input,
    void* gathered,
    const void* token_ids,
    int64_t width,
    int64_t count,
    int64_t element_size_bytes);

/* In-place bias: data[i,j] += bias[j]
 *   No-op if bias is NULL.
 */
HIP_KERNEL_API int hip_qmoe_add_bias(
    void* stream,
    void* data,
    const void* bias,
    int64_t n,
    int64_t width,
    int64_t element_size_bytes);

/* SwiGLU activation (fused, swiglu_fusion=1):
 *   input  [n, 2*inter_size] -> output [n, inter_size]
 *   G = min(gate, limit)
 *   L = clamp(linear, -limit, limit)
 *   out = G * sigmoid(alpha*G) * (L + beta)
 *
 * row_scale (fp32 [n], may be null): row r is stored as out / row_scale[r],
 * a power of two that keeps the row within fp16 range (1 for ordinary rows).
 * Pass the same buffer to hip_qmoe_reduce_sorted_pairs. With null, rows are
 * stored unscaled.
 */
HIP_KERNEL_API int hip_qmoe_swiglu(
    void* stream,
    const void* input,
    void* output,
    void* row_scale,
    int64_t n,
    int64_t inter_size,
    float alpha,
    float beta,
    float limit,
    int64_t element_size_bytes);

/* GeGLU activation (interleaved gate/up pairs):
 *   input  [n, 2*inter_size] -> output [n, inter_size]
 *   out = GELU_tanh(gate) * up
 * Alpha, beta and limit are retained in the signature for ABI compatibility.
 */
HIP_KERNEL_API int hip_qmoe_geglu(
    void* stream,
    const void* input,
    void* output,
    int64_t n,
    int64_t inter_size,
    float alpha,
    float beta,
    float limit,
    int64_t element_size_bytes);

/* Weighted scatter-add: output[token_ids[i],:] += weights[i] * expert_out[i,:]
 *   token_ids - GPU [count] int32
 *   weights   - GPU [count] (same type as output)
 */
HIP_KERNEL_API int hip_qmoe_scatter_add(
    void* stream,
    void* output,
    const void* expert_out,
    const void* token_ids,
    const void* weights,
    int64_t width,
    int64_t count,
    int64_t element_size_bytes);

/* GPU-side expert bucketing (Phase 2 foundation).
 *
 * Reorders (expert_indices, expert_weights) into per-expert contiguous slices
 * on the device, eliminating the D2H + hipStreamSynchronize that the host
 * bucket loop would otherwise need. Outputs the per-expert count and exclusive
 * prefix-sum offsets; downstream per-expert dispatch can read these directly
 * via device pointers (or as a tiny D2H of just the counts when needed).
 *
 *   expert_indices   - GPU [num_tokens * k] int32 (input from topk_routing)
 *   expert_weights   - GPU [num_tokens * k] fp16  (input from topk_routing)
 *   expert_counts    - GPU [num_experts]      int32 (output)
 *   expert_offsets   - GPU [num_experts + 1]  int32 (output, exclusive scan)
 *   sorted_token_ids - GPU [num_tokens * k]   int32 (output, grouped by eid;
 *                      entries past the last routed pair are zeroed)
 *   sorted_weights   - GPU [num_tokens * k]   fp16  (output, aligned w/ ids)
 *
 * Pairs whose expert id is outside [0, num_experts) are dropped.
 * Constraints: fp16 only; num_experts <= 1024.
 */
HIP_KERNEL_API int hip_qmoe_bucket_tokens(
    void* stream,
    const void* expert_indices,
    const void* expert_weights,
    void* expert_counts,
    void* expert_offsets,
    void* sorted_token_ids,
    void* sorted_weights,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t k,
    int64_t element_size_bytes);

/* Extended bucket output for the device-driven prefill path. In addition to
 * the regular sorted buffers, writes:
 *   pair_to_sorted [num_tokens*k] : inverse map for deterministic reduction
 *   row_groups     [num_tokens*k,4]: {expert,row_begin,row_count,task_kind},
 *                                    packed densely with row_count <= 64;
 *                                    kinds are GEMV=0, WMMA16=1, WMMA64=2
 *   row_group_count[1]            : number of valid row_groups
 *   fc1/fc2_queue_head[1]         : initialized to zero for persistent MM
 */
HIP_KERNEL_API int hip_qmoe_bucket_tokens_ragged(
    void* stream,
    const void* expert_indices,
    const void* expert_weights,
    void* expert_counts,
    void* expert_offsets,
    void* sorted_token_ids,
    void* sorted_weights,
    void* pair_to_sorted,
    void* row_groups,
    void* row_group_count,
    void* fc1_queue_head,
    void* fc2_queue_head,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t k,
    int64_t row_group_size,
    int64_t element_size_bytes);

#define HIP_QMOE_MAX_ROW_TILE_CLASSES 4

/* Row tiles for the grouped expert GEMMs (hip_matmul_nbits_wmma_smallm_grouped,
 * hip_matmul_nbits_wmma_tiled_grouped), built in one launch on the device from
 * the bucketed expert counts. Class c (c < num_classes <=
 * HIP_QMOE_MAX_ROW_TILE_CLASSES) takes every expert with
 * lo[c] < count <= hi[c] (hi[c] < 0: no upper bound) and cuts it into tiles of
 * rows[c] rows. Classes may overlap, so the same experts can be tiled at two
 * heights for two GEMMs. lo, hi and rows are host arrays. tiles[c] is a device
 * int32 list receiving (expert, row0, rows) per tile in ascending expert order;
 * num_tiles is a device int32 [num_classes] receiving each list's length.
 * Capacity of tiles[c]: one tile per expert when hi[c] is set and
 * hi[c] <= rows[c], else total_rows / rows[c] plus the number of experts in
 * the class. Returns -1 when (num_classes + 1) * num_experts int32 exceed the
 * 64 KB of LDS the counts are staged in. */
HIP_KERNEL_API int hip_qmoe_build_row_tile_classes(
    void* stream, const void* expert_counts, int64_t num_experts,
    int64_t num_classes, const int64_t* lo, const int64_t* hi,
    const int64_t* rows, void* const* tiles, void* num_tiles);

/* One-launch ragged quantized MatMulNBits over every row group/expert.
 * input_row_ids may be null for already-sorted input rows; otherwise it maps
 * each sorted output row to a source input row (FC1 fused gather).
 * zero_points_u8 is null, or for bits=4 unpacked to one byte per group
 * [E,N,ceil(K/block_size)], for bits=2 the ONNX packing (four per byte,
 * [E,N,ceil(ceil(K/block_size)/4)]).
 * block_size must be a power of two and at least 32.
 */
HIP_KERNEL_API int hip_qmoe_ragged_matmul_nbits(
    void* stream,
    const void* input,
    const void* input_row_ids,
    const void* row_groups,
    const void* row_group_count,
    void* queue_head,
    const void* weights,
    const void* scales,
    const void* zero_points_u8,
    const void* bias,
    void* output,
    int64_t total_rows,
    int64_t num_experts,
    int64_t N,
    int64_t K,
    int64_t bits,
    int64_t block_size,
    int64_t element_size_bytes);

/* Query the exact grid policy used by hip_qmoe_ragged_matmul_nbits. With no
 * benchmark override, the returned grid is min(upper_tasks, occupancy_window
 * * factor), where factor is 1 below 512 total rows and 2 otherwise, and the
 * occupancy window is queried for the adaptive 128-thread kernel of the given
 * weight width (2 or 4) on the current HIP device. Output pointers are
 * host-side.
 */
HIP_KERNEL_API int hip_qmoe_ragged_matmul_nbits_get_launch_config(
    int64_t total_rows,
    int64_t N,
    int64_t bits,
    int32_t* device_cu_count,
    int32_t* resident_blocks_per_cu,
    int32_t* grid_blocks,
    int64_t* upper_tasks);

/* Query the process-latched stage policy's task kind for a row group.
 * is_fc1=1 selects the gather/FC1 policy and is_fc1=0 the contiguous/FC2
 * policy; bits (2 or 4) and K apply the 2-bit GEMV row limit, which depends on
 * K. policy_id is P0..P3 and task_kind is GEMV=0, WMMA16=1, WMMA64=2. This
 * internal query keeps the standalone boundary/fallback test aligned with the
 * exact selector used by the production kernel.
 */
HIP_KERNEL_API int hip_qmoe_ragged_matmul_nbits_get_task_kind(
    int64_t is_fc1,
    int64_t bits,
    int64_t K,
    int64_t row_count,
    int32_t* policy_id,
    int32_t* task_kind);

/* Deterministic routed-pair reduction. Reorders each token's k contributions
 * by ascending expert id and rounds to fp16 after every addition, matching the
 * old serial per-expert scatter-add path without atomics. row_scale (fp32
 * [sorted rows], may be null) multiplies each sorted row's contribution; it is
 * the buffer hip_qmoe_swiglu filled for that row's fc2 input. fc2_bias (fp16
 * [num_experts, width], may be null) is added to each contribution after the
 * row scale, so the fc2 GEMM must not also add it. order_ids (int32
 * [num_tokens, k], may be null) replaces expert_indices as the ordering key
 * when expert_indices hold remapped rows; fc2_bias is still indexed by
 * expert_indices.
 */
HIP_KERNEL_API int hip_qmoe_reduce_sorted_pairs(
    void* stream,
    const void* sorted_expert_output,
    const void* pair_to_sorted,
    const void* expert_indices,
    const void* order_ids,
    const void* expert_weights,
    const void* row_scale,
    const void* fc2_bias,
    void* output,
    int64_t num_tokens,
    int64_t width,
    int64_t k,
    int64_t element_size_bytes);

/* -------------------------------------------------------------------------
 * Fully fused MoE decode (num_tokens == 1).
 *
 * Replaces the multi-pass topk -> bucket -> per-expert (gather, FC1, SwiGLU,
 * FC2, scatter_add) sequence with three back-to-back kernel launches and
 * zero hipStreamSynchronize calls per layer. Caller still issues the topk
 * (hip_qmoe_topk_routing) before invoking this; the fused launcher reads
 * expert_indices/expert_weights and dispatches all k experts inline.
 *
 * Layout (single token):
 *   input            - GPU [hidden]              fp16
 *   expert_indices   - GPU [k]                   int32 (from topk_routing)
 *   expert_weights   - GPU [k]                   fp16  (from topk_routing)
 *   fc1_weights      - GPU [E, 2*inter, K_pack]  uint8
 *   fc1_scales       - GPU [E, 2*inter, n_blk]   fp16
 *   fc1_zero_points  - GPU [E, 2*inter, packed blocks] uint8
 *   fc1_bias         - GPU [E, 2*inter] or null  fp16
 *   fc2_weights      - GPU [E, hidden, K_pack]   uint8
 *   fc2_scales       - GPU [E, hidden, n_blk]    fp16
 *   fc2_zero_points  - GPU [E, hidden, packed blocks] uint8
 *   fc2_bias         - GPU [E, hidden] or null   fp16
 *   slot_buf         - GPU [k, hidden]           fp32  (transient scratch)
 *   act_out          - GPU [k, inter]            fp32  (transient scratch)
 *   output           - GPU [hidden]              fp16  (final, weighted sum)
 *
 * The scratch is fp32 because an expert's SwiGLU activation and weighted
 * output can exceed the fp16 range while the reduced output still fits.
 *
 * Constraints: fp16 only (element_size_bytes == 2); hidden_size and
 * inter_size both multiples of 32; block_size is a power of two and at
 * least 32.
 */
HIP_KERNEL_API int hip_qmoe_decode_fused(
    void* stream,
    const void* input,
    const void* expert_indices,
    const void* expert_weights,
    const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias,
    const void* fc2_weights, const void* fc2_scales,
    const void* fc2_zero_points, const void* fc2_bias,
    void* slot_buf,
    void* act_out,
    void* output,
    int64_t hidden_size, int64_t inter_size,
    int64_t k, int64_t expert_weight_bits, int64_t block_size,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit,
    int64_t element_size_bytes);

// The router and fused GeGLU reduction share this top-k capacity.
enum { HIP_QMOE_MAX_TOP_K = 32 };

static inline int hip_qmoe_decode_geglu_supports_shape(
    int64_t hidden_size, int64_t inter_size, int64_t k) {
  // The GEMV kernels read whole 32-element blocks. Kernel indices for the
  // [k, hidden] and [k, inter] scratch tensors and the doubled FC1 width are
  // signed 32-bit integers.
  return k > 0 && k <= HIP_QMOE_MAX_TOP_K &&
         hidden_size > 0 && hidden_size % 32 == 0 &&
         inter_size > 0 && inter_size % 32 == 0 &&
         hidden_size <= INT32_MAX / k && inter_size <= INT32_MAX / k &&
         inter_size <= INT32_MAX / 2;
}

// Internal GeGLU decode entry. Both scratch buffers use float storage, but
// preserve FP16 rounding at the FC1, activation, FC2 and reduction boundaries.
// Caller guarantees a supported shape, one FP16 token, INT4/block32, and no
// zero points or biases. As with hip_qmoe_geglu, alpha, beta and limit are ignored.
HIP_KERNEL_API int hip_qmoe_decode_geglu(
    void* stream, const void* input, const void* expert_indices,
    const void* expert_weights, const void* fc1_weights, const void* fc1_scales,
    const void* fc2_weights, const void* fc2_scales, void* slot_buf,
    void* act_out, void* output, int64_t hidden_size, int64_t inter_size,
    int64_t k, float alpha, float beta, float limit);

// W4A8 dp4a decode variant of hip_qmoe_decode_fused (env-gated via
// HIPDNN_EP_MATMUL_DP4A). Additionally takes 4 scratch buffers: quantized
// int8 activations + per-group scales for the fc1 input ([hidden]) and the
// fc2 slot activations ([k, inter]). fp16 only; block_size a multiple of 32.
// slot_buf and act_out are fp32, as for hip_qmoe_decode_fused.
// num_tokens > 1 serves a short burst (speculative verify) in the same
// launches: input/output are [num_tokens, hidden], expert_indices/weights
// [num_tokens, k], and every scratch buffer is num_tokens times larger.
HIP_KERNEL_API int hip_qmoe_decode_fused_dp4a(
    void* stream,
    const void* input,
    const void* expert_indices,
    const void* expert_weights,
    const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias,
    const void* fc2_weights, const void* fc2_scales,
    const void* fc2_zero_points, const void* fc2_bias,
    void* slot_buf,
    void* act_out,
    void* output,
    void* a_qb_in, void* a_scale_in,
    void* a_qb_mid, void* a_scale_mid,
    int64_t hidden_size, int64_t inter_size,
    int64_t k, int64_t block_size,
    float swiglu_alpha, float swiglu_beta, float swiglu_limit,
    int64_t element_size_bytes, int64_t num_tokens);

// hip_qmoe_decode_fused_dp4a with expert-major kernels for a burst of 2..8
// tokens (num_tokens * k <= 64): each distinct expert's weights are walked once
// for every token routed to it. expert_scratch holds 1 + 10 * num_tokens * k
// int32. expert_mode 1: expert-major FC1; 2: FC1 and FC2. Single-token calls,
// expert_mode 0 or a null scratch run hip_qmoe_decode_fused_dp4a's kernels.
HIP_KERNEL_API int hip_qmoe_decode_fused_dp4a_experts(
    void* stream, const void* input, const void* expert_indices,
    const void* expert_weights, const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias, const void* fc2_weights,
    const void* fc2_scales, const void* fc2_zero_points, const void* fc2_bias,
    void* slot_buf, void* act_out, void* output, void* a_qb_in,
    void* a_scale_in, void* a_qb_mid, void* a_scale_mid, int64_t hidden_size,
    int64_t inter_size, int64_t k, int64_t block_size, float swiglu_alpha,
    float swiglu_beta, float swiglu_limit, int64_t element_size_bytes,
    int64_t num_tokens, void* expert_scratch, int expert_mode);

// W2A8 dp4a decode for 2-bit experts (fp16, packed 2-bit zero points or
// none). Same buffers as hip_qmoe_decode_fused_dp4a plus a_sum_in
// ([num_tokens, hidden/64] int32) and a_sum_mid ([num_tokens*k, inter/64]
// int32). Returns -1 without launching unless block_size is a power of two in
// [64, 512] dividing hidden and inter.
HIP_KERNEL_API int hip_qmoe_decode_fused_dp4a_u2(
    void* stream, const void* input, const void* expert_indices,
    const void* expert_weights, const void* fc1_weights, const void* fc1_scales,
    const void* fc1_zero_points, const void* fc1_bias, const void* fc2_weights,
    const void* fc2_scales, const void* fc2_zero_points, const void* fc2_bias,
    void* slot_buf, void* act_out, void* output, void* a_qb_in,
    void* a_scale_in, void* a_sum_in, void* a_qb_mid, void* a_scale_mid,
    void* a_sum_mid, int64_t hidden_size, int64_t inter_size, int64_t k,
    int64_t block_size, float swiglu_alpha, float swiglu_beta,
    float swiglu_limit, int64_t num_tokens);

/* =========================================================================
 * com.amd QMoE Sub-Kernels (LatentMoE)
 * =========================================================================
 *
 * The two kernels genuinely new to this op: sigmoid + correction-bias
 * routing (raw prob for weighting, biased score for top-k selection), and
 * the relu2 activation. Everything else in the com.amd QMoE runtime path
 * (lib/Runtime/real/qmoe_amd.cpp) reuses hip_matmul_nbits, the
 * hip_qmoe_gather_tokens / hip_qmoe_bucket_tokens / hip_qmoe_scatter_add
 * kernels declared above unmodified.
 */

/* com.amd QMoE routing (fp16 only):
 *   logits = hidden_states @ router_weight   (dense, NOT quantized)
 *   probs  = sigmoid(logits)
 *   sel    = top_k(probs + correction_bias, k)   -- selection only
 *   w      = probs[sel]                           -- raw prob for weighting
 *   w      = (normalize) ? w / (sum(w) + eps) : w; w *= routed_scaling_factor
 *
 *   hidden_states   - GPU [num_tokens, hidden_size]
 *   router_weight   - GPU [hidden_size, num_experts] (dense, unquantized)
 *   correction_bias - GPU [num_experts] (nullable iff use_correction_bias==0)
 *   expert_indices  - GPU [num_tokens, k] int32 (output)
 *   expert_weights  - GPU [num_tokens, k] (output, same type as hidden_states)
 *   decode_logits_scratch - GPU [num_experts] fp32 scratch for the parallel
 *                           num_tokens==1 path; nullable to force the generic
 *                           one-block route kernel
 */
HIP_KERNEL_API int hip_qmoe_amd_route(
    void* stream,
    const void* hidden_states,
    const void* router_weight,
    const void* correction_bias,
    void* expert_indices,
    void* expert_weights,
    void* decode_logits_scratch,
    int64_t num_tokens,
    int64_t hidden_size,
    int64_t num_experts,
    int64_t k,
    int64_t normalize,
    int64_t use_correction_bias,
    float routed_scaling_factor,
    int64_t element_size_bytes);

/* relu2 activation (fp16 only): output[i] = relu(input[i])^2, elementwise
 * over n*width elements. Used by com.amd QMoE for both the per-expert and
 * shared-expert branches. input == output is allowed (the callers activate in
 * place), so neither pointer is declared __restrict__ in the kernel.
 */
HIP_KERNEL_API int hip_qmoe_amd_relu2(
    void* stream,
    const void* input,
    void* output,
    int64_t n,
    int64_t width,
    int64_t element_size_bytes);

/* Expert bucketing for com.amd QMoE. Same inputs/outputs and the same
 * token-major in-expert ordering as hip_qmoe_bucket_tokens, but parallelized
 * over experts (one block each) instead of running one thread per expert in a
 * single block. The shared kernel's serial-per-expert scan is tuned for the
 * ~32 experts / k<=4 of com.microsoft::QMoE; this op runs a far larger
 * (num_tokens * k) pair space, where that layout leaves all the work on one
 * compute unit.
 *
 * The sorted_* layout is byte-identical to the serial version: each thread
 * owns a contiguous slice of the pair space and a block-wide exclusive scan
 * places its matches so that concatenating the threads' writes reproduces the
 * ascending (token, slot) order exactly.
 *
 * Unlike hip_qmoe_bucket_tokens there is no num_experts <= 1024 limit, since
 * experts map to blocks rather than to threads within one block.
 *
 *   expert_indices   - GPU [num_tokens, k] int32
 *   expert_weights   - GPU [num_tokens, k] fp16
 *   expert_counts    - GPU [num_experts] int32 (output)
 *   expert_offsets   - GPU [num_experts + 1] int32 (output, exclusive scan)
 *   sorted_token_ids - GPU [num_tokens * k] int32 (output)
 *   sorted_pair_ids  - GPU [num_tokens * k] int32 (output, nullable): the
 *                      routing slot (token * k + slot) each sorted row came
 *                      from, so consumers that scatter back to slot-major
 *                      order need no search over the token's k entries
 *   sorted_weights   - GPU [num_tokens * k] fp16 (output)
 */
HIP_KERNEL_API int hip_qmoe_amd_bucket_tokens(
    void* stream,
    const void* expert_indices,
    const void* expert_weights,
    void* expert_counts,
    void* expert_offsets,
    void* sorted_token_ids,
    void* sorted_pair_ids,
    void* sorted_weights,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t k,
    int64_t element_size_bytes);

/* Fully device-side expert-grouped QMoE prefill via ragged WMMA.
 * packed_latent/packed_act hold the expert slices back-to-back in
 * expert-sorted order (valid_rows = sum of counts), so a row's position in
 * that order is its packed row, and sorted_pair_ids[row] carries the routing
 * slot it came from. sorted_* are [num_tokens*k] scratch filled by the
 * bucketing pass. packed_latent is reused for the FC2 output.
 */
HIP_KERNEL_API int hip_qmoe_amd_prefill_grouped_wmma(
    void* stream,
    const void* latent,
    const void* expert_indices,
    const void* expert_weights,
    const void* fc1_weights,
    const void* fc1_scales,
    const void* fc2_weights,
    const void* fc2_scales,
    void* expert_counts,
    void* expert_offsets,
    void* sorted_token_ids,
    void* sorted_pair_ids,
    void* sorted_weights,
    void* packed_latent,
    void* packed_act,
    void* slot_scratch,
    void* acc,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t latent_size,
    int64_t moe_intermediate_size,
    int64_t k,
    int64_t expert_weight_bits,
    int64_t block_size,
    int64_t element_size_bytes);

/* Fully fused routed branch for com.amd QMoE decode (num_tokens == 1).
 *
 * A single token selects k distinct experts, so the k routing slots ARE the
 * active expert set: no bucketing, no count readback, and no host-side
 * dispatch loop are needed. This collapses the general path's
 * (bucket + D2H + hipStreamSynchronize + 5 launches per active expert) into
 * three launches that look the expert id up from expert_indices on the device.
 *
 *   latent [latent_size] -> per-slot fc1 -> relu2 -> per-slot fc2
 *   -> weighted sum over slots -> acc [latent_size]
 *
 * acc is fully overwritten (no pre-zeroing needed) and the k slot
 * contributions are summed in fp32 before the single fp16 store, where the
 * general path's scatter_add rounds to fp16 after every expert.
 *
 * FP16 activations, 4-bit symmetric (zero-point 8) weights, no bias -- the
 * only configuration com.amd QMoE has. Call
 * hip_qmoe_amd_decode_fused_supported() first: the packed-nibble main loop
 * needs 32-element K tiles and power-of-two quant blocks, so shapes outside
 * that must keep using the general path.
 *
 *   latent           - GPU [latent_size] fp16 (fc1_latent_proj output)
 *   expert_indices   - GPU [k] int32
 *   expert_weights   - GPU [k] fp16
 *   fc1_weights      - GPU [num_experts, moe_intermediate_size, latent/2]
 *   fc1_scales       - GPU [num_experts, moe_intermediate_size, latent/block]
 *   fc2_weights      - GPU [num_experts, latent_size, moe_inter/2]
 *   fc2_scales       - GPU [num_experts, latent_size, moe_inter/block]
 *   act_scratch      - GPU [k, moe_intermediate_size] fp16 (scratch)
 *   slot_scratch     - GPU [k, latent_size] fp16 (scratch)
 *   acc              - GPU [latent_size] fp16 (output)
 */
HIP_KERNEL_API int hip_qmoe_amd_decode_fused(
    void* stream,
    const void* latent,
    const void* expert_indices,
    const void* expert_weights,
    const void* fc1_weights,
    const void* fc1_scales,
    const void* fc2_weights,
    const void* fc2_scales,
    void* act_scratch,
    void* slot_scratch,
    void* acc,
    int64_t latent_size,
    int64_t moe_intermediate_size,
    int64_t k,
    int64_t expert_weight_bits,
    int64_t block_size,
    int64_t element_size_bytes);

/* Returns 1 if hip_qmoe_amd_decode_fused can handle this shape, 0 otherwise.
 * Lets the caller fall back to the general path silently rather than failing
 * the op on an unsupported geometry.
 */
HIP_KERNEL_API int hip_qmoe_amd_decode_fused_supported(
    int64_t latent_size,
    int64_t moe_intermediate_size,
    int64_t block_size,
    int64_t expert_weight_bits,
    int64_t element_size_bytes);

/* =========================================================================
 * Linear Attention Decode (Single-Token Recurrence, Prefill-Friendly)
 * =========================================================================
 *
 * Performs one step of the linear attention recurrence for a single query
 * token. Updates state in-place and writes the attention output for that
 * token. The caller is expected to invoke this once per time step for
 * prefill (seq_len > 1); no batching across the time dimension is
 * performed inside the kernel.
 *
 * For each (batch, kv_head) pair, the recurrence is:
 *   linear:       S = S + k (x) v
 *   gated:        S = diag(exp(g)) * S + k (x) v
 *   delta:        S = S + beta * k (x) (v - S^T k)
 *   gated_delta:  S = diag(exp(g)) * S + beta * k (x) (v - diag(exp(g)) * S^T k)
 *   output_h = scale * S^T q_h   (for each query head h mapped to this KV head)
 *
 * Input tensors are views into the packed [B, T, H*D] layout of the full
 * sequence: query/key/value/output/decay/beta pointers must already point
 * at the start of the current time step (i.e. the caller has pre-advanced
 * the pointer by t * token_bytes). seq_len is the original T dimension
 * of the packed layout and is used by the kernel to compute the per-batch
 * stride (seq_len * H*D). Pass seq_len = 1 in the pure decode case where
 * the tensors are already shaped [B, 1, H*D].
 *
 * Head counts are three-way and subject to the following divisibility
 * constraints:
 *   - n_k_heads | kv_num_heads
 *       When n_k_heads < kv_num_heads multiple KV heads share the same key
 *       head (mapping: h_k = h_kv * n_k_heads / kv_num_heads).
 *   - Either q_num_heads % kv_num_heads == 0  (standard GQA, H_q >= H_kv)
 *       or   kv_num_heads % q_num_heads == 0  (inverse GQA, H_q < H_kv)
 *
 * Parameters:
 *   stream             - hipStream_t cast to void*
 *   query              - GPU [batch, T, q_num_heads * head_dim_k]
 *                        pointing at time step t
 *   key                - GPU [batch, T, n_k_heads * head_dim_k]
 *                        pointing at time step t
 *                        n_k_heads may differ from kv_num_heads; it must
 *                        divide kv_num_heads.
 *   value              - GPU [batch, T, kv_num_heads * head_dim_v]
 *                        pointing at time step t
 *   decay              - GPU decay tensor in log-space, or nullptr.
 *                        Layout is selected by decay_per_key_dim:
 *                          1 -> [batch, T, kv_num_heads * head_dim_k]
 *                               per-key-dimension decay (GLA / RWKV-6)
 *                          0 -> [batch, T, kv_num_heads]
 *                               per-head scalar decay (DeltaNet / RetNet),
 *                               broadcast across the head_dim_k axis.
 *                        Pointer must already be advanced to time step t.
 *                        Required for gated and gated_delta modes.
 *   beta               - GPU update-rate tensor, or nullptr.
 *                        Layout is selected by beta_per_head:
 *                          1 -> [batch, T, kv_num_heads]
 *                               per-head update rate.
 *                          0 -> [batch, T, 1]
 *                               single scalar update rate per (batch, T),
 *                               broadcast across all kv heads.
 *                        Pointer must already be advanced to time step t.
 *                        Required for delta and gated_delta modes.
 *   state              - GPU [batch, kv_num_heads, head_dim_k, head_dim_v]
 *                        Read/write. Must be pre-initialized (from past_state
 *                        or zeros) before the first time step.
 *   output             - GPU [batch, T, max(q_num_heads, kv_num_heads) *
 *                             head_dim_v], pointing at time step t.
 *                        Standard GQA: heads packed in Q-head order.
 *                        Inverse GQA: heads packed in KV-head order.
 *   B                  - batch dimension
 *   seq_len            - length of the T dimension in the packed layout;
 *                        used to compute per-batch stride. Use 1 when the
 *                        tensors are already shaped [B, 1, H*D].
 *   Hq                 - number of query heads
 *   Hkv                - number of key/value state heads
 *   Nk                 - number of key heads packed in the key tensor;
 *                        must divide Hkv
 *   dk                 - key dimension per head
 *   dv                 - value dimension per head
 *   scale              - output scaling factor (typically 1/sqrt(d_k))
 *   update_rule        - 0=linear, 1=gated, 2=delta, 3=gated_delta
 *   decay_per_key_dim  - decay layout flag (see `decay` above). Ignored when
 *                        decay == nullptr. Any non-zero value is treated as 1.
 *   beta_per_head      - beta  layout flag (see `beta`  above). Ignored when
 *                        beta  == nullptr. Any non-zero value is treated as 1.
 *   type               - element type enum: 0=float, 1=float16, 2=bfloat16
 *                        (HIPDNN_EP_DATATYPE_* in hipdnn_ep_runtime.h)
 *
 * Returns: 0 on success, non-zero on failure
 */
HIP_KERNEL_API int hip_linear_attention_decode(
    void* stream,
    const void* query,
    const void* key,
    const void* value,
    const void* decay,
    const void* beta,
    void* state,
    void* output,
    int64_t B,
    int64_t seq_len,
    int64_t Hq,
    int64_t Hkv,
    int64_t Nk,
    int64_t dk,
    int64_t dv,
    float scale,
    int64_t update_rule,
    int64_t decay_per_key_dim,
    int64_t beta_per_head,
    int64_t type);

// Short-burst linear attention: runs all seq_len time steps of the packed
// [B, T, H*D] inputs in one launch with the state held in registers (fp32
// between steps). Same parameters as hip_linear_attention_decode, but the
// pointers are at time step 0 and the initial state is read from past_state
// (null = zeros, may alias state), so no past->present copy is needed.
// query/key/value/beta/output are typed io_type and decay/past_state/state
// state_type. A mixed pair needs an fp32 state with an fp16 or bf16 io_type.
// A non-null decay_scale ([Hkv] fp32, with decay_bias) makes decay the raw
// per-head io_type projection, and beta_sigmoid applies a sigmoid to beta
// (the gate prologue of hip.linear_attention). Pass null / 0 for none.
// Returns 0 on success, 1 when the shape or type combination is not supported
// or HIPDNN_EP_LA_COLS=0 (caller falls back), <0 on launch error.
HIP_KERNEL_API int hip_linear_attention_burst(
    void* stream, const void* query, const void* key, const void* value,
    const void* decay, const void* beta, const void* past_state, void* state,
    void* output, int64_t B, int64_t seq_len, int64_t Hq, int64_t Hkv,
    int64_t Nk, int64_t dk, int64_t dv, float scale, int64_t update_rule,
    int64_t decay_per_key_dim, int64_t beta_per_head, int64_t io_type,
    int64_t state_type, const float* decay_bias, const float* decay_scale,
    int64_t beta_sigmoid);

// Materializes the gate prologue for the non-burst paths:
//   g_out[n]    = decay_scale[n % Hkv] * softplus(decay[n] + decay_bias[n % Hkv])
//   beta_out[m] = sigmoid(beta[m]) rounded to io_type
// for n < n_decay and m < n_beta (either count may be 0).
HIP_KERNEL_API int hip_linear_attention_gate_prep(
    void* stream, const void* decay, const float* decay_bias,
    const float* decay_scale, float* g_out, int64_t n_decay, int64_t Hkv,
    const void* beta, void* beta_out, int64_t n_beta, int64_t io_type);

// Chunked-parallel gated/gated-delta prefill kernel (windowed launches,
// processes the whole sequence). Returns >0 (=1) when it declines (caller must
// fall back to the per-token decode loop); 0 on success; <0 on launch error.
// The gated and gated_delta rules with scalar log-decay
// (decay_per_key_dim==0) are supported; other rules/layouts/oversized smem are
// declined. beta may be null for gated and is required for gated_delta.
// Gated keeps the chunk scan and output in fp32; gated_delta uses the WMMA
// path and may round-trip S/Q/K through fp16.
// scratch / scratch_bytes: caller-owned device scratch for the chunk-parallel
// path (RuntimeState::la_scratch, grown on demand, freed on session cleanup).
// Size it with hip_linear_attention_prefill_scratch_bytes() below, passing the
// same update_rule: the two rules need different layouts, so a mismatch makes
// the launcher decline its own arena. When null or under-sized the launcher
// declines (returns 1) and the caller falls back to the per-token loop.
HIP_KERNEL_API int hip_linear_attention_prefill_chunked(
    void* stream,
    const void* query,
    const void* key,
    const void* value,
    const void* decay,
    const void* beta,
    void* state,
    void* output,
    int64_t B,
    int64_t seq_len,
    int64_t Hq,
    int64_t Hkv,
    int64_t Nk,
    int64_t dk,
    int64_t dv,
    float scale,
    int64_t update_rule,
    int64_t decay_per_key_dim,
    int64_t beta_per_head,
    int64_t type,
    void* scratch,
    size_t scratch_bytes);

// Device-scratch bytes the chunk-parallel prefill needs for a given shape and
// update rule. Returns 0 for shapes/params the parallel path will decline. The
// runtime wrapper uses this to grow RuntimeState::la_scratch before the launch.
// The rule is required because the two supported rules run different kernels:
// gated holds the recurrent state in fp32 and needs no W tile, gated_delta
// holds it in fp16 on the matrix cores and does.
HIP_KERNEL_API size_t hip_linear_attention_prefill_scratch_bytes(
    int B, int seq_len, int Hkv, int dk, int dv, int64_t update_rule);

// Max memref rank honoured by the strided memref.copy fast path
// (hip_strided_copy) and the host per-row fallback in memrefCopy. Defined
// once here so the kernel and the runtime helper cannot drift out of sync.
#define HIPDNN_MAX_MEMREF_RANK 12

// Parallel strided device-to-device copy (one launch) for MLIR memref.copy
// where neither side is contiguous and the copy spans multiple outer dims.
// Replaces the host per-row hipMemcpyAsync loop in memrefCopy. Pointers are
// element-aligned bases; outer_sizes/strides cover the outer dims, row_elems
// is the contiguous inner suffix. Returns 0 on success, -2 if elem_size is
// unsupported (caller falls back to the host per-row path).
HIP_KERNEL_API int hip_strided_copy(void *stream, void *dst, const void *src,
                     int64_t elem_size, int outer_rank,
                     const int64_t *outer_sizes,
                     const int64_t *src_outer_strides,
                     const int64_t *dst_outer_strides, int64_t row_elems,
                     int64_t outer_total);

// N-D strided device-to-device copy (one launch). sizes and strides are in
// elements and cover every dim, the innermost included. Source strides may be
// negative, in which case `src` points at the element with every index 0. Up
// to HIPDNN_MAX_MEMREF_RANK + 1 dims. Returns 0 on success, -2 if elem_size is
// unsupported.
HIP_KERNEL_API int hip_strided_copy_nd(void *stream, void *dst,
                                       const void *src, int64_t elem_size,
                                       int rank, const int64_t *sizes,
                                       const int64_t *src_strides,
                                       const int64_t *dst_strides);

// Concat of `num_inputs` contiguous device buffers along a row-major axis in
// one launch (more than 16 inputs take one launch per 16). The output and
// input i are viewed as [outer, width]; input i has row width src_widths[i]
// (elements) and the output row width is their sum. `srcs` is a host array of
// device pointers. Returns 0 on success, -2 if elem_size is unsupported.
HIP_KERNEL_API int hip_concat(void *stream, void *dst, int num_inputs,
                              const void *const *srcs,
                              const int64_t *src_widths, int64_t outer,
                              int64_t elem_size);

// hip.tensor_scatter row writes into a [batch, outer, axis_size, row] buffer:
// output[b, o, w, :] = updates[b, o, t, :] for t < update_len, where w is
// offsets[b] + t (device int64 [batch], null = 0), taken modulo axis_size
// when `circular`; update_len <= axis_size. A linear write outside
// [0, axis_size) is dropped and sets *device_error_flag (if not null) to -1.
// row_bytes is the byte size of one row. Does not copy the source data into
// output.
HIP_KERNEL_API int hip_tensor_scatter(void *stream, void *output,
                                      const void *updates,
                                      const int64_t *offsets, int64_t batch,
                                      int64_t outer, int64_t axis_size,
                                      int64_t update_len, int64_t row_bytes,
                                      int circular, int *device_error_flag);

// seqlens_k[i] = lengths[i] - 1 on the device: int64 valid-row counts to the
// int32 "total length - 1" form the GQA decode kernels read. A count outside
// [min_len, min(max_len, INT32_MAX)] is clamped into it and sets
// *device_error_flag (if not null) to -1. Returns -1 without launching when
// min_len < 1 or the range is empty.
HIP_KERNEL_API int hip_lengths_to_seqlens_k(void *stream,
                                            const int64_t *lengths,
                                            int32_t *seqlens_k, int64_t n,
                                            int64_t min_len, int64_t max_len,
                                            int *device_error_flag);

/* =========================================================================
 * Causal Depthwise 1D Conv -- single-step "decode" path
 * =========================================================================
 *
 * Fused fast path for the seq_len == 1 case of CausalConvWithState used by
 * Mamba / Gated DeltaNet decoders. Replaces the MIOpen virtual-buffer +
 * convolution + bias + activation chain with one compute kernel that:
 *   - reads past_state[b,c,0..k-2] (or zero if past_state==nullptr),
 *   - reads input[b,c,0],
 *   - computes the depthwise convolution dot product:
 *       output[b,c,0] = sum_{j=0..k-2} weight[c,0,j] * past_state[b,c,j]
 *                     + weight[c,0,k-1] * input[b,c,0]
 *                     + (bias ? bias[c] : 0)
 *   - applies optional SiLU (activation == 1):
 *       output[b,c,0] *= 1 / (1 + exp(-output[b,c,0]))
 *   - writes the new state by shifting forward by one step:
 *       present_state[b,c,0..k-3] = past_state[b,c,1..k-2]
 *       present_state[b,c,k-2]    = input[b,c,0]
 *
 * Bypasses hipMemcpy2DAsync entirely: at decode-shape (rows=B*C, width=k-1
 * elements) the 2D copy has thousands of pathologically thin rows and is
 * massively slower than a single launch with the same arithmetic.
 *
 * Shapes (matching wrap_causal_conv_with_state layout):
 *   input         [B, C, 1]           (past_state is [B, C, k-1])
 *   weight        [C, 1, k]           (depthwise: one k-tap filter per channel)
 *   bias          [C] or nullptr
 *   output        [B, C, 1]
 *   past_state    [B, C, k-1] or nullptr (treated as zeros)
 *   present_state [B, C, k-1]
 *
 * Constraints:
 *   - kernel_size >= 1. Widths up to 8 take the templated kernels, where k-1
 *     fits in a small register array; past that a dynamic-K kernel stages the
 *     window and the taps in LDS instead, which bounds k at roughly 8000.
 *   - element_size_bytes in {2, 4} (fp16 or fp32; matches wrapper validation)
 *   - activation in {0, 1}   (0=none, 1=SiLU)
 *
 * Returns: 0 on success, non-zero on failure.
 */
HIP_KERNEL_API int hip_causal_conv_step_decode(
    void* stream,
    const void* input,
    const void* weight,
    const void* bias,
    const void* past_state,
    void* output,
    void* present_state,
    int64_t batch_size,
    int64_t channels,
    int64_t kernel_size,
    int64_t activation,
    int64_t element_size_bytes);

// Prefill (seq_len > 1) fused causal depthwise 1D conv + bias + SiLU. One
// launch replaces what used to be a MIOpen path (Find + 3 pitched memcpys +
// conv + bias + activation + mul). fp32 accumulate; numerically matches the
// decode-step kernel at seq_len==1. Same layout/contract as
// hip_causal_conv_step_decode plus a seq_len argument. activation 0/1 and
// element_size 2/4; kernel_size >= 1, with widths past 8 served by the
// dynamic-K kernel (bounded by LDS at roughly k=8000).
HIP_KERNEL_API int hip_causal_conv_prefill(
    void* stream,
    const void* input,
    const void* weight,
    const void* bias,
    const void* past_state,
    void* output,
    void* present_state,
    int64_t batch_size,
    int64_t channels,
    int64_t seq_len,
    int64_t kernel_size,
    int64_t activation,
    int64_t element_size_bytes);

// Channels-last prefill: same contract as hip_causal_conv_prefill except that
// input and output are [B, L, C]. The state keeps its [B, C, K-1] layout.
//
// The ONNX export wraps this convolution in a Transpose pair only because ONNX
// Conv wants channels first; on Qwen3.6-35B-A3B those two transposes move 65 MB
// apiece and together cost more than the convolution between them. A caller that
// can fold the transposes away calls this instead, and pays neither. Results are
// bit-identical to the channels-first kernel on the same data -- same fp32
// accumulation of the same K taps in the same order.
//
// Widths past 8 take a dynamic-K kernel that keeps the sliding window in a
// per-lane LDS ring rather than in registers. That ring is what bounds k here,
// at roughly 500, rather than the ~8000 of the channels-first path.
HIP_KERNEL_API int hip_causal_conv_prefill_nlc(
    void* stream,
    const void* input,
    const void* weight,
    const void* bias,
    const void* past_state,
    void* output,
    void* present_state,
    int64_t batch_size,
    int64_t channels,
    int64_t seq_len,
    int64_t kernel_size,
    int64_t activation,
    int64_t element_size_bytes);

// Channels-last activations AND state, with dilated taps: input and output are
// [B, L, C], past_state and present_state are [B, S, C] with
// S = (K-1) * dilation. Any seq_len >= 1. Over the virtual sequence
// x = [past_state | input], output t is act(bias + sum_j w[c,j] * x[t + j*dilation])
// and present_state is the last S positions of x, oldest first. past_state may
// be null (zeros) and may alias present_state.
HIP_KERNEL_API int hip_causal_conv_nlc_state(
    void* stream,
    const void* input,
    const void* weight,
    const void* bias,
    const void* past_state,
    void* output,
    void* present_state,
    int64_t batch_size,
    int64_t channels,
    int64_t seq_len,
    int64_t kernel_size,
    int64_t dilation,
    int64_t activation,
    int64_t element_size_bytes);

// Packed token-major causal depthwise conv. input/output are
// [total_tokens, channels]; weight is [channels, 1, kernel_size];
// cumulative_sequence_length is device int32 [batch + 1]; both states are
// [batch, channels, (kernel_size - 1) * dilation] and may alias. activation
// 0/1, element_size 2/4. Returns 0 on success.
HIP_KERNEL_API int hip_varlen_causal_conv(
    void *stream, const void *input, const void *weight,
    const void *cumulative_sequence_length, const void *bias,
    const void *initial_state, void *output, void *final_state,
    int64_t total_tokens, int64_t channels, int64_t batch, int64_t kernel_size,
    int64_t dilation, int64_t state_len, int64_t activation,
    int64_t element_size_bytes);

// com.microsoft GatedDeltaNet with packed QKV, gate_activation=qwen,
// beta_activation=sigmoid, qk_l2_norm=1, update_rule=gated_delta.
//   qkv           [T, 2*Hqk*dk + Hv*dv]      T = fp16 / fp32 (element_size_bytes)
//   decay, beta   [T, Hv]                    fp32, raw projections
//   initial_state [B, Hv, dv, dk]            fp32, may alias final_state
//   a_log, dt_bias [Hv]                      fp32
//   output        [T, Hv, dv]                T
//   final_state   [B, Hv, dv, dk]            fp32
// T is the total token count. cumulative_sequence_length is int32 device
// memory of length batch + 1: request b owns tokens [cu[b], cu[b+1]), and a
// request whose range is empty or out of bounds leaves its state unchanged.
// When it is null every request has T / batch tokens.
// dk must be 32, 64, 128 or 256 and Hv a multiple of Hqk.
// gate_f16 = 0: decay and beta are fp32 [T, Hv] (gate_stride and
// gate_scratch are unused). gate_f16 = 1: they are fp16 with token stride
// gate_stride >= Hv, e.g. the two halves of one [T, 2 * Hv] projection; when
// the chunked prefill kernel runs, gate_scratch (2 * T * Hv fp32, or null to
// use the recurrent kernel instead) receives fp32 copies.
HIP_KERNEL_API int hip_gated_delta_net(
    void* stream,
    const void* qkv,
    const void* decay,
    const void* beta,
    const void* cumulative_sequence_length,
    const float* initial_state,
    const float* a_log,
    const float* dt_bias,
    void* output,
    float* final_state,
    int64_t total_tokens,
    int64_t batch,
    int64_t num_heads_qk,
    int64_t num_heads_v,
    int64_t head_size_qk,
    int64_t head_size_v,
    float scale,
    int element_size_bytes,
    int gate_f16,
    int64_t gate_stride,
    void* gate_scratch);

// GGML's GATED_DELTA_NET (llama.cpp's graphs), on the same recurrence: q and
// k as given, the gate exp(gate), beta as given, scale 1/sqrt(head_size).
//   q, k          [B, L, Hqk, D]   fp32 (value head h reads q/k head h % Hqk)
//   v             [B, L, Hv, D]    fp32
//   gate, beta    [B, L, Hv]       fp32
//   initial_state [B, Hv, D, D]    fp32
//   out           [B, L, Hv, D] of attention, then `snapshots` states
//                 [B, Hv, D, D], the newest first (slot n the state n
//                 tokens before the last); slots from L on are not written
//   states        (nullable) where the snapshots go instead: slot n
//                 state_stride floats past it (a cache's rows); no snapshot
//                 is then needed
// D must be 32, 64, 128 or 256 and Hv a multiple of Hqk.
//   workspace     (nullable) hip_gated_delta_net_ggml_workspace_bytes of
//                 device memory (0: none needed): a prompt then runs the
//                 chunked recurrence on the matrix cores, its chunks' state-
//                 independent parts prepared there; without it, token by
//                 token
// hip_gated_delta_net_ggml_packed takes the same workspace.
HIP_KERNEL_API size_t hip_gated_delta_net_ggml_workspace_bytes(
    int64_t batch, int64_t seq_len, int64_t num_heads_v, int64_t head_size);
HIP_KERNEL_API int hip_gated_delta_net_ggml(
    void* stream,
    const float* q,
    const float* k,
    const float* v,
    const float* gate,
    const float* beta,
    const float* initial_state,
    float* out,
    float* states,
    int64_t state_stride,
    int64_t batch,
    int64_t seq_len,
    int64_t num_heads_qk,
    int64_t num_heads_v,
    int64_t head_size,
    int64_t snapshots,
    void* workspace);

/* Exact int32 matmul. A is [batch, M, K]. b_batch_stride is 0 when every
 * batch reuses one [K, N] matrix and K*N when B is batch-contiguous.
 * Accumulates in int64 and stores a wrapping int32. transA/transB are not
 * supported. Returns 0 on success. */
HIP_KERNEL_API int hip_matmul_i32(
    void* stream,
    const void* a,
    const void* b,
    void* c,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t batch,
    int64_t b_batch_stride);

// Per-head prologue of hip_dynamic_sparse_attention: every query and key head
// is RMS-normalized, rounded to fp16, and its first rotary_dim channels are
// rotated by split-half MRoPE, rounded to fp16 again, exactly as an unfused
// SimplifiedLayerNormalization then MRotaryEmbedding (interleaved = 0,
// scale = 1) would. Frequency j < rotary_dim / 2 reads its position from row
// 0 (T), 1 (H) or 2 (W) of position_ids, the MRoPE section that section and
// layout give it (0: contiguous sections, 1: interleaved); a position outside
// [0, rotary_rows) leaves the pair unrotated.
typedef struct HipDsaPrologue {
  const void* q_norm_weight;   // [D] fp16
  const void* k_norm_weight;   // [D] fp16
  const int64_t* position_ids; // [3, B, S]
  const void* cos_cache;       // [rotary_rows, rotary_dim / 2] fp16
  const void* sin_cache;       // [rotary_rows, rotary_dim / 2] fp16
  int64_t rotary_rows;
  int64_t rotary_dim;
  int64_t section[3];
  int64_t layout;
  float epsilon;
} HipDsaPrologue;

// Pairing of hip_dynamic_sparse_attention with a pair_format
// hip_sparse_attention_indexer of past length past_len that wrote
// selected_indices. Rows s < clamp(max_selected - past_len, 0, S) of every
// batch are dense: they take positions 0, 1, ... (their count of them) and
// their selected_indices rows are never read. When enough rows are dense, the
// attention runs them as one causal GQA prefill under gqa_policy (the
// session's autotune policy, may be null) and only redoes a batch whose
// seqlens_k disagrees with past_len.
typedef struct HipDsaPair {
  int64_t past_len;
  void* gqa_policy;
} HipDsaPair;

// com.microsoft DynamicSparseAttention, attention_mode=selected_only over the
// main cache, fp16, no sink.
//   query            [B, S, N*D], or packed [B, S, (N + 2*kvN)*D] (q, k, v
//                    per token) when key and value are both null
//   key, value       [B, S, kvN*D]
//   past_*, present_* [B, kvN, capacity, D]; past may alias present, otherwise
//                    present is first filled from past
//   selected_indices [B*S, max_selected] int32
//   selected_counts  [B*S] int32, seqlens_k [B] int32
//   gate             [B, S, N*D] or null: output = attention * Sigmoid(gate)
//                    with the rounding of an unfused Sigmoid then Mul
//   prologue         null, or the q/k norm and MRoPE above
//   pair             null, or the pairing above
//   output           [B, S, N*D]
// D must be 128 or 256, N/kvN at most 16, all tensors 16-byte aligned.
// workspace must hold hip_dynamic_sparse_attention_workspace_size() bytes.
HIP_KERNEL_API size_t hip_dynamic_sparse_attention_workspace_size(
    int64_t batch,
    int64_t seq_len,
    int64_t num_heads,
    int64_t kv_num_heads,
    int64_t head_size,
    int64_t max_selected,
    int has_prologue);

HIP_KERNEL_API int hip_dynamic_sparse_attention(
    void* stream,
    const void* query,
    const void* key,
    const void* value,
    const void* past_key,
    const void* past_value,
    const int32_t* selected_indices,
    const int32_t* selected_counts,
    const int32_t* seqlens_k,
    const void* gate,
    const HipDsaPrologue* prologue,
    void* output,
    void* present_key,
    void* present_value,
    void* workspace,
    size_t workspace_bytes,
    int64_t batch,
    int64_t seq_len,
    int64_t num_heads,
    int64_t kv_num_heads,
    int64_t head_size,
    int64_t capacity,
    int64_t max_selected,
    float scale,
    const HipDsaPair* pair);

// com.microsoft SparsePagedAttention, attention_mode = selected_only over the
// main paged KV cache (f16): writes the packed tokens' K/V into the cache and
// attends each query row to its own selected request-local positions.
//   query            [T, N*D]; key, value [T, kvN*D]
//   key_cache, value_cache [num_blocks, block_size, kvN, D]
//   cumulative_sequence_length [B+1], past_seqlens [B], block_table
//                    [B, max_blocks] (int32, device resident; -1 = unmapped)
//   selected_indices [T, max_selected] request-local positions, selected_counts
//                    [T]; a position above the row's own or in an unmapped
//                    block is skipped, an empty row outputs zeros
//   output           [T, N*D]
// key_cache_out / value_cache_out are the updated caches: the input buffers
// themselves, or distinct buffers that first receive a full copy. A request
// whose metadata is inconsistent (past < 0, or past + tokens beyond
// max_blocks * block_size) writes nothing and outputs zeros. scale 0 is the
// caller's to resolve. D must be 128 or 256, N/kvN at most 16, tensors 16-byte
// aligned, each cache below 4 GiB. workspace must hold
// hip_sparse_paged_attention_workspace_size() bytes.
HIP_KERNEL_API size_t hip_sparse_paged_attention_workspace_size(
    int64_t tokens,
    int64_t num_heads,
    int64_t kv_num_heads,
    int64_t head_size,
    int64_t max_selected);

HIP_KERNEL_API int hip_sparse_paged_attention(
    void* stream,
    const void* query,
    const void* key,
    const void* value,
    const void* key_cache,
    const void* value_cache,
    const int32_t* cumulative_sequence_length,
    const int32_t* past_seqlens,
    const int32_t* block_table,
    const int32_t* selected_indices,
    const int32_t* selected_counts,
    void* output,
    void* key_cache_out,
    void* value_cache_out,
    void* workspace,
    size_t workspace_bytes,
    int64_t tokens,
    int64_t batch,
    int64_t num_heads,
    int64_t kv_num_heads,
    int64_t head_size,
    int64_t num_blocks,
    int64_t block_size,
    int64_t max_blocks,
    int64_t max_selected,
    float scale);

/* Explicit, validated launch tuple for native UT ranking and callers that
 * already selected a configuration. The original entry and wrapper ABI stay
 * unchanged. Workspace remains bounded by the original workspace-size API. */
HIP_KERNEL_API int hip_sparse_paged_attention_configured(
void *stream, const void *query, const void *key, const void *value,
    const void *key_cache, const void *value_cache,
    const int32_t *cumulative_sequence_length, const int32_t *past_seqlens,
    const int32_t *block_table, const int32_t *selected_indices,
    const int32_t *selected_counts, void *output, void *key_cache_out,
    void *value_cache_out, void *workspace, size_t workspace_bytes,
    int64_t tokens, int64_t batch, int64_t num_heads, int64_t kv_num_heads,
    int64_t head_size, int64_t num_blocks, int64_t block_size,
    int64_t max_blocks, int64_t max_selected, float scale,
    const hip_sparse_paged_attention_config* config);
HIP_KERNEL_API int hip_sparse_paged_attention_last_config(
    hip_sparse_paged_attention_config* config);
HIP_KERNEL_API const char* hip_sparse_paged_attention_last_source();


// com.microsoft SparseAttentionIndexer, policy_mode=qsa, packed QK.
// T = fp16 (element_size_bytes 2) or fp32 (4).
//   query            [B, S, (N+1)*D] T; the last D channels are the key
//   query/key_norm_weight [D] T
//   cos/sin_cache    [X, R] (rotary_batched 0) or [B, X, R] (1) T, or with
//                    rotary_position_ids [rotary_rows, R/2] T base tables
//   mask             [B, P+S] int64 or null (all visible)
//   past_key         [B, past_rows, D] T, P <= past_rows; may be null when
//                    P == 0
//   selected_indices [B, S, token_budget + r - 1] int32
//   present_key      [B, present_rows, D] T, P+S <= present_rows; may alias
//                    past_key when present_rows == past_rows, in which case
//                    rows < P are not rewritten
//   rotary_position_ids [id_sections, B, id_rows] int64 or null; frequency f
//                    of row t reads base row
//                    rotary_position_ids[rotary_sections[f], b, t]
//   rotary_sections  host [R/2] bytes, each frequency's MRoPE section,
//                    < id_sections (with ids only)
//   selected_counts  [B, S] int32 or null; receives the number of valid
//                    (non-negative) entries of each selected_indices row
//   pair_format      0, or 1 (needs selected_counts and no mask): rows with
//                    P + s + 1 <= token_budget + r - 1 select every position
//                    and only get their count; the other rows list their
//                    blocks by ascending index instead of by score
// D must be 128, 1 <= N <= 8, R even in (0, D], token_budget / r <= 512.
// workspace must hold hip_sparse_attention_indexer_workspace_size() bytes.
HIP_KERNEL_API size_t hip_sparse_attention_indexer_workspace_size(
    int64_t batch,
    int64_t seq_len,
    int64_t past_len,
    int64_t num_heads,
    int64_t head_size,
    int64_t compress_ratio);

HIP_KERNEL_API int hip_sparse_attention_indexer(
    void* stream,
    const void* query,
    const void* query_norm_weight,
    const void* key_norm_weight,
    const void* cos_cache,
    const void* sin_cache,
    const int64_t* mask,
    const void* past_key,
    int32_t* selected_indices,
    void* present_key,
    void* workspace,
    size_t workspace_bytes,
    int64_t batch,
    int64_t seq_len,
    int64_t past_len,
    int64_t past_rows,
    int64_t present_rows,
    int64_t num_heads,
    int64_t head_size,
    int64_t rotary_width,
    int64_t rotary_rows,
    int64_t rotary_batched,
    int64_t compress_ratio,
    int64_t token_budget,
    int element_size_bytes,
    float epsilon,
    float scale,
    const int64_t* rotary_position_ids,
    const uint8_t* rotary_sections,
    int64_t id_sections,
    int64_t id_rows,
    int32_t* selected_counts,
    int pair_format);

// com.microsoft PackedSparseAttentionIndexer, policy_mode=qsa.
// T = fp16 (element_size_bytes 2) or fp32 (4). The tokens of `batch` requests
// are packed into `tokens` rows; request b owns rows cumulative[b] ..
// cumulative[b + 1] - 1.
//   query            [tokens, N*D] T, or [tokens, (N+1)*D] with key == null
//                    (packed_key), whose last D channels are the key
//   key              [tokens, D] T or null
//   query/key_norm_weight [D] T
//   cos/sin_cache    [X, R] (rotary_batched 0) or [batch, X, R] (1) T
//   cumulative_sequence_lengths [batch + 1] int32, past_sequence_lengths
//                    [batch] int32, past/present_state_lengths [batch, 2]
//                    int32 (complete blocks, pending keys): all read on the
//                    device, nothing is copied to the host
//   past/present_key_state [batch, state_capacity, D] T prepared block keys
//   past/present_kv_buffer [batch, 2 * r - 1, D] T raw keys of the incomplete
//                    block
//   selected_indices [tokens, token_budget + r - 1] int32,
//   selected_counts  [tokens] int32
// past_* and present_* may alias; otherwise the valid prefix of the state is
// copied. A request with inconsistent metadata keeps its state and gets an
// empty selection. Pointers must be 16-byte aligned. D must be 128,
// 1 <= N <= 8, R even in (0, D], r <= 32, token_budget / r <= 512.
// workspace must hold hip_packed_sparse_attention_indexer_workspace_size()
// bytes.
HIP_KERNEL_API size_t hip_packed_sparse_attention_indexer_workspace_size(
    int64_t tokens,
    int64_t batch,
    int64_t num_heads,
    int64_t state_capacity);

HIP_KERNEL_API int hip_packed_sparse_attention_indexer(
    void* stream,
    const void* query,
    const void* key,
    const void* query_norm_weight,
    const void* key_norm_weight,
    const void* cos_cache,
    const void* sin_cache,
    const int32_t* cumulative_sequence_lengths,
    const int32_t* past_sequence_lengths,
    const void* past_key_state,
    const void* past_kv_buffer,
    const int32_t* past_state_lengths,
    int32_t* selected_indices,
    int32_t* selected_counts,
    void* present_key_state,
    void* present_kv_buffer,
    int32_t* present_state_lengths,
    void* workspace,
    size_t workspace_bytes,
    int64_t tokens,
    int64_t batch,
    int64_t num_heads,
    int64_t head_size,
    int64_t rotary_width,
    int64_t rotary_rows,
    int64_t rotary_batched,
    int64_t state_capacity,
    int64_t compress_ratio,
    int64_t token_budget,
    int element_size_bytes,
    float epsilon,
    float scale);

/* =========================================================================
 * Conv workspace.
 * =========================================================================
 * Some shapes are faster with the reduction split across blocks
 * (split-K), which needs device memory for the partial sums. The kernel asks for
 * it through `workspace_fn(workspace_ctx, bytes)`: called at most once per
 * hip_conv call, before any launch, with the size the chosen plan needs. The
 * returned device pointer must stay valid until the work enqueued on `stream`
 * has run, and may be reused by a later hip_conv on the same stream (stream
 * order serialises them). A NULL return, or a NULL `workspace_fn`, is not an
 * error: the kernel then uses a path that needs no workspace.
 */
typedef void* (*hip_conv_workspace_fn)(void* ctx, size_t bytes);

/* =========================================================================
 * Conv — general forward convolution (1D / 2D / 3D spatial)
 * =========================================================================
 *
 * Forward ONNX Conv over an `(N, C_in, D_1[, D_2[, D_3]])` input against a
 * `(C_out, C_in/group, k_1[, k_2[, k_3]])` filter, writing
 * `(N, C_out, O_1[, O_2[, O_3]])` in the same row-major layout. Arbitrary
 * stride, dilation, group and asymmetric padding; per-channel `bias` is
 * optional (pass NULL) and is fused into the accumulator rather than costing a
 * second pass over the output.
 *
 * Only `pads_begin` is in the ABI. Pad positions are never read -- they fall
 * outside the input bounds and contribute zero -- so the trailing pad affects
 * nothing but how many output positions exist, which the caller already passes
 * as `out_d*`. That makes asymmetric padding fall out for free.
 *
 * `spatial_rank` selects how many of the per-axis arrays are read; for
 * spatial_rank < 3 the trailing slots in `in_d`, `out_d`, `k`, `s` and `dil`
 * must be 1 and those in `p` must be 0 (the lowering does this).
 *
 * Float dtypes accumulate in float, so a fp16 convolution with a contraction
 * extent in the thousands does not lose the reduction to rounding.
 * HIP_DTYPE_INT32 is a spatial-rank-2 convolution that accumulates in int64
 * and stores a wrapping int32. Its trailing spatial slots must be the identity
 * (extent / kernel / stride / dilation 1, pad 0).
 *
 * Supported hip_dtypes: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16,
 * HIP_DTYPE_BFLOAT16, HIP_DTYPE_INT32. All of input / weights / bias / output
 * share the dtype.
 *
 * Returns: 0 on success, non-zero on failure.
 */
HIP_KERNEL_API int hip_conv(
    void* stream,
    const void* input,
    const void* weights,
    const void* bias,         /* nullable */
    void* output,
    int hip_dtype,
    int spatial_rank,
    int64_t N, int64_t Cin, int64_t Cout,
    int64_t in_d0, int64_t in_d1, int64_t in_d2,
    int64_t out_d0, int64_t out_d1, int64_t out_d2,
    int64_t k0, int64_t k1, int64_t k2,
    int64_t s0, int64_t s1, int64_t s2,
    int64_t p0, int64_t p1, int64_t p2,
    int64_t dil0, int64_t dil1, int64_t dil2,
    int64_t group,
    hip_conv_workspace_fn workspace_fn,  /* nullable, see "Workspace" above */
    void* workspace_ctx);

/* =========================================================================
 * ConvTranspose — forward transposed convolution (2D spatial)
 * =========================================================================
 *
 * Forward ONNX ConvTranspose over an `(N, C, H, W)` input against a
 * `(C, M/group, kH, kW)` filter -- input channels first, unlike forward Conv's
 * `(M, C/group, ...)` -- writing `(N, M, out_h, out_w)` in the same row-major
 * layout. Arbitrary stride, dilation, group and asymmetric padding;
 * per-channel `bias` is optional (pass NULL) and is fused into the
 * accumulator.
 *
 * ONNX defines this by scattering each input element across a strided footprint
 * of the output. The kernel inverts that into a gather, so it uses no atomics
 * and its result does not depend on scheduling order.
 *
 * As in `hip_conv`, only `pads_begin` is in the ABI. Padding on a transposed
 * convolution crops the output, and cropping at the far end only removes
 * output positions, which the caller has already accounted for in `out_h` /
 * `out_w`. `output_padding` is absent for the same reason: it only extends
 * `out_h` / `out_w`, and the cells it adds are ones no input reaches, so they
 * come out as just the bias.
 *
 * Accumulation is in float for every dtype.
 *
 * Supported hip_dtypes: HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16,
 * HIP_DTYPE_BFLOAT16. All of input / weights / bias / output share the dtype.
 * Returns: 0 on success, non-zero on failure.
 */
HIP_KERNEL_API int hip_conv_transpose(
    void* stream,
    const void* input,
    const void* weights,
    const void* bias,         /* nullable */
    void* output,
    int hip_dtype,
    int64_t N, int64_t Cin, int64_t Cout,
    int64_t in_h, int64_t in_w,
    int64_t out_h, int64_t out_w,
    int64_t k_h, int64_t k_w,
    int64_t s_h, int64_t s_w,
    int64_t pad_top, int64_t pad_left,
    int64_t dil_h, int64_t dil_w,
    int64_t group);

// fp16 GEMV out[N] = a[K] . B[K, N] with B row-major (N contiguous), fp32
// accumulation. For single-row decode MatMuls, from MoE routers (N=128) to
// dense projections.
// N must be a multiple of 8 and B 16-byte aligned; returns -1 otherwise.
HIP_KERNEL_API int hip_gemv_f16_kn(void* stream, const void* a, const void* B,
                                   void* out, int64_t K, int64_t N);

// fp32 GEMV out[n] = a[K] . B[n, :] with B row-major [N, K] (K contiguous),
// fp32 accumulation: a one-row MatMul against a transposed B. float4 loads
// when K is a multiple of 4 and a and B are 16-byte aligned.
HIP_KERNEL_API int hip_gemv_f32_nk(void* stream, const void* a, const void* B,
                                   void* out, int64_t K, int64_t N);

// fp32 variant of hip_gemv_f16_kn (fp32 MoE routers). N must be a multiple of
// 4 and B 16-byte aligned; returns -1 otherwise.
HIP_KERNEL_API int hip_gemv_f32_kn(void* stream, const void* a, const void* B,
                                   void* out, int64_t K, int64_t N);

/* =========================================================================
 * WMMA GEMM (Small-M Matrix Multiply via Wave Matrix Multiply-Accumulate)
 * =========================================================================
 *
 * Computes C[M,N] = A[M,K] * B[K,N] using RDNA 3+ WMMA instructions.
 * FP16 inputs, FP32 accumulation, FP16 output. All matrices row-major.
 *
 * Designed for M <= 512 where hipBLASLt's register-heavy tiling (256 VGPRs,
 * 4/16 occupancy) underperforms. This kernel targets ~30 VGPRs and 16/16
 * occupancy via 16x16 WMMA tiles.
 *
 * Requires K and N to be multiples of 16.
 *
 * Parameters:
 *   stream - hipStream_t cast to void*
 *   A      - GPU pointer to activation matrix [M, K] row-major (fp16)
 *   B      - GPU pointer to weight matrix [K, N] row-major (fp16)
 *   C      - GPU pointer to output matrix [M, N] (fp16)
 *   M      - number of rows in A / output
 *   K      - inner dimension (reduction axis), must be multiple of 16
 *   N      - number of columns in B / output, must be multiple of 16
 *
 * Returns: 0 on success, non-zero on failure
 */
HIP_KERNEL_API int hip_gemm_wmma_fp16(void* stream, const void* A, const void* B,
                       void* C, int M, int K, int N);

/* ==================================================================
 * KV-Pareto KV-cache codecs (hip/kv_pareto/). Experimental: compiled by
 * default (HIP_EP_ENABLE_KV_PARETO=ON), inference opt-in through
 * HIPDNN_EP_USE_KV_PARETO=1. Implemented: per-token k8v8_g32_planar_v1.
 * =========================================================================
 *
 * The codec lives inside the GQA cache tensors: each [1, 4, C, 140] FP16
 * carrier tensor holds 4*C*280 bytes as a planar block of INT8 payload
 * [4][C][256], BF16 scales [4][C][8] and INT8 zero points [4][C][8] (asymmetric
 * per token, KV head and 32-channel group). Geometry: batch 1, 4 KV heads,
 * head dimension 256, 16 or 24 query heads, FP16 activations, causal,
 * C <= 262272 (a 256K prompt plus 128 generated tokens), at most 262144 new
 * tokens per call. Return 0 on success and -1 on invalid arguments, an
 * unsupported device or a launch failure. */
#define HIP_EP_KV_PARETO_K8V8_WIDTH 140 /* FP16 carriers per token and head */
/* Validated bounds, the same as Ring attention's (hip-ep PR #1366). */
#define HIP_EP_KV_PARETO_MAX_CAPACITY 262272
#define HIP_EP_KV_PARETO_MAX_NEW_TOKENS 262144
/* 1 when this kernel library carries KV-Pareto device code and the current
 * device is a validated target (gfx1151 or gfx1201). */
HIP_KERNEL_API int hip_kv_pareto_device_supported(void);
HIP_KERNEL_API int hip_kv_pareto_k8v8_supported(int num_heads, int kv_num_heads,
                                                int head_dim);
/* Workspace bytes hip_kv_pareto_k8v8_gqa needs for this call (0 = unsupported). */
HIP_KERNEL_API size_t hip_kv_pareto_k8v8_workspace(int num_heads, int seq_q,
                                                   int past);
/* Quantize `count` BSHD FP16 K/V tokens into cache rows [start, start+count). */
HIP_KERNEL_API int hip_kv_pareto_k8v8_encode(void* stream, const void* key,
                                             const void* value, void* k_cache,
                                             void* v_cache, int start,
                                             int count, int capacity);
/* One GQA call over a K8V8 KV-Pareto cache; picks the phase itself.
 * Q/K/V/output are BSHD FP16 with seq_q rows; `past` packed rows are already
 * in the cache.
 *   seq_q == 1 && past > 0: decode over packed history + direct current K/V;
 *                           writes packed row `past`.
 *   otherwise:              prefill over [dequantized history | direct new
 *                           K/V]; writes packed rows [past, past + seq_q).
 * prefill_config: optional {hb, qw, mt, bkv, nd} for the v8x flash prefill
 * (hip_gqa_flash_prefill_v3_configured); NULL self-tunes online. */
HIP_KERNEL_API int hip_kv_pareto_k8v8_gqa(void* stream, const void* query,
                                          const void* key, const void* value,
                                          void* k_cache, void* v_cache,
                                          void* output, int num_heads,
                                          int seq_q, int past, int capacity,
                                          float scale, void* workspace,
                                          size_t bytes,
                                          const int* prefill_config);

/* ===================================================================
 * K-quant projections and token-major GQA (hip/kquant, hip/token_major_gqa)
 *
 * Packed weights are an [N, K] matrix of Q4_K, Q5_K or Q6_K blocks
 * (format_id: HIP_KQUANT_FORMAT_*), read in place; Q8_1 activations are
 * 36-byte blocks of 32 values. Layouts are in hip/kquant_abi.h. Leading
 * dimensions fold into batch_count; M rows of K values a batch. Return 0 on
 * success.
 * =================================================================== */

/* The F32 pre-mix and post-mix-norm (llama.cpp's ggml path) that also write
 * `output` / `normed` as Q8_1 blocks into `quantized`, as hip_quantize_q8_1
 * writes them with K a multiple of 32 dividing the row (hidden % 32 == 0):
 * `sum_integer` holds one row's integer sums (hip/kquant_abi.h). */
HIP_KERNEL_API int hip_hyper_connection_pre_mix_q8_1(
    void *stream, const float *streams, const float *pre_mix, float *output,
    void *quantized, int64_t rows, int64_t branches, int64_t hidden,
    int feature_gate, int gate_sigmoid, float reduction_scale,
    int sum_integer);
HIP_KERNEL_API int hip_hyper_connection_post_mix_norm_q8_1(
    void *stream, const float *streams, const float *block_output,
    const float *gate, const float *stream_mix, const float *scale,
    float *residual, float *normed, void *quantized, int64_t rows,
    int64_t branches, int64_t hidden, int feature_gate, int gate_activation,
    float epsilon, int sum_integer);

HIP_KERNEL_API int hip_quantize_q8_1(void *stream, const float *activation,
                                     void *quantized_activation, int64_t M,
                                     int64_t K, int64_t batch_count);

/* Each of `rows` rows [K] divided by its divisor
 * exp(exp_scale * clamp(ceil(log_scale * log(amax_scale * max|row|)),
 * exponent_min, exponent_max)), quantized into Q8_1 as hip_quantize_q8_1
 * does, and the divisors into `scales` [rows], each times
 * `multipliers[row]` when `multipliers` is not null. */
HIP_KERNEL_API int hip_quantize_q8_1_row_scaled(
    void *stream, const float *activation, void *quantized_activation,
    float *scales, int64_t rows, int64_t K, float amax_scale, float log_scale,
    float exponent_min, float exponent_max, float exp_scale,
    const float *multipliers);

/* hip_quantize_q8_1 of the value act(activation * input_scale)
 * (input_activation a hip_kquant_quantize_input_t: SiLU x / (1 + exp(-x)), or
 * max(x, 0) squared) times gate_act(gate[i]) when `gate` is not null
 * (gate_activation a hip_kquant_quantize_gate_t: the sigmoid
 * 1 / (1 + exp(-g))), each step an F32 operation. */
HIP_KERNEL_API int hip_quantize_q8_1_prologue(
    void *stream, const float *activation, void *quantized_activation,
    int64_t M, int64_t K, int64_t batch_count, float input_scale,
    int input_activation, const float *gate, int gate_activation);

/* residual = lhs + rhs, then RMSNorm(residual) * scale into Q8_1, and into
 * `normalized` as F32 when it is not null. With `rhs_scale` the addend is
 * RMSNorm(rhs) * rhs_scale (epsilon `rhs_epsilon`) instead: a sandwich
 * norm's post-norm of the block's output, added to the residual stream. */
HIP_KERNEL_API int hip_skip_rms_norm_q8_1(void *stream, const float *lhs,
                                          const float *rhs, const float *scale,
                                          float *residual,
                                          void *quantized_activation,
                                          int64_t row_count, int64_t K,
                                          float epsilon, float *normalized,
                                          const float *rhs_scale,
                                          float rhs_epsilon);

/* hip_kquant_matmul_q8_1 of one activation row by up to four weights of one
 * format and K (`parts` of them, part p's `Ns[p]` rows from
 * packed_weights[p] into outputs[p]) in one launch: a layer's projections of
 * the same input (Q, K and V; a Mamba-2 in_proj's parts). One row only. */
HIP_KERNEL_API int hip_kquant_matmul_q8_1_parts(
    void *stream, const void *quantized_activation,
    const void *const *packed_weights, float *const *outputs,
    const int64_t *Ns, int parts, int64_t K, int format_id);

/* Each `group_width` values of `rows` rows [K] (input * gate / (1 +
 * exp(-gate)) when `gate` is not null) RMS-normalized (epsilon) and
 * multiplied by `gamma` (its value at each row offset modulo
 * `gamma_period`: group_width, or K for a weight a group), quantized into
 * Q8_1 as hip_quantize_q8_1 quantizes `rows` rows. group_width is a multiple
 * of 32 dividing K. */
HIP_KERNEL_API int hip_rms_norm_q8_1(void *stream, const float *input,
                                     const float *gate, const float *gamma,
                                     int64_t gamma_period,
                                     void *quantized_activation, int64_t rows,
                                     int64_t K, int64_t group_width,
                                     float epsilon);

/* Reads `bytes` of `data` (its whole 16-byte words) on `workgroups`
 * workgroups and drops them: they are then in the last-level cache for
 * whatever reads them next. */
HIP_KERNEL_API int hip_prefetch_bytes(void *stream, const void *data,
                                      size_t bytes, int workgroups);

/* GGML's GET_ROWS of a packed table: rows `indices` (index_count of them,
 * each below row_count) of `table`, width values each in format_id's blocks,
 * decoded to F32 [index_count, width]. An index out of range writes NaNs and
 * sets *error_flag (device memory) to -1. */
HIP_KERNEL_API int hip_kquant_get_rows(void *stream, const void *table,
                                       const int32_t *indices, float *output,
                                       int64_t index_count, int64_t row_count,
                                       int64_t width, int format_id,
                                       int *error_flag);

/* A strided read of `src` made dense: element (i0, i1, i2, i3) of `dst`
 * (extents[0..3], outermost first) is source element
 * offset + sum(i_d * strides[d]); elements are moved as words of
 * element_bytes (1, 2, 4 or 8). extents and strides are host arrays. */
HIP_KERNEL_API int hip_strided_gather(void *stream, void *dst, const void *src,
                                      int64_t element_bytes,
                                      const int64_t *extents, int64_t offset,
                                      const int64_t *strides);

/* Two to eight rows run llama.cpp's MMVQ over several columns, whose
 * Q4_K/Q5_K minimums take the quants' integer sums as llama.cpp's do. */
/* A few F32 rows [batches, rows, K] by dense matrices [batches, N, K] (K
 * contiguous) of f32, f16 or bf16 weights (format), into output
 * [batches, rows, N], accumulated in F32: llama.cpp's ggml path's decode
 * step by a weight kept dense, batch b's rows by matrix b.
 * hip_ggml_gemv_supported says whether the call fits (at most 4 rows a
 * batch, at most 65535 batches, rows of whole 16-byte chunks, 16-byte aligned
 * input and weight). */
#define HIP_GGML_GEMV_F32 0
#define HIP_GGML_GEMV_F16 1
#define HIP_GGML_GEMV_BF16 2
HIP_KERNEL_API int hip_ggml_gemv_supported(const void *input,
                                           const void *weight, int64_t rows,
                                           int64_t N, int64_t K,
                                           int64_t batches, int format);
HIP_KERNEL_API int hip_ggml_gemv(void *stream, const float *input,
                                 const void *weight, float *output,
                                 int64_t rows, int64_t N, int64_t K,
                                 int64_t batches, int format);

/* `count` f32 values as bf16 by dropping their low 16 bits, into
 * `narrowed`; sets *inexact (device memory, zeroed by the caller) when any
 * value had one of those bits set, so the bf16 copy holds the same values
 * exactly when it stays zero. */
HIP_KERNEL_API int hip_ggml_narrow_exact(void *stream, const float *source,
                                         void *narrowed, int64_t count,
                                         int *inexact);

/* Any number of F32 rows [rows, K] by a narrow dense matrix [N, K] (N at
 * most 8; K contiguous, format as hip_ggml_gemv's) into output [rows, N],
 * accumulated in F32: a prompt's product by a weight kept dense of a few
 * outputs (a shared expert's gate, a hyper-connection's mixing weights).
 * hip_ggml_narrow_matmul_supported says whether the call fits (rows of whole
 * 16-byte chunks, 16-byte aligned input and weight). */
HIP_KERNEL_API int hip_ggml_narrow_matmul_supported(const void *input,
                                                    const void *weight,
                                                    int64_t rows, int64_t N,
                                                    int64_t K, int format);
HIP_KERNEL_API int hip_ggml_narrow_matmul(void *stream, const float *input,
                                          const void *weight, float *output,
                                          int64_t rows, int64_t N, int64_t K,
                                          int format);

/* F32 rows [rows, K] as F16 for a product by an F16 weight, each times the
 * power of two that brings its norm below one: its products are then at most
 * the weight rows' norms and stay in F16's range. hip_ggml_scale_rows takes
 * the product [rows, N] back to F32 by the inverses in `scales` [rows]. */
HIP_KERNEL_API int hip_ggml_half_rows(void *stream, const float *input,
                                      void *output, float *scales, int64_t rows,
                                      int64_t K);
HIP_KERNEL_API int hip_ggml_scale_rows(void *stream, const void *input,
                                       const float *scales, float *output,
                                       int64_t rows, int64_t N);

HIP_KERNEL_API int hip_kquant_matmul_q8_1(void *stream,
                                          const void *quantized_activation,
                                          const void *packed_weights,
                                          float *output, int64_t M, int64_t N,
                                          int64_t K, int64_t batch_count,
                                          int format_id);

/* act(activation * gate^T) * (activation * up^T), act a hip_kquant_glu_t
 * (SiLU or GELU's tanh approximation). Several rows need `output_scratch` of
 * M * N floats for the gate projection. */
HIP_KERNEL_API int hip_kquant_swiglu_q8_1(
    void *stream, const void *quantized_activation, const void *gate_weights,
    const void *up_weights, float *output, int64_t M, int64_t N, int64_t K,
    int64_t batch_count, int gate_format_id, int up_format_id, int activation,
    void *output_scratch, size_t output_scratch_size);

/* act(gate) * up over `count` floats (`output` may be `up`), act a
 * hip_kquant_glu_t: a gated product's epilogue. */
HIP_KERNEL_API int hip_kquant_glu_f32(void *stream, const float *gate,
                                      const float *up, float *output,
                                      int64_t count, int activation);

/* A mixture of experts' products (GGML's MUL_MAT_ID). Packed weights are
 * [E, N, K]: expert_count matrices one after another. expert_ids [T, S] chose
 * an expert per route; route s of token t reads Q8_1 activation row
 * (t, s % activation_routes) of [T, R, K]. `bias`, when not null, holds a row
 * [E, N] per expert added to its products (GGML's ADD_ID). Expert ids out of
 * range set `device_error_flag` (an int on the device) and write NaN. */
HIP_KERNEL_API int hip_kquant_mul_mat_id_q8_1(
    void *stream, const void *quantized_activations, const void *packed_weights,
    const int32_t *expert_ids, const float *bias, float *output,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int format_id,
    void *device_error_flag);


/* Each token's S routes (activations [T, S, K]) by their experts, plus the
 * expert's `bias` row [E, N] when not null, each times route_weights [T, S]
 * (and its expert's `expert_scale` [E] when that is not null), added in
 * route order: output [T, N]. Then `addend` [T, N] when not null, times
 * sigmoid(addend_gate [T]) when that is not null (a shared expert and its
 * gate), is added; or, with `shared_activation` (`addend` null), the addend
 * a shared expert's down projection makes here: Q8_1 `shared_activation`
 * [T, shared_K] by `shared_weights` [N, shared_K] in `shared_format_id`
 * (Q8_0), times sigmoid(addend_gate) alike. */
HIP_KERNEL_API int hip_kquant_mul_mat_id_weighted_sum_q8_1(
    void *stream, const void *quantized_activations, const void *packed_weights,
    const int32_t *expert_ids, const float *route_weights, const float *bias,
    float *output, int64_t token_count, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int format_id,
    void *device_error_flag, const float *addend, const float *addend_gate,
    const void *shared_activation, const void *shared_weights, int64_t shared_K,
    int shared_format_id, const float *expert_scale);

/* The GLU of each route's gate and up projections, each with its expert's
 * bias row [E, N] when not null: SiLU(gate) * up, or with a positive `limit`
 * GGML's SWIGLU_OAI as hip_swiglu_clamped computes it (alpha, beta, limit),
 * or GEGLU (GELU's tanh form) when `gelu`. Output [T, S, N]. A fused gate-up
 * weight when `expert_rows` is not 0: each expert's matrix of expert_rows
 * rows, the gate's N from row `gate_row_offset`, the up's from
 * `up_row_offset` (no biases then). `q8_output` (nullable) as the _q8out
 * entries'. */
HIP_KERNEL_API int hip_kquant_mul_mat_id_glu_q8_1(
    void *stream, const void *quantized_activations, const void *gate_weights,
    const void *up_weights, const int32_t *expert_ids, float *output,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int gate_format_id,
    int up_format_id, const float *gate_bias, const float *up_bias, float alpha,
    float beta, float limit, int gelu, int64_t expert_rows,
    int64_t gate_row_offset, int64_t up_row_offset, void *device_error_flag,
    void *q8_output, unsigned *block_counters);

/* The routed GLU of a fused gate-up product [rows, row_width]: columns
 * gate_offset and up_offset on, N each, into `output` [rows, N]. */
HIP_KERNEL_API int hip_kquant_moe_glu_fused_f32(
    void *stream, const float *product, float *output,
    const int32_t *expert_ids, int64_t rows, int64_t N, int64_t expert_count,
    int64_t row_width, int64_t gate_offset, int64_t up_offset, int gelu,
    float alpha, float beta, float limit, void *device_error_flag);

/* A row program (hip.row_program): `rows_count` rows of K values (K a
 * multiple of 32 when the program stores Q8_1), each run through
 * `instructions` instructions of 4 int32 (`code`: opcode, destination, a, b)
 * on `registers` row registers and HIP_ROW_PROGRAM_MAX_SCALARS scalar slots:
 *   LOAD d, i          register d = row of rows[i] (F16 when bit i of
 *                      `half_rows` is set, F32 otherwise)
 *   RMS s, r, eps      scalar s = 1 / sqrt(mean(r^2) + eps) (eps's F32 bits)
 *   CENTER d, r        d = r - mean(r)
 *   SCALE d, r, s      d = r * scalar s
 *   MUL_VECTOR d, r, v d = r * vectors[v] (K values)
 *   MUL_SCALAR d, r, v d = r * vectors[v][0]
 *   ADD_VECTOR d, r, v d = r + vectors[v] (K values)
 *   MIN_SCALAR d, r, v d = min(r, vectors[v][0]) / max (a NaN of r kept, as
 *   / MAX_SCALAR       hip.min and hip.max keep it)
 *   ADD d, r, q / MUL  d = r + q / r * q
 *   GELU d, r, tanh    d = GELU(r), its tanh form when `tanh` is 1
 *   STORE o, r         outputs[o] (F32 rows) = r
 *   STORE_F16 o, r     outputs[o] (F16 rows) = r rounded to F16
 *   STORE_Q8 o, r      outputs[o] (Q8_1 rows) = r quantized, as
 *                      hip_quantize_q8_1 quantizes it. */
/* (hip/row_program_abi.h: the opcodes and limits.) */
HIP_KERNEL_API int hip_row_program(void *stream, const void *const *rows,
                                   int row_count_inputs, int half_rows,
                                   const float *const *vectors,
                                   int vector_count, void *const *outputs,
                                   int output_count, const int32_t *code,
                                   int instructions, int registers,
                                   int64_t rows_count, int64_t K);

/* The products above, with their values quantized as they are written:
 * `q8_output` receives the output's rows (N a multiple of 32) in Q8_1, as
 * hip_quantize_q8_1_prologue would make them from `output` with
 * `output_activation` (0 none, 2 max(v, 0) squared; the GLUs' none), which
 * is still written. `block_counters` holds one zero counter a Q8_1 block of
 * the output, left zero: the decode kernels count each block's values in it
 * and the lane group that completes a block writes it; other paths quantize
 * the output after. */
HIP_KERNEL_API int hip_kquant_matmul_q8_1_q8out(
    void *stream, const void *quantized_activation, const void *packed_weights,
    float *output, int64_t M, int64_t N, int64_t K, int64_t batch_count,
    int format_id, void *q8_output, int output_activation,
    unsigned *block_counters);
HIP_KERNEL_API int hip_kquant_swiglu_q8_1_q8out(
    void *stream, const void *quantized_activation, const void *gate_weights,
    const void *up_weights, float *output, int64_t M, int64_t N, int64_t K,
    int64_t batch_count, int gate_format_id, int up_format_id, int activation,
    void *output_scratch, size_t output_scratch_size, void *q8_output,
    unsigned *block_counters);
HIP_KERNEL_API int hip_kquant_mul_mat_id_q8_1_q8out(
    void *stream, const void *quantized_activations, const void *packed_weights,
    const int32_t *expert_ids, const float *bias, float *output,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int format_id,
    void *device_error_flag, void *q8_output, int output_activation,
    unsigned *block_counters);

/* MMQ runs a product in the tile width (activation columns a tile) its
 * autotune table resolves for the product's shape (autotune/kquant_mmq;
 * HIPDNN_KQUANT_MMQ_LUT_LOG=1 logs each shape's width once). The _configured
 * entries below run it in `tile_width` instead (16, 32, ..., 128; 0 resolves
 * it), for the table's sweep and for tests: -1 when that width does not run
 * the product. A width runs it when the format's row tile at that width,
 * hip_kquant_mmq_tile_rows (0: no tile), divides N. */
HIP_KERNEL_API int hip_kquant_mmq_tile_rows(int format_id, int tile_width);


/* A mixture of experts' products by MMQ (gfx1151, many tokens): the routed
 * rows sorted by expert into `workspace` (hip_kquant_mmq_moe_workspace_bytes
 * of it) with their activations packed for MMQ by _prepare, then each
 * expert's tile products by _matmul into output [T, S, N]; one prepare
 * serves several matmuls of the same activations and
 * ids, in stream order (a matmul lists its column tiles in the workspace). */
HIP_KERNEL_API int hip_kquant_mmq_moe_is_supported(int64_t token_count,
                                                   int64_t selected_experts,
                                                   int64_t expert_count,
                                                   int64_t N, int64_t K,
                                                   int format_id);
HIP_KERNEL_API size_t hip_kquant_mmq_moe_workspace_bytes(
    int64_t token_count, int64_t selected_experts, int64_t expert_count,
    int64_t K);
HIP_KERNEL_API int hip_kquant_mmq_moe_prepare(
    void *stream, const void *quantized_activations, const int32_t *expert_ids,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t K, int format_id, void *workspace,
    void *device_error_flag);
HIP_KERNEL_API int hip_kquant_mmq_moe_matmul(
    void *stream, const void *workspace, const void *quantized_activations,
    const void *packed_weights, float *output, int64_t token_count,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int format_id);
HIP_KERNEL_API int hip_kquant_mmq_moe_matmul_configured(
    void *stream, const void *workspace, const void *quantized_activations,
    const void *packed_weights, float *output, int64_t token_count,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int format_id, int tile_width);
/* The gated routed product act(gate) * up (`activation` a hip_kquant_glu_t)
 * in one MMQ pass over each expert's gate and up matrices (N rows each, one
 * format) after _prepare, into output [T, S, N]: K whole 256-value steps and
 * a tile dividing the rows, else -1 (nothing run). */
HIP_KERNEL_API int hip_kquant_mmq_moe_glu(
    void *stream, const void *workspace, const void *gate_weights,
    const void *up_weights, float *output, int64_t token_count,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int format_id, int activation);

/* projected [T, S, N], plus each route's expert's `bias` row [E, N] when not
 * null, times route_weights [T, S], added in route order; then `addend` and
 * `addend_gate` as hip_kquant_mul_mat_id_weighted_sum_q8_1 adds them. */
HIP_KERNEL_API int hip_kquant_moe_weighted_sum_f32(
    void *stream, const float *projected, const int32_t *expert_ids,
    const float *route_weights, const float *bias, float *output,
    int64_t tokens, int64_t selected_experts, int64_t N, int64_t expert_count,
    void *device_error_flag, const float *addend, const float *addend_gate,
    const float *expert_scale);
/* A mixture of experts' routing, one row of router logits [experts] a token:
 * gate them (HIP_MOE_ROUTE_GATE_SOFTMAX: a softmax over the experts;
 * _SIGMOID: each logit's sigmoid, selected by the sigmoid plus `bias`
 * [experts] and weighted by the sigmoid alone; _NONE: the logits), select the
 * `selected_count` largest (ties to the lower expert) into expert_ids
 * [rows, selected], then their weights: divided by
 * max(their sum, denominator_floor) when the floor is positive (with
 * `additive_floor`, by sum + floor), or a softmax over them
 * (`delayed_softmax`, gate _NONE), times `scale`. The gates and bounds are
 * hip/moe_route_abi.h's. */
HIP_KERNEL_API int hip_moe_route(void *stream, const float *logits,
                                 float *weights, int32_t *expert_ids,
                                 int64_t row_count, int64_t expert_count,
                                 int64_t selected_count, int gate,
                                 float denominator_floor, int delayed_softmax,
                                 float scale, int additive_floor,
                                 const float *bias);

/* The routed GLU of `gate` and `up` rows [rows, N] (`output` may be `up`),
 * as hip_kquant_mul_mat_id_glu_q8_1 ends: each with its row's expert's
 * bias when not null. */
HIP_KERNEL_API int hip_kquant_moe_glu_f32(
    void *stream, const float *gate, const float *up, float *output,
    const int32_t *expert_ids, const float *gate_bias, const float *up_bias,
    int64_t rows, int64_t N, int64_t expert_count, float alpha, float beta,
    float limit, void *device_error_flag);

/* Each routed row of `output` [rows, N] plus its expert's `bias` row [E, N]. */
HIP_KERNEL_API int hip_kquant_moe_bias_f32(void *stream, float *output,
                                           const int32_t *expert_ids,
                                           const float *bias, int64_t rows,
                                           int64_t N, int64_t expert_count,
                                           void *device_error_flag);

/* GGML's SSM_CONV of one sequence with its state in place: x [tokens,
 * channels] token-major, weights [channels, kernel], state [channels,
 * kernel - 1]; output[t, c] = act(sum_k sx[c][t + k] * weights[c][k] +
 * bias[c]) with sx[c] the state's columns then the tokens', bias [channels]
 * when not null, act SiLU when `activation` is 1; new_state (which may be
 * `state`) gets sx[c]'s last kernel - 1 columns. */
HIP_KERNEL_API int hip_ssm_conv_ggml_cache_f32(
    void *stream, const float *x, const float *weights, const float *state,
    float *output, float *new_state, int64_t tokens, int64_t channels,
    int64_t kernel, int activation, const float *bias);

/* GGML's gated delta rule of one sequence over packed rows qkv [T,
 * (2 Hk + Hv) D] (q heads, k heads, v heads): q and k normalized by
 * 1 / sqrt(sum(x^2) + norm_epsilon), value head h reading q/k head h mod Hk,
 * the gate exp(a[h] softplus(alpha[t, h] + dt_bias[h])), beta
 * sigmoid(beta[t, h]); attention rows [T, Hv D] into `out`, scaled by
 * 1 / sqrt(D), the state [Hv, D, D] from initial_state to final_state (which
 * may be the same buffer); `workspace` as hip_gated_delta_net_ggml's (batch
 * 1). */
HIP_KERNEL_API int hip_gated_delta_net_ggml_packed(
    void *stream, const float *qkv, const float *alpha, const float *beta,
    const float *dt_bias, const float *a, const float *initial_state,
    float *out, float *final_state, int64_t seq_len, int64_t num_heads_qk,
    int64_t num_heads_v, int64_t head_size, float norm_epsilon,
    void *workspace);

/* The F32 activation is quantized into `q8_1_scratch` on the way. */
HIP_KERNEL_API int hip_kquant_matmul(
    void *stream, const float *activation, const void *packed_weights,
    float *output, int64_t M, int64_t N, int64_t K, int64_t batch_count,
    int format_id, void *q8_1_scratch, size_t q8_1_scratch_size);

/* llama.cpp's quantized tile product (MMQ) on gfx1151, for at least 9 rows;
 * K is a multiple of 256, or for a format of 32-value blocks at least 256 and
 * a multiple of 32 (a last part of 256 values run as a step shifted back
 * into the rows). MMQ-layout activations hold a row in whole 128-value
 * blocks and need HIP_KQUANT_MMQ_PADDING_BYTES of addressable padding past
 * the last input tile (a tile of 128 rows of four Q8_1 blocks). An
 * `mmq_scratch` (or hip_kquant_mmq_f32's `q8_scratch`) below holds them and,
 * past them, the partial sums of a product of few tiles split over a long K:
 * hip_kquant_mmq_scratch_bytes for `rows` rows of K by N rows of the format
 * (0 on overflow). hip_kquant_mmq_f32's F32 activations need
 * HIP_KQUANT_MMQ_F32_ALIGNMENT alignment. */
#define HIP_KQUANT_MMQ_PADDING_BYTES (128 * 4 * 36)
#define HIP_KQUANT_MMQ_F32_ALIGNMENT 16
HIP_KERNEL_API size_t hip_kquant_mmq_scratch_bytes(int64_t rows, int64_t N,
                                                   int64_t K, int format_id);

HIP_KERNEL_API int hip_kquant_mmq_is_supported(int64_t M, int64_t N, int64_t K,
                                               int64_t batch_count,
                                               int format_id);

/* Whether the product must start from standard Q8_1 blocks
 * (hip_kquant_mmq_from_q8_1): K has values past its whole 256-value steps;
 * otherwise F32 activations may be quantized straight into the MMQ layout
 * (hip_kquant_mmq_f32: as hip_quantize_q8_1 quantizes them for a format that
 * reads the blocks' sums). hip_kquant_mmq_packed_q8_1 runs only where K is
 * whole steps. */
HIP_KERNEL_API int hip_kquant_mmq_reads_q8_1(int64_t K, int format_id);

HIP_KERNEL_API int hip_kquant_mmq_packed_q8_1(void *stream,
                                              const void *mmq_activation,
                                              const void *packed_weights,
                                              float *output, int64_t M,
                                              int64_t N, int64_t K,
                                              int64_t batch_count,
                                              int format_id);
HIP_KERNEL_API int hip_kquant_mmq_packed_q8_1_configured(
    void *stream, const void *mmq_activation, const void *packed_weights,
    float *output, int64_t M, int64_t N, int64_t K, int64_t batch_count,
    int format_id, int tile_width);

HIP_KERNEL_API int hip_kquant_mmq_from_q8_1(
    void *stream, const void *quantized_activation, void *mmq_scratch,
    const void *packed_weights, float *output, int64_t M, int64_t N, int64_t K,
    int64_t batch_count, int format_id);

/* A gated product act(gate) * up (`activation` a hip_kquant_glu_t) in one
 * MMQ pass over both weight matrices (N rows each, one format), from
 * standard Q8_1 rows packed into `mmq_scratch`. Supported where K is whole
 * 256-value steps and a tile divides the rows. */
HIP_KERNEL_API int hip_kquant_mmq_glu_is_supported(int64_t M, int64_t N,
                                                   int64_t K,
                                                   int64_t batch_count,
                                                   int format_id);
HIP_KERNEL_API int hip_kquant_mmq_glu_from_q8_1(
    void *stream, const void *quantized_activation, void *mmq_scratch,
    const void *gate_weights, const void *up_weights, float *output, int64_t M,
    int64_t N, int64_t K, int64_t batch_count, int format_id, int activation);

/* Up to four products of one standard-Q8_1 activation (one format, K whole
 * 256-value steps, one sample) packed once for every part's MMQ, part p
 * `Ns[p]` rows of `weights[p]` into `outputs[p]`. -1 when a part is not
 * MMQ's: the caller runs them one by one. */
HIP_KERNEL_API int hip_kquant_mmq_parts_from_q8_1(
    void *stream, const void *quantized_activation, void *mmq_scratch,
    const void *const *weights, float *const *outputs, const int64_t *Ns,
    int parts, int64_t M, int64_t K, int format_id);

HIP_KERNEL_API int hip_kquant_mmq_f32(void *stream, const float *activation,
                                      void *q8_scratch,
                                      const void *packed_weights,
                                      float *output, int64_t M, int64_t N,
                                      int64_t K, int64_t batch_count,
                                      int format_id);

// GGML's SSM_SCAN with one decay per head (Mamba-2), one state snapshot:
//   states [rows, H, D, S] fp32, sequence b continuing row ids[b]
//   x [B, T, H, D], dt [B, T, H], a [H], b and c [B, T, G, S] fp32, x, B and
//     C read at `strides` (elements: x's sequence and token strides, then
//     B's, then C's - dense, or Mamba-2's xBC columns of one packed row), the
//     heads (groups) and their values dense within a token
//   output [B, T, H, D] of outputs, then the final states [B, H, D, S]
//     (in `final_states` when it is not null - which may be `states` only
//     when ids[b] == b for every b, as for a cache of one row read and
//     written in place)
// `skip` (one value a head, or null) adds skip[h] * x to each output
// (Mamba-2's D); `dt_bias` (one value a head, or null) is added to dt before
// its softplus. H a multiple of G, S at most 8 times the wave size. An id out
// of range sets the device error flag.
HIP_KERNEL_API int hip_ssm_scan_strided_f32(
    void *stream, const float *states, const float *x, const float *dt,
    const float *a, const float *b, const float *c, const int32_t *ids,
    const float *skip, const float *dt_bias, float *output,
    float *final_states, const int64_t *strides, int64_t state_rows,
    int64_t sequence_count, int64_t token_count, int64_t head_count,
    int64_t head_width, int64_t group_count, int64_t state_width,
    void *device_error_flag);

/* Sparse attention's indexer scores of one stream (llama.cpp's ggml path):
 * output[t, n] = sum_h weights[t, h] * max(q[t, h, :] . k[n, :], 0) +
 * mask[t or 0, n], q [tokens, heads, width] and weights F32, k [keys, width]
 * of k_bytes (2: f16, 4: f32), mask [mask_rows, keys] of mask_bytes. */
HIP_KERNEL_API int hip_lightning_indexer(void *stream, const float *q,
                                         const void *k, const float *weights,
                                         const void *mask, float *output,
                                         int64_t tokens, int64_t heads,
                                         int64_t width, int64_t keys,
                                         int64_t mask_rows, int k_bytes,
                                         int mask_bytes);

/* Per row of `rows` F32 rows of n, the I32 indices of its k largest (k <= n)
 * (GGML's TOP_K, whose order is unspecified; llama.cpp's ggml path): every
 * larger element in index order, then the ones equal to the k-th largest of
 * the lowest indices, the same on every run. Values compare as ordered F32
 * bit keys: -0 below +0; positive NaNs above +infinity and negative NaNs
 * below -infinity, NaNs of different payloads not equal. */
HIP_KERNEL_API int hip_select_top_k(void *stream, const float *input,
                                    int32_t *output, int64_t rows, int64_t n,
                                    int64_t k);

/* GGML's TOP_K_MASK: output [rows, cells] (element_bytes 2: f16, 4: f32) is
 * minus infinity but at the kept cells, which take mask's value (mask
 * [mask_rows, cells], mask_rows 1 or rows): the cells of each pick p =
 * top_k[r, j] in [0, Q) whose score[r, p] (when given) is above minus
 * infinity - p, or with blocks [Q, members] its block's members - and
 * extra [r, 0..extra_width) (when given). Q is block_count with blocks,
 * else score_width with scores, else cells. */
HIP_KERNEL_API int
hip_top_k_mask(void *stream, const void *mask, const int32_t *top_k,
               void *output, int64_t rows, int64_t cells, int64_t mask_rows,
               int64_t picks, const float *score, int64_t score_width,
               const int32_t *blocks, int64_t block_count, int64_t members,
               const int32_t *extra, int64_t extra_width, int element_bytes);

/* Attention of F32 `query` [B, T, H, D] over a token-major F16 cache
 * [B, capacity, G, D] under an additive F16 `mask` [1|B, T, capacity], into
 * F32 `output` [B, T, H, Dv], on the kernel its autotune table resolves for
 * the shape (autotune/token_major_gqa: the matrix-core kernel on gfx11, or
 * llama.cpp's tile kernel; HIPDNN_TOKEN_MAJOR_GQA_LUT_LOG=1 logs each
 * shape's choice once). The values are the
 * first Dv (`value_dim`) columns of `value_cache` [B, capacity, G,
 * `value_width`]: D itself, or a latent attention's narrower values read from
 * its keys' cache. `written_rows`, when
 * not null, are the `written_row_count` cache rows just written: rows past
 * the largest are not read. `sinks`, when not null, are a logit per query
 * head [H] that joins each query's softmax and attends to nothing.
 * `max_visible`, when not 0, bounds the finite entries of every mask row: a
 * bound well under the capacity has each query read only its visible rows
 * (llama.cpp's sparse flash attention, GGML's n_kv_max). `scratch`
 * of `scratch_size` bytes holds partial results;
 * hip_token_major_gqa_scratch_size bytes are what the shape wants, and less
 * runs with fewer parallel blocks, down to two. */
HIP_KERNEL_API int hip_token_major_gqa(
    void *stream, const float *query, const void *key_cache,
    const void *value_cache, const void *mask, float *output,
    int64_t batch_count, int64_t query_tokens, int64_t query_heads,
    int64_t kv_heads, int64_t cache_capacity, const int64_t *written_rows,
    int64_t written_row_count, int64_t head_dim, int64_t value_dim,
    int64_t value_width, int64_t mask_batch_count, float scale,
    const float *sinks, int64_t max_visible, void *scratch,
    size_t scratch_size);

/* hip_token_major_gqa on the kernel a caller names rather than the one its
 * autotune table resolves (autotune/token_major_gqa): llama.cpp's tile
 * kernel, the matrix-core one, or the streaming decode kernel. For the table's
 * sweep and for tests; -1 when the call cannot run there. */
#define HIP_TOKEN_MAJOR_GQA_KERNEL_TILE 0
#define HIP_TOKEN_MAJOR_GQA_KERNEL_WMMA 1
#define HIP_TOKEN_MAJOR_GQA_KERNEL_DECODE 2
HIP_KERNEL_API int hip_token_major_gqa_configured(
    void *stream, const float *query, const void *key_cache,
    const void *value_cache, const void *mask, float *output,
    int64_t batch_count, int64_t query_tokens, int64_t query_heads,
    int64_t kv_heads, int64_t cache_capacity, const int64_t *written_rows,
    int64_t written_row_count, int64_t head_dim, int64_t value_dim,
    int64_t value_width, int64_t mask_batch_count, float scale,
    const float *sinks, int64_t max_visible, void *scratch,
    size_t scratch_size, int kernel);

/* 0 when hip_token_major_gqa takes no call of this shape. */
HIP_KERNEL_API size_t hip_token_major_gqa_scratch_size(
    int64_t batch_count, int64_t query_tokens, int64_t query_heads,
    int64_t kv_heads, int64_t cache_capacity, int64_t head_dim,
    int64_t value_dim, int64_t max_visible);

/* fp16 causal paged attention. Metadata pointers may be host or device memory.
 * scratch is device memory of at least hip_paged_attention_scratch_bytes()
 * bytes for the same shape; it stages the metadata and holds the key-range
 * slice partials, and must stay untouched until the stream has consumed the
 * launch. key_cache and value_cache are updated in place; the caller supplies
 * the buffers to update. */
HIP_KERNEL_API size_t hip_paged_attention_scratch_bytes(
    int64_t num_heads, int64_t kv_num_heads, int64_t num_tokens,
    int64_t head_size, int64_t batch, int64_t block_size, int64_t max_blocks);
HIP_KERNEL_API int hip_paged_attention(
    void *stream, const void *query, const void *key, const void *value,
    void *key_cache, void *value_cache, const void *cumulative_sequence_length,
    const void *past_seqlens, const void *block_table, void *output,
    int64_t num_heads, int64_t kv_num_heads, int64_t num_tokens,
    int64_t head_size, int64_t batch, int64_t num_blocks, int64_t block_size,
    int64_t max_blocks, float scale, void *scratch, size_t scratch_bytes);


#ifdef __cplusplus
}
#endif

#endif /* HIP_CUSTOM_KERNELS_H */
