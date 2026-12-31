/*
 * Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "hip_custom_kernels.h"
#include "gqa_paged_attention.h"
#include "hip_arch_compat.h"
#include "debug_log.h"
#include "autotune/gqa/gqa_autotune.h"

static constexpr int GQA_THREADS = 256;
// Wavefront size: 32 on RDNA (wave32), 64 on CDNA (wave64, e.g. MI350). Keyed
// off the device-pass arch macros via hip_arch_compat.h so the shuffle-based
// reductions and per-wave shared-memory fan-in below span the whole hardware
// wave on both families.
static constexpr int WAVE_SIZE = HIPDNN_WAVE_SIZE;
static constexpr float LOG2E = 1.4426950408889634f;

// Environment overrides are read once and latched: a getenv per decode call
// would serialize every token through the CRT environment lock.
static int readEnvInt(const char* name) {
  const char* e = getenv(name);
  return e != nullptr ? atoi(e) : 0;
}

static bool envGqaDecodeScalar() {
  static const bool enabled = readEnvInt("HIPDNN_GQA_DECODE_SCALAR") != 0;
  return enabled;
}

static bool envGqaDecodeWmma() {
  static const bool enabled = readEnvInt("HIPDNN_GQA_DECODE_WMMA") != 0;
  return enabled;
}

static int envGqaDecodeSplits() {
  static const int value = readEnvInt("HIPDNN_GQA_DECODE_SPLITS");
  return value;
}

static int envGqaDecodeBkv() {
  static const int value = readEnvInt("HIPDNN_GQA_DECODE_BKV");
  return value;
}

static bool envGqaDecodeNoAutotune() {
  static const bool enabled = readEnvInt("HIPDNN_GQA_DECODE_NOAUTOTUNE") != 0;
  return enabled;
}

static bool envPrefillTuneDebug() {
  static const bool enabled = getenv("HIPDNN_PREFILL_TUNE_DEBUG") != nullptr;
  return enabled;
}

// Element-size dispatch helper for the pure data-movement kernels (transpose,
// kv-cache append/concat, kv-expand, split-qkv). These kernels only copy bytes
// of the element type, so templating them on T and selecting __half (2 bytes)
// vs float (4 bytes) is sufficient to fp32-enable the decomposed GQA path
// (Whisper no_causal). 2 == fp16, 4 == fp32; anything else is an error.
#define GQA_DISPATCH_BY_ELEM_SIZE(elem_size, FN, ...)                          \
  do {                                                                         \
    /* Clear any stale error so a launch failure is attributed to THIS         \
     * kernel, not blamed on the next op that happens to call                  \
     * hipGetLastError() (was misreported as "hip_layer_norm launch           \
     * failed" on the Whisper path). */                                        \
    (void)hipGetLastError();                                                   \
    if ((elem_size) == 2) {                                                    \
      FN<__half>(__VA_ARGS__);                                                 \
    } else if ((elem_size) == 4) {                                            \
      FN<float>(__VA_ARGS__);                                                  \
    } else {                                                                   \
      fprintf(stderr, "%s: unsupported element_size_bytes=%d (must be 2 or 4)\n", \
              __func__, (int)(elem_size));                                     \
      return -1;                                                               \
    }                                                                          \
  } while (0)

// Report (and return) the launch status of the kernel issued just above.
// hipGetLastError() returns + clears the most recent error, so pairing this
// with the clear in GQA_DISPATCH_BY_ELEM_SIZE (or an explicit clear before a
// raw <<<>>> launch) attributes errors to the correct kernel.
#define GQA_RETURN_LAUNCH_STATUS()                                             \
  do {                                                                         \
    hipError_t _gqa_err = hipGetLastError();                                   \
    if (_gqa_err != hipSuccess)                                                \
      fprintf(stderr, "[custom_kernels] %s launch failed: %s\n", __func__,     \
              hipGetErrorString(_gqa_err));                                     \
    return _gqa_err;                                                           \
  } while (0)

//===----------------------------------------------------------------------===//
// Algorithm: ONNX com.microsoft.GroupQueryAttention
//===----------------------------------------------------------------------===//
//
// This module implements the device kernels for the ONNX Runtime
// GroupQueryAttention (GQA) contrib operator as specified in
// docs/ContribOperators.md. The operator performs multi-head attention
// with grouped key/value heads (GQA), optional rotary positional
// embeddings (RoPE), and KV cache management.
//
// ONNX OPERATOR SPECIFICATION
// -----------------------------------------------------------------------
//   Attributes:
//     num_heads       (H)  — number of query heads             (e.g. 32)
//     kv_num_heads    (G)  — number of key/value heads         (e.g. 8)
//     scale                — attention scaling factor           (1/sqrt(d))
//     do_rotary            — apply RoPE inside the operator    (0 or 1)
//     rotary_interleaved   — RoPE pairing mode                 (0=half-rotated)
//     softcap              — soft capping for logits            (0=disabled)
//     local_window_size    — sliding window size for local attention (-1=full)
//     smooth_softmax       — use smooth softmax                (0 or 1)
//
//   Inputs (separate Q/K/V path):
//     [0] query       : (B, S, H*d)      — FP16, BSNH layout (3D)
//     [1] key         : (B, S, G*d)      — FP16, BSNH layout (3D)
//     [2] value       : (B, S, G*d)      — FP16, BSNH layout (3D)
//
//   Inputs (packed QKV path — key and value are absent):
//     [0] query       : (B, S, (H+2G)*d) — FP16, packed Q|K|V (3D)
//
//   Common inputs:
//     [3] past_key    : (B, G, P, d)     — FP16, BNSH layout (4D), P=past buf len
//     [4] past_value  : (B, G, P, d)     — FP16, BNSH layout (4D)
//     [5] seqlens_k   : (B,)             — INT32, seqlens_k[b] = total_seqlen - 1
//     [6] total_seqlen : scalar           — INT32
//     [7] cos_cache   : (max_pos, d/2)   — optional, when do_rotary=1
//     [8] sin_cache   : (max_pos, d/2)   — optional, when do_rotary=1
//     [9] position_ids: (B,) or (B,S)    — optional, not yet implemented
//    [10] attn_bias   : (B,H,S,T) etc.   — optional, not yet implemented
//    [11] head_sink   : (H,)             — optional, per-head smooth softmax factor
//
//   Outputs:
//     [0] output      : (B, S, H*d)      — FP16, BSNH layout (3D)
//     [1] present_key : (B, G, T, d)     — FP16, BNSH layout (4D), T=total_seqlen
//     [2] present_value: (B, G, T, d)    — FP16, BNSH layout (4D)
//
//   Layout equivalence:
//     ONNX 3D BSNH [B, S, H*d] == our 4D BSHD [B, S, H, d] (identical memory)
//     ONNX 4D BNSH [B, G, T, d] == our 4D BNSD [B, G, T, d] (identical memory)
//
// ALGORITHM — 12-STEP PIPELINE (Step 0 + Steps 1-11)
// -----------------------------------------------------------------------
// Given: B=batch, S=seq_q, T=total_seqlen(=past_len+S), H=num_heads,
//        G=kv_num_heads, d=head_dim, HPG=H/G (heads per group)
//
// Step 0: Split packed QKV (when key/value are absent)
//   Split packed input [B, S, (H+2G)*d] into Q [B*S, H*d], K [B*S, G*d],
//   V [B*S, G*d].  Skipped when separate Q/K/V inputs are provided.
//
// Step 1-2: RoPE (when do_rotary=1, skipped when do_rotary=0)
//   For each position s in [0, S), compute pos = past_len + s.
//   Half-rotated (non-interleaved) formula per head:
//     Q_out[d_i]          = Q[d_i]*cos[pos,d_i] - Q[d_i+half]*sin[pos,d_i]
//     Q_out[d_i+half]     = Q[d_i+half]*cos[pos,d_i] + Q[d_i]*sin[pos,d_i]
//   where half = d/2, d_i in [0, half). Same formula for K.
//   cos/sin cache: precomputed as cos(pos * theta_i), sin(pos * theta_i)
//   where theta_i = 1 / (base^(2*i/d)), base typically 10000.
//   Ref: onnxruntime/core/mlas/lib/rotary_embedding.cpp (MlasRotaryEmbedOneRow)
//
// Step 3: Q Transpose — BSHD [B,S,H,d] -> BNSD [B,H,S,d]
//   Transposes the middle two dimensions for batched GEMM compatibility.
//
// Step 4-5: KV Cache Update
//   Write new K (after RoPE) from BSHD [B,S,G,d] into BNSD cache [B,G,present_seq,d]
//   at positions [past_len, past_len+S). Same for V (V is never RoPE'd).
//   Fuses BSHD->BNSD transpose with the cache write.
//   Ref: onnxruntime/contrib_ops/cpu/bert/gqa_attention_base.h (ConcatStateChunkGQA)
//
// Step 6-7: KV Expand — G groups -> H heads
//   For each query head h, copy data from KV group g = h / HPG.
//   Produces K_exp, V_exp each of shape [B*H, T, d] (flattened for batched GEMM).
//   Ref: onnxruntime/contrib_ops/cpu/bert/gqa_attention_base.h line 238
//        (k = K + kv_input_chunk_length * (i / kv_num_heads_factor))
//
// Step 8: Score GEMM — S = K_exp^T * Q_trans * scale
//   hipBLASLt batched GEMM over B*H heads:
//     A = K_exp  [d, T]  col-major, transA=T -> op(A) = [T, d]
//     B = Q_trans [d, S]  col-major, transB=N -> op(B) = [d, S]
//     D = S      [T, S]  col-major
//   alpha = 1/sqrt(d), beta = 0.
//   Ref: onnxruntime/contrib_ops/cpu/bert/gqa_attention_base.h line 259
//        (math::GemmEx Q * K^T with alpha=scale)
//
// Step 9: Causal Mask + Softmax
//   Causal mask (prefill only, skipped when S==1):
//     S[k, q] = -inf  where k > past_len + q  (future tokens)
//   When local_window_size > 0, also masks distant past:
//     S[k, q] = -inf  where k < past_len + q - local_window_size + 1
//   This makes each query attend only to a sliding window of tokens.
//   Equivalent to ORT's approach of zeroing future positions and running
//   softmax on the valid window only (gqa_attention_base.h line 337).
//   Then column-wise softmax: for each query column, compute
//     softmax(S[:,q]) = exp(S[:,q] - max) / sum(exp(S[:,q] - max))
//   Smooth softmax (when head_sink is provided or smooth_softmax=1):
//     softmax_i = exp(x_i - m) / (exp(s - m) + sum_j exp(x_j - m))
//     where s = head_sink[h] (per-head) or 0 (ORT default when no sink).
//   Ref: onnxruntime/contrib_ops/cpu/bert/gqa_attention_base.h lines 297-354
//
// Step 10: Value GEMM — O = V_exp * softmax(S)
//   hipBLASLt batched GEMM over B*H heads:
//     A = V_exp  [d, T]  col-major, transA=N -> op(A) = [d, T]
//     B = S      [T, S]  col-major, transB=N -> op(B) = [T, S]
//     D = O      [d, S]  col-major
//   alpha = 1, beta = 0.
//   Ref: onnxruntime/contrib_ops/cpu/bert/gqa_attention_base.h line 458
//        (math::GemmEx attn_probs * V)
//
// Step 11: O Transpose — BNSD [B,H,S,d] -> BSHD [B,S,H,d]
//   Transposes back to match the ONNX output layout [B, S, H*d].
//   Ref: onnxruntime/contrib_ops/cpu/bert/attention_cpu_base.h line 414
//        (memcpy loop transposing BNSH -> BSNH)
//
// ONNX RUNTIME REFERENCE FILES
// -----------------------------------------------------------------------
//   Operator spec:       docs/ContribOperators.md (com.microsoft.GroupQueryAttention)
//   CPU GQA compute:     contrib_ops/cpu/bert/gqa_attention_base.h
//   CPU GQA entry:       contrib_ops/cpu/bert/group_query_attention.cc
//   Input validation:    contrib_ops/cpu/bert/group_query_attention_helper.h
//   RoPE (CPU, MLAS):    core/mlas/lib/rotary_embedding.cpp
//   RoPE (CUDA):         contrib_ops/cuda/bert/rotary_embedding_impl.cu
//   CUDA GQA:            contrib_ops/cuda/bert/group_query_attention_impl.cu
//   CUDA fused QKV+RoPE: contrib_ops/cuda/bert/group_query_attention_qkv.cuh
//
// DATA FLOW (GPU buffer names)
// -----------------------------------------------------------------------
//  Packed QKV path (when key/value absent):
//    query --[Step 0: Split]--> d_Q, d_K, d_V
//  Separate Q/K/V path:
//    d_Q = query, d_K = key, d_V = value
//
//  d_Q --[Step 1: RoPE]--> d_Qroped --[Step 3: Transpose]--> d_Qtrans
//  d_K --[Step 2: RoPE]--> d_Kroped --[Step 4: Cache]-------> d_Kcache
//  d_V --------------------------------[Step 5: Cache]-------> d_Vcache
//
//  d_Kcache --[Step 6: Expand]--> d_Kexp --+
//  d_Vcache --[Step 7: Expand]--> d_Vexp --+--> GEMMs
//  d_Qtrans ----------------------------->-+
//
//  d_Kexp, d_Qtrans --[Step 8:  Score GEMM]-----------> d_S
//  d_S ---------------[Step 9:  Causal Mask + Softmax]-> d_S (in-place)
//  d_Vexp, d_S -------[Step 10: Value GEMM]-----------> d_O
//  d_O ---------------[Step 11: Transpose]-------------> d_Obshd (output)
//
//===----------------------------------------------------------------------===//

// -------------------------------------------------------------------------
// Step 1-2: RoPE -- Rotary Positional Embedding (half-rotated)
// -------------------------------------------------------------------------
// Applies to Q (Step 1) and K (Step 2) independently.
// Layout: BSHD [B, seq, num_heads, head_dim]
//
// For position s, head h, dimension d_i (d_i < half_rot):
//   pos = past_len + s
//   out[d_i]      = in[d_i]*cos[pos,d_i] - in[d_i+half]*sin[pos,d_i]
//   out[d_i+half] = in[d_i+half]*cos[pos,d_i] + in[d_i]*sin[pos,d_i]
//
// Partial rotary (2*half_rot < head_dim): dims [2*half_rot, head_dim) are
// copied through unrotated, since the output is a separate buffer.
//
// Thread: one per (b,s,h,j) where j in [0, head_dim - half_rot): j < half_rot
// rotates the pair (j, j+half_rot), larger j copies one pass-through dim.
// blockIdx.y = batch.
// Ref: onnxruntime/core/mlas/lib/rotary_embedding.cpp (MlasRotaryEmbedOneRow)
// -------------------------------------------------------------------------

// Scalar load/store helpers that promote the element type to float for math
// and narrow back on store. Specialized for __half (HW convert) and float
// (identity) so the data-movement / RoPE kernels can be templated on T.
template <typename T>
__device__ __forceinline__ float gqa_to_float(T v);
template <>
__device__ __forceinline__ float gqa_to_float<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float gqa_to_float<float>(float v) {
  return v;
}

template <typename T>
__device__ __forceinline__ T gqa_from_float(float v);
template <>
__device__ __forceinline__ __half gqa_from_float<__half>(float v) {
  return __float2half(v);
}
template <>
__device__ __forceinline__ float gqa_from_float<float>(float v) {
  return v;
}

template <typename T>
__global__ void rope_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    const T* __restrict__ cos_cache,
    const T* __restrict__ sin_cache,
    int seq_len, int num_heads, int head_dim,
    int half_rot, int past_len,
    const int* __restrict__ seqlens_k) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  // When seqlens_k is provided, read past_len from device memory
  // (ORT convention: seqlens_k[b] = total_tokens - 1, so past_len = total - sq;
  // seqlens_k[b] == -1 is the prefill sentinel meaning past_len = 0).
  // All threads read the same address; hardware coalesces into a broadcast.
  const int seq_val = seqlens_k ? seqlens_k[batch_idx] : 0;
  int eff_past_len =
      seqlens_k ? (seq_val == -1 ? 0 : seq_val + 1 - seq_len) : past_len;
  const int per_head = head_dim - half_rot;
  int elems = seq_len * num_heads * per_head;
  if (idx >= elems) return;

  int d = idx % per_head;
  int remaining = idx / per_head;
  int h = remaining % num_heads;
  int s = remaining / num_heads;
  if (s >= seq_len) return;

  int base = ((batch_idx * seq_len + s) * num_heads + h) * head_dim;
  if (d >= half_rot) {
    const int pass = d + half_rot;
    output[base + pass] = input[base + pass];
    return;
  }

  int pos = eff_past_len + s;
  float x1 = gqa_to_float<T>(input[base + d]);
  float x2 = gqa_to_float<T>(input[base + d + half_rot]);
  float c  = gqa_to_float<T>(cos_cache[pos * half_rot + d]);
  float sn = gqa_to_float<T>(sin_cache[pos * half_rot + d]);

  output[base + d]            = gqa_from_float<T>(x1 * c - x2 * sn);
  output[base + d + half_rot] = gqa_from_float<T>(x2 * c + x1 * sn);
}

// -------------------------------------------------------------------------
// Step 3 / Step 11: Middle-dimension transpose
// -------------------------------------------------------------------------
// Transposes dims 1 and 2 of a 4D tensor [B, dim1, dim2, D]:
//   Step 3  (Q):  BSHD [B,S,H,d] -> BNSD [B,H,S,d]  (dim1=S, dim2=H)
//   Step 11 (O):  BNSD [B,H,S,d] -> BSHD [B,S,H,d]  (dim1=H, dim2=S)
//
// Thread: one per element in dim1*dim2*D sub-tensor. blockIdx.y = batch.
// -------------------------------------------------------------------------

template <typename T>
__global__ void transpose_mid_dims_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int dim1, int dim2, int D) {
  const int batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int per_batch = dim1 * dim2 * D;
  if (idx >= per_batch) return;

  int di = idx % D;
  int remaining = idx / D;
  int d2 = remaining % dim2;
  int d1 = remaining / dim2;

  int src_off = batch_idx * per_batch + idx;
  int dst_off = batch_idx * per_batch + (d2 * dim1 + d1) * D + di;
  dst[dst_off] = src[src_off];
}

// -------------------------------------------------------------------------
// Step 4-5: KV Cache Append (fused transpose + scatter)
// -------------------------------------------------------------------------
// Appends new K (Step 4) or V (Step 5) tokens into an existing BNSD cache.
//   Src: BSHD [B, sq, G, d]              (new tokens from current input)
//   Dst: BNSD [B, G, present_seq, d]     (pre-allocated KV cache)
//   Write offset: [past_len .. past_len + sq)
//
// present_seq is the sequence dimension of the present buffer (its stride),
// which may be larger than past_len + sq if the buffer is pre-allocated.
//
// Fuses the BSHD -> BNSD layout transpose with the cache scatter,
// avoiding a separate transpose pass.  Past data is assumed to already be
// at the correct positions (same-buffer / aliased KV cache).
// Thread: one per (b,s,g,d_i) element. blockIdx.y = batch.
// Ref: onnxruntime/contrib_ops/cpu/bert/gqa_attention_base.h (ConcatStateChunkGQA)
// -------------------------------------------------------------------------

// Widest copy unit for the KV data-movement kernels. Both append and concat are
// pure relocation, so the element type only matters for indexing -- the payload
// can move as opaque 16 B chunks. One fp16 per lane leaves the copy issue-rate
// limited well short of the memory roofline (measured ~99 GB/s of 256 GB/s at
// 12K context); eight per lane is what closes that gap.
struct __align__(16) KvVec16 {
  uint32_t x, y, z, w;
};

// The vectorised path indexes in KvVec16 units, which is only valid when the
// head dim divides evenly and every buffer is 16 B aligned. Element offsets are
// then automatically aligned too: each is (multiple of d) + (multiple of VEC),
// and d % VEC == 0. Callers fall back to the scalar kernel when this fails.
static inline bool kv_is_16b_aligned(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

template <typename T>
__global__ void kv_cache_append_kernel(
    const T* __restrict__ src,
    T* __restrict__ cache,
    int sq, int G, int d, int present_seq, int past_len,
    const int* __restrict__ seqlens_k) {
  const int batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  const int seq_val = seqlens_k ? seqlens_k[batch_idx] : 0;
  int eff_past_len =
      seqlens_k ? (seq_val == -1 ? 0 : seq_val + 1 - sq) : past_len;
  // Skip malformed batches rather than write past this slice.
  if (eff_past_len < 0 || eff_past_len + sq > present_seq) return;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_per_batch = sq * G * d;
  if (idx >= total_per_batch) return;

  int di = idx % d;
  int remaining = idx / d;
  int g = remaining % G;
  int s = remaining / G;

  int src_idx = ((batch_idx * sq + s) * G + g) * d + di;
  int dst_idx = ((batch_idx * G + g) * present_seq + (eff_past_len + s)) * d + di;
  cache[dst_idx] = src[src_idx];
}

// 16 B-per-lane form of kv_cache_append_kernel. VEC elements of T are moved as
// one KvVec16, so the thread count drops by VEC and each lane issues a single
// dwordx4. Indexing is identical, just in vector units along d.
template <typename T, int VEC>
__global__ void kv_cache_append_vec_kernel(
    const T* __restrict__ src,
    T* __restrict__ cache,
    int sq, int G, int d, int present_seq, int past_len,
    const int* __restrict__ seqlens_k) {
  const int batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  const int seq_val = seqlens_k ? seqlens_k[batch_idx] : 0;
  int eff_past_len =
      seqlens_k ? (seq_val == -1 ? 0 : seq_val + 1 - sq) : past_len;
  if (eff_past_len < 0 || eff_past_len + sq > present_seq) return;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int dv = d / VEC;
  int total_per_batch = sq * G * dv;
  if (idx >= total_per_batch) return;

  int dvi = idx % dv;
  int remaining = idx / dv;
  int g = remaining % G;
  int s = remaining / G;

  int src_idx = ((batch_idx * sq + s) * G + g) * d + dvi * VEC;
  int dst_idx =
      ((batch_idx * G + g) * present_seq + (eff_past_len + s)) * d + dvi * VEC;
  *reinterpret_cast<KvVec16*>(cache + dst_idx) =
      *reinterpret_cast<const KvVec16*>(src + src_idx);
}

// -------------------------------------------------------------------------
// Step 4-5 (separate-buffer variant): KV Cache Concat
// -------------------------------------------------------------------------
// Concatenates past KV data and new tokens into a fresh present buffer.
// Used when past and present are separate allocations with different strides.
//   - Positions [0, past_len): copy from past BNSD [B, G, past_seq, d]
//     (different stride: past has stride past_seq*d, present has present_seq*d)
//   - Positions [past_len, past_len+sq): transpose new tokens from
//     BSHD [B, sq, G, d] into BNSD present buffer
//
// past_seq and present_seq are the actual sequence dimensions (strides) of
// the respective buffers, which may differ from the active token counts.
//
// Performs both the strided past copy and the BSHD->BNSD new-token transpose
// in a single kernel launch, avoiding host-side loop overhead.
// Thread: one per (b, s_present, g, d_i) element. blockIdx.y = batch.
//
// s_lo is the first present position written; [0, s_lo) is left untouched, for
// a caller that will not read it back (a sliding-window layer at decode). The
// grid is sized to (total_seq - s_lo) so the skipped positions cost no threads,
// which is the entire point -- the indices below stay absolute in s.
// -------------------------------------------------------------------------

template <typename T>
__global__ void kv_cache_concat_kernel(
    const T* __restrict__ past,
    const T* __restrict__ current,
    T* __restrict__ present,
    int past_len, int sq, int G, int d,
    int past_seq, int present_seq, int s_lo) {
  const int batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_seq = past_len + sq;
  int total_per_batch = (total_seq - s_lo) * G * d;
  if (idx >= total_per_batch) return;

  int di = idx % d;
  int remaining = idx / d;
  int g = remaining % G;
  int s = s_lo + remaining / G;

  int dst_idx = ((batch_idx * G + g) * present_seq + s) * d + di;

  if (s < past_len) {
    int src_idx = ((batch_idx * G + g) * past_seq + s) * d + di;
    present[dst_idx] = past[src_idx];
  } else {
    int cs = s - past_len;
    int src_idx = ((batch_idx * sq + cs) * G + g) * d + di;
    present[dst_idx] = current[src_idx];
  }
}

// 16 B-per-lane form of kv_cache_concat_kernel. A VEC-wide chunk never straddles
// the past/new boundary (the split is along s, the chunk runs along d), so the
// source branch stays uniform per lane exactly as in the scalar kernel.
template <typename T, int VEC>
__global__ void kv_cache_concat_vec_kernel(
    const T* __restrict__ past,
    const T* __restrict__ current,
    T* __restrict__ present,
    int past_len, int sq, int G, int d,
    int past_seq, int present_seq, int s_lo) {
  const int batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int dv = d / VEC;
  int total_seq = past_len + sq;
  int total_per_batch = (total_seq - s_lo) * G * dv;
  if (idx >= total_per_batch) return;

  int dvi = idx % dv;
  int remaining = idx / dv;
  int g = remaining % G;
  int s = s_lo + remaining / G;

  int dst_idx = ((batch_idx * G + g) * present_seq + s) * d + dvi * VEC;

  if (s < past_len) {
    int src_idx = ((batch_idx * G + g) * past_seq + s) * d + dvi * VEC;
    *reinterpret_cast<KvVec16*>(present + dst_idx) =
        *reinterpret_cast<const KvVec16*>(past + src_idx);
  } else {
    int cs = s - past_len;
    int src_idx = ((batch_idx * sq + cs) * G + g) * d + dvi * VEC;
    *reinterpret_cast<KvVec16*>(present + dst_idx) =
        *reinterpret_cast<const KvVec16*>(current + src_idx);
  }
}

// -------------------------------------------------------------------------
// INT8 KV cache: quantized append / concat + dequant (per-channel symmetric)
// -------------------------------------------------------------------------
// For the quantized-KV GroupQueryAttention variant (k/v_quant_type=PER_CHANNEL,
// kv_cache_bit_width=8): the KV cache is stored as symmetric INT8 with a static
// per-channel fp32 scale [G, d] (no zero point). These mirror the fp16
// append/concat above, but fold in QuantizeLinear on the incoming fp16 tokens
// (q = clamp(round(x / scale[g*d+di]), -128, 127)) and a matching DequantizeLinear
// used to rebuild an fp16 view for the compute-bound prefill (x = q * scale).

// Quantize-append (in-place cache): fp16 BSHD [B,sq,G,d] -> INT8 BNSD
// [B,G,present_seq,d] at offset past_len (or seqlens_k-derived).
__global__ void kv_cache_append_quant_i8_kernel(
    const _Float16* __restrict__ src,     // BSHD [B, sq, G, d]
    int8_t* __restrict__ cache,           // BNSD [B, G, present_seq, d]
    const float* __restrict__ scale,      // [G, d]
    int sq, int G, int d, int present_seq, int past_len,
    const int* __restrict__ seqlens_k) {
  const int batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  int eff_past_len = seqlens_k ? (seqlens_k[batch_idx] + 1 - sq) : past_len;
  if (eff_past_len < 0 || eff_past_len + sq > present_seq) return;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_per_batch = sq * G * d;
  if (idx >= total_per_batch) return;
  int di = idx % d;
  int remaining = idx / d;
  int g = remaining % G;
  int s = remaining / G;
  int src_idx = ((batch_idx * sq + s) * G + g) * d + di;
  int dst_idx = ((batch_idx * G + g) * present_seq + (eff_past_len + s)) * d + di;
  float inv = 1.0f / scale[g * d + di];
  float q = rintf((float)src[src_idx] * inv);
  q = fminf(fmaxf(q, -128.0f), 127.0f);
  cache[dst_idx] = (int8_t)q;
}

// Quantize-concat (separate past/present buffers): copy past INT8 [0,past_len)
// then quantize new fp16 tokens [past_len, past_len+sq) into present INT8.
__global__ void kv_cache_concat_quant_i8_kernel(
    const int8_t* __restrict__ past,      // BNSD int8 [B, G, past_seq, d]
    const _Float16* __restrict__ current, // BSHD fp16 [B, sq, G, d]
    int8_t* __restrict__ present,         // BNSD int8 [B, G, present_seq, d]
    const float* __restrict__ scale,      // [G, d]
    int past_len, int sq, int G, int d, int past_seq, int present_seq,
    int s_lo) {
  const int batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_seq = past_len + sq;
  if (idx >= (total_seq - s_lo) * G * d) return;
  int di = idx % d;
  int r = idx / d;
  int g = r % G;
  int s = s_lo + r / G;
  int dst_idx = ((batch_idx * G + g) * present_seq + s) * d + di;
  if (s < past_len) {
    present[dst_idx] = past[((batch_idx * G + g) * past_seq + s) * d + di];
  } else {
    int cs = s - past_len;
    float inv = 1.0f / scale[g * d + di];
    float q = rintf((float)current[((batch_idx * sq + cs) * G + g) * d + di] * inv);
    q = fminf(fmaxf(q, -128.0f), 127.0f);
    present[dst_idx] = (int8_t)q;
  }
}

// Dequant INT8 BNSD [B,G,src_seq,d] -> fp16 BNSD [B,G,dst_seq,d] over the first
// total_seq positions (rebuilds an fp16 cache view for the fp16 prefill kernel).
__global__ void dequant_kv_i8_to_fp16_kernel(
    const int8_t* __restrict__ src,   // BNSD int8 [B, G, src_seq, d]
    _Float16* __restrict__ dst,       // BNSD fp16 [B, G, dst_seq, d]
    const float* __restrict__ scale,  // [G, d]
    int total_seq, int G, int d, int src_seq, int dst_seq) {
  const int batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_seq * G * d) return;
  int di = idx % d;
  int r = idx / d;
  int g = r % G;
  int s = r / G;
  int src_idx = ((batch_idx * G + g) * src_seq + s) * d + di;
  int dst_idx = ((batch_idx * G + g) * dst_seq + s) * d + di;
  dst[dst_idx] = (_Float16)((float)src[src_idx] * scale[g * d + di]);
}

// -------------------------------------------------------------------------
// Step 6-7: KV Group Expansion (G groups -> H heads)
// -------------------------------------------------------------------------
// Replicates each KV group for HPG = H/G query heads.
//   Src: [B*G groups, present_seq*d each]   (KV cache)
//   Dst: [B*H heads,  skv*d each]       (expanded for batched GEMM)
//   For head h: source group g = h / HPG
//
// blockIdx.x = head (0..B*H-1)
// blockIdx.y * blockDim.x + threadIdx.x = element within the skv*d slice
// Ref: onnxruntime/contrib_ops/cpu/bert/gqa_attention_base.h line 238
// -------------------------------------------------------------------------

template <typename T>
__global__ void expand_kv_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int heads_per_group,
    int src_stride,
    int dst_stride,
    int copy_elems) {
  const int h = __builtin_amdgcn_readfirstlane(blockIdx.x);
  const int g = __builtin_amdgcn_readfirstlane(h / heads_per_group);
  int idx = blockIdx.y * blockDim.x + threadIdx.x;
  if (idx < copy_elems) {
    dst[(size_t)h * dst_stride + idx] =
        src[(size_t)g * src_stride + idx];
  }
}

// -------------------------------------------------------------------------
// Step 0: Split packed QKV into separate Q, K, V buffers
// -------------------------------------------------------------------------
// When GQA receives a single packed query tensor [B*S, (H + 2*G)*d],
// this kernel splits it into:
//   Q [B*S, H*d],  K [B*S, G*d],  V [B*S, G*d]
//
// Thread: one per element in the packed tensor.
// -------------------------------------------------------------------------

template <typename T>
__global__ void split_qkv_kernel(
    const T* __restrict__ packed,
    T* __restrict__ Q,
    T* __restrict__ K,
    T* __restrict__ V,
    int BS, int D_total, int Q_dim, int K_dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= BS * D_total) return;

  int row = idx / D_total;
  int col = idx % D_total;
  T val = packed[idx];

  if (col < Q_dim)
    Q[row * Q_dim + col] = val;
  else if (col < Q_dim + K_dim)
    K[row * K_dim + (col - Q_dim)] = val;
  else
    V[row * K_dim + (col - Q_dim - K_dim)] = val;
}

// -------------------------------------------------------------------------
// Step 9a: Causal Mask (prefill only, skipped when seq_q == 1)
// -------------------------------------------------------------------------
// Masks future positions so each query attends only to past + itself.
//   Score matrix: col-major [skv, sq] per head
//   S[k, q] = -inf where k > past_len + q
//
// When local_window_size > 0, also masks distant past positions:
//   S[k, q] = -inf where k < past_len + q - local_window_size + 1
//
// blockIdx.y = head (0..B*H-1)
//
// Templated on T ∈ {__half, float}. The mask value is -65504 for fp16
// (largest finite negative) and -INFINITY for fp32.
// -------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ T causal_mask_fill_value();

template <>
__device__ __forceinline__ __half causal_mask_fill_value<__half>() {
  return __float2half(-65504.0f);
}

template <>
__device__ __forceinline__ float causal_mask_fill_value<float>() {
  return -INFINITY;
}

// A key bias read by a fused online-softmax kernel. Exports also drop keys
// with -inf (or fp32 -3.4e38, which is -inf in fp16); every running max starts
// at -inf, so a first scanned key at -inf would give exp2(-inf - -inf) = NaN.
// fp16's most negative finite value keeps such a key at weight zero.
__device__ __forceinline__ float key_bias_value(float b) {
  return fmaxf(b, -65504.0f);
}

template <typename T>
__global__ void causal_mask_kernel_impl(
    T* __restrict__ S,
    int skv, int sq, int batch_stride, int past_len,
    int local_window_size) {
  const int head = __builtin_amdgcn_readfirstlane(blockIdx.y);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = skv * sq;
  if (idx >= total) return;

  int k = idx % skv;
  int q = idx / skv;
  int abs_q = past_len + q;
  const T fill = causal_mask_fill_value<T>();
  if (k > abs_q) {
    S[(size_t)head * batch_stride + (size_t)q * skv + k] = fill;
  } else if (local_window_size > 0 && k < abs_q - local_window_size + 1) {
    S[(size_t)head * batch_stride + (size_t)q * skv + k] = fill;
  }
}

// -------------------------------------------------------------------------
// Step 9b: Column-wise Softmax (numerically stable, in-place)
// -------------------------------------------------------------------------
// Per column q: softmax(S[:,q]) = exp(S[:,q]-max) / sum(exp(S[:,q]-max))
//
// Smooth softmax (matching ORT behaviour):
//   Activated when head_sink is non-null OR use_smooth_softmax is set.
//   softmax_i = exp(x_i - m) / (exp(s - m) + sum_j exp(x_j - m))
//   where s = head_sink[h] when provided, or 0 when head_sink is null.
//
// One threadblock per (head, query) pair.
// Uses shared memory for parallel max-reduction and sum-reduction.
// -------------------------------------------------------------------------

// Warp-level reduction helpers (wave-size portable: 32 on RDNA, 64 on CDNA)

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
  for (int offset = WAVE_SIZE >> 1; offset > 0; offset >>= 1)
    val = fmaxf(val, __shfl_xor(val, offset));
  return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = WAVE_SIZE >> 1; offset > 0; offset >>= 1)
    val += __shfl_xor(val, offset);
  return val;
}

#if !defined(HIP_EP_DEVICE_ONLY)
// Column-wise Softmax in-place
// One threadblock per (head, query) pair.
// Uses warp shuffles for intra-wave reductions and LDS only for cross-wave.
// Uses exp2f(x * LOG2E) instead of expf(x) for native HW instruction.

__global__ void softmax_inplace_kernel(
    __half* data, int rows, int cols, int batch_stride,
    const __half* head_sink, int num_heads, int use_smooth_softmax) {
  const int linear = __builtin_amdgcn_readfirstlane(blockIdx.x);
  const int head = __builtin_amdgcn_readfirstlane(linear / cols);
  const int col  = __builtin_amdgcn_readfirstlane(linear % cols);
  __half* col_ptr = data + (size_t)head * batch_stride + (size_t)col * rows;

  const int tid = threadIdx.x;
  const int wave_id = tid / WAVE_SIZE;
  const int num_waves = blockDim.x / WAVE_SIZE;

  extern __shared__ float smem[];

  // Pass 1: find max
  float local_max = -INFINITY;
  for (int i = tid; i < rows; i += blockDim.x)
    local_max = fmaxf(local_max, __half2float(col_ptr[i]));

  local_max = warp_reduce_max(local_max);
  if (tid % WAVE_SIZE == 0)
    smem[wave_id] = local_max;
  __syncthreads();

  if (tid < WAVE_SIZE) {
    float v = (tid < num_waves) ? smem[tid] : -INFINITY;
    v = warp_reduce_max(v);
    smem[0] = v;
  }
  __syncthreads();
  float max_val = smem[0];
  // Every wave must read the max before wave 0 overwrites smem[0] with its sum.
  __syncthreads();

  // Pass 2: exp2f + sum
  float local_sum = 0.0f;
  for (int i = tid; i < rows; i += blockDim.x) {
    float e = exp2f((__half2float(col_ptr[i]) - max_val) * LOG2E);
    col_ptr[i] = __float2half(e);
    local_sum += e;
  }

  local_sum = warp_reduce_sum(local_sum);
  if (tid % WAVE_SIZE == 0)
    smem[wave_id] = local_sum;
  __syncthreads();

  if (tid < WAVE_SIZE) {
    float v = (tid < num_waves) ? smem[tid] : 0.0f;
    v = warp_reduce_sum(v);
    smem[0] = v;
  }
  __syncthreads();
  float sum_val = smem[0];

  // Smooth softmax: add exp(s - max) to the denominator.
  if (head_sink != nullptr) {
    int actual_head = head % num_heads;
    float s = __half2float(head_sink[actual_head]);
    sum_val += expf(s - max_val);
  } else if (use_smooth_softmax) {
    sum_val += expf(0.0f - max_val);
  }

  float inv_sum = 1.0f / sum_val;
  for (int i = tid; i < rows; i += blockDim.x)
    col_ptr[i] = __float2half(__half2float(col_ptr[i]) * inv_sum);
}

//===----------------------------------------------------------------------===//
// Extern "C" Launchers (thin wrappers, ordered by pipeline step)
//===----------------------------------------------------------------------===//

// Templated launch helpers (one per data-movement kernel). The extern "C"
// launchers below dispatch to <__half> or <float> via element_size_bytes.

template <typename T>
static void launch_rope(
    hipStream_t stream, const void* input, void* output,
    const void* cos_cache, const void* sin_cache,
    int batch_size, int seq_len, int num_heads,
    int head_dim, int half_rot, int past_len, const void* seqlens_k) {
  int elems = seq_len * num_heads * (head_dim - half_rot);
  int blocks = (elems + GQA_THREADS - 1) / GQA_THREADS;
  rope_kernel<T><<<dim3(blocks, batch_size), GQA_THREADS, 0, stream>>>(
      static_cast<const T*>(input), static_cast<T*>(output),
      static_cast<const T*>(cos_cache), static_cast<const T*>(sin_cache),
      seq_len, num_heads, head_dim, half_rot, past_len,
      static_cast<const int*>(seqlens_k));
}

template <typename T>
static void launch_transpose_mid_dims(
    hipStream_t stream, const void* src, void* dst,
    int batch_size, int dim1, int dim2, int D) {
  int per_batch = dim1 * dim2 * D;
  int blocks = (per_batch + GQA_THREADS - 1) / GQA_THREADS;
  transpose_mid_dims_kernel<T><<<dim3(blocks, batch_size), GQA_THREADS, 0,
                                 stream>>>(
      static_cast<const T*>(src), static_cast<T*>(dst), dim1, dim2, D);
}

template <typename T>
static void launch_kv_cache_append(
    hipStream_t stream, const void* src, void* cache,
    int batch_size, int sq, int G, int d, int present_seq, int past_len,
    const void* seqlens_k) {
  constexpr int VEC = 16 / sizeof(T);
  if ((d % VEC) == 0 && kv_is_16b_aligned(src) && kv_is_16b_aligned(cache)) {
    int total = sq * G * (d / VEC);
    int blocks = (total + GQA_THREADS - 1) / GQA_THREADS;
    kv_cache_append_vec_kernel<T, VEC><<<dim3(blocks, batch_size), GQA_THREADS,
                                         0, stream>>>(
        static_cast<const T*>(src), static_cast<T*>(cache),
        sq, G, d, present_seq, past_len, static_cast<const int*>(seqlens_k));
    return;
  }
  int total = sq * G * d;
  int blocks = (total + GQA_THREADS - 1) / GQA_THREADS;
  kv_cache_append_kernel<T><<<dim3(blocks, batch_size), GQA_THREADS, 0,
                              stream>>>(
      static_cast<const T*>(src), static_cast<T*>(cache),
      sq, G, d, present_seq, past_len, static_cast<const int*>(seqlens_k));
}

template <typename T>
static void launch_kv_cache_concat(
    hipStream_t stream, const void* past, const void* current, void* present,
    int batch_size, int past_len, int sq, int G, int d,
    int past_seq, int present_seq, int s_lo) {
  int total_seq = past_len + sq;
  constexpr int VEC = 16 / sizeof(T);
  if ((d % VEC) == 0 && kv_is_16b_aligned(past) && kv_is_16b_aligned(current) &&
      kv_is_16b_aligned(present)) {
    int total = (total_seq - s_lo) * G * (d / VEC);
    int blocks = (total + GQA_THREADS - 1) / GQA_THREADS;
    kv_cache_concat_vec_kernel<T, VEC><<<dim3(blocks, batch_size), GQA_THREADS,
                                         0, stream>>>(
        static_cast<const T*>(past), static_cast<const T*>(current),
        static_cast<T*>(present), past_len, sq, G, d, past_seq, present_seq,
        s_lo);
    return;
  }
  int total = (total_seq - s_lo) * G * d;
  int blocks = (total + GQA_THREADS - 1) / GQA_THREADS;
  kv_cache_concat_kernel<T><<<dim3(blocks, batch_size), GQA_THREADS, 0,
                              stream>>>(
      static_cast<const T*>(past), static_cast<const T*>(current),
      static_cast<T*>(present), past_len, sq, G, d, past_seq, present_seq,
      s_lo);
}

template <typename T>
static void launch_expand_kv(
    hipStream_t stream, const void* src, void* dst,
    int total_heads, int heads_per_group,
    int src_stride, int dst_stride, int copy_elems) {
  int blocksY = (copy_elems + GQA_THREADS - 1) / GQA_THREADS;
  expand_kv_kernel<T><<<dim3(total_heads, blocksY), GQA_THREADS, 0, stream>>>(
      static_cast<const T*>(src), static_cast<T*>(dst),
      heads_per_group, src_stride, dst_stride, copy_elems);
}

template <typename T>
static void launch_split_qkv(
    hipStream_t stream, const void* packed, void* Q, void* K, void* V,
    int BS, int D_total, int Q_dim, int K_dim) {
  int total_elems = BS * D_total;
  int blocks = (total_elems + GQA_THREADS - 1) / GQA_THREADS;
  split_qkv_kernel<T><<<blocks, GQA_THREADS, 0, stream>>>(
      static_cast<const T*>(packed), static_cast<T*>(Q),
      static_cast<T*>(K), static_cast<T*>(V), BS, D_total, Q_dim, K_dim);
}

// Step 1-2: RoPE
extern "C" int hip_gqa_rope(
    void* stream_ptr, const void* input, void* output,
    const void* cos_cache, const void* sin_cache,
    int batch_size, int seq_len, int num_heads,
    int head_dim, int half_rot, int past_len,
    const void* seqlens_k, int element_size_bytes) {
  if (half_rot <= 0 || 2 * half_rot > head_dim) {
    fprintf(stderr, "%s: half_rot=%d must be in (0, head_dim/2], head_dim=%d\n",
            __func__, half_rot, head_dim);
    return -1;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  GQA_DISPATCH_BY_ELEM_SIZE(element_size_bytes, launch_rope, stream, input,
                            output, cos_cache, sin_cache, batch_size, seq_len,
                            num_heads, head_dim, half_rot, past_len, seqlens_k);
  GQA_RETURN_LAUNCH_STATUS();
}

// Step 3 / Step 11: Transpose middle dims
extern "C" int hip_gqa_transpose_mid_dims(
    void* stream_ptr, const void* src, void* dst,
    int batch_size, int dim1, int dim2, int D, int element_size_bytes) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  GQA_DISPATCH_BY_ELEM_SIZE(element_size_bytes, launch_transpose_mid_dims,
                            stream, src, dst, batch_size, dim1, dim2, D);
  GQA_RETURN_LAUNCH_STATUS();
}

// Step 4-5: KV cache append (same-buffer). `kv_dtype` selects the format:
//   HIP_KV_DTYPE_FP16 -> plain elem-size copy/transpose (fp16 or fp32 cache).
//   HIP_KV_DTYPE_INT8 -> symmetric per-channel INT8 quant (fp16 src, [G,d] scale
//                        -> int8 cache). The format decision lives here so the
//                        host only calls one append entry.
extern "C" int hip_gqa_kv_cache_append(
    void* stream_ptr, const void* src, void* cache,
    int batch_size, int sq, int G, int d, int present_seq, int past_len,
    const void* seqlens_k, int element_size_bytes,
    int kv_dtype, const void* scale) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (kv_dtype == HIP_KV_DTYPE_INT8) {
    if (scale == nullptr) {
      fprintf(stderr, "hip_gqa_kv_cache_append: INT8 requires scale\n");
      return -1;
    }
    int total = sq * G * d;
    int blocks = (total + GQA_THREADS - 1) / GQA_THREADS;
    (void)hipGetLastError();
    kv_cache_append_quant_i8_kernel<<<dim3(blocks, batch_size), GQA_THREADS, 0,
                                      stream>>>(
        static_cast<const _Float16*>(src), static_cast<int8_t*>(cache),
        static_cast<const float*>(scale), sq, G, d, present_seq, past_len,
        static_cast<const int*>(seqlens_k));
    GQA_RETURN_LAUNCH_STATUS();
  }
  if (kv_dtype != HIP_KV_DTYPE_FP16) {
    fprintf(stderr, "hip_gqa_kv_cache_append: unsupported kv_dtype=%d\n",
            kv_dtype);
    return -1;
  }
  GQA_DISPATCH_BY_ELEM_SIZE(element_size_bytes, launch_kv_cache_append, stream,
                            src, cache, batch_size, sq, G, d, present_seq,
                            past_len, seqlens_k);
  GQA_RETURN_LAUNCH_STATUS();
}

// Step 4-5: KV cache concat (separate-buffer). `kv_dtype` selects the format, as
// in hip_gqa_kv_cache_append (FP16 -> plain copy, INT8 -> INT8 quant).
//
// s_lo skips the past prefix below it. It is clamped to [0, past_len] here, once
// for all three kernels: past_len is the hard ceiling because [past_len,
// total_seq) is the new tokens, which are the one thing this call must never
// drop. A caller asking for more than that is asking for silent data loss, so
// the boundary refuses rather than obeys.
extern "C" int hip_gqa_kv_cache_concat(
    void* stream_ptr, const void* past, const void* current, void* present,
    int batch_size, int past_len, int sq, int G, int d,
    int past_seq, int present_seq, int element_size_bytes,
    int kv_dtype, const void* scale, int s_lo) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (s_lo < 0) s_lo = 0;
  if (s_lo > past_len) s_lo = past_len;
  if (kv_dtype == HIP_KV_DTYPE_INT8) {
    if (scale == nullptr) {
      fprintf(stderr, "hip_gqa_kv_cache_concat: INT8 requires scale\n");
      return -1;
    }
    int total_seq = past_len + sq;
    int total = (total_seq - s_lo) * G * d;
    int blocks = (total + GQA_THREADS - 1) / GQA_THREADS;
    (void)hipGetLastError();
    kv_cache_concat_quant_i8_kernel<<<dim3(blocks, batch_size), GQA_THREADS, 0,
                                      stream>>>(
        static_cast<const int8_t*>(past),
        static_cast<const _Float16*>(current), static_cast<int8_t*>(present),
        static_cast<const float*>(scale), past_len, sq, G, d, past_seq,
        present_seq, s_lo);
    GQA_RETURN_LAUNCH_STATUS();
  }
  if (kv_dtype != HIP_KV_DTYPE_FP16) {
    fprintf(stderr, "hip_gqa_kv_cache_concat: unsupported kv_dtype=%d\n",
            kv_dtype);
    return -1;
  }
  GQA_DISPATCH_BY_ELEM_SIZE(element_size_bytes, launch_kv_cache_concat, stream,
                            past, current, present, batch_size, past_len, sq, G,
                            d, past_seq, present_seq, s_lo);
  GQA_RETURN_LAUNCH_STATUS();
}

// INT8 KV cache: dequant to fp16 view (for the compute-bound fp16 prefill)
extern "C" int hip_gqa_dequant_kv_i8_to_fp16(
    void* stream_ptr, const void* src, void* dst, const void* scale,
    int batch_size, int total_seq, int G, int d, int src_seq, int dst_seq) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  int total = total_seq * G * d;
  int blocks = (total + GQA_THREADS - 1) / GQA_THREADS;
  (void)hipGetLastError();
  dequant_kv_i8_to_fp16_kernel<<<dim3(blocks, batch_size), GQA_THREADS, 0,
                                 stream>>>(
      static_cast<const int8_t*>(src), static_cast<_Float16*>(dst),
      static_cast<const float*>(scale), total_seq, G, d, src_seq, dst_seq);
  GQA_RETURN_LAUNCH_STATUS();
}

// Step 6-7: KV group expansion
extern "C" int hip_gqa_expand_kv(
    void* stream_ptr, const void* src, void* dst,
    int total_heads, int heads_per_group,
    int src_stride, int dst_stride, int copy_elems, int element_size_bytes) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  GQA_DISPATCH_BY_ELEM_SIZE(element_size_bytes, launch_expand_kv, stream, src,
                            dst, total_heads, heads_per_group, src_stride,
                            dst_stride, copy_elems);
  GQA_RETURN_LAUNCH_STATUS();
}

// Step 0: Split packed QKV
extern "C" int hip_gqa_split_qkv(
    void* stream_ptr, const void* packed, void* Q, void* K, void* V,
    int batch_size, int seq_len, int num_heads, int kv_num_heads, int head_dim,
    int element_size_bytes) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  int BS = batch_size * seq_len;
  int Q_dim = num_heads * head_dim;
  int K_dim = kv_num_heads * head_dim;
  int D_total = Q_dim + 2 * K_dim;
  GQA_DISPATCH_BY_ELEM_SIZE(element_size_bytes, launch_split_qkv, stream, packed,
                            Q, K, V, BS, D_total, Q_dim, K_dim);
  GQA_RETURN_LAUNCH_STATUS();
}

// Step 9a: Causal mask launchers (fp16 and fp32 instantiations)

extern "C" int hip_gqa_causal_mask(
    void* stream_ptr, void* S,
    int total_heads, int skv, int sq,
    int batch_stride, int past_len, int local_window_size) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  int total = skv * sq;
  int blocksX = (total + GQA_THREADS - 1) / GQA_THREADS;
  (void)hipGetLastError();  // clear stale error for correct attribution
  causal_mask_kernel_impl<__half><<<dim3(blocksX, total_heads), GQA_THREADS, 0, stream>>>(
      static_cast<__half*>(S),
      skv, sq, batch_stride, past_len, local_window_size);
  GQA_RETURN_LAUNCH_STATUS();
}

extern "C" int hip_gqa_causal_mask_f32(
    void* stream_ptr, void* S,
    int total_heads, int skv, int sq,
    int batch_stride, int past_len, int local_window_size) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  int total = skv * sq;
  int blocksX = (total + GQA_THREADS - 1) / GQA_THREADS;
  (void)hipGetLastError();  // clear stale error for correct attribution
  causal_mask_kernel_impl<float><<<dim3(blocksX, total_heads), GQA_THREADS, 0, stream>>>(
      static_cast<float*>(S),
      skv, sq, batch_stride, past_len, local_window_size);
  GQA_RETURN_LAUNCH_STATUS();
}

// The score matrix and the bias tensor are indexed independently on both axes,
// because `scores` can be a sub-block of the full [sq, total_seq] logical
// matrix while the bias always describes the whole thing.
//
// Query axis: `sq` counts the query rows present in `scores`, which is a chunk
// of the full query range when the caller is tiling the prefill. `bias_sq` is
// the full query extent of the bias tensor and `bias_row_offset` locates the
// chunk inside it.
//
// Key axis: `score_cols` counts the key columns present in `scores`, which is
// just the sliding window when the caller narrowed the decode key range.
// `bias_total_seq` is the bias tensor's true last dim and `bias_col_offset`
// locates the narrowed range inside it.
//
// Neither offset can be folded into the `bias` pointer: `bias_plane` must stay
// on the bias tensor's own full extents or every batch/head plane after the
// first mis-strides, so with bias_batch > 1 or bias_heads > 1 a pointer bump
// would be wrong.
template <typename TBias>
__global__ void add_attention_bias_kernel(
    float* __restrict__ scores, const TBias* __restrict__ bias,
    int total_heads, int num_heads, int bias_batch, int bias_heads, int sq,
    int score_cols, int score_batch_stride, int bias_sq, int bias_row_offset,
    int bias_total_seq, int bias_col_offset) {
  int head = blockIdx.y;
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int n = sq * score_cols;
  if (tid >= n)
    return;
  int row = tid / score_cols;
  int col = tid % score_cols;
  int b = head / num_heads;
  int h = head % num_heads;
  int bias_b = (bias_batch == 1) ? 0 : b;
  int bias_h = (bias_heads == 1) ? 0 : h;
  size_t bias_plane = static_cast<size_t>(bias_sq) * bias_total_seq;
  size_t bias_idx = static_cast<size_t>(bias_b) * bias_heads * bias_plane +
                    static_cast<size_t>(bias_h) * bias_plane +
                    static_cast<size_t>(bias_row_offset + row) * bias_total_seq +
                    (bias_col_offset + col);
  scores[static_cast<size_t>(head) * score_batch_stride + tid] +=
      static_cast<float>(bias[bias_idx]);
}

extern "C" int hip_gqa_add_attention_bias_f32(
    void* stream_ptr, void* scores, const void* bias, int total_heads,
    int num_heads, int bias_batch, int bias_heads, int sq, int score_cols,
    int score_batch_stride, int bias_element_size_bytes, int bias_sq,
    int bias_row_offset, int bias_total_seq, int bias_col_offset) {
  if (!scores || !bias)
    return -1;
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (bias_sq <= 0)
    bias_sq = sq;
  if (bias_total_seq <= 0)
    bias_total_seq = score_cols;
  int n = sq * score_cols;
  int blocksX = (n + GQA_THREADS - 1) / GQA_THREADS;
  (void)hipGetLastError();
  if (bias_element_size_bytes == 2) {
    add_attention_bias_kernel<__half>
        <<<dim3(blocksX, total_heads), GQA_THREADS, 0, stream>>>(
            static_cast<float*>(scores), static_cast<const __half*>(bias),
            total_heads, num_heads, bias_batch, bias_heads, sq, score_cols,
            score_batch_stride, bias_sq, bias_row_offset, bias_total_seq,
            bias_col_offset);
  } else if (bias_element_size_bytes == 4) {
    add_attention_bias_kernel<float>
        <<<dim3(blocksX, total_heads), GQA_THREADS, 0, stream>>>(
            static_cast<float*>(scores), static_cast<const float*>(bias),
            total_heads, num_heads, bias_batch, bias_heads, sq, score_cols,
            score_batch_stride, bias_sq, bias_row_offset, bias_total_seq,
            bias_col_offset);
  } else {
    fprintf(stderr,
            "hip_gqa_add_attention_bias_f32: unsupported bias elem size %d\n",
            bias_element_size_bytes);
    return -1;
  }
  GQA_RETURN_LAUNCH_STATUS();
}

// Highest key position any query row in a chunk can attend, read off the
// additive mask instead of assumed.
//
// The decomposed prefill tiles the query range into chunks and gives each its
// own key extent. For a causal op that extent is the chunk's own last row,
// which is exact and needs no mask inspection. A BIDIRECTIONAL op
// (onnx.Attention is_causal=0) has no such bound in its attributes, so every
// chunk scores every key -- and on Gemma-4's 5 global layers that is the
// largest single block of wasted work in a 16K prefill, because their mask is
// causal apart from a same-image-block leg reaching one image block above the
// diagonal. AttentionWindowFold cannot supply the bound: the block extent is a
// property of the input, not of the mask's structure.
//
// The mask itself already carries it, exactly, for one streaming read. An entry
// whose additive bias is at or below -65504 -- the fp16 lower bound, and the
// sentinel HF exports write for "not attended" -- cannot survive the softmax:
// relative to any score the GEMM ahead of it can produce, exp() of it
// underflows to exactly zero. That is the same property the mask relies on to
// mask at all, and softmax_f32_to_out_kernel above already documents this
// value for the same reason. So dropping those key positions from a chunk's
// range is bit-exact rather than an approximation, and anything less negative
// than the sentinel is treated as attended, which only narrows less.
//
// Only the region ABOVE the chunk's last row is scanned. Keys at or below it
// are kept whatever the mask says, so the answer is max(diagonal, highest
// attended key above it) and the work is half the mask rather than all of it.
// The max is reduced over every bias batch/head plane as well as every row in
// the chunk, so a broadcast plane and a per-head mask both yield a bound valid
// for all of them.
#define GQA_BIAS_EXTENT_THREADS 256

// Additive bias at or below this cannot survive the softmax. Not a tolerance:
// it is the fp16 lower bound, which is the sentinel itself.
#define GQA_BIAS_MASKED_MAX (-65504.0f)

template <typename TBias>
__global__ void bias_key_extent_kernel(
    const TBias* __restrict__ bias, int* __restrict__ out,
    int bias_batch, int bias_heads, int bias_sq, int bias_total_seq,
    int sq, int sq_chunk, int past_len) {
  const int chunk = blockIdx.x;
  const int q0 = chunk * sq_chunk;
  if (q0 >= sq)
    return;
  const int c = min(sq_chunk, sq - q0);

  // Absolute key position of the chunk's last query row. Keys at or below it
  // are attended by the causal leg and are never dropped, so it is the floor.
  const int diag = past_len + q0 + c - 1;
  int best = diag;

  const int scan_lo = diag + 1;
  if (scan_lo < bias_total_seq) {
    const size_t plane = static_cast<size_t>(bias_sq) * bias_total_seq;
    const int planes = bias_batch * bias_heads;
    for (int p = 0; p < planes; ++p) {
      // A one-row bias serves every query row, so one pass covers the chunk.
      const int rows = (bias_sq == 1) ? 1 : c;
      for (int r = 0; r < rows; ++r) {
        const int bias_q = (bias_sq == 1) ? 0 : q0 + r;
        const size_t row_base = static_cast<size_t>(p) * plane +
                                static_cast<size_t>(bias_q) * bias_total_seq;
        // `k > best` first: once this thread has seen a high hit, the lower
        // columns cannot raise the answer and the load is skipped.
        for (int k = scan_lo + threadIdx.x; k < bias_total_seq;
             k += blockDim.x) {
          if (k > best &&
              static_cast<float>(bias[row_base + k]) > GQA_BIAS_MASKED_MAX)
            best = k;
        }
      }
    }
  }

  __shared__ int red[GQA_BIAS_EXTENT_THREADS];
  red[threadIdx.x] = best;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      red[threadIdx.x] = max(red[threadIdx.x], red[threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    out[chunk] = red[0];
}

extern "C" int hip_gqa_bias_key_extent(
    void* stream_ptr, const void* bias, void* out_chunk_hi,
    int bias_batch, int bias_heads, int bias_sq, int bias_total_seq,
    int sq, int sq_chunk, int past_len, int num_chunks,
    int bias_element_size_bytes) {
  if (!bias || !out_chunk_hi || num_chunks <= 0 || sq_chunk <= 0 ||
      bias_total_seq <= 0 || bias_sq <= 0)
    return -1;
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (bias_batch <= 0)
    bias_batch = 1;
  if (bias_heads <= 0)
    bias_heads = 1;
  (void)hipGetLastError();
  if (bias_element_size_bytes == 2) {
    bias_key_extent_kernel<__half>
        <<<dim3(num_chunks), GQA_BIAS_EXTENT_THREADS, 0, stream>>>(
            static_cast<const __half*>(bias), static_cast<int*>(out_chunk_hi),
            bias_batch, bias_heads, bias_sq, bias_total_seq, sq, sq_chunk,
            past_len);
  } else if (bias_element_size_bytes == 4) {
    bias_key_extent_kernel<float>
        <<<dim3(num_chunks), GQA_BIAS_EXTENT_THREADS, 0, stream>>>(
            static_cast<const float*>(bias), static_cast<int*>(out_chunk_hi),
            bias_batch, bias_heads, bias_sq, bias_total_seq, sq, sq_chunk,
            past_len);
  } else {
    fprintf(stderr, "hip_gqa_bias_key_extent: unsupported bias elem size %d\n",
            bias_element_size_bytes);
    return -1;
  }
  GQA_RETURN_LAUNCH_STATUS();
}

// Step 9b (fp32->fp16 variant): Softmax reading fp32 scores, writing fp16 output
// Avoids inf-inf=NaN by operating entirely in fp32 before the final fp16 store.

// Output-type-templated: reads fp32 scores, writes TOut ∈ {__half, float}.
// fp16 output (TOut=__half) feeds the fp16 Value GEMM; fp32 output (TOut=float)
// feeds the fp32 Value GEMM on the Whisper no_causal fp32 decomposed path.
//
// HAS_BIAS folds the external additive mask in here instead of running
// add_attention_bias_kernel first. That kernel was a full read-modify-write
// over the score buffer -- 2.14 GB per head at a 16K prompt -- purely to hand
// this kernel a value it is about to read anyway. A block owns one query row,
// and the bias runs along the key axis in the same order the reduction below
// does, so the fold is one extra contiguous stream to read. The three passes
// re-read it, but a row is 32-64 KB and stays resident across them, so the cost
// is one stream from memory against the two the separate pass spent on the
// scores alone.
//
// The bias is indexed on its own full extents rather than through a bumped
// pointer, for the reason add_attention_bias_kernel gives at length: `input`
// can be a sub-block of the logical [bias_sq, bias_total_seq] matrix -- `cols`
// query rows from bias_row_offset when the caller tiles the prefill, and `rows`
// key columns from bias_col_offset when it narrows to a sliding window -- while
// the bias always describes the whole thing. Folding either offset into the
// pointer would mis-stride every batch/head plane after the first.
//
// The bias is added to the score BEFORE the max is taken, which is required
// rather than incidental: taking the max of unbiased scores and then adding the
// bias could leave a masked entry (bias -65504) as the column max and put every
// exponent off scale.
template <typename TOut, bool HAS_BIAS = false, typename TBias = __half>
__global__ void softmax_f32_to_out_kernel(
    const float* input, TOut* output,
    int rows, int cols, int input_batch_stride, int output_batch_stride,
    const __half* head_sink, int num_heads, int use_smooth_softmax,
    const TBias* __restrict__ bias, int bias_batch, int bias_heads,
    int bias_sq, int bias_row_offset, int bias_total_seq, int bias_col_offset) {
  const int linear = __builtin_amdgcn_readfirstlane(blockIdx.x);
  const int head = __builtin_amdgcn_readfirstlane(linear / cols);
  const int col  = __builtin_amdgcn_readfirstlane(linear % cols);
  const float* in_col = input + (size_t)head * input_batch_stride + (size_t)col * rows;
  TOut* out_col = output + (size_t)head * output_batch_stride + (size_t)col * rows;

  // Start of this query row inside the bias, resolved exactly as
  // add_attention_bias_kernel resolves it. `col` is the query row (this kernel
  // reduces along `rows`, the key axis), so it indexes the bias's row axis.
  const TBias* bias_row = nullptr;
  if (HAS_BIAS) {
    const int b = head / num_heads;
    const int h = head % num_heads;
    const int bias_b = (bias_batch == 1) ? 0 : b;
    const int bias_h = (bias_heads == 1) ? 0 : h;
    const size_t bias_plane = (size_t)bias_sq * bias_total_seq;
    // A one-row bias (a per-key bias, [B, 1, 1, T]) serves every query row.
    const int bias_q = (bias_sq == 1) ? 0 : bias_row_offset + col;
    bias_row = bias + (size_t)bias_b * bias_heads * bias_plane +
               (size_t)bias_h * bias_plane +
               (size_t)bias_q * bias_total_seq + bias_col_offset;
  }

  // Score with the bias already folded in, or the raw score when there is none.
  auto score_at = [&](int i) -> float {
    float s = in_col[i];
    if (HAS_BIAS)
      s += static_cast<float>(bias_row[i]);
    return s;
  };

  const int tid = threadIdx.x;
  const int wave_id = tid / WAVE_SIZE;
  const int num_waves = blockDim.x / WAVE_SIZE;

  extern __shared__ float smem[];

  // Pass 1: find max (fp32, no overflow risk)
  float local_max = -INFINITY;
  for (int i = tid; i < rows; i += blockDim.x)
    local_max = fmaxf(local_max, score_at(i));

  local_max = warp_reduce_max(local_max);
  if (tid % WAVE_SIZE == 0)
    smem[wave_id] = local_max;
  __syncthreads();

  if (tid < WAVE_SIZE) {
    float v = (tid < num_waves) ? smem[tid] : -INFINITY;
    v = warp_reduce_max(v);
    smem[0] = v;
  }
  __syncthreads();
  float max_val = smem[0];
  // Every wave must read the max before wave 0 overwrites smem[0] with its sum.
  __syncthreads();

  // Pass 2: exp2f + sum (fp32 throughout, values recomputed in Pass 3)
  float local_sum = 0.0f;
  for (int i = tid; i < rows; i += blockDim.x)
    local_sum += exp2f((score_at(i) - max_val) * LOG2E);

  local_sum = warp_reduce_sum(local_sum);
  if (tid % WAVE_SIZE == 0)
    smem[wave_id] = local_sum;
  __syncthreads();

  if (tid < WAVE_SIZE) {
    float v = (tid < num_waves) ? smem[tid] : 0.0f;
    v = warp_reduce_sum(v);
    smem[0] = v;
  }
  __syncthreads();
  float sum_val = smem[0];

  if (head_sink != nullptr) {
    int actual_head = head % num_heads;
    float s = __half2float(head_sink[actual_head]);
    sum_val += expf(s - max_val);
  } else if (use_smooth_softmax) {
    sum_val += expf(0.0f - max_val);
  }

  // Pass 3: normalize and write output (fp16 or fp32 per TOut).
  float inv_sum = 1.0f / sum_val;
  for (int i = tid; i < rows; i += blockDim.x) {
    float e = exp2f((score_at(i) - max_val) * LOG2E);
    out_col[i] = gqa_from_float<TOut>(e * inv_sum);
  }
}

template <typename TOut, bool HAS_BIAS, typename TBias>
static void launch_softmax_f32_to_out(
    hipStream_t stream, const void* input_f32, void* output,
    int total_head_queries, int rows, int cols,
    int input_batch_stride, int output_batch_stride,
    const void* head_sink, int num_heads, int use_smooth_softmax,
    const void* bias, int bias_batch, int bias_heads,
    int bias_sq, int bias_row_offset, int bias_total_seq, int bias_col_offset) {
  // The block must be a whole multiple of the hardware wave, else the tail of a
  // partial wave is inactive and the __shfl_xor reduction folds in its lanes.
  // The floor is therefore the device wave size: 32 on wave32 (RDNA, unchanged
  // from the original geometry) and 64 on wave64 (CDNA/MI350). num_waves must
  // use the same value so the LDS fan-in buffer matches the kernel's
  // blockDim.x / WAVE_SIZE.
  const int wave = hipdnn_device_wave_size();
  int threads = wave;
  while (threads < std::min(rows, 256)) threads *= 2;
  if (threads > 256) threads = 256;
  int num_waves = threads / wave;
  softmax_f32_to_out_kernel<TOut, HAS_BIAS, TBias>
      <<<total_head_queries, threads, num_waves * sizeof(float), stream>>>(
          static_cast<const float*>(input_f32), static_cast<TOut*>(output),
          rows, cols, input_batch_stride, output_batch_stride,
          static_cast<const __half*>(head_sink), num_heads, use_smooth_softmax,
          static_cast<const TBias*>(bias), bias_batch, bias_heads, bias_sq,
          bias_row_offset, bias_total_seq, bias_col_offset);
}

// Selects the no-bias instantiation, so the existing callers stay on exactly
// the code they had.
template <typename TOut>
static void launch_softmax_f32_to_out(
    hipStream_t stream, const void* input_f32, void* output,
    int total_head_queries, int rows, int cols,
    int input_batch_stride, int output_batch_stride,
    const void* head_sink, int num_heads, int use_smooth_softmax) {
  launch_softmax_f32_to_out<TOut, false, __half>(
      stream, input_f32, output, total_head_queries, rows, cols,
      input_batch_stride, output_batch_stride, head_sink, num_heads,
      use_smooth_softmax, nullptr, 1, 1, 0, 0, 0, 0);
}

extern "C" int hip_gqa_softmax_f32_to_f16(
    void* stream_ptr, const void* input_f32, void* output_f16,
    int total_head_queries, int rows, int cols,
    int input_batch_stride, int output_batch_stride,
    const void* head_sink, int num_heads, int use_smooth_softmax) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  (void)hipGetLastError();  // clear stale error for correct attribution
  launch_softmax_f32_to_out<__half>(
      stream, input_f32, output_f16, total_head_queries, rows, cols,
      input_batch_stride, output_batch_stride, head_sink, num_heads,
      use_smooth_softmax);
  GQA_RETURN_LAUNCH_STATUS();
}

// fp32-output variant: fp32 scores -> fp32 probabilities, feeding the fp32
// Value GEMM on the Whisper no_causal fp32 decomposed path. output_batch_stride
// is in float elements (same units as the fp16 variant's half elements).
extern "C" int hip_gqa_softmax_f32_to_f32(
    void* stream_ptr, const void* input_f32, void* output_f32,
    int total_head_queries, int rows, int cols,
    int input_batch_stride, int output_batch_stride,
    const void* head_sink, int num_heads, int use_smooth_softmax) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  (void)hipGetLastError();  // clear stale error for correct attribution
  launch_softmax_f32_to_out<float>(
      stream, input_f32, output_f32, total_head_queries, rows, cols,
      input_batch_stride, output_batch_stride, head_sink, num_heads,
      use_smooth_softmax);
  GQA_RETURN_LAUNCH_STATUS();
}

// Bias-folding variant: adds the external additive mask while reading the score
// column, replacing a separate hip_gqa_add_attention_bias_f32 pass over the
// same buffer. bias_element_size_bytes selects the mask dtype (2 = fp16, the
// usual ONNX Attention export; 4 = fp32). output_fp32 picks the probability
// dtype, matching the two entries above. The bias extents follow
// hip_gqa_add_attention_bias_f32, including its convention that a
// non-positive bias_sq / bias_total_seq means the bias covers exactly the block
// passed in; note this kernel's `cols` is the query count and `rows` the key
// extent, the transpose of the names that entry uses.
extern "C" int hip_gqa_softmax_f32_to_out_biased(
    void* stream_ptr, const void* input_f32, void* output,
    int total_head_queries, int rows, int cols,
    int input_batch_stride, int output_batch_stride,
    const void* head_sink, int num_heads, int use_smooth_softmax,
    const void* bias, int bias_batch, int bias_heads,
    int bias_element_size_bytes, int output_fp32,
    int bias_sq, int bias_row_offset, int bias_total_seq, int bias_col_offset) {
  if (!bias)
    return -1;
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  (void)hipGetLastError();  // clear stale error for correct attribution
  if (bias_element_size_bytes != 2 && bias_element_size_bytes != 4) {
    fprintf(stderr,
            "hip_gqa_softmax_f32_to_out_biased: unsupported bias elem size %d\n",
            bias_element_size_bytes);
    return -1;
  }
  if (bias_sq <= 0)
    bias_sq = cols;
  if (bias_total_seq <= 0)
    bias_total_seq = rows;
#define GQA_SOFTMAX_BIASED(TOUT, TBIAS)                                        \
  launch_softmax_f32_to_out<TOUT, true, TBIAS>(                                \
      stream, input_f32, output, total_head_queries, rows, cols,               \
      input_batch_stride, output_batch_stride, head_sink, num_heads,           \
      use_smooth_softmax, bias, bias_batch, bias_heads, bias_sq,               \
      bias_row_offset, bias_total_seq, bias_col_offset)
  if (output_fp32) {
    if (bias_element_size_bytes == 2)
      GQA_SOFTMAX_BIASED(float, __half);
    else
      GQA_SOFTMAX_BIASED(float, float);
  } else {
    if (bias_element_size_bytes == 2)
      GQA_SOFTMAX_BIASED(__half, __half);
    else
      GQA_SOFTMAX_BIASED(__half, float);
  }
#undef GQA_SOFTMAX_BIASED
  GQA_RETURN_LAUNCH_STATUS();
}

// Step 9b: Softmax
extern "C" int hip_gqa_softmax_inplace(
    void* stream_ptr, void* data,
    int total_head_queries, int rows, int cols,
    int batch_stride, const void* head_sink, int num_heads,
    int use_smooth_softmax) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  // Block floor is the device wave size: see launch_softmax_f32_to_out.
  const int wave = hipdnn_device_wave_size();
  int threads = wave;
  while (threads < std::min(rows, 256)) threads *= 2;
  if (threads > 256) threads = 256;
  int num_waves = threads / wave;
  (void)hipGetLastError();  // clear stale error for correct attribution
  softmax_inplace_kernel<<<total_head_queries, threads,
                           num_waves * sizeof(float), stream>>>(
      static_cast<__half*>(data),
      rows, cols, batch_stride,
      static_cast<const __half*>(head_sink), num_heads, use_smooth_softmax);
  GQA_RETURN_LAUNCH_STATUS();
}
#endif // !defined(HIP_EP_DEVICE_ONLY)

//===----------------------------------------------------------------------===//
// WMMA types for fused kernels (RDNA 3 / 3.5 / 4, wave32)
//===----------------------------------------------------------------------===//
// Two WMMA f16 16x16x16 encodings exist across these architectures (see
// hip_arch_compat.h for how each was empirically verified): the original
// gfx11 encoding (half16 fragments, K replicated across the wave's two
// lane-halves) and the newer gfx12-style encoding gfx1170/gfx12xx use (half8
// fragments, K split by pair = lane/16, no replication). HIPDNN_WMMA_FRAG_ELEMS
// / HIPDNN_WMMA_F32_16X16X16_F16 / hipdnn_wmma_k_off / hipdnn_wmma_acc_row
// abstract the three points of difference so the kernels below are written
// once and compile correctly for either encoding.

static constexpr int kWmmaTile = 16;  // WMMA tile dimension (16x16x16)

// half16 holds one WMMA A/B fragment; its vector width matches
// HIPDNN_WMMA_FRAG_ELEMS (16 on gfx11, 8 on the gfx12-style encoding). The
// name is kept for continuity with the existing RDNA3-era call sites even
// though the width is arch-dependent.
typedef _Float16 half16 __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS)));
typedef float    float8 __attribute__((ext_vector_type(8)));
// Loads one A/B fragment of HIPDNN_WMMA_FRAG_ELEMS contiguous K-major
// elements starting at `pointer`, offset by this lane's pair-half
// (hipdnn_wmma_k_off(pair): 0 on gfx11, pair*8 on the gfx12-style encoding).
// Only valid when the source is contiguous along K, as it is at every call
// site below (Q rows, K/P cache rows are all D- or BKV-contiguous).
#define HALF16(pointer, pair)                                                  \
  (reinterpret_cast<half16*>(                                                  \
       (void *)(&(pointer) + hipdnn_wmma_k_off(pair)))[0])

// 16-byte opaque vector, used only to widen KV cache global loads to a single
// dwordx4 per lane. The element type is irrelevant; the bytes are memcpy'd
// into the typed prefetch registers.
typedef unsigned int bytes16 __attribute__((ext_vector_type(4)));

// Where neither WMMA builtin is available (non-RDNA3/3.5/4 arch), trap
// instead so this file still compiles and a WMMA launch on an unsupported
// arch aborts loudly rather than returning garbage.
#if !HIPDNN_HAS_WMMA
static __device__ __forceinline__ float8
hipdnn_wmma_f32_16x16x16_f16_unavailable(half16, half16, float8 c) {
  __builtin_trap();
  return c;
}
#undef HIPDNN_WMMA_F32_16X16X16_F16
#define HIPDNN_WMMA_F32_16X16X16_F16(a, b, c)                                  \
  hipdnn_wmma_f32_16x16x16_f16_unavailable((a), (b), (c))
#endif

// [removed] fused_gqa_decode_kernel / hip_gqa_fused_decode: the legacy
// one-block-per-(batch,head_q) decode kernel has been retired. Decode is now a
// single path -- hip_gqa_flash_decode (FA-2 split-K, scalar|WMMA selected by
// geometry) -- which serves GQA and MHA (HpG==1) alike. See gqa.cpp decode
// dispatch and the SCALAR/WMMA kernels above.

//===----------------------------------------------------------------------===//
// FA-2 Split-K GQA Decode Kernel (Phase 1)
//===----------------------------------------------------------------------===//
// Goal: 4-15x speedup over hip_gqa_fused_decode at high KV depth (skv >= 256)
// by exploiting:
//   1. GQA-aware KV reuse: one block per (batch, head_kv) instead of per
//      (batch, head_q). HPG=4 query heads share K/V loaded once into LDS,
//      reducing global KV bandwidth by 4x.
//   2. Split-K parallelism: K_SPLITS blocks per (batch, head_kv) cover
//      different KV ranges, raising occupancy for long sequences.
//   3. LDS-staged K/V tiles (BKV=64): K[t] is loaded once and reused HPG
//      times for dot products across 4 query heads.
//
// Algorithm:
//   Each block computes partial (m, l, O) for its slice [kv_start, kv_end)
//   using online softmax in log2e space. Partials written to workspace
//   [B, H, K_SPLITS, D+2] floats. A second kernel (gqa_flash_decode_reduce)
//   merges the K_SPLITS partials per (batch, head_q) into the final output.
//
// Block geometry:
//   Block = HPG waves of 32 = HPG * 32 threads. Each wave handles ONE query
//   head out of HPG. Thread `lane` in wave handles d-elements
//   [lane * EPT, (lane+1) * EPT) where EPT = D / WAVE_SIZE.
//
// Grid:
//   gridX = B * G        - one block per (batch, head_kv)
//   gridY = K_SPLITS     - split-K dimension
//
// Supported HPG specializations (template param):
//   - HPG=4  (Llama-3.x family at d=64 and d=128)
//   - HPG=8  (gpt-oss-20b at d=64; 64 q heads / 8 kv heads)
//
// Constraints (asserted at launcher):
//   - D must be 64, 96, 128 or 256 (EPT = D/32 in 1..8; D=256 -> BKV=8 to keep
//     the LDS tile small; D=96 -> EPT=3, see kPairSlots). The scalar kernel is
//     otherwise D-generic.
//   - RDNA wave32 (uses __shfl_xor across 32 lanes).
//===----------------------------------------------------------------------===//

static constexpr int FLASH_DECODE_BKV     = 64;

// Partial layout per (b, h_q, k_split): {m: float, l: float, O[D]: float}
__device__ __forceinline__ size_t flash_decode_partial_offset(
    int b, int h_q, int k_split, int H, int K_SPLITS, int D) {
  return ((size_t)((b * H + h_q) * K_SPLITS + k_split)) * (size_t)(D + 2);
}

// KV-cache element format for the unified decode kernels. Extensible: to add a
// new quantized cache (INT4, FP8, per-tensor int8, ...) add an enum value here
// plus the matching `if constexpr` branch inside the kernels -- no new template
// parameter is needed (a bool per format would not scale).
enum class KvDtype { kF16, kI8 };

// Element type of the KV cache for a given format. Lets the launchers below be
// written once against the format rather than once per element type.
template <KvDtype FMT>
using KvElem = std::conditional_t<FMT == KvDtype::kI8, int8_t, __half>;

// FMT==kF16: fp16 K/V cache (k_scale/v_scale ignored, pass nullptr).
// FMT==kI8 : symmetric per-channel INT8 K/V cache with fp32 scales [G, D]:
//   k_fp16 = k_i8 * k_scale[head_kv*D + channel]  (folded into Q here)
//   v_fp16 = v_i8 * v_scale[head_kv*D + channel]  (deferred to the epilogue)
// The int8 read stays 1 byte/elem, halving the fp16 path's DRAM traffic on the
// bandwidth-bound decode. All divergent code is a compile-time `if constexpr`
// branch, so FMT==kF16 lowers to byte-identical SASS as the original fp16
// kernel. Both paths emit the SAME [B, H, K_SPLITS, D+2] partials.
// HAS_KB is compile-time because a runtime bias check inside the per-key
// softmax loop slows the no-bias decode.
//
// COPY fuses the separate-buffer KV concat into the decode: each tile is
// staged from `past` (positions < past_len, stride past_seq) or from the new
// token (position past_len), and the staged vectors are also stored to
// present (Kcache/Vcache geometry, stride max_seq). The splits partition
// [0, past_len] with no gaps, so every present position is written exactly
// once and past is read once instead of twice. The length is the host-known
// past_len + 1, not seqlens_k. fp16 GQA only (needs the LDS staging), B==1,
// no sliding window: a window would leave present below kv_lo unwritten.
struct FlashDecodeCopyArgs {
  const __half* past_k;  // [B, G, past_seq, D]
  const __half* past_v;
  const __half* new_k;   // [B, 1, G, D]
  const __half* new_v;
  __half* present_k;     // [B, G, max_seq, D]
  __half* present_v;
  int past_len;
  int past_seq;
};

template <int D, int HPG, KvDtype FMT = KvDtype::kF16, bool HAS_KB = false,
          bool COPY = false, bool PAGED = false>
static __device__ __forceinline__ void gqa_flash_decode_device(
    const __half* __restrict__ Q_roped,    // [B, 1, H, D] (BSHD with sq=1)
    const std::conditional_t<FMT == KvDtype::kI8, int8_t, __half>* __restrict__ Kcache,  // [B, G, max_seq, D]
    const std::conditional_t<FMT == KvDtype::kI8, int8_t, __half>* __restrict__ Vcache,  // [B, G, max_seq, D]
    const float* __restrict__ k_scale,     // [G, D] per-channel; FMT==kI8 only
    const float* __restrict__ v_scale,     // [G, D] per-channel; FMT==kI8 only
    float* __restrict__ partials,          // [B, H, K_SPLITS, D+2]
    int H, int G, int max_seq,
    float scale,
    const int* __restrict__ seqlens_k,
    int local_window_size,
    int K_SPLITS,  // runtime split-K count (was a template param)
    const __half* __restrict__ key_bias,  // [B, key_bias_stride] or null
    int key_bias_stride,
    std::conditional_t<PAGED, GqaPagedArgs, FlashDecodeCopyArgs> args) {
  // Keep one scalar definition directly in the global template. The last
  // argument keeps the dense COPY ABI and becomes page metadata only for Page.
  const FlashDecodeCopyArgs cp = [&] {
    if constexpr (PAGED) return FlashDecodeCopyArgs{};
    else return args;
  }();
  const GqaPagedArgs pg = [&] {
    if constexpr (PAGED) return args;
    else return GqaPagedArgs{};
  }();
  constexpr bool KV_I8 = (FMT == KvDtype::kI8);
  using KVt = std::conditional_t<KV_I8, int8_t, __half>;
  static_assert(!COPY || (!KV_I8 && HPG > 1),
                "COPY needs the fp16 LDS-staged path");
  // Size the K+V LDS tile for block residency, since this kernel is bandwidth
  // bound and the split-K grid always supplies more blocks than fit. 2*BKV*D*2
  // bytes: D=128 -> BKV=32 (16KB), D=64 -> BKV=64 (16KB). At BKV=64,D=128 the
  // tile would be 32KB -> only 2 resident blocks -> latency-bound (decode
  // stalls ~1.6x).
  //
  // D>=256 uses 8KB (BKV=8) rather than the 16KB the other widths get, which
  // doubles resident blocks per WGP. Measured on gfx1151 with
  // test_gqa_decode --iters 500, vs BKV=16, taking the min of 5-7 runs
  // (the absolute numbers drift a few % with clocks, so only compare within a
  // run):
  //   Qwen3.5-9B   H16 G4 d256 skv3860   0.0440 -> 0.0409 ms  (7-9% faster)
  //   Qwen3.6-35B  H16 G2 d256 skv18646  0.1772 -> 0.1745 ms  (neutral..+3%)
  // Going further the wrong way in either direction is worse: BKV=32 costs 37%
  // on the 9B (halved residency), and BKV=4 costs 6% on the 35B (the tile stops
  // amortizing the per-tile __syncthreads and staging setup).
  //
  // D=96 reaches this kernel only with an INT8 cache (fp16 D=96 runs
  // gqa_flash_decode_d96_kernel) and takes the D=128 tile height.
  constexpr int BKV = (D >= 256) ? 8
                    : (D == 128 || D == 96) ? 32
                                            : FLASH_DECODE_BKV;
  constexpr int THREADS = HPG * WAVE_SIZE;  // total threads in block
  constexpr int EPT = D / WAVE_SIZE;  // elements-per-thread along d

  // D=96 does not split evenly over a wave64 (CDNA) wave. Flash decode is
  // never launched there (wrap_group_query_attention keeps the fused path off
  // wave64), but the device pass still compiles it, so that instantiation
  // traps instead of silently dropping a third of the row.
  static_assert(D % WAVE_SIZE == 0 || WAVE_SIZE != 32,
                "D must be a multiple of WAVE_SIZE");
  static_assert(EPT >= 1 && EPT <= 8, "EPT must be 1..8");
  if constexpr (D % WAVE_SIZE != 0) __builtin_trap();

  const int batch     = __builtin_amdgcn_readfirstlane(blockIdx.x / G);
  const int head_kv   = __builtin_amdgcn_readfirstlane(blockIdx.x % G);
  const int split_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  const int tid       = threadIdx.x;
  const int wave_id   = tid / WAVE_SIZE;       // [0, HPG)
  const int lane_id   = tid % WAVE_SIZE;
  const int head_q    = head_kv * HPG + wave_id;
  if constexpr (PAGED) { if (!pg.active(batch)) return; }

  // total_seq = seqlens_k[batch] + 1, clamped to [0, max_seq].
  const int raw_skv = PAGED ? __builtin_amdgcn_readfirstlane(pg.post[batch]) : COPY ? cp.past_len + 1
      : seqlens_k
      ? __builtin_amdgcn_readfirstlane(seqlens_k[batch] + 1)
      : max_seq;
  const int eff_skv = PAGED ? raw_skv : (raw_skv > 0)
      ? (raw_skv < max_seq ? raw_skv : max_seq) : 0;

  // Sliding-window: at decode (sq==1) the query position is total_seq-1, so
  // it attends to KV positions [max(0, total_seq - window), total_seq). When
  // window <= 0 the attention is full (kv_lo = 0). gpt-oss-20b alternates
  // sliding (local_window_size=128) and full layers; clamping kv_lo here lets
  // sliding layers skip the full KV cache scan and process only ~window slots.
  int kv_lo = 0;
  if (local_window_size > 0 && eff_skv > local_window_size) {
    kv_lo = eff_skv - local_window_size;
  }
  const int kv_range = eff_skv - kv_lo;

  // Adaptive Page partitioning keeps the allocated/launch stride independent
  // of each request's active length. Unused split blocks write no partials.
  const int partial_stride=K_SPLITS;
  if constexpr (PAGED) {
    if(pg.adaptive_decode) {
      K_SPLITS=GqaPagedArgs::effective_splits(kv_range,0,partial_stride,pg.decode_min_splits);
      if(split_idx>=K_SPLITS)return;
    }
  }
  // Partition KV range into K_SPLITS roughly-equal chunks.
  using Position = std::conditional_t<PAGED, int64_t, int>;
  const Position chunk = (Position(kv_range) + K_SPLITS - 1) / K_SPLITS;
  const Position kv_start = kv_lo + chunk * split_idx;
  Position kv_end_tmp = kv_start + chunk;
  if (kv_end_tmp > eff_skv) kv_end_tmp = eff_skv;
  const Position kv_end = kv_end_tmp;

  // Output partials destination for THIS wave's query head.
  float* partial_dst = partials +
      flash_decode_partial_offset(batch, head_q, split_idx, H, partial_stride, D);

  // Lane-to-element mapping. Even EPT gives each lane one contiguous run of
  // EPT elements, read as __half2 / char2 pairs. An odd EPT (D=96 -> 3) cannot
  // do that: a 3-element run starts on a 2-byte boundary for every odd lane,
  // so the pair loads would be misaligned. There the first EPT-1 slots are a
  // pair run over the leading (EPT-1)*WAVE_SIZE elements of the row and the
  // last slot holds one element per lane of the tail; both stay coalesced and
  // every lane stays busy. Slot e < kPairSlots is element
  // lane_id * kPairSlots + e, the tail slot is element kTailBase + lane_id.
  // The index is spelled out at each use rather than hoisted so the even-EPT
  // instantiations keep the exact instruction stream they had before D=96.
  // Flash-decode is a wave32 (RDNA) path only -- wrap_group_query_attention
  // clears fused_supported on wave64 (hipdnn_device_is_wave64()) -- so on the
  // wave64 device pass (D=64 -> EPT=1) this is dead code that must compile.
  constexpr int kPairSlots = EPT & ~1;
  constexpr bool kTailSlot = (EPT & 1);
  constexpr int kTailBase  = kPairSlots * WAVE_SIZE;

  // Empty slice: write neutral identity so the merge ignores this split.
  // exp2(-INFINITY - global_m) == 0, so l/O contributions vanish.
  if (kv_start >= kv_end) {
    if (lane_id == 0) {
      partial_dst[0] = -INFINITY;  // m
      partial_dst[1] = 0.0f;       // l
    }
    #pragma unroll
    for (int e = 0; e < kPairSlots; ++e)
      partial_dst[2 + lane_id * kPairSlots + e] = 0.0f;
    if constexpr (kTailSlot) partial_dst[2 + kTailBase + lane_id] = 0.0f;
    return;
  }

  // LDS tiles for K/V (shared across HPG=4 query heads for dedup). 16B-aligned
  // so the cooperative load can move 8 fp16 per float4 (see staging below).
  // HpG==1 (MHA) runs a single wave per block, so the K/V tile in LDS is never
  // reused across waves -- staging is pure overhead (32KB LDS + a __syncthreads
  // every tile). Stream straight from global instead (kStage=false): the LDS
  // arrays shrink to 1 elem and the inner loop reads the global tile directly.
  // GQA (HpG>1) keeps the shared tile so HpG query heads load K/V once. The
  // per-lane inner math is byte-identical either way (OPTIMIZATION.md §3.1).
  constexpr bool kStage = (HPG > 1 || PAGED);
  constexpr int kShElems = kStage ? (BKV * D) : 1;
  __shared__ __align__(16) KVt K_lds[kShElems];
  __shared__ __align__(16) KVt V_lds[kShElems];

  // Load this wave's Q into registers, pre-converted to fp32 (the per-key dot
  // is fp32; converting once here avoids EPT half->float casts per key). For
  // INT8 the per-channel K scale is folded into Q here (dot = sum_e
  // (Q[e]*Ksc[e]) * K_i8[e]) so the inner loop is a plain int8*fp32 MAC and the
  // K-scale registers are freed; the per-channel V scale is deferred to the
  // epilogue (loaded once there instead of held live across the KV loop).
  float Q_f[EPT];
  {
    const __half* Q_ptr = Q_roped + (PAGED ? (size_t(pg.cum[batch]) * H + head_q) * D : (size_t)(batch * H + head_q) * D);
    if constexpr (KV_I8) {
      const float* ks = k_scale + (size_t)head_kv * D;
      #pragma unroll
      for (int e = 0; e < kPairSlots; ++e)
        Q_f[e] = __half2float(Q_ptr[lane_id * kPairSlots + e]) *
                 ks[lane_id * kPairSlots + e];
      if constexpr (kTailSlot)
        Q_f[EPT - 1] = __half2float(Q_ptr[kTailBase + lane_id]) *
                       ks[kTailBase + lane_id];
    } else {
      #pragma unroll
      for (int e = 0; e < kPairSlots; ++e)
        Q_f[e] = __half2float(Q_ptr[lane_id * kPairSlots + e]);
      if constexpr (kTailSlot)
        Q_f[EPT - 1] = __half2float(Q_ptr[kTailBase + lane_id]);
    }
  }

  // KV cache base offset for this (batch, head_kv).
  const size_t kv_base = PAGED ? 0 : (size_t)__builtin_amdgcn_readfirstlane(
      (unsigned)((batch * G + head_kv) * max_seq)) * (size_t)D;

  const float scale_log2e = scale * LOG2E;
  // The bias row is in natural-log units like an ONNX mask; the scores here
  // are in log2 units, hence the LOG2E on every bias read. Each tile's bias
  // is loaded once at the tile start, key j * WAVE_SIZE + lane in kb_reg[j],
  // and every key step takes its value with a readlane: a load per key would
  // put its latency on the serial softmax chain.
  const __half* kb_row =
      HAS_KB ? key_bias + (size_t)batch * key_bias_stride : nullptr;
  constexpr int KB_REGS = (BKV + WAVE_SIZE - 1) / WAVE_SIZE;
  float kb_reg[KB_REGS] = {};

  // Online softmax accumulators (per query head, in registers).
  float m_acc = -INFINITY;
  float l_acc = 0.0f;
  float O_acc[EPT];
  #pragma unroll
  for (int e = 0; e < EPT; ++e) O_acc[e] = 0.0f;

  // Iterate KV tiles within this block's split.
  for (Position tile_start = kv_start; tile_start < kv_end; tile_start += BKV) {
    const int tile_n = (tile_start + BKV <= kv_end)
        ? BKV : int(kv_end - tile_start);
    if constexpr (HAS_KB) {
      #pragma unroll
      for (int j = 0; j < KB_REGS; ++j) {
        const int k = j * WAVE_SIZE + lane_id;
        kb_reg[j] = k < tile_n
            ? key_bias_value(__half2float(kb_row[tile_start + k])) * LOG2E
            : 0.0f;
      }
    }

    // Stage the K/V tile into LDS (GQA: reused across the HpG waves) or point
    // straight at the global tile (MHA HpG==1: single wave, no reuse).
    const KVt* Kt;
    const KVt* Vt;
    if constexpr (kStage) {
      if constexpr (KV_I8) {
        // INT8 tile: tile_n*D is a multiple of 16 bytes (D % 16 == 0), so a
        // single int4 (16 int8) vectorized copy tiles it exactly -- no tail.
        const int total_vec = (tile_n * D) / 16;
        const int4* Kv = reinterpret_cast<const int4*>(
            Kcache + kv_base + (size_t)tile_start * D);
        const int4* Vv = reinterpret_cast<const int4*>(
            Vcache + kv_base + (size_t)tile_start * D);
        int4* Ksv = reinterpret_cast<int4*>(K_lds);
        int4* Vsv = reinterpret_cast<int4*>(V_lds);
        for (int i = tid; i < total_vec; i += THREADS) {
          Ksv[i] = Kv[i];
          Vsv[i] = Vv[i];
        }
      } else if constexpr (PAGED) {
        constexpr int kRowVec = D / 8;
        const int total_vec = (tile_n * D) / 8;
        const auto tile=pg.tile(batch,head_kv,tile_start,tile_n,D,eff_skv);
        auto* ks = reinterpret_cast<float4*>(K_lds);
        auto* vs = reinterpret_cast<float4*>(V_lds);
        for (int i = tid; i < total_vec; i += THREADS) {
          const size_t src = (tile.continuous?tile.base+size_t(i/kRowVec)*pg.kv_heads*D:pg.offset(batch, tile_start + i / kRowVec, head_kv, D)) + (i % kRowVec) * 8;
          ks[i] = *reinterpret_cast<const float4*>(Kcache + src);
          vs[i] = *reinterpret_cast<const float4*>(Vcache + src);
        }
      } else if constexpr (COPY) {
        constexpr int kRowVec = D / 8;
        const int total_vec = (tile_n * D) / 8;
        const size_t past_base =
            (size_t)(batch * G + head_kv) * cp.past_seq * D;
        const size_t new_base = (size_t)(batch * G + head_kv) * D;
        float4* Ksv = reinterpret_cast<float4*>(K_lds);
        float4* Vsv = reinterpret_cast<float4*>(V_lds);
        for (int i = tid; i < total_vec; i += THREADS) {
          const int pos = tile_start + i / kRowVec;
          const int c = i % kRowVec;
          const size_t src =
              pos < cp.past_len ? past_base + (size_t)pos * D : new_base;
          const float4* Ks = reinterpret_cast<const float4*>(
              (pos < cp.past_len ? cp.past_k : cp.new_k) + src);
          const float4* Vs = reinterpret_cast<const float4*>(
              (pos < cp.past_len ? cp.past_v : cp.new_v) + src);
          const float4 kv = Ks[c];
          const float4 vv = Vs[c];
          Ksv[i] = kv;
          Vsv[i] = vv;
          const size_t dst = kv_base + (size_t)pos * D;
          reinterpret_cast<float4*>(cp.present_k + dst)[c] = kv;
          reinterpret_cast<float4*>(cp.present_v + dst)[c] = vv;
        }
      } else {
        // Cooperative vectorized LDS load: one float4 moves 8 fp16 (D % 8 == 0,
        // tile base kv_base+tile_start*D is 16B-aligned since tile_start*D*2 is a
        // multiple of D*2 >= 128B), cutting load instructions 8x vs per-element.
        const int total_vec = (tile_n * D) / 8;
        const float4* Kv = reinterpret_cast<const float4*>(
            Kcache + kv_base + (size_t)tile_start * D);
        const float4* Vv = reinterpret_cast<const float4*>(
            Vcache + kv_base + (size_t)tile_start * D);
        float4* Ksv = reinterpret_cast<float4*>(K_lds);
        float4* Vsv = reinterpret_cast<float4*>(V_lds);
        for (int i = tid; i < total_vec; i += THREADS) {
          Ksv[i] = Kv[i];
          Vsv[i] = Vv[i];
        }
      }
      // The copy shares tiles only through LDS and never reads back the
      // present it writes, so its barriers need not drain the stores.
      if constexpr (COPY)
        HIPDNN_LDS_BARRIER();
      else
        __syncthreads();
      Kt = K_lds;
      Vt = V_lds;
    } else {
      // &Kt[t*D + ...] == Kcache[kv_base + (tile_start + t)*D + ...].
      Kt = Kcache + kv_base + (size_t)tile_start * D;
      Vt = Vcache + kv_base + (size_t)tile_start * D;
    }

    // Each wave processes the tile against its own query head.
    for (int t = 0; t < tile_n; ++t) {
      // Per-lane partial dot. fp16: __half2 reads (2 fp16/load + half22float2).
      // int8: K scale is pre-folded into Q_f, so this is a plain int8*fp32 MAC;
      // when EPT % 4 == 0 a single char4 (32-bit) LDS load beats two 16-bit reads.
      float dot_partial = 0.0f;
      if constexpr (KV_I8) {
        if constexpr (EPT % 4 == 0) {
          #pragma unroll
          for (int e = 0; e < EPT; e += 4) {
            const char4 kk =
                *reinterpret_cast<const char4*>(&Kt[t * D + lane_id * EPT + e]);
            dot_partial += Q_f[e]     * (float)kk.x + Q_f[e + 1] * (float)kk.y
                         + Q_f[e + 2] * (float)kk.z + Q_f[e + 3] * (float)kk.w;
          }
        } else {
          #pragma unroll
          for (int e = 0; e < kPairSlots; e += 2) {
            const char2 kk = *reinterpret_cast<const char2*>(
                &Kt[t * D + lane_id * kPairSlots + e]);
            dot_partial += Q_f[e] * (float)kk.x + Q_f[e + 1] * (float)kk.y;
          }
          if constexpr (kTailSlot)
            dot_partial += Q_f[EPT - 1] * (float)Kt[t * D + kTailBase + lane_id];
        }
      } else {
        #pragma unroll
        for (int e = 0; e < kPairSlots; e += 2) {
          const __half2 kk = *reinterpret_cast<const __half2*>(
              &Kt[t * D + lane_id * kPairSlots + e]);
          const float2 kf = __half22float2(kk);
          dot_partial += Q_f[e] * kf.x + Q_f[e + 1] * kf.y;
        }
        if constexpr (kTailSlot)
          dot_partial +=
              Q_f[EPT - 1] * __half2float(Kt[t * D + kTailBase + lane_id]);
      }
      // Warp reduce across the wave -> all lanes hold the full dot.
#pragma unroll
      for (int offset = WAVE_SIZE >> 1; offset > 0; offset >>= 1)
        dot_partial += __shfl_xor(dot_partial, offset);

      float score = dot_partial * scale_log2e;
      if constexpr (HAS_KB) {
        int b = __builtin_amdgcn_readlane(__builtin_bit_cast(int, kb_reg[0]),
                                          t % WAVE_SIZE);
        #pragma unroll
        for (int j = 1; j < KB_REGS; ++j)
          if (t >= j * WAVE_SIZE)
            b = __builtin_amdgcn_readlane(__builtin_bit_cast(int, kb_reg[j]),
                                          t % WAVE_SIZE);
        score += __builtin_bit_cast(float, b);
      }
      const float m_new = fmaxf(m_acc, score);
      const float correction = exp2f(m_acc - m_new);
      const float p = exp2f(score - m_new);
      l_acc = correction * l_acc + p;

      // fp16: dequant-on-read via __half2. int8: accumulate raw p*V_i8; the
      // per-channel V scale is applied once in the epilogue.
      if constexpr (KV_I8) {
        if constexpr (EPT % 4 == 0) {
          #pragma unroll
          for (int e = 0; e < EPT; e += 4) {
            const char4 vv =
                *reinterpret_cast<const char4*>(&Vt[t * D + lane_id * EPT + e]);
            O_acc[e]     = correction * O_acc[e]     + p * (float)vv.x;
            O_acc[e + 1] = correction * O_acc[e + 1] + p * (float)vv.y;
            O_acc[e + 2] = correction * O_acc[e + 2] + p * (float)vv.z;
            O_acc[e + 3] = correction * O_acc[e + 3] + p * (float)vv.w;
          }
        } else {
          #pragma unroll
          for (int e = 0; e < kPairSlots; e += 2) {
            const char2 vv = *reinterpret_cast<const char2*>(
                &Vt[t * D + lane_id * kPairSlots + e]);
            O_acc[e]     = correction * O_acc[e]     + p * (float)vv.x;
            O_acc[e + 1] = correction * O_acc[e + 1] + p * (float)vv.y;
          }
          if constexpr (kTailSlot)
            O_acc[EPT - 1] = correction * O_acc[EPT - 1] +
                             p * (float)Vt[t * D + kTailBase + lane_id];
        }
      } else {
        #pragma unroll
        for (int e = 0; e < kPairSlots; e += 2) {
          const __half2 vv = *reinterpret_cast<const __half2*>(
              &Vt[t * D + lane_id * kPairSlots + e]);
          const float2 vf = __half22float2(vv);
          O_acc[e]     = correction * O_acc[e]     + p * vf.x;
          O_acc[e + 1] = correction * O_acc[e + 1] + p * vf.y;
        }
        if constexpr (kTailSlot)
          O_acc[EPT - 1] = correction * O_acc[EPT - 1] +
                           p * __half2float(Vt[t * D + kTailBase + lane_id]);
      }
      m_acc = m_new;
    }
    if constexpr (COPY)
      HIPDNN_LDS_BARRIER();
    else if constexpr (kStage)
      __syncthreads();
  }

  // Write partial (m, l, O) for this wave's query head.
  if (lane_id == 0) {
    partial_dst[0] = m_acc;
    partial_dst[1] = l_acc;
  }
  if constexpr (KV_I8) {
    // Apply the deferred per-channel V scale on the way out (loaded here, not
    // held in registers across the KV loop).
    const float* vs = v_scale + (size_t)head_kv * D;
    #pragma unroll
    for (int e = 0; e < kPairSlots; ++e)
      partial_dst[2 + lane_id * kPairSlots + e] =
          O_acc[e] * vs[lane_id * kPairSlots + e];
    if constexpr (kTailSlot)
      partial_dst[2 + kTailBase + lane_id] =
          O_acc[EPT - 1] * vs[kTailBase + lane_id];
  } else {
    #pragma unroll
    for (int e = 0; e < kPairSlots; ++e)
      partial_dst[2 + lane_id * kPairSlots + e] = O_acc[e];
    if constexpr (kTailSlot)
      partial_dst[2 + kTailBase + lane_id] = O_acc[EPT - 1];
  }
}

template <int D, int HPG, KvDtype FMT = KvDtype::kF16, bool HAS_KB = false,
          bool COPY = false, bool PAGED = false>
__global__ void __launch_bounds__(HPG * WAVE_SIZE)
gqa_flash_decode_kernel(
    const __half* __restrict__ Q_roped,
    const std::conditional_t<FMT == KvDtype::kI8, int8_t, __half>* __restrict__ Kcache,
    const std::conditional_t<FMT == KvDtype::kI8, int8_t, __half>* __restrict__ Vcache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ partials,
    int H, int G, int max_seq,
    float scale,
    const int* __restrict__ seqlens_k,
    int local_window_size,
    int K_SPLITS,
    const __half* __restrict__ key_bias,
    int key_bias_stride,
    std::conditional_t<PAGED, GqaPagedArgs, FlashDecodeCopyArgs> args) {
  gqa_flash_decode_device<D, HPG, FMT, HAS_KB, COPY, PAGED>(
      Q_roped, Kcache, Vcache, k_scale, v_scale, partials, H, G, max_seq,
      scale, seqlens_k, local_window_size, K_SPLITS, key_bias, key_bias_stride,
      args);
}


//===----------------------------------------------------------------------===//
// D=96 Split-K Decode Kernel (scalar, fp16 KV)
//===----------------------------------------------------------------------===//
// Drop-in producer of the same [B, H, K_SPLITS, D+2] partials as
// gqa_flash_decode_kernel, used for fp16 D=96 decode (Phi-3-mini / Phi-3.5-mini
// are D=96 MHA). The generic kernel at D=96 gives each lane 3 elements, so a
// row costs a b32 + a u16 load per lane, one row of K and V is in flight per
// wave, and every key pays a 5-step shuffle reduction on its own. Here:
//   1. A wave scores two keys per step, one per 16-lane half; each lane holds
//      6 fp16 (12 B) of the row, one b96 load. The reduction is 4 steps and
//      serves both keys, and the halves swap scores so m / l stay wave-uniform.
//   2. K/V rows are prefetched into a ring of register buffers (see kRing), so
//      each wave keeps several row pairs in flight instead of one.
// K/V stream straight from global for every HpG: the HpG waves of a block read
// the same rows, which hit in cache, so there is no LDS tile and no barrier.
//
// Measured on gfx1151 against the generic kernel at D=96 (Phi-3-mini H32 G32,
// B=1, best split count for each): 0.0233 -> 0.0096 ms at 512 keys,
// 0.0517 -> 0.0322 ms at 2048, 0.304 -> 0.250 ms at 4096, 2.10 -> 1.89 ms at
// 32768 (213 GB/s, the DRAM ceiling).
//
// The cross-lane steps use DPP row_xmask (xor within a 16-lane row) and
// v_permlanex16 (swap the two rows of a wave32) on RDNA. Those are VALU
// operand modifiers; __shfl_xor lowers to ds_bpermute, an LDS round trip that
// sits on the per-key critical path five times over. Other archs (the kernel
// only runs on wave32 RDNA but must compile everywhere) keep __shfl_xor.
template <int MASK>
__device__ __forceinline__ float d96_row_xor(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
  static_assert(MASK > 0 && MASK < 16, "row_xmask stays within a 16-lane row");
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v),
                                         0x160 | MASK, 0xF, 0xF, false));
#else
  return __shfl_xor(v, MASK);
#endif
}

__device__ __forceinline__ float d96_swap_halves(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
  const int x = __builtin_bit_cast(int, v);
  return __builtin_bit_cast(
      float, __builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false,
                                          false));
#else
  return __shfl_xor(v, 16);
#endif
}

// HAS_KB is compile-time for the same reason as in gqa_flash_decode_kernel:
// a runtime bias check in the key loop slows the no-bias decode.
template <int HPG, bool HAS_KB = false>
static __device__ __forceinline__ void gqa_flash_decode_d96_device(
    const __half* __restrict__ Q_roped,  // [B, 1, H, 96]
    const __half* __restrict__ Kcache,   // [B, G, max_seq, 96]
    const __half* __restrict__ Vcache,   // [B, G, max_seq, 96]
    float* __restrict__ partials,        // [B, H, K_SPLITS, 98]
    int H, int G, int max_seq,
    float scale,
    const int* __restrict__ seqlens_k,
    int local_window_size,
    int K_SPLITS,
    const __half* __restrict__ key_bias,  // [B, key_bias_stride] or null
    int key_bias_stride) {
  constexpr int D   = 96;
  constexpr int LPK = 16;          // lanes per key
  constexpr int EPL = D / LPK;     // fp16 elements per lane
  constexpr int DW  = EPL / 2;     // dwords per lane per row
  // Flash decode never runs on wave64 (see gqa_flash_decode_kernel), but the
  // device pass still compiles this; the two-halves layout needs wave32.
  if constexpr (WAVE_SIZE != 2 * LPK) __builtin_trap();

  const int batch   = __builtin_amdgcn_readfirstlane(blockIdx.x / G);
  const int head_kv = __builtin_amdgcn_readfirstlane(blockIdx.x % G);
  const int split   = __builtin_amdgcn_readfirstlane(blockIdx.y);
  const int wave_id = threadIdx.x / WAVE_SIZE;
  const int lane    = threadIdx.x % WAVE_SIZE;
  const int half    = lane / LPK;  // which key of the pair this lane scores
  const int hl      = lane % LPK;  // which 6-element slice of the row
  const int head_q  = head_kv * HPG + wave_id;

  // Same length / window / split partition as gqa_flash_decode_kernel.
  const int raw_skv = seqlens_k
      ? __builtin_amdgcn_readfirstlane(seqlens_k[batch] + 1)
      : max_seq;
  const int eff_skv = (raw_skv > 0)
      ? (raw_skv < max_seq ? raw_skv : max_seq) : 0;
  int kv_lo = 0;
  if (local_window_size > 0 && eff_skv > local_window_size)
    kv_lo = eff_skv - local_window_size;
  const int kv_range = eff_skv - kv_lo;
  const int chunk    = (kv_range + K_SPLITS - 1) / K_SPLITS;
  const int kv_start = kv_lo + chunk * split;
  const int kv_end   = min(kv_start + chunk, eff_skv);

  float* pd = partials +
      flash_decode_partial_offset(batch, head_q, split, H, K_SPLITS, D);
  if (kv_start >= kv_end) {
    if (lane == 0) {
      pd[0] = -INFINITY;
      pd[1] = 0.0f;
    }
    for (int c = lane; c < D; c += WAVE_SIZE) pd[2 + c] = 0.0f;
    return;
  }

  float q[EPL];
  {
    const __half2* qp = reinterpret_cast<const __half2*>(
        Q_roped + (size_t)(batch * H + head_q) * D + hl * EPL);
    #pragma unroll
    for (int i = 0; i < DW; ++i) {
      const float2 f = __half22float2(qp[i]);
      q[2 * i]     = f.x;
      q[2 * i + 1] = f.y;
    }
  }

  const size_t kv_base = (size_t)__builtin_amdgcn_readfirstlane(
      (unsigned)((batch * G + head_kv) * max_seq)) * (size_t)D;
  const uint32_t* Kw = reinterpret_cast<const uint32_t*>(Kcache + kv_base) + hl * DW;
  const uint32_t* Vw = reinterpret_cast<const uint32_t*>(Vcache + kv_base) + hl * DW;

  // A half whose key is past kv_end re-reads row kv_start (always valid) and
  // masks its score to -inf, so the loads stay unpredicated.
  auto load_rows = [&](int kv, uint32_t (&k)[DW], uint32_t (&v)[DW]) {
    const size_t off = (size_t)(kv < kv_end ? kv : kv_start) * (D / 2);
    #pragma unroll
    for (int i = 0; i < DW; ++i) {
      k[i] = Kw[off + i];
      v[i] = Vw[off + i];
    }
  };

  const float scale_log2e = scale * LOG2E;
  const __half* kb_row =
      HAS_KB ? key_bias + (size_t)batch * key_bias_stride : nullptr;
  // The bias rides the K/V ring so its load latency is hidden like theirs.
  auto load_kb = [&](int kv) -> float {
    if constexpr (HAS_KB)
      return key_bias_value(__half2float(kb_row[kv < kv_end ? kv : kv_start])) *
             LOG2E;
    else
      return 0.0f;
  };
  float m = -INFINITY;
  float l = 0.0f;
  float o[EPL];
  #pragma unroll
  for (int i = 0; i < EPL; ++i) o[i] = 0.0f;

  // Ring of kRing row-pair buffers. The body is unrolled kRing times so every
  // buffer index is static: a slot is refilled in place right after it is
  // consumed, with no register rotation, and while one pair is reduced the next
  // kRing-1 pairs are in flight. One pair ahead (kRing=2) is fastest only while
  // the KV range sits in the MALL and falls ~5% behind the generic kernel once
  // decode is DRAM-bound; 4 wins at every length measured on gfx1151, and 6 or
  // 8 buy nothing more for the extra registers.
  constexpr int kRing = 4;
  uint32_t kb[kRing][DW], vb[kRing][DW];
  float kbias[kRing];
  #pragma unroll
  for (int r = 0; r < kRing; ++r) {
    load_rows(kv_start + 2 * r + half, kb[r], vb[r]);
    kbias[r] = load_kb(kv_start + 2 * r + half);
  }

  for (int base = kv_start; base < kv_end; base += 2 * kRing) {
    #pragma unroll
    for (int r = 0; r < kRing; ++r) {
      const int kv = base + 2 * r + half;

      float dot = 0.0f;
      #pragma unroll
      for (int i = 0; i < DW; ++i) {
        const float2 kf = __half22float2(__builtin_bit_cast(__half2, kb[r][i]));
        dot += q[2 * i] * kf.x + q[2 * i + 1] * kf.y;
      }
      dot += d96_row_xor<8>(dot);
      dot += d96_row_xor<4>(dot);
      dot += d96_row_xor<2>(dot);
      dot += d96_row_xor<1>(dot);

      // Both halves see the same pair of scores (in swapped order), so m and l
      // come out bit-identical across the wave. A pair wholly past kv_end (the
      // tail of the last ring pass) leaves the state untouched: m is finite by
      // then, since the very first key of the split is always in range.
      float s = -INFINITY;
      if (kv < kv_end) {
        s = dot * scale_log2e;
        if constexpr (HAS_KB) s += kbias[r];
      }
      const float s_o   = d96_swap_halves(s);
      const float m_new = fmaxf(m, fmaxf(s, s_o));
      const float corr  = exp2f(m - m_new);
      const float p     = exp2f(s - m_new);
      const float p_o   = exp2f(s_o - m_new);
      l = corr * l + (p + p_o);
      #pragma unroll
      for (int i = 0; i < DW; ++i) {
        const float2 vf = __half22float2(__builtin_bit_cast(__half2, vb[r][i]));
        o[2 * i]     = corr * o[2 * i]     + p * vf.x;
        o[2 * i + 1] = corr * o[2 * i + 1] + p * vf.y;
      }
      m = m_new;

      load_rows(kv + 2 * kRing, kb[r], vb[r]);
      kbias[r] = load_kb(kv + 2 * kRing);
    }
  }

  // Each half accumulated its own keys against the shared m: add the halves.
  #pragma unroll
  for (int i = 0; i < EPL; ++i) o[i] += d96_swap_halves(o[i]);
  if (half == 0) {
    #pragma unroll
    for (int i = 0; i < EPL; ++i) pd[2 + hl * EPL + i] = o[i];
  }
  if (lane == 0) {
    pd[0] = m;
    pd[1] = l;
  }
}

template <int HPG, bool HAS_KB = false>
__global__ void __launch_bounds__(HPG * WAVE_SIZE)
gqa_flash_decode_d96_kernel(
    const __half* __restrict__ Q_roped,
    const __half* __restrict__ Kcache,
    const __half* __restrict__ Vcache,
    float* __restrict__ partials,
    int H, int G, int max_seq,
    float scale,
    const int* __restrict__ seqlens_k,
    int local_window_size,
    int K_SPLITS,
    const __half* __restrict__ key_bias,
    int key_bias_stride) {
  gqa_flash_decode_d96_device<HPG, HAS_KB>(
      Q_roped, Kcache, Vcache, partials, H, G, max_seq, scale, seqlens_k,
      local_window_size, K_SPLITS, key_bias, key_bias_stride);
}

#if !defined(HIP_EP_DEVICE_ONLY)
//===----------------------------------------------------------------------===//
// WMMA Split-K Decode Kernel (sq == 1) -- optimized TPS path
//===----------------------------------------------------------------------===//
// Drop-in producer of the SAME [B, H, K_SPLITS, D+2] partials as the scalar
// gqa_flash_decode_kernel above, so it shares the identical FA-2 reduce (and
// therefore seqlens_k / sliding-window / head-sink / smooth-softmax handling).
//
// Why WMMA: the scalar kernel's per-key Q.K dot ends in a 5-step __shfl_xor
// cross-lane reduction that is a serialized VALU latency chain (~41% of the
// decode runtime for high-GQA D=64, see OPTIMIZATION.md ch.8). This kernel
// instead packs the HPG query heads of one KV group into the M=16 rows of a
// WMMA 16x16x16 tile and runs the QK / PV GEMMs on the matrix unit, removing
// the reduction entirely. A software pipeline keeps the NEXT KV tile's global
// loads in flight (in registers) across the current tile's GEMMs to hide DRAM
// latency on the single resident wave.
//
// Grid: (G, K_SPLITS, B). Block: 32 (one wave). M=16 rows == HPG query heads
// (rows >= HPG are inert / never written). Split math mirrors the scalar
// kernel exactly (eff_skv, kv_lo, chunk).
//===----------------------------------------------------------------------===//
// FMT==kF16: fp16 K/V cache (k_scale/v_scale ignored, pass nullptr).
// FMT==kI8 : symmetric per-channel INT8 K/V cache -- the int8 tile is loaded
// at 1 byte/elem (HALF the fp16 DRAM traffic) and dequantized to fp16 only on
// the LDS write, so the 16x16x16 WMMA score/value GEMMs stay byte-identical to
// the fp16 path. All divergent code is a compile-time `if constexpr` branch, so
// FMT==kF16 lowers to the same SASS as the original fp16 kernel. Both paths
// emit the SAME [B, H, K_SPLITS, D+2] partials.
// HAS_KB is compile-time because the bias path's registers would otherwise
// cost the no-bias D=64 tiles an occupancy step.
template <int D, int HPG, int BKV, KvDtype FMT = KvDtype::kF16,
          bool HAS_KB = false>
__global__ void __launch_bounds__(32)
gqa_flash_decode_wmma_kernel(
    const __half* __restrict__ Q_in,       // [B, 1, H, D] (sq=1) == [B, H, D]
    const std::conditional_t<FMT == KvDtype::kI8, int8_t, __half>* __restrict__ K_in,  // [B, G, max_seq, D]
    const std::conditional_t<FMT == KvDtype::kI8, int8_t, __half>* __restrict__ V_in,  // [B, G, max_seq, D]
    const float* __restrict__ k_scale,     // [G, D] per-channel; FMT==kI8 only
    const float* __restrict__ v_scale,     // [G, D] per-channel; FMT==kI8 only
    float* __restrict__ partials,          // [B, H, K_SPLITS, D+2]
    int H, int G, int max_seq, float scale,
    const int* __restrict__ seqlens_k,
    int local_window_size,
    int K_SPLITS,  // runtime split-K count (was a template param)
    const __half* __restrict__ key_bias,  // [B, key_bias_stride] or null
    int key_bias_stride) {
  constexpr bool KV_I8 = (FMT == KvDtype::kI8);
  using KVt = std::conditional_t<KV_I8, int8_t, __half>;
  constexpr int DSTR    = D + 2;
  constexpr int S_STR   = BKV + 1;
  constexpr int P_STR   = BKV + 2;
  constexpr int Q_TILES = D / kWmmaTile;
  constexpr int O_TILES = D / kWmmaTile;
  constexpr int N_TILES = BKV / kWmmaTile;

  const _Float16* Q = reinterpret_cast<const _Float16*>(Q_in);
  // fp16: KVt==_Float16 (reinterpret of __half*); int8: KVt==int8_t (identity).
  const KVt* Ksrc = reinterpret_cast<const KVt*>(K_in);
  const KVt* Vsrc = reinterpret_cast<const KVt*>(V_in);

  const int head_kv = __builtin_amdgcn_readfirstlane(blockIdx.x);
  const int split   = __builtin_amdgcn_readfirstlane(blockIdx.y);
  const int batch   = __builtin_amdgcn_readfirstlane(blockIdx.z);

  const int lane      = threadIdx.x;
  const int wmma_lane = lane % kWmmaTile;
  const int pair      = lane / kWmmaTile;

  // total_seq = seqlens_k[batch] + 1, clamped to [0, max_seq] (mirrors scalar).
  const int raw_skv = seqlens_k
      ? __builtin_amdgcn_readfirstlane(seqlens_k[batch] + 1)
      : max_seq;
  const int eff_skv = (raw_skv > 0)
      ? (raw_skv < max_seq ? raw_skv : max_seq) : 0;
  int kv_lo = 0;
  if (local_window_size > 0 && eff_skv > local_window_size) {
    kv_lo = eff_skv - local_window_size;
  }
  const int kv_range = eff_skv - kv_lo;
  const int chunk    = (kv_range + K_SPLITS - 1) / K_SPLITS;
  const int kv_start = kv_lo + chunk * split;
  int kv_end_tmp     = kv_start + chunk;
  if (kv_end_tmp > eff_skv) kv_end_tmp = eff_skv;
  const int kv_end   = kv_end_tmp;

  // Empty slice: emit identity partials so the reduce ignores this split.
  if (kv_start >= kv_end) {
    if (lane < HPG) {
      const int head_q = head_kv * HPG + lane;
      float* pd = partials +
          flash_decode_partial_offset(batch, head_q, split, H, K_SPLITS, D);
      pd[0] = -INFINITY;  // m
      pd[1] = 0.0f;       // l
      #pragma unroll
      for (int c = 0; c < D; ++c) pd[2 + c] = 0.0f;
    }
    return;
  }

  extern __shared__ char smem_dw[];
  float*    S_lds = reinterpret_cast<float*>(smem_dw);
  _Float16* K_lds = reinterpret_cast<_Float16*>(smem_dw + 16 * S_STR * sizeof(float));
  _Float16* V_lds = K_lds + BKV * DSTR;
  _Float16* P_lds = V_lds + BKV * DSTR;
  float*    ml    = reinterpret_cast<float*>(P_lds + 16 * P_STR);  // [16*3]

  const size_t kv_base = (static_cast<size_t>(batch) * G + head_kv)
                         * static_cast<size_t>(max_seq) * D;

  // Q fragments: lane wmma_lane holds row wmma_lane (head_kv*HPG + wmma_lane).
  // For INT8 the per-channel K scale is folded in here, exactly as the scalar
  // kernel does: dot = sum_e (Q[e]*Ksc[e]) * K_i8[e]. Q is 16xD per block and
  // read once, whereas scaling K would cost a multiply per staged element on
  // every tile. Fragment element e is D-index tk*16+e, which is the channel the
  // scale is indexed by.
  half16 Q_reg[Q_TILES];
  {
    const bool valid = wmma_lane < HPG;
    const int head = head_kv * HPG + wmma_lane;
    const size_t q_row = (static_cast<size_t>(batch) * H + head) * D;
    if constexpr (KV_I8) {
      const float* ks = k_scale + (size_t)head_kv * D;
      const int k_off = hipdnn_wmma_k_off(pair);
      #pragma unroll
      for (int tk = 0; tk < Q_TILES; ++tk) {
        half16 q{};
        if (valid) {
          #pragma unroll
          for (int e = 0; e < HIPDNN_WMMA_FRAG_ELEMS; ++e)
            q[e] = (_Float16)((float)Q[q_row + tk * 16 + k_off + e] *
                               ks[tk * 16 + k_off + e]);
        }
        Q_reg[tk] = q;
      }
    } else {
      #pragma unroll
      for (int tk = 0; tk < Q_TILES; ++tk)
        Q_reg[tk] = valid ? HALF16(Q[q_row + tk * 16], pair) : half16{};
    }
  }

  if (lane < 16) {
    ml[lane * 3]     = -INFINITY;
    ml[lane * 3 + 1] = 0.0f;
    ml[lane * 3 + 2] = 1.0f;
  }

  float8 O_frag[O_TILES] = {};

  const float scale_log2e = scale * LOG2E;
  const __half* kb_row =
      HAS_KB ? key_bias + (size_t)batch * key_bias_stride : nullptr;
  const int num_tiles = (kv_end - kv_start + BKV - 1) / BKV;

  // Software pipeline: prefetch the next tile's K/V global loads into registers
  // while the current tile's GEMMs run. For INT8 the prefetch registers stay
  // int8 (KVt) and widen to fp16 only on the LDS write, so the global read
  // stays at 1 byte per element.
  constexpr int kPET = (BKV * D) / 32;          // elements per lane per tile
  // Budget the prefetch by the register footprint it costs, not by element
  // count: K and V together hold 2*kPFBytes per lane, so 128 B caps them at
  // 64 VGPRs. Element count alone would reject D=64/BKV=32, which fits.
  constexpr int kPFBytes = kPET * (int)sizeof(KVt);
  constexpr bool kPrefetch = (kPFBytes <= 128);

  // A KV row is D*sizeof(KVt) bytes; for D=64 fp16 that is exactly one 128 B
  // gfx1151 cache line. Loading one element per lane only reaches 64 B across
  // the wave, so every line is requested in two halves and RGP shows twice the
  // DRAM traffic the kernel actually needs. Loading 16 B per lane makes one
  // instruction cover four whole lines. Safe as long as the cache base is 16 B
  // aligned (hipMalloc guarantees 256 B) since every lane offset here is a
  // multiple of kVecElems.
  constexpr int kVecElems = KV_I8 ? 16 : 8;
  constexpr bool kVecLoad =
      kPrefetch && (D % kVecElems == 0) && (kPET % kVecElems == 0);
  constexpr int kSlotElems = kVecLoad ? kVecElems : 1;
  // Zero when there is no prefetch, so the staging loops below collapse away
  // instead of indexing the placeholder one-element register arrays.
  constexpr int kSlots     = kPrefetch ? (kPET / kSlotElems) : 0;

  KVt k_pf[kPrefetch ? kPET : 1];
  KVt v_pf[kPrefetch ? kPET : 1];

  // First element this lane owns in slot s. kSlotElems divides D, so a slot
  // never straddles two KV rows and the bounds check stays per row.
  auto slot_first = [&](int s) { return (lane + s * 32) * kSlotElems; };

  auto prefetch_tile = [&](int tile_kv0) {
    #pragma unroll
    for (int s = 0; s < kSlots; ++s) {
      const int i = slot_first(s);
      const int row = i / D, col = i % D;
      const int kv_pos = tile_kv0 + row;
      const bool ok = kv_pos < kv_end;
      const size_t off = kv_base + static_cast<size_t>(kv_pos) * D + col;
      if constexpr (kVecLoad) {
        bytes16 kv{}, vv{};
        if (ok) {
          kv = *reinterpret_cast<const bytes16*>(Ksrc + off);
          vv = *reinterpret_cast<const bytes16*>(Vsrc + off);
        }
        __builtin_memcpy(&k_pf[s * kSlotElems], &kv, sizeof(bytes16));
        __builtin_memcpy(&v_pf[s * kSlotElems], &vv, sizeof(bytes16));
      } else {
        k_pf[s] = ok ? Ksrc[off] : (KVt)0;
        v_pf[s] = ok ? Vsrc[off] : (KVt)0;
      }
    }
  };

  if constexpr (kPrefetch) prefetch_tile(kv_start);

  for (int t = 0; t < num_tiles; ++t) {
    const int kv0 = kv_start + t * BKV;

    if constexpr (kPrefetch) {
      // Write the prefetched tile to LDS (int8 widens to fp16 here; its scales
      // are applied outside the KV loop).
      #pragma unroll
      for (int s = 0; s < kSlots; ++s) {
        const int i0 = slot_first(s);
        const int row = i0 / D, col0 = i0 % D;
        #pragma unroll
        for (int e = 0; e < kSlotElems; ++e) {
          const int col = col0 + e;
          const KVt kval = k_pf[s * kSlotElems + e];
          const KVt vval = v_pf[s * kSlotElems + e];
          if constexpr (KV_I8) {
            // Raw int8 magnitudes; both scales are applied outside the KV loop.
            K_lds[row * DSTR + col] = (_Float16)(float)kval;
            V_lds[row * DSTR + col] = (_Float16)(float)vval;
          } else {
            K_lds[row * DSTR + col] = kval;
            V_lds[row * DSTR + col] = vval;
          }
        }
      }
      __syncthreads();
      if (t + 1 < num_tiles) prefetch_tile(kv_start + (t + 1) * BKV);
    } else {
      for (int i = lane; i < BKV * D; i += 32) {
        const int row = i / D, col = i % D;
        const int kv_pos = kv0 + row;
        if (kv_pos < kv_end) {
          const size_t off = kv_base + static_cast<size_t>(kv_pos) * D + col;
          if constexpr (KV_I8) {
            K_lds[row * DSTR + col] = (_Float16)(float)Ksrc[off];
            V_lds[row * DSTR + col] = (_Float16)(float)Vsrc[off];
          } else {
            K_lds[row * DSTR + col] = Ksrc[off];
            V_lds[row * DSTR + col] = Vsrc[off];
          }
        } else {
          K_lds[row * DSTR + col] = (_Float16)0;
          V_lds[row * DSTR + col] = (_Float16)0;
        }
      }
      __syncthreads();
    }

    // scoreGEMM: S[16, BKV] = Q . K^T (scaled, log2 domain) -> S_lds.
    #pragma unroll
    for (int sj = 0; sj < N_TILES; ++sj) {
      float8 s_frag = {};
      #pragma unroll
      for (int tk = 0; tk < Q_TILES; ++tk) {
        half16 kf = HALF16(K_lds[(sj * 16 + wmma_lane) * DSTR + tk * 16], pair);
        s_frag = HIPDNN_WMMA_F32_16X16X16_F16(Q_reg[tk], kf, s_frag);
      }
      // All 8 rows of this lane share key column c, so its bias is one load.
      const int c = sj * 16 + wmma_lane;
      float kb = 0.0f;
      if constexpr (HAS_KB)
        kb = kv0 + c < kv_end
                 ? key_bias_value(__half2float(kb_row[kv0 + c])) * LOG2E
                 : 0.0f;
      #pragma unroll
      for (int ele = 0; ele < 8; ++ele) {
        const int r = hipdnn_wmma_acc_row(pair, ele);
        if constexpr (HAS_KB)
          S_lds[r * S_STR + c] = s_frag[ele] * scale_log2e + kb;
        else
          S_lds[r * S_STR + c] = s_frag[ele] * scale_log2e;
      }
    }
    __syncthreads();

    // Online softmax over the BKV columns (no causal mask at decode).
    {
      const int row  = lane / 2;
      const int half = lane & 1;
      const int col_start = half * (BKV / 2);

      float local_max = -INFINITY;
      #pragma unroll
      for (int c = 0; c < BKV / 2; ++c) {
        const int kv_pos = kv0 + col_start + c;
        float s = -INFINITY;
        if (kv_pos < kv_end) s = S_lds[row * S_STR + col_start + c];
        S_lds[row * S_STR + col_start + c] = s;
        local_max = fmaxf(local_max, s);
      }
      local_max = fmaxf(local_max, __shfl_xor(local_max, 1));

      const float m_old = ml[row * 3];
      const float l_old = ml[row * 3 + 1];
      const float m_new = fmaxf(m_old, local_max);
      const float correction = exp2f(m_old - m_new);

      float local_sum = 0.0f;
      #pragma unroll
      for (int c = 0; c < BKV / 2; ++c) {
        const float p = exp2f(S_lds[row * S_STR + col_start + c] - m_new);
        local_sum += p;
        P_lds[row * P_STR + col_start + c] = static_cast<_Float16>(p);
      }
      local_sum += __shfl_xor(local_sum, 1);

      if (half == 0) {
        ml[row * 3]     = m_new;
        ml[row * 3 + 1] = correction * l_old + local_sum;
        ml[row * 3 + 2] = correction;
      }
    }
    __syncthreads();

    // valueGEMM: rescale running O by correction, then O += P . V.
    #pragma unroll
    for (int tj = 0; tj < O_TILES; ++tj)
      #pragma unroll
      for (int ele = 0; ele < 8; ++ele)
        O_frag[tj][ele] *= ml[hipdnn_wmma_acc_row(pair, ele) * 3 + 2];

    #pragma unroll
    for (int tj = 0; tj < O_TILES; ++tj) {
      #pragma unroll
      for (int tk = 0; tk < N_TILES; ++tk) {
        half16 p = HALF16(P_lds[wmma_lane * P_STR + tk * 16], pair);
        half16 v;
        const int v_k_off = hipdnn_wmma_k_off(pair);
        #pragma unroll
        for (int e = 0; e < HIPDNN_WMMA_FRAG_ELEMS; ++e)
          v[e] = V_lds[(tk * 16 + v_k_off + e) * DSTR + tj * 16 + wmma_lane];
        O_frag[tj] = HIPDNN_WMMA_F32_16X16X16_F16(p, v, O_frag[tj]);
      }
    }
    __syncthreads();
  }

  // Epilogue: write UN-normalized partials (m, l, O) per query head row; the
  // shared reduce kernel performs the /l normalization + sink terms.
  // INT8 applies the deferred per-channel V scale here. O accumulates in fp32
  // over the KV range for a fixed channel, so one multiply at the end is both
  // cheaper and more accurate than scaling every staged V element.
  #pragma unroll
  for (int tj = 0; tj < O_TILES; ++tj)
    #pragma unroll
    for (int ele = 0; ele < 8; ++ele) {
      const int r = hipdnn_wmma_acc_row(pair, ele);
      const int c = tj * 16 + wmma_lane;
      if (r < HPG) {
        const int head_q = head_kv * HPG + r;
        float* pd = partials +
            flash_decode_partial_offset(batch, head_q, split, H, K_SPLITS, D);
        if constexpr (KV_I8) {
          pd[2 + c] = O_frag[tj][ele] * v_scale[(size_t)head_kv * D + c];
        } else {
          pd[2 + c] = O_frag[tj][ele];
        }
      }
    }
  if (lane < HPG) {
    const int head_q = head_kv * HPG + lane;
    float* pd = partials +
        flash_decode_partial_offset(batch, head_q, split, H, K_SPLITS, D);
    pd[0] = ml[lane * 3];
    pd[1] = ml[lane * 3 + 1];
  }
}
#endif // !defined(HIP_EP_DEVICE_ONLY)

// FA-2 Split-K Reduction
//===----------------------------------------------------------------------===//
// Combines K_SPLITS partial (m, l, O) into the final output per (B, head_q).
//
//   global_m = max_k m_k
//   global_l = sum_k (exp2(m_k - global_m) * l_k)
//   global_O = sum_k (exp2(m_k - global_m) * O_k) / global_l
//
// Empty splits write m=-INFINITY, l=0, O=0; exp2(-INF - global_m) = 0 so
// those splits contribute nothing.
//
// Smooth softmax (attention sink): when head_sink is non-null OR
// use_smooth_softmax is set, an extra term is added to the denominator only:
//   global_l += exp(s - global_m_natural)
// where s is in natural (qk*scale) units. The partials are in log2-scaled
// space (m and l use exp2/LOG2E), so the natural identity becomes
//   exp(s - m_nat) = exp2((s - m_nat) * LOG2E) = exp2(s*LOG2E - global_m).
// The sink contributes to L only — there is no V term for it (gpt-oss-20b /
// Mistral-style attention sink).
//
// Grid: (B * H, 1) - one block per query head.
// Block: D threads. Each thread reduces one element of the d-dimension.
//===----------------------------------------------------------------------===//

template <int D, bool PAGED = false>
__device__ __forceinline__ void gqa_flash_decode_reduce_body(
    const float* __restrict__ partials,    // [B, H, K_SPLITS, D+2]
    __half* __restrict__ O,                // [B, 1, H, D] (BSHD with sq=1)
    int H,
    const __half* __restrict__ head_sink,  // [num_heads] or null
    int num_heads,
    int use_smooth_softmax,
    int K_SPLITS, GqaPagedArgs pg = {}) {  // runtime split-K count (was a template param)
  const int linear = __builtin_amdgcn_readfirstlane(blockIdx.x);
  const int batch  = __builtin_amdgcn_readfirstlane(linear / H);
  const int head_q = __builtin_amdgcn_readfirstlane(linear % H);
  const int tid    = threadIdx.x;
  if constexpr (PAGED) { if (!pg.active(batch)) return; }
  // Preserve dense int arithmetic; packed paged output needs wide offsets.
  using OutputIndex = std::conditional_t<PAGED, size_t, int>;
  const OutputIndex output_row = PAGED ? OutputIndex(pg.cum[batch]) : batch;

  const int partial_stride=K_SPLITS;
  if constexpr (PAGED) {
    if(pg.adaptive_decode)K_SPLITS=GqaPagedArgs::effective_splits(__builtin_amdgcn_readfirstlane(pg.post[batch]),pg.decode_window,partial_stride,pg.decode_min_splits);
  }
  // Pass 1: find global_m. K_SPLITS is small (8..64) - serial per thread is fine.
  float global_m = -INFINITY;
  for (int k = 0; k < K_SPLITS; ++k) {
    const float* p = partials +
        flash_decode_partial_offset(batch, head_q, k, H, partial_stride, D);
    const float m_k = p[0];
    global_m = fmaxf(global_m, m_k);
  }

  // When all splits are -INF (eff_skv == 0) but a sink is configured, the
  // sink term still defines a valid (zero) output: softmax over empty +
  // sink ⇒ all weight on the sink, which contributes 0 to V. We therefore
  // write a zero output here either way.
  if (!isfinite(global_m)) {
    O[(output_row * H + head_q) * D + tid] = __float2half(0.0f);
    return;
  }

  // Pass 2: accumulate l and O contributions.
  float l_sum = 0.0f;
  float O_sum = 0.0f;
  for (int k = 0; k < K_SPLITS; ++k) {
    const float* p = partials +
        flash_decode_partial_offset(batch, head_q, k, H, partial_stride, D);
    const float m_k = p[0];
    const float l_k = p[1];
    const float scale_k = exp2f(m_k - global_m);
    l_sum += scale_k * l_k;
    O_sum += scale_k * p[2 + tid];
  }

  // Smooth softmax: add the sink term to the denominator only. global_m is
  // in log2-scaled units (it's the max of dot*scale*LOG2E across splits), so
  // the natural-space exp(s - m_nat) becomes exp2(s*LOG2E - global_m).
  if (head_sink != nullptr) {
    const int actual_head = head_q % num_heads;
    const float s = __half2float(head_sink[actual_head]);
    l_sum += exp2f(s * (float)LOG2E - global_m);
  } else if (use_smooth_softmax) {
    // s = 0 in natural units; exp2(0*LOG2E - global_m) = exp2(-global_m).
    l_sum += exp2f(-global_m);
  }

  const float inv_l = 1.0f / fmaxf(l_sum, 1e-6f);
  O[(output_row * H + head_q) * D + tid] = __float2half(O_sum * inv_l);
}


template <int D>
__global__ void __launch_bounds__(D)
gqa_flash_decode_reduce_kernel(
    const float* __restrict__ partials,    // [B, H, K_SPLITS, D+2]
    __half* __restrict__ O,                // [B, 1, H, D] (BSHD with sq=1)
    int H,
    const __half* __restrict__ head_sink,  // [num_heads] or null
    int num_heads,
    int use_smooth_softmax,
    int K_SPLITS) {
  gqa_flash_decode_reduce_body<D>(partials, O, H, head_sink, num_heads,
                                  use_smooth_softmax, K_SPLITS);
}

#if defined(HIP_EP_DEVICE_ONLY)
// Unified static-LDS KV cache update (`present == past` appends `sq` tokens
// in-place; `present != past` copies `[0, past_len)` + appends `sq` tokens).
extern "C" __global__ __launch_bounds__(256) void hipep_native_kv_update_f16(
    const __half* __restrict__ past, const __half* __restrict__ fresh,
    const int* __restrict__ seqlens_k, __half* __restrict__ present, int sq,
    int G, int d, int past_seq, int present_seq) {
  const int batch_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  const int past_len  = seqlens_k[batch_idx] + 1 - sq;
  if (past_len < 0 || past_len + sq > present_seq)
    return;

  if (present == past && past_seq == present_seq) {
    const int total_new = sq * G * d;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_new;
         idx += gridDim.x * blockDim.x) {
      int di      = idx % d;
      int rem     = idx / d;
      int g       = rem % G;
      int s       = rem / G;
      int src_idx = ((batch_idx * sq + s) * G + g) * d + di;
      int dst_idx =
          ((batch_idx * G + g) * present_seq + (past_len + s)) * d + di;
      present[dst_idx] = fresh[src_idx];
    }
    return;
  }

  const int total_seq   = past_len + sq;
  const int total_elems = total_seq * G * d;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_elems;
       idx += gridDim.x * blockDim.x) {
    int di      = idx % d;
    int rem     = idx / d;
    int g       = rem % G;
    int s       = rem / G;
    int dst_idx = ((batch_idx * G + g) * present_seq + s) * d + di;
    if (s < past_len) {
      int src_idx      = ((batch_idx * G + g) * past_seq + s) * d + di;
      present[dst_idx] = past[src_idx];
    } else {
      int cs           = s - past_len;
      int src_idx      = ((batch_idx * sq + cs) * G + g) * d + di;
      present[dst_idx] = fresh[src_idx];
    }
  }
}

#define HIPEP_NATIVE_GQA_DECODE_ENTRY(D_VAL, HPG_VAL)                          \
  extern "C" __global__ __launch_bounds__((HPG_VAL) * WAVE_SIZE) void          \
      hipep_native_gqa_flash_decode_d##D_VAL##_hpg##HPG_VAL##_f16(             \
          const __half* __restrict__ Q_roped,                                  \
          const __half* __restrict__ Kcache,                                   \
          const __half* __restrict__ Vcache,                                   \
          const int* __restrict__ seqlens_k, float* __restrict__ partials,     \
          int H, int G, int max_seq, float scale, int local_window_size,       \
          int K_SPLITS) {                                                      \
    gqa_flash_decode_device<D_VAL, HPG_VAL, KvDtype::kF16, false, false,       \
                            false>(Q_roped, Kcache, Vcache, nullptr, nullptr,  \
                                   partials, H, G, max_seq, scale, seqlens_k,  \
                                   local_window_size, K_SPLITS, nullptr, 0,    \
                                   FlashDecodeCopyArgs{});                     \
  }

#define HIPEP_NATIVE_GQA_DECODE_D96_ENTRY(HPG_VAL)                             \
  extern "C" __global__ __launch_bounds__((HPG_VAL) * WAVE_SIZE) void          \
      hipep_native_gqa_flash_decode_d96_hpg##HPG_VAL##_f16(                    \
          const __half* __restrict__ Q_roped,                                  \
          const __half* __restrict__ Kcache,                                   \
          const __half* __restrict__ Vcache,                                   \
          const int* __restrict__ seqlens_k, float* __restrict__ partials,     \
          int H, int G, int max_seq, float scale, int local_window_size,       \
          int K_SPLITS) {                                                      \
    gqa_flash_decode_d96_device<HPG_VAL, false>(                               \
        Q_roped, Kcache, Vcache, partials, H, G, max_seq, scale, seqlens_k,    \
        local_window_size, K_SPLITS, nullptr, 0);                              \
  }

#define HIPEP_NATIVE_GQA_ALL_HPG(D_VAL)                                        \
  HIPEP_NATIVE_GQA_DECODE_ENTRY(D_VAL, 1)                                      \
  HIPEP_NATIVE_GQA_DECODE_ENTRY(D_VAL, 2)                                      \
  HIPEP_NATIVE_GQA_DECODE_ENTRY(D_VAL, 3)                                      \
  HIPEP_NATIVE_GQA_DECODE_ENTRY(D_VAL, 4)                                      \
  HIPEP_NATIVE_GQA_DECODE_ENTRY(D_VAL, 5)                                      \
  HIPEP_NATIVE_GQA_DECODE_ENTRY(D_VAL, 6)                                      \
  HIPEP_NATIVE_GQA_DECODE_ENTRY(D_VAL, 7)                                      \
  HIPEP_NATIVE_GQA_DECODE_ENTRY(D_VAL, 8)                                      \
  HIPEP_NATIVE_GQA_DECODE_ENTRY(D_VAL, 16)

HIPEP_NATIVE_GQA_ALL_HPG(64)
HIPEP_NATIVE_GQA_ALL_HPG(128)
HIPEP_NATIVE_GQA_ALL_HPG(256)

HIPEP_NATIVE_GQA_DECODE_D96_ENTRY(1)
HIPEP_NATIVE_GQA_DECODE_D96_ENTRY(2)
HIPEP_NATIVE_GQA_DECODE_D96_ENTRY(3)
HIPEP_NATIVE_GQA_DECODE_D96_ENTRY(4)
HIPEP_NATIVE_GQA_DECODE_D96_ENTRY(5)
HIPEP_NATIVE_GQA_DECODE_D96_ENTRY(6)
HIPEP_NATIVE_GQA_DECODE_D96_ENTRY(7)
HIPEP_NATIVE_GQA_DECODE_D96_ENTRY(8)
HIPEP_NATIVE_GQA_DECODE_D96_ENTRY(16)

#undef HIPEP_NATIVE_GQA_ALL_HPG
#undef HIPEP_NATIVE_GQA_DECODE_D96_ENTRY
#undef HIPEP_NATIVE_GQA_DECODE_ENTRY

#define HIPEP_NATIVE_GQA_REDUCE_ENTRY(D_VAL)                                   \
  extern "C" __global__ __launch_bounds__(D_VAL) void                          \
      hipep_native_gqa_flash_decode_reduce_d##D_VAL##_f16(                     \
          const float* __restrict__ partials, __half* __restrict__ O, int H,   \
          int num_heads, int use_smooth_softmax, int K_SPLITS) {               \
    gqa_flash_decode_reduce_body<D_VAL>(partials, O, H, nullptr, num_heads,    \
                                        use_smooth_softmax, K_SPLITS);         \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(D_VAL) void                          \
      hipep_native_gqa_flash_decode_reduce_sink_d##D_VAL##_f16(                \
          const __half* __restrict__ head_sink,                                \
          const float* __restrict__ partials, __half* __restrict__ O, int H,   \
          int num_heads, int use_smooth_softmax, int K_SPLITS) {               \
    gqa_flash_decode_reduce_body<D_VAL>(partials, O, H, head_sink, num_heads,  \
                                        use_smooth_softmax, K_SPLITS);         \
  }

HIPEP_NATIVE_GQA_REDUCE_ENTRY(64)
HIPEP_NATIVE_GQA_REDUCE_ENTRY(96)
HIPEP_NATIVE_GQA_REDUCE_ENTRY(128)
HIPEP_NATIVE_GQA_REDUCE_ENTRY(256)
#undef HIPEP_NATIVE_GQA_REDUCE_ENTRY
#else // !defined(HIP_EP_DEVICE_ONLY)

//===----------------------------------------------------------------------===//
// Wide-head WMMA split-K decode (multi-query latent attention)
//===----------------------------------------------------------------------===//
// Absorbed MLA (Mistral-Small-4 / DeepSeek-V2 style) is GQA with ONE KV head
// shared by H=32 query heads at d=320: the 256-wide latent plus 64 RoPE dims.
// gqa_flash_decode_wmma_kernel cannot serve it: its single wave keeps Q and O
// for D/16 tiles in registers, 2 * 20 * 8 = 320 VGPRs at d=320. Here Q is
// staged in LDS and all HPG heads of a KV group share one block, so each K/V
// tile is read from DRAM once. Each 16-head tile gets two waves that split D:
// both sum half of the Q.K dot products into LDS, both run the (identical)
// online softmax on the summed scores, and each keeps only its half of O in
// registers. That leaves room to prefetch the next K/V tile into registers
// while the current one is consumed, which is what keeps DRAM busy: a block
// is the only consumer of its tile and there are few blocks per CU.
//
// V_FROM_K skips the V cache and takes V rows from the staged K tile. That is
// only valid when both caches hold the same rows, i.e. the GQA's key and value
// inputs are one tensor and K is not roped; the launcher's caller signals it
// by passing the K cache as Vcache.
//
// HPG need not be a multiple of 16 (GLM-4.7-Flash: 20 heads at d=576, a
// 512-wide latent plus 64 RoPE dims). The last head tile is then partial: its
// spare rows read the last head's Q and are never written out. At d=576 three
// waves split D, so each keeps 12 O tiles in registers instead of 18.
//
// Grid: (G, K_SPLITS, B). Block: ceil(HPG/16) * NWD waves. Emits the shared
// [B, H, K_SPLITS, D+2] partials, combined by gqa_flash_decode_wide_reduce_kernel.
template <int D, int HPG, int BKV>
struct FlashDecodeWideLayout {
  static constexpr int NWH   = (HPG + kWmmaTile - 1) / kWmmaTile;  // head tiles
  static constexpr int NWD   = D > 320 ? 3 : 2;  // waves splitting one tile's D
  static constexpr int NW    = NWH * NWD;
  static constexpr int DSTR  = D + 8;    // halves; keeps rows 16 B aligned
  static constexpr int S_STR = BKV + 4;  // floats
  static constexpr int P_STR = BKV + 8;  // halves
  static constexpr size_t kv_tile_bytes = (size_t)BKV * DSTR * sizeof(_Float16);
  static constexpr size_t q_bytes = (size_t)HPG * DSTR * sizeof(_Float16);
  static constexpr size_t s_bytes = (size_t)NW * 16 * S_STR * sizeof(float);
  static constexpr size_t p_bytes = (size_t)NW * 16 * P_STR * sizeof(_Float16);
  static constexpr size_t ml_bytes = (size_t)NW * 16 * 3 * sizeof(float);
  static constexpr size_t smem(bool v_from_k) {
    return (v_from_k ? 1 : 2) * kv_tile_bytes + q_bytes + s_bytes + p_bytes +
           ml_bytes;
  }
};

template <int D, int HPG, int BKV, bool V_FROM_K>
__global__ void __launch_bounds__((FlashDecodeWideLayout<D, HPG, BKV>::NW * 32))
gqa_flash_decode_wide_kernel(
    const __half* __restrict__ Q_in,   // [B, H, D]
    const __half* __restrict__ K_in,   // [B, G, max_seq, D]
    const __half* __restrict__ V_in,   // [B, G, max_seq, D]; unused if V_FROM_K
    float* __restrict__ partials,      // [B, H, K_SPLITS, D+2]
    int H, int G, int max_seq, float scale,
    const int* __restrict__ seqlens_k,
    int local_window_size,
    int K_SPLITS) {
  using L = FlashDecodeWideLayout<D, HPG, BKV>;
  constexpr int NWD     = L::NWD;
  constexpr int NW      = L::NW;
  constexpr int THREADS = NW * 32;
  constexpr int DSTR    = L::DSTR;
  constexpr int S_STR   = L::S_STR;
  constexpr int P_STR   = L::P_STR;
  constexpr int D_TILES = D / kWmmaTile;
  constexpr int DT_W    = D_TILES / NWD;         // D tiles owned by one wave
  constexpr int N_TILES = BKV / kWmmaTile;
  constexpr int VPR     = D / 8;                 // 16 B vectors per row
  constexpr int KV_VECS = BKV * VPR / THREADS;   // per thread per tile
  constexpr bool FULL_TILES = HPG % kWmmaTile == 0;
  static_assert(D % kWmmaTile == 0 && BKV % kWmmaTile == 0 &&
                D_TILES % NWD == 0, "tile multiples");
  static_assert((BKV * VPR) % THREADS == 0,
                "every thread stages the same number of K/V vectors");

  const int head_kv = __builtin_amdgcn_readfirstlane(blockIdx.x);
  const int split   = __builtin_amdgcn_readfirstlane(blockIdx.y);
  const int batch   = __builtin_amdgcn_readfirstlane(blockIdx.z);
  const int tid       = threadIdx.x;
  const int wave      = __builtin_amdgcn_readfirstlane(tid / 32);
  const int mt        = wave / NWD;  // head tile
  const int dh        = wave % NWD;  // D half
  const int lane      = tid % 32;
  const int wmma_lane = lane % kWmmaTile;
  const int pair      = lane / kWmmaTile;

  const int raw_skv = seqlens_k
      ? __builtin_amdgcn_readfirstlane(seqlens_k[batch] + 1)
      : max_seq;
  const int eff_skv = (raw_skv > 0)
      ? (raw_skv < max_seq ? raw_skv : max_seq) : 0;
  int kv_lo = 0;
  if (local_window_size > 0 && eff_skv > local_window_size)
    kv_lo = eff_skv - local_window_size;
  const int kv_range = eff_skv - kv_lo;
  const int chunk    = (kv_range + K_SPLITS - 1) / K_SPLITS;
  const int kv_start = kv_lo + chunk * split;
  const int kv_end   = min(kv_start + chunk, eff_skv);

  if (kv_start >= kv_end) {
    for (int h = tid; h < HPG; h += THREADS) {
      float* pd = partials + flash_decode_partial_offset(
                                 batch, head_kv * HPG + h, split, H, K_SPLITS, D);
      pd[0] = -INFINITY;
      pd[1] = 0.0f;
      for (int c = 0; c < D; ++c) pd[2 + c] = 0.0f;
    }
    return;
  }

  extern __shared__ __attribute__((aligned(16))) char smem_wide[];
  _Float16* K_lds = reinterpret_cast<_Float16*>(smem_wide);
  _Float16* V_lds = V_FROM_K ? K_lds : K_lds + BKV * DSTR;
  _Float16* Q_lds = K_lds + (V_FROM_K ? 1 : 2) * BKV * DSTR;
  float* S_all = reinterpret_cast<float*>(Q_lds + HPG * DSTR);
  float* S_lds = S_all + wave * 16 * S_STR;
  const float* S_tile = S_all + mt * NWD * 16 * S_STR;  // NWD partial-score slabs
  _Float16* P_all = reinterpret_cast<_Float16*>(S_all + NW * 16 * S_STR);
  _Float16* P_lds = P_all + wave * 16 * P_STR;
  float* ml = reinterpret_cast<float*>(P_all + NW * 16 * P_STR) + wave * 16 * 3;

  {
    const __half* q_src = Q_in + ((size_t)batch * H + (size_t)head_kv * HPG) * D;
    if constexpr ((HPG * VPR) % THREADS == 0) {
      constexpr int Q_VECS = HPG * VPR / THREADS;
      bytes16 qv[Q_VECS];
      #pragma unroll
      for (int s = 0; s < Q_VECS; ++s) {
        const int i = tid + s * THREADS;
        qv[s] = *reinterpret_cast<const bytes16*>(q_src + (size_t)(i / VPR) * D + (i % VPR) * 8);
      }
      #pragma unroll
      for (int s = 0; s < Q_VECS; ++s) {
        const int i = tid + s * THREADS;
        *reinterpret_cast<bytes16*>(&Q_lds[(i / VPR) * DSTR + (i % VPR) * 8]) = qv[s];
      }
    } else {
      for (int i = tid; i < HPG * VPR; i += THREADS)
        *reinterpret_cast<bytes16*>(&Q_lds[(i / VPR) * DSTR + (i % VPR) * 8]) =
            *reinterpret_cast<const bytes16*>(q_src + (size_t)(i / VPR) * D + (i % VPR) * 8);
    }
  }
  if (lane < 16) {
    ml[lane * 3]     = -INFINITY;
    ml[lane * 3 + 1] = 0.0f;
    ml[lane * 3 + 2] = 1.0f;
  }

  const size_t kv_base = (static_cast<size_t>(batch) * G + head_kv) *
                         static_cast<size_t>(max_seq) * D;
  const _Float16* Qw = Q_lds + mt * 16 * DSTR;
  const int q_lane = FULL_TILES ? wmma_lane : min(wmma_lane, HPG - 1 - mt * 16);
  const float scale_log2e = scale * LOG2E;
  const int num_tiles = (kv_end - kv_start + BKV - 1) / BKV;
  float8 O_frag[DT_W] = {};

  bytes16 rk[KV_VECS];
  bytes16 rv[V_FROM_K ? 1 : KV_VECS];
  auto load = [&](const __half* src, bytes16* r, int kv0) {
    #pragma unroll
    for (int s = 0; s < KV_VECS; ++s) {
      const int i = tid + s * THREADS;
      const int pos = kv0 + i / VPR;
      r[s] = pos < kv_end
          ? *reinterpret_cast<const bytes16*>(src + kv_base + (size_t)pos * D + (i % VPR) * 8)
          : bytes16{};
    }
  };
  auto store = [&](const bytes16* r, _Float16* dst) {
    #pragma unroll
    for (int s = 0; s < KV_VECS; ++s) {
      const int i = tid + s * THREADS;
      *reinterpret_cast<bytes16*>(&dst[(i / VPR) * DSTR + (i % VPR) * 8]) = r[s];
    }
  };

  load(K_in, rk, kv_start);
  if constexpr (!V_FROM_K) load(V_in, rv, kv_start);
  for (int t = 0; t < num_tiles; ++t) {
    const int kv0 = kv_start + t * BKV;
    __syncthreads();  // previous tile consumed by every wave
    store(rk, K_lds);
    if constexpr (!V_FROM_K) store(rv, V_lds);
    if (t + 1 < num_tiles) {
      load(K_in, rk, kv0 + BKV);
      if constexpr (!V_FROM_K) load(V_in, rv, kv0 + BKV);
    }
    __syncthreads();

    #pragma unroll
    for (int sj = 0; sj < N_TILES; ++sj) {
      float8 s_frag = {};
      #pragma unroll
      for (int tk = dh * DT_W; tk < (dh + 1) * DT_W; ++tk) {
        half16 qf = HALF16(Qw[q_lane * DSTR + tk * 16], pair);
        half16 kf = HALF16(K_lds[(sj * 16 + wmma_lane) * DSTR + tk * 16], pair);
        s_frag = HIPDNN_WMMA_F32_16X16X16_F16(qf, kf, s_frag);
      }
      #pragma unroll
      for (int ele = 0; ele < 8; ++ele)
        S_lds[hipdnn_wmma_acc_row(pair, ele) * S_STR + sj * 16 + wmma_lane] =
            s_frag[ele] * scale_log2e;
    }
    __syncthreads();

    {
      const int row  = lane / 2;
      const int half = lane & 1;
      const int col_start = half * (BKV / 2);
      float sv[BKV / 2];
      float local_max = -INFINITY;
      #pragma unroll
      for (int c = 0; c < BKV / 2; ++c) {
        const int kv_pos = kv0 + col_start + c;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWD; ++w) s += S_tile[(w * 16 + row) * S_STR + col_start + c];
        sv[c] = (kv_pos < kv_end) ? s : -INFINITY;
        local_max = fmaxf(local_max, sv[c]);
      }
      local_max = fmaxf(local_max, __shfl_xor(local_max, 1));
      const float m_old = ml[row * 3];
      const float m_new = fmaxf(m_old, local_max);
      const float correction = exp2f(m_old - m_new);
      float local_sum = 0.0f;
      #pragma unroll
      for (int c = 0; c < BKV / 2; ++c) {
        const float p = exp2f(sv[c] - m_new);
        local_sum += p;
        P_lds[row * P_STR + col_start + c] = static_cast<_Float16>(p);
      }
      local_sum += __shfl_xor(local_sum, 1);
      if (half == 0) {
        ml[row * 3]     = m_new;
        ml[row * 3 + 1] = correction * ml[row * 3 + 1] + local_sum;
        ml[row * 3 + 2] = correction;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int tj = 0; tj < DT_W; ++tj)
      #pragma unroll
      for (int ele = 0; ele < 8; ++ele)
        O_frag[tj][ele] *= ml[hipdnn_wmma_acc_row(pair, ele) * 3 + 2];

    const int v_k_off = hipdnn_wmma_k_off(pair);
    #pragma unroll
    for (int tk = 0; tk < N_TILES; ++tk) {
      const half16 p = HALF16(P_lds[wmma_lane * P_STR + tk * 16], pair);
      #pragma unroll
      for (int tj = 0; tj < DT_W; ++tj) {
        const int col = (dh * DT_W + tj) * 16 + wmma_lane;
        half16 v;
        #pragma unroll
        for (int e = 0; e < HIPDNN_WMMA_FRAG_ELEMS; ++e)
          v[e] = V_lds[(tk * 16 + v_k_off + e) * DSTR + col];
        O_frag[tj] = HIPDNN_WMMA_F32_16X16X16_F16(p, v, O_frag[tj]);
      }
    }
  }

  #pragma unroll
  for (int tj = 0; tj < DT_W; ++tj)
    #pragma unroll
    for (int ele = 0; ele < 8; ++ele) {
      if (!FULL_TILES && mt * 16 + hipdnn_wmma_acc_row(pair, ele) >= HPG)
        continue;
      const int head_q = head_kv * HPG + mt * 16 + hipdnn_wmma_acc_row(pair, ele);
      partials[flash_decode_partial_offset(batch, head_q, split, H, K_SPLITS, D) +
               2 + (dh * DT_W + tj) * 16 + wmma_lane] = O_frag[tj][ele];
    }
  if (dh == 0 && lane < 16 && (FULL_TILES || mt * 16 + lane < HPG)) {
    float* pd = partials + flash_decode_partial_offset(
                               batch, head_kv * HPG + mt * 16 + lane, split, H,
                               K_SPLITS, D);
    pd[0] = ml[lane * 3];
    pd[1] = ml[lane * 3 + 1];
  }
}

//===----------------------------------------------------------------------===//
// FA-2 split-K decode: runtime split count + (scalar|WMMA) autotune cache
//
// The three decode kernels above take K_SPLITS as a *runtime* argument, so the
// launcher is free to pick any split count up to the workspace capacity the
// caller allocated. Production previously locked K_SPLITS=8 (one template
// instantiation + a fixed B*H*8*(D+2) partials workspace). On the 20-CU gfx1151
// that under-fills the GPU at long context: split-K decode launches only
// B*G*K_SPLITS thread blocks, so with B=1, G=8, K_SPLITS=8 just 64 blocks share
// 20 CUs and the kernel is launch/occupancy-bound, not bandwidth-bound. Raising
// the split count at large skv fills the CUs and is the dominant decode-TPS win.
//
// Following matmul_nbits' GEMV autotuner (matmul_nbits_kernel.hip): the first
// call for each (B,H,G,d, skv-bucket) shape benchmarks a small candidate set of
// (impl, split-count) pairs with hipEvent timing and caches the fastest config
// in a process-wide map; every later call for that shape just looks it up (no
// re-timing). skv is bucketed to the next power of two so the map holds
// O(log max_seq) entries per layer-shape rather than one per decode step (skv
// grows by 1 every token). The map stores exactly the shapes that are fed.
//===----------------------------------------------------------------------===//

// Workspace capacity / autotune ceiling. Splitting decode into >64 chunks on a
// 20-CU part yields diminishing returns and inflates the partials workspace and
// the reduce's per-head serial scan, so cap here.
static constexpr int kFlashDecodeMaxSplits = 64;

// bkv is the WMMA KV tile height and only applies to d==64, where both 16 and
// 32 are instantiated. A taller tile halves the barrier count per KV element
// but wastes more of the last tile and costs more registers, so which one wins
// depends on how many tiles a split actually covers; it is autotuned. d==128
// has only the BKV=32 instantiation and ignores this.
struct FlashDecodeCfg { bool use_wmma; int splits; int bkv = 16; };

// WMMA decode packs the HpG query heads of a KV group into a 16-row tile, so it
// only pays off (and is only instantiated) for these geometries:
//   (HpG==4, d in {64,128})  and  (HpG==8, d==64).
// Every other geometry -- including MHA (HpG==1) and HpG in {2,3,16} -- runs the
// HpG-generic scalar decode kernel.
static inline bool flash_decode_wmma_supported(int d, int hpg) {
  if (hpg == 4) return d == 64 || d == 128;
  if (hpg == 8) return d == 64;
  // NOTE: HpG=5 (Qwen2.5-14B 40:8) deliberately has NO WMMA path. Packing only
  // 5 of the 16 M-tile rows wastes 11 lanes and measured 3-4x SLOWER than the
  // scalar kernel across skv (even losing to the legacy decode at skv=2k), so
  // HpG=5 runs the HpG-generic scalar decode exclusively.
  return false;
}

// Reduce: one block per query head, block dim D. seqlens_k / sliding-window /
// head_sink / smooth_softmax are all folded in here (not the partials).
static inline void launchFlashDecodeReduce(hipStream_t stream, const float* hP,
                                           __half* hO, int B, int H, int d,
                                           const __half* hSink,
                                           int use_smooth_softmax,
                                           int splits) {
  dim3 grid_reduce(B * H);
  if (d == 256)
    gqa_flash_decode_reduce_kernel<256><<<grid_reduce, 256, 0, stream>>>(
        hP, hO, H, hSink, H, use_smooth_softmax, splits);
  else if (d == 128)
    gqa_flash_decode_reduce_kernel<128><<<grid_reduce, 128, 0, stream>>>(
        hP, hO, H, hSink, H, use_smooth_softmax, splits);
  else if (d == 96)
    gqa_flash_decode_reduce_kernel<96><<<grid_reduce, 96, 0, stream>>>(
        hP, hO, H, hSink, H, use_smooth_softmax, splits);
  else
    gqa_flash_decode_reduce_kernel<64><<<grid_reduce, 64, 0, stream>>>(
        hP, hO, H, hSink, H, use_smooth_softmax, splits);
}

// Launch one (impl, splits, bkv) configuration: split-K decode + FA-2 reduce.
// Both impls emit identical [B,H,splits,D+2] partials, so the reduce is shared.
//
// Templated on the KV format because the decode kernels already are, and the
// two formats pick their kernel by the same (d, hpg, bkv) rules. Writing those
// ladders once is what keeps a newly supported geometry from being reachable in
// fp16 but not INT8; they used to be two copies and the INT8 one had already
// drifted. kSc/vSc are ignored when FMT is kF16 -- pass nullptr.
template <KvDtype FMT>
static inline void launchFlashDecodeConfig(
    const FlashDecodeCfg& cfg, hipStream_t stream, const __half* hQ,
    const KvElem<FMT>* hK, const KvElem<FMT>* hV,
    const float* kSc, const float* vSc, __half* hO, float* hP,
    int B, int H, int G, int d, int hpg, int max_seq, float scale,
    const int* iSeq, int local_window_size,
    const __half* hSink, int use_smooth_softmax,
    const __half* kb, int kb_stride) {
  const int splits = cfg.splits;
  const bool use_wmma = cfg.use_wmma && flash_decode_wmma_supported(d, hpg);
  // Diagnostic: print the config actually launched (works in both lookup and
  // online/autotune modes) so a run can be diffed against the other mode.
  static const bool s_log_cfg = gqa_autotune_log_enabled() || custom_kernels_debug_enabled();
  if (s_log_cfg)
    fprintf(stderr,
            "[gqa-cfg] decode B=%d H=%d G=%d d=%d hpg=%d maxseq=%d -> "
            "impl=%s splits=%d bkv=%d\n",
            B, H, G, d, hpg, max_seq, use_wmma ? "wmma" : "scalar", splits,
            cfg.bkv);
  if (use_wmma) {
    // BKV: D=64 has both 16 and 32 instantiated and cfg.bkv picks between them;
    // D=128 has only 32. Grid (G, splits, B), one wave per block.
    auto smem_bytes = [](int D_, int bkv) -> size_t {
      const int DSTR = D_ + 2;
      return (size_t)16 * (bkv + 1) * sizeof(float)
           + (size_t)2 * bkv * DSTR * sizeof(_Float16)
           + (size_t)16 * (bkv + 2) * sizeof(_Float16)
           + (size_t)16 * 3 * sizeof(float);
    };
    dim3 grid_wmma((unsigned)G, (unsigned)splits, (unsigned)B);
    #define LAUNCH_DW_KB(D_, HPG_, BKV_, KB_)                                  \
      gqa_flash_decode_wmma_kernel<D_, HPG_, BKV_, FMT, KB_>                   \
          <<<grid_wmma, 32, smem_bytes(D_, BKV_), stream>>>(                   \
              hQ, hK, hV, kSc, vSc, hP, H, G, max_seq, scale, iSeq,            \
              local_window_size, splits, kb, kb_stride)
    #define LAUNCH_DW(D_, HPG_, BKV_)                                          \
      do {                                                                     \
        if (kb) LAUNCH_DW_KB(D_, HPG_, BKV_, true);                            \
        else LAUNCH_DW_KB(D_, HPG_, BKV_, false);                              \
      } while (0)
    if (hpg == 4) {
      if (d == 128) LAUNCH_DW(128, 4, 32);
      else if (cfg.bkv == 32) LAUNCH_DW(64, 4, 32);
      else LAUNCH_DW(64, 4, 16);
    } else { /* hpg == 8, d == 64 */
      if (cfg.bkv == 32) LAUNCH_DW(64, 8, 32); else LAUNCH_DW(64, 8, 16);
    }
    #undef LAUNCH_DW
    #undef LAUNCH_DW_KB
  } else {
    dim3 grid_main(B * G, splits);
    // Scalar decode: one wave (32 lanes) per query head, HpG waves per block.
    // The kernel body is HpG-generic (each wave owns one query head and reads
    // the KV cache with the max_seq stride), so a single template covers GQA
    // and MHA (HpG==1) alike; we just instantiate every supported HpG.
    #define LAUNCH_SCALAR_D_KB(D_, HPG_, KB_)                                  \
      gqa_flash_decode_kernel<D_, HPG_, FMT, KB_>                              \
          <<<grid_main, (HPG_) * WAVE_SIZE, 0, stream>>>(                      \
              hQ, hK, hV, kSc, vSc, hP, H, G, max_seq, scale, iSeq,            \
              local_window_size, splits, kb, kb_stride, FlashDecodeCopyArgs{})
    #define LAUNCH_SCALAR_D(D_, HPG_)                                          \
      do {                                                                     \
        if (kb) LAUNCH_SCALAR_D_KB(D_, HPG_, true);                            \
        else LAUNCH_SCALAR_D_KB(D_, HPG_, false);                              \
      } while (0)
    // fp16 D=96 has its own split kernel (gqa_flash_decode_d96_kernel); the
    // INT8 cache keeps the generic one.
    #define LAUNCH_D96_KB(HPG_, KB_)                                           \
      gqa_flash_decode_d96_kernel<HPG_, KB_>                                   \
          <<<grid_main, (HPG_) * WAVE_SIZE, 0, stream>>>(                      \
              hQ, hK, hV, hP, H, G, max_seq, scale, iSeq,                      \
              local_window_size, splits, kb, kb_stride)
    #define LAUNCH_SCALAR_D96(HPG_)                                            \
      do {                                                                     \
        if constexpr (FMT == KvDtype::kF16) {                                  \
          if (kb) LAUNCH_D96_KB(HPG_, true);                                   \
          else LAUNCH_D96_KB(HPG_, false);                                     \
        } else                                                                 \
          LAUNCH_SCALAR_D(96, HPG_);                                           \
      } while (0)
    #define LAUNCH_SCALAR(HPG_)                                                \
      do {                                                                     \
        if (d == 256)      LAUNCH_SCALAR_D(256, HPG_);                         \
        else if (d == 128) LAUNCH_SCALAR_D(128, HPG_);                         \
        else if (d == 96)  LAUNCH_SCALAR_D96(HPG_);                            \
        else               LAUNCH_SCALAR_D(64, HPG_);                          \
      } while (0)
    switch (hpg) {
      case 1:  LAUNCH_SCALAR(1);  break;
      case 2:  LAUNCH_SCALAR(2);  break;
      case 3:  LAUNCH_SCALAR(3);  break;
      case 4:  LAUNCH_SCALAR(4);  break;
      case 5:  LAUNCH_SCALAR(5);  break;
      case 6:  LAUNCH_SCALAR(6);  break;
      case 8:  LAUNCH_SCALAR(8);  break;
      // HpG=9 exists only at d=128 (72:8 sliding-window layers); the other
      // widths would add instantiations nothing reaches.
      case 9:  if (d == 128) LAUNCH_SCALAR_D(128, 9); break;
      case 16: LAUNCH_SCALAR(16); break;
      default: break;  // unsupported HpG is rejected in hip_gqa_flash_decode
    }
    #undef LAUNCH_SCALAR
    #undef LAUNCH_SCALAR_D96
    #undef LAUNCH_D96_KB
    #undef LAUNCH_SCALAR_D
    #undef LAUNCH_SCALAR_D_KB
  }

  launchFlashDecodeReduce(stream, hP, hO, B, H, d, hSink, use_smooth_softmax,
                          splits);
}

// Candidate split counts, clamped to [1, cap] and to the useful range for skv
// (no point launching more splits than there are 16-key tiles). Deduplicated.
static void flashDecodeCandidateSplits(int skv, int max_splits,
                                       int (&out)[7], int& n) {
  // Small counts {2,4} let short contexts pick a leaner reduce (fewer partial
  // rows -> smaller reduce launch). But a small split at LARGE skv makes each
  // block serial-scan skv/splits keys, which is a hard cliff (measured at
  // skv=8192: splits=2 -> 1.13ms, splits=4 -> 0.59ms, vs splits>=8 ->
  // <=0.36ms). Guard it structurally: never offer a split whose per-block KV
  // scan exceeds kMaxKeysPerSplit.
  //
  // The bound is 1024, not the 256 it started at: at 256 the floor was
  // min_splits=17 at skv=4096 and 33 at skv=8192, which excluded splits=16
  // outright, and 16 measured at least as fast as every wider split there for
  // both impls (the spread across 16/32/48/64 was single-digit percent, i.e.
  // inside this part's run-to-run drift -- what matters is that 16 was not
  // worse, so there is no reason to forbid it). The tight bound existed because
  // a 10-iteration tune could noisily mis-pick a catastrophic small split;
  // timeDecodeCandidate now budgets by duration and keeps the fastest of
  // several bursts, so the tuner can be trusted with the wider set. 1024 still
  // fences off the cliff (it leaves min_splits=8 at skv=8192, where the worst
  // survivor is ~1.4x off the best rather than 4.5x).
  static const int kBase[7] = {2, 4, 8, 16, 32, 48, 64};
  constexpr int kMaxKeysPerSplit = 1024;
  int cap = max_splits < kFlashDecodeMaxSplits ? max_splits : kFlashDecodeMaxSplits;
  if (cap < 1) cap = 1;
  int eff = skv > 0 ? skv : 1;
  int max_useful = (eff + 15) / 16; if (max_useful < 1) max_useful = 1;
  int min_splits = (eff + kMaxKeysPerSplit - 1) / kMaxKeysPerSplit;
  if (min_splits < 1) min_splits = 1;
  if (min_splits > cap) min_splits = cap;
  n = 0;
  for (int s : kBase) {
    int v = s; if (v > cap) v = cap; if (v > max_useful) v = max_useful;
    if (v < min_splits) continue;  // too few splits for this skv -> skip
    bool dup = false;
    for (int i = 0; i < n; ++i) if (out[i] == v) dup = true;
    if (!dup) out[n++] = v;
  }
  if (n == 0) { out[0] = min_splits; n = 1; }  // safety: always >=1 candidate
}

// Waves the split kernel should aim to launch, derived from the device's actual
// wave-slot capacity rather than an assumed SIMD count -- multiProcessorCount
// reports WGPs on RDNA (a 40-CU 8060S reports 20), so counting SIMDs from it
// would be off by 2x. maxThreadsPerMultiProcessor/WAVE_SIZE is the wave slots
// per unit and needs no such assumption: 2048/32 = 64 slots, i.e. 4 SIMD32 with
// 16 waves each. A quarter of the machine's slots is ~4 waves/SIMD, enough to
// hide DRAM latency without inflating the partials workspace.
static int flashDecodeTargetWaves() {
  static const int target = [] {
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) != hipSuccess ||
        hipGetDeviceProperties(&prop, dev) != hipSuccess ||
        prop.multiProcessorCount <= 0 || prop.maxThreadsPerMultiProcessor <= 0)
      return 128;
    const int slots =
        prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / WAVE_SIZE);
    return slots >= 4 ? slots / 4 : 1;
  }();
  return target;
}

// Fallback split count (used when autotune is disabled or overridden).
// Decode is bandwidth-bound -- d=64 GQA reads 2*G*skv*d*2 bytes to do
// 4*H*skv*d flops, i.e. 8 flop/byte against a machine balance two orders up --
// so splits buy nothing but memory-level parallelism, and every extra split
// adds partials traffic to the reduce. Take the smallest candidate that fills
// the device, or the widest one when the KV range is too short to fill it at
// all (a 128-key sliding window cannot, and should not try).
//
// This has to be impl-aware: the scalar kernel launches HpG waves per block and
// WMMA exactly one, so a fixed count under-fills the WMMA path by HpG-x. The
// old constant 8 is G*8 = 64 waves for gpt-oss-20b, which covers all 32 SIMDs
// of an 8-WGP part twice over but cannot even cover the 80 SIMDs of a 20-WGP
// 8060S once -- a fifth of them would get no work at all.
//
// Candidates come from flashDecodeCandidateSplits so the pick inherits its
// min_splits floor; occupancy alone would happily choose splits=1 for the
// scalar kernel at skv=8192 (already 64 waves), which is the 4.5x serial-scan
// cliff that floor exists to fence off.
static int flashDecodeDefaultSplits(bool use_wmma, int B, int H, int G, int skv,
                                    int cap) {
  int split_set[7];
  int n = 0;
  flashDecodeCandidateSplits(skv, cap, split_set, n);
  const int waves_per_split = use_wmma ? (B * G) : (B * H);
  const int target = flashDecodeTargetWaves();
  for (int i = 0; i < n; ++i)
    if (waves_per_split * split_set[i] >= target) return split_set[i];
  return split_set[n - 1];  // ascending; nothing reaches the target
}

// Split count of the fused-copy decode. That kernel streams past into present
// as it attends, so it is bound by a read plus a write of the cache, and it
// reaches that floor with about 4 blocks (B*G*splits) per reported
// multiprocessor, 80 on a 20-WGP part. Measured on gfx1151 at HpG 4/5/6/8 and
// G 2-32, that count is the best one or within 2% of it from 8K keys up and
// within 5 us below that, while the decode table's counts for the same shapes
// (32 or more at G=8) are 8-14% slower from 2K to 16K keys. Some counts just
// past it are up to a third slower (16 at G=8, 32 at G=4, 8 at G=16), so it
// is not rounded up to a power of two. Like the decode table's clamp, it keeps
// at least 16 keys per split.
static int flashDecodeFusedCopySplits(int B, int G, int kv_len, int cap) {
  static const int target_blocks = [] {
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) != hipSuccess ||
        hipGetDeviceProperties(&prop, dev) != hipSuccess ||
        prop.multiProcessorCount <= 0)
      return 80;
    return 4 * prop.multiProcessorCount;
  }();
  const int per_split = std::max(1, B * G);
  int splits = (target_blocks + per_split / 2) / per_split;
  splits = std::min(splits, (kv_len + 15) / 16);
  return std::max(1, std::min(splits, cap));
}

// A taller WMMA tile pays for itself by halving the barriers per KV element,
// but it only amortises once a split spans many tiles, and it costs registers
// and a longer ragged tail. Measured on gfx1151, BKV=32 wins by 4-6% once a
// split covers a few hundred KV positions and loses by a similar margin below
// that. Keeping the short-range candidate set exactly as it was also stops the
// extra candidates from perturbing tuning decisions where they cannot win.
static inline bool flashDecodeTallTileUseful(int bkv, int kv_range,
                                             int splits) {
  if (bkv <= 16) return true;
  return kv_range / (splits > 0 ? splits : 1) >= 512;
}

static std::unordered_map<uint64_t, FlashDecodeCfg> g_flash_decode_cache;
static std::mutex g_flash_decode_mutex;

// Packed integer key (no heap alloc on the hot path -- the old std::string key
// did 5x to_string + concat + a malloc on EVERY decode token). NOTE: this is
// host-CPU hygiene only -- it does NOT move the dispatch-bench numbers, because
// that bench enqueues thousands of async calls and the host runs far ahead, so
// the per-call CPU cost overlaps GPU execution. It matters in *host-bound* real
// decode (per-token host sync / sampling between steps drains the queue, so the
// CPU cost is on the critical path). skv is bucketed to its next-power-of-two
// exponent. Layout: has_key_bias[52] B[40..51] H[28..39] G[16..27] d[6..15]
// log2bucket[0..5]. d gets a full 10 bits so d=256 (Qwen3 16:4) does not spill
// into G. A key bias selects different kernel instantiations, so a config tuned
// without one does not carry over.
//
// Bucketing skv is what keeps an autotune cache usable in a decode loop at all:
// the KV length grows by one every token, so a key holding the exact length
// misses on every single call and re-tunes forever. The exponent changes only
// when the context doubles, so a whole run costs a handful of tunes.
static inline int skvLog2Bucket(int skv) {
  int blog = 0;
  uint32_t bucket = 1;
  while (bucket < (uint32_t)skv) { bucket <<= 1; ++blog; }
  return blog;
}

static uint64_t flashDecodeKey(int B, int H, int G, int d, int skv,
                               bool has_key_bias) {
  const int blog = skvLog2Bucket(skv);
  return ((uint64_t)has_key_bias << 52) |
         ((uint64_t)(uint32_t)B << 40) | ((uint64_t)(uint32_t)H << 28) |
         ((uint64_t)(uint32_t)G << 16) | ((uint64_t)(uint32_t)d << 6) |
         (uint64_t)(uint32_t)blog;
}

// Time one candidate, shared by the fp16 and INT8 tuners.
//
// A fixed iteration count is wrong at both ends of this kernel's range. Decode
// spans ~3us (a 128-key sliding window) to ~300us (8k context): 10 iterations
// of the 3us case is 30us of GPU work, small enough that launch jitter swamps
// it -- repeated 10-iteration bursts on an IDENTICAL config measured a 1.4-2.3x
// spread, enough for the tuner to hand a 2.4x-slower config to every sliding
// layer for the process lifetime. Meanwhile 10 iterations of the 300us case
// costs 3ms per candidate for statistics it never needed.
//
// So budget by duration and run several bursts. The reduction over bursts was
// originally the MINIMUM (fastest burst == sample least polluted by system
// interference). That is right for SLOW outliers -- contention only ever makes
// a burst slower -- but it is catastrophic for FAST ones: on the 8060S the
// hipEvent timer intermittently reports a sub-physical elapsed time (measured a
// scalar/8 gpt-oss full@512 burst at 0.0006 ms, ~18x faster than the kernel can
// physically run), and `min` latches onto exactly that glitch, caching a config
// that loses to the baseline for the whole process lifetime -- the very failure
// mode the duration budget above was added to prevent. The MEDIAN of the bursts
// rejects an outlier in EITHER direction, so a lone timer glitch (fast) or a
// lone scheduling hiccup (slow) can no longer decide the ranking; a physical
// floor (a real burst cannot beat the warm probe by more than 2x) drops
// glitches before they can even enter the median. kBursts is raised to 5 so the
// median survives up to two bad samples; the ~1ms total-work budget is
// unchanged (it is divided across the bursts).
template <typename LaunchFn>
static float timeDecodeCandidate(hipStream_t stream, LaunchFn&& launch) {
  constexpr float kBudgetMs = 1.0f;  // GPU work per candidate, across bursts
  constexpr int kBursts = 5;
  constexpr int kProbeIters = 3;
  constexpr int kMaxIters = 4096;

  hipEvent_t ev0, ev1;
  (void)hipEventCreate(&ev0);
  (void)hipEventCreate(&ev1);

  // Warm up first: the initial launch of each kernel pays lazy module load.
  launch();
  launch();

  (void)hipEventRecord(ev0, stream);
  for (int i = 0; i < kProbeIters; ++i) launch();
  (void)hipEventRecord(ev1, stream);
  (void)hipEventSynchronize(ev1);
  float probe_ms = 0.0f;
  (void)hipEventElapsedTime(&probe_ms, ev0, ev1);
  const float per_iter = probe_ms / kProbeIters;

  int iters = 1;
  if (per_iter > 0.0f) {
    const float want = kBudgetMs / (kBursts * per_iter);
    iters = want < 1.0f ? 1 : (want > kMaxIters ? kMaxIters : (int)want);
  }

  // A real burst averages many warm launches; it cannot beat the (already warm)
  // probe estimate by more than this factor. Anything faster is a timer glitch.
  const float glitch_floor = (per_iter > 0.0f) ? per_iter * 0.5f : 0.0f;

  float samples[kBursts];
  int n = 0;
  for (int b = 0; b < kBursts; ++b) {
    (void)hipEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) launch();
    (void)hipEventRecord(ev1, stream);
    (void)hipEventSynchronize(ev1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, ev0, ev1);
    ms /= iters;
    if (ms > glitch_floor) samples[n++] = ms;  // drop sub-physical readings
  }

  (void)hipEventDestroy(ev0);
  (void)hipEventDestroy(ev1);

  if (n == 0) return per_iter;  // every burst glitched -> fall back to the probe
  std::sort(samples, samples + n);
  return samples[n / 2];  // median of the surviving bursts
}

// Benchmark every (impl, splits, bkv) candidate on the actual device buffers
// and pick the fastest. Leaves the output buffers holding the *last*
// candidate's result; the caller relaunches the winner afterwards to produce
// the correct output.
//
// fp16 and INT8 share this: the candidate set and the selection rule are the
// same, only the launcher differs, so `launch` is a callable taking the config.
// Keeping one copy is the point. The two used to be separate near-identical
// functions, and a tuning change applied to one but not the other would make
// that format silently pick a worse configuration while every test still
// passed, since the choice affects speed and not results. `launch` is a lambda
// and inlines, so this costs nothing at runtime.
template <typename LaunchFn>
static FlashDecodeCfg tuneFlashDecodeConfig(
    hipStream_t stream, int d, int hpg, int skv, int max_splits,
    const char* tag, LaunchFn&& launch) {
  int split_set[7]; int n_splits = 0;
  flashDecodeCandidateSplits(skv, max_splits, split_set, n_splits);
  const bool impls[2] = {false, true};  // {scalar, WMMA}; geometry is identical

  const bool wmma_ok = flash_decode_wmma_supported(d, hpg);
  FlashDecodeCfg best{wmma_ok && (d == 64), split_set[0]};
  float best_ms = 1e30f;

  // Only d==64 WMMA has a choice of tile height; everything else has one.
  const int bkv_set[2] = {16, 32};
  const int n_bkv = (wmma_ok && d == 64) ? 2 : 1;

  for (int ii = 0; ii < 2; ++ii) {
    if (impls[ii] && !wmma_ok) continue;  // skip WMMA where it isn't templated
    const int bkv_count = impls[ii] ? n_bkv : 1;
    for (int bi = 0; bi < bkv_count; ++bi) {
      for (int si = 0; si < n_splits; ++si) {
        if (!flashDecodeTallTileUseful(bkv_set[bi], skv, split_set[si]))
          continue;
        const FlashDecodeCfg cfg{impls[ii], split_set[si], bkv_set[bi]};
        const float ms = timeDecodeCandidate(stream, [&] { launch(cfg); });
        CUSTOM_KERNELS_DEBUG_LOG(
            "[custom_kernels]   %s cand impl=%-6s splits=%2d bkv=%2d "
            ": %.4f ms%s\n",
            tag, cfg.use_wmma ? "wmma" : "scalar", cfg.splits, cfg.bkv, ms,
            ms < best_ms ? "  <-- best so far" : "");
        if (ms < best_ms) { best_ms = ms; best = cfg; }
      }
    }
  }
  return best;
}

// Split-K reduce for the wide kernel. It runs 32-64 splits where the shared
// reduce's per-thread serial scan of m/l costs more than the decode itself;
// here one wave turns the splits into weights in parallel and every thread
// then sums its channel over independent loads. Same sink / smooth-softmax
// handling as gqa_flash_decode_reduce_kernel.
template <int D>
__global__ void __launch_bounds__(D)
gqa_flash_decode_wide_reduce_kernel(
    const float* __restrict__ partials,    // [B, H, K_SPLITS, D+2]
    __half* __restrict__ O,                // [B, H, D]
    int H,
    const __half* __restrict__ head_sink,
    int num_heads,
    int use_smooth_softmax,
    int K_SPLITS) {
  __shared__ float w[kFlashDecodeMaxSplits];
  __shared__ float s_inv_l;
  const int linear = __builtin_amdgcn_readfirstlane(blockIdx.x);
  const int batch  = __builtin_amdgcn_readfirstlane(linear / H);
  const int head_q = __builtin_amdgcn_readfirstlane(linear % H);
  const int tid    = threadIdx.x;
  const float* base = partials + flash_decode_partial_offset(batch, head_q, 0, H, K_SPLITS, D);

  if (tid < 32) {
    float m = -INFINITY;
    for (int k = tid; k < K_SPLITS; k += 32) m = fmaxf(m, base[(size_t)k * (D + 2)]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off));
    float l = 0.0f;
    for (int k = tid; k < K_SPLITS; k += 32) {
      const float* p = base + (size_t)k * (D + 2);
      const float s = isfinite(m) ? exp2f(p[0] - m) : 0.0f;
      w[k] = s;
      l += s * p[1];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) l += __shfl_xor(l, off);
    if (tid == 0) {
      if (!isfinite(m)) {
        s_inv_l = 0.0f;
      } else {
        if (head_sink != nullptr)
          l += exp2f(__half2float(head_sink[head_q % num_heads]) * (float)LOG2E - m);
        else if (use_smooth_softmax)
          l += exp2f(-m);
        s_inv_l = 1.0f / fmaxf(l, 1e-6f);
      }
    }
  }
  __syncthreads();

  float acc = 0.0f;
  #pragma unroll 8
  for (int k = 0; k < K_SPLITS; ++k) acc += w[k] * base[(size_t)k * (D + 2) + 2 + tid];
  O[(batch * H + head_q) * D + tid] = __float2half(acc * s_inv_l);
}

// Wide-head decode (gqa_flash_decode_wide_kernel): absorbed MLA with one KV
// head, 32:1:320 (Mistral-Small-4) or 20:1:576 (GLM-4.7-Flash). Vcache ==
// Kcache selects the V_FROM_K variant, the only one at d=576.
static inline bool flash_decode_wide_geometry(int d, int hpg) {
  return (d == 320 && hpg == 32) || (d == 576 && hpg == 20);
}

template <int D, int HPG>
static void launchFlashDecodeWideFor(
    int splits, hipStream_t stream, const __half* hQ, const __half* hK,
    const __half* hV, __half* hO, float* hP, int B, int H, int G, int max_seq,
    float scale, const int* iSeq, int local_window_size, const __half* hSink,
    int use_smooth_softmax) {
  // 32-key tiles when only K is staged at d=320; with a separate V, or at
  // d=576, that would pass the 64 KB LDS limit, so those stay at 16.
  constexpr int BKV_K = D == 320 ? 32 : 16, BKV_KV = 16;
  using LK  = FlashDecodeWideLayout<D, HPG, BKV_K>;
  static_assert(LK::smem(true) <= 65536, "LDS");
  const dim3 grid((unsigned)G, (unsigned)splits, (unsigned)B);
  if (hK == hV) {
    gqa_flash_decode_wide_kernel<D, HPG, BKV_K, true>
        <<<grid, LK::NW * 32, LK::smem(true), stream>>>(
            hQ, hK, hV, hP, H, G, max_seq, scale, iSeq, local_window_size,
            splits);
  } else if constexpr (FlashDecodeWideLayout<D, HPG, BKV_KV>::smem(false) <=
                       65536) {
    using LKV = FlashDecodeWideLayout<D, HPG, BKV_KV>;
    gqa_flash_decode_wide_kernel<D, HPG, BKV_KV, false>
        <<<grid, LKV::NW * 32, LKV::smem(false), stream>>>(
            hQ, hK, hV, hP, H, G, max_seq, scale, iSeq, local_window_size,
            splits);
  } else {
    return;  // runGqaFlashDecode rejects this geometry
  }
  gqa_flash_decode_wide_reduce_kernel<D><<<dim3(B * H), D, 0, stream>>>(
      hP, hO, H, hSink, H, use_smooth_softmax, splits);
}

static void launchFlashDecodeWide(
    int d, int splits, hipStream_t stream, const __half* hQ, const __half* hK,
    const __half* hV, __half* hO, float* hP, int B, int H, int G, int max_seq,
    float scale, const int* iSeq, int local_window_size, const __half* hSink,
    int use_smooth_softmax) {
  auto* launch = d == 320 ? launchFlashDecodeWideFor<320, 32>
                          : launchFlashDecodeWideFor<576, 20>;
  launch(splits, stream, hQ, hK, hV, hO, hP, B, H, G, max_seq, scale, iSeq,
         local_window_size, hSink, use_smooth_softmax);
}

static std::unordered_map<uint64_t, int> g_flash_decode_wide_cache;
static std::mutex g_flash_decode_wide_mutex;

static int runGqaFlashDecodeWide(
    hipStream_t stream, const __half* hQ, const __half* hK, const __half* hV,
    __half* hO, float* hP, int B, int H, int G, int d, int skv, int max_seq,
    int cap, float scale, const int* iSeq, int local_window_size, const __half* hSink,
    int use_smooth_softmax, int fixed_splits) {
  const int tune_len = (local_window_size > 0 && skv > local_window_size)
                           ? local_window_size
                           : skv;
  int splits = fixed_splits > 0 ? fixed_splits
                                : hipdnn_ep::gqa_wide_decode_default_splits(
                                      B, G, tune_len, cap);
  bool forced = fixed_splits > 0;
  if (const char* e = getenv("HIPDNN_GQA_DECODE_SPLITS")) {
    const int v = atoi(e);
    if (v >= 1) { splits = v > cap ? cap : v; forced = true; }
  }
  bool no_autotune = false;
  if (const char* e = getenv("HIPDNN_GQA_DECODE_NOAUTOTUNE"))
    no_autotune = no_autotune || atoi(e) != 0;
  auto launch = [&](int s) {
    launchFlashDecodeWide(d, s, stream, hQ, hK, hV, hO, hP, B, H, G, max_seq,
                          scale, iSeq, local_window_size, hSink,
                          use_smooth_softmax);
  };
  if (!forced && !no_autotune) {
    // The V_FROM_K variant reads half the bytes, so it tunes separately.
    const uint64_t key = flashDecodeKey(B, H, G, d, tune_len, false) |
                         (hK == hV ? (1ull << 63) : 0ull);
    std::lock_guard<std::mutex> lock(g_flash_decode_wide_mutex);
    auto it = g_flash_decode_wide_cache.find(key);
    if (it != g_flash_decode_wide_cache.end()) {
      // The key does not include the workspace capacity.
      splits = it->second < cap ? it->second : cap;
    } else {
      int cands[7];
      int n = 0;
      flashDecodeCandidateSplits(tune_len, cap, cands, n);
      float best_ms = 1e30f;
      for (int i = 0; i < n; ++i) {
        const float ms = timeDecodeCandidate(stream, [&] { launch(cands[i]); });
        CUSTOM_KERNELS_DEBUG_LOG(
            "[custom_kernels]   flash_decode_wide cand splits=%2d : %.4f ms\n",
            cands[i], ms);
        if (ms < best_ms) { best_ms = ms; splits = cands[i]; }
      }
      g_flash_decode_wide_cache[key] = splits;
    }
  }
  (void)hipGetLastError();
  launch(splits);
  return hipGetLastError();
}

// INT8 decode autotune state + helpers (defined below). Forward-declared here so
// the unified hip_gqa_flash_decode can dispatch the int8 path when scales are
// supplied. Launching and tuning are both shared with fp16:
// launchFlashDecodeConfig<KvDtype::kI8> and tuneFlashDecodeConfig above. Only
// the config cache is per format, because the two time differently on the same
// geometry.
static std::unordered_map<uint64_t, FlashDecodeCfg> g_flash_decode_i8_cache;
static std::mutex g_flash_decode_i8_mutex;

// Launcher: dispatches FA-2 split-K decode + reduction.
//   partials_workspace: float scratch of size B*H*max_splits*(d+2)*4 bytes.
//   skv:        current total KV length (host-known) used only for autotune
//               keying + candidate clamping; the kernels read seqlens_k for the
//               exact per-batch length at runtime.
//   max_splits: workspace capacity in splits (autotune picks an actual count
//               <= this). Pass <= kFlashDecodeMaxSplits.
// Impl / split selection is autotuned per (B,H,G,d, skv-bucket) and cached.
// Env overrides (skip autotune entirely):
//   HIPDNN_GQA_DECODE_SCALAR=1 / _WMMA=1 -> force impl
//   HIPDNN_GQA_DECODE_SPLITS=N           -> force split count
//   HIPDNN_GQA_DECODE_NOAUTOTUNE=1       -> fixed heuristic (wmma@d64, splits=8)
//
// KV-cache format is chosen by kv_dtype (hip_kv_dtype_t), not a separate entry:
//   HIP_KV_DTYPE_FP16 -> fp16 K/V cache (Kcache/Vcache are __half).
//   HIP_KV_DTYPE_INT8 -> symmetric per-channel INT8 K/V cache
//     (Kcache/Vcache are int8 [B,G,max_seq,d]; k_scale/v_scale fp32 [G,d]).
// The int8 read is 1 byte/elem (half the DRAM traffic on the bandwidth-bound
// decode). Both formats share this autotune/env skeleton and emit identical
// [B,H,splits,d+2] partials, so only the tune/launch tail differs. Adding INT4/
// FP8 = one enumerator (hip_kv_dtype_t) + a kernel specialization + a branch.
static int runGqaFlashDecode(
    void* stream_ptr,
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
    int configured_use_wmma,
    int configured_splits,
    int configured_bkv,
    bool allow_autotune,
    const void* key_bias,
    int key_bias_stride) {
  // HPG = heads-per-group (Q heads sharing one KV head). The kernels are
  // instantiated for HPG=4 (Llama-3.x family at d=64 and d=128), HPG=5
  // (Qwen2.5-14B's 40:8 at d=128), HPG=6 (Qwen3.6/3.8-27B's 24:4 at d=256) and
  // HPG=8 (gpt-oss-20b at d=64). HPG=8 with d=128 is rejected to keep template
  // bloat bounded; no current model needs it.
  if (G <= 0 || H % G != 0) {
    fprintf(stderr, "hip_gqa_flash_decode: H=%d not divisible by G=%d\n", H, G);
    return -1;
  }
  const int hpg = H / G;
  if (flash_decode_wide_geometry(d, hpg)) {
    if (kv_dtype != HIP_KV_DTYPE_FP16) {
      fprintf(stderr, "hip_gqa_flash_decode: d=%d HPG=%d needs an fp16 KV cache\n",
              d, hpg);
      return -1;
    }
    if (key_bias) {
      fprintf(stderr, "hip_gqa_flash_decode: d=%d HPG=%d has no key_bias\n", d,
              hpg);
      return -1;
    }
    if (d == 576 && Kcache != Vcache) {
      fprintf(stderr,
              "hip_gqa_flash_decode: d=576 HPG=%d needs V read from the K cache\n",
              hpg);
      return -1;
    }
    int cap = max_splits < kFlashDecodeMaxSplits ? max_splits : kFlashDecodeMaxSplits;
    if (cap < 1) cap = 1;
    // The wide kernel has no impl or tile-size choice, so only the split
    // count of an explicit config applies.
    if (!allow_autotune && (configured_splits < 1 || configured_splits > cap)) {
      fprintf(stderr,
              "hip_gqa_flash_decode_configured: invalid config (splits=%d "
              "cap=%d H=%d G=%d d=%d)\n",
              configured_splits, cap, H, G, d);
      return -1;
    }
    return runGqaFlashDecodeWide(
        static_cast<hipStream_t>(stream_ptr), static_cast<const __half*>(Q),
        static_cast<const __half*>(Kcache), static_cast<const __half*>(Vcache),
        static_cast<__half*>(O), static_cast<float*>(partials_workspace), B, H,
        G, d, skv > 0 ? skv : max_seq, max_seq, cap, scale,
        static_cast<const int*>(seqlens_k), local_window_size,
        static_cast<const __half*>(head_sink), use_smooth_softmax,
        allow_autotune ? 0 : configured_splits);
  }
  // Scalar decode is templated for these HpG (GQA + MHA); WMMA is layered on
  // top where flash_decode_wmma_supported() says so. Anything else is rejected.
  if ((hpg != 1 && hpg != 2 && hpg != 3 && hpg != 4 && hpg != 5 && hpg != 6 &&
       hpg != 8 && hpg != 9 && hpg != 16) ||
      (hpg == 9 && d != 128)) {
    fprintf(stderr,
            "hip_gqa_flash_decode: unsupported HPG=%d (must be "
            "1/2/3/4/5/6/8/16, or 9 at d=128; H=%d, G=%d, d=%d)\n",
            hpg, H, G, d);
    return -1;
  }
  if (d != 64 && d != 96 && d != 128 && d != 256) {
    fprintf(stderr,
            "hip_gqa_flash_decode: unsupported d=%d (must be 64/96/128/256)\n",
            d);
    return -1;
  }
  // Cache format is chosen by kv_dtype (extensible: add a case for INT4/FP8).
  if (kv_dtype != HIP_KV_DTYPE_FP16 && kv_dtype != HIP_KV_DTYPE_INT8) {
    fprintf(stderr, "hip_gqa_flash_decode: unsupported kv_dtype=%d\n",
            kv_dtype);
    return -1;
  }
  const bool kv_i8 = (kv_dtype == HIP_KV_DTYPE_INT8);
  if (kv_i8 && (k_scale == nullptr || v_scale == nullptr)) {
    fprintf(stderr,
            "hip_gqa_flash_decode: INT8 KV requires k_scale and v_scale\n");
    return -1;
  }

  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  const __half* hQ = static_cast<const __half*>(Q);
  __half* hO = static_cast<__half*>(O);
  float* hP = static_cast<float*>(partials_workspace);
  const int* iSeq = static_cast<const int*>(seqlens_k);
  const __half* hSink = static_cast<const __half*>(head_sink);
  const __half* hKb = static_cast<const __half*>(key_bias);

  int cap = max_splits;
  if (cap < 1) cap = 1;
  if (cap > kFlashDecodeMaxSplits) cap = kFlashDecodeMaxSplits;
  const int eff_skv = skv > 0 ? skv : max_seq;  // host-side length for tuning
  // Effective KV range each query actually scans. Sliding-window layers clamp
  // to `local_window_size`, so their optimal split count is driven by the
  // window (e.g. 128), NOT the full context -- they MUST key/tune separately
  // from full-attention layers of the same (B,H,G,d,skv) or they would reuse a
  // large split count and pay reduce/empty-split overhead over a tiny range.
  const int tune_len = (local_window_size > 0 && eff_skv > local_window_size)
                           ? local_window_size
                           : eff_skv;

  // --- Config selection: explicit LUT config > env override > online tune ---
  // Heuristic default favours WMMA at d==64, but only where it is templated;
  // every other geometry (incl. MHA) starts from the scalar kernel. The split
  // count is sized from the device rather than fixed, and keys off tune_len so
  // sliding-window layers do not over-split their (much shorter) range.
  const bool default_wmma = flash_decode_wmma_supported(d, hpg) && (d == 64);
  FlashDecodeCfg cfg{
      default_wmma,
      flashDecodeDefaultSplits(default_wmma, B, H, G, tune_len, cap)};

  bool forced = !allow_autotune;
  if (!allow_autotune) {
    if (configured_use_wmma < 0 || configured_splits < 1 ||
        configured_bkv < 1) {
      fprintf(stderr,
              "hip_gqa_flash_decode_configured: missing explicit config\n");
      return -1;
    }
    if (configured_splits > cap || (configured_bkv != 16 &&
                                    configured_bkv != 32) ||
        (configured_use_wmma == 0 && configured_bkv != 16) ||
        (configured_use_wmma != 0 &&
         !flash_decode_wmma_supported(d, hpg))) {
      fprintf(stderr,
              "hip_gqa_flash_decode_configured: invalid config "
              "(wmma=%d splits=%d bkv=%d cap=%d H=%d G=%d d=%d)\n",
              configured_use_wmma, configured_splits, configured_bkv, cap, H,
              G, d);
      return -1;
    }
    cfg = FlashDecodeCfg{configured_use_wmma != 0, configured_splits,
                         configured_bkv};
  }
  if (envGqaDecodeScalar()) { cfg.use_wmma = false; forced = true; }
  if (envGqaDecodeWmma())   { cfg.use_wmma = true;  forced = true; }
  if (const int v = envGqaDecodeSplits(); v >= 1) {
    cfg.splits = v > cap ? cap : v; forced = true;
  }
  if (const int v = envGqaDecodeBkv(); v == 16 || v == 32) {
    cfg.bkv = v; forced = true;
  }
  const bool no_autotune = envGqaDecodeNoAutotune();

  // INT8 path: cache is int8, scales are per-channel fp32. Autotune keeps its
  // own cache/mutex (identical geometry, but the int8 kernels time differently).
  if (kv_i8) {
    const int8_t* hK  = static_cast<const int8_t*>(Kcache);
    const int8_t* hV  = static_cast<const int8_t*>(Vcache);
    const float*  kSc = static_cast<const float*>(k_scale);
    const float*  vSc = static_cast<const float*>(v_scale);
    if (!forced && !no_autotune) {
      const uint64_t key = flashDecodeKey(B, H, G, d, tune_len, hKb != nullptr);
      std::lock_guard<std::mutex> lock(g_flash_decode_i8_mutex);
      auto it = g_flash_decode_i8_cache.find(key);
      if (it != g_flash_decode_i8_cache.end()) {
        cfg = it->second;
      } else {
        cfg = tuneFlashDecodeConfig(
            stream, d, hpg, tune_len, cap, "flash_decode_i8",
            [&](const FlashDecodeCfg& c) {
              launchFlashDecodeConfig<KvDtype::kI8>(
                  c, stream, hQ, hK, hV, kSc, vSc, hO, hP, B, H, G, d, hpg,
                  max_seq, scale, iSeq, local_window_size, hSink,
                  use_smooth_softmax, hKb, key_bias_stride);
            });
        g_flash_decode_i8_cache[key] = cfg;
      }
    }
    (void)hipGetLastError();
    launchFlashDecodeConfig<KvDtype::kI8>(
        cfg, stream, hQ, hK, hV, kSc, vSc, hO, hP, B, H, G, d, hpg, max_seq,
        scale, iSeq, local_window_size, hSink, use_smooth_softmax, hKb,
        key_bias_stride);
    return hipGetLastError();
  }

  const __half* hK = static_cast<const __half*>(Kcache);
  const __half* hV = static_cast<const __half*>(Vcache);
  if (!forced && !no_autotune) {
    const uint64_t key = flashDecodeKey(B, H, G, d, tune_len, hKb != nullptr);
    std::lock_guard<std::mutex> lock(g_flash_decode_mutex);
    auto it = g_flash_decode_cache.find(key);
    if (it != g_flash_decode_cache.end()) {
      cfg = it->second;
    } else {
      cfg = tuneFlashDecodeConfig(
          stream, d, hpg, tune_len, cap, "flash_decode",
          [&](const FlashDecodeCfg& c) {
            launchFlashDecodeConfig<KvDtype::kF16>(
                c, stream, hQ, hK, hV, nullptr, nullptr, hO, hP, B, H, G, d,
                hpg, max_seq, scale, iSeq, local_window_size, hSink,
                use_smooth_softmax, hKb, key_bias_stride);
          });
      g_flash_decode_cache[key] = cfg;
      CUSTOM_KERNELS_DEBUG_LOG(
          "[custom_kernels] flash_decode autotune: key=0x%llx -> impl=%s splits=%d "
          "(cache size=%zu)\n",
          (unsigned long long)key, cfg.use_wmma ? "wmma" : "scalar", cfg.splits,
          g_flash_decode_cache.size());
    }
  }

  // Produce the correct output with the selected config (tuning above left the
  // buffers holding the last candidate's result).
  (void)hipGetLastError();
  launchFlashDecodeConfig<KvDtype::kF16>(
      cfg, stream, hQ, hK, hV, nullptr, nullptr, hO, hP, B, H, G, d, hpg,
      max_seq, scale, iSeq, local_window_size, hSink, use_smooth_softmax, hKb,
      key_bias_stride);

  return hipGetLastError();
}

// Keep the established public entry as the online-tuning path. The lookup-only
// sibling below takes an explicit config from gqa_autotune.cpp.
extern "C" int hip_gqa_flash_decode(
    void* stream_ptr,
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
    int key_bias_stride) {
  return runGqaFlashDecode(
      stream_ptr, Q, Kcache, Vcache, O, partials_workspace, B, H, G, d, skv,
      max_seq, max_splits, scale, seqlens_k, local_window_size, head_sink,
      use_smooth_softmax, kv_dtype, k_scale, v_scale,
      /*configured_use_wmma=*/-1, /*configured_splits=*/0,
      /*configured_bkv=*/-1,
      /*allow_autotune=*/true, key_bias, key_bias_stride);
}

extern "C" int hip_gqa_flash_decode_configured(
    void* stream_ptr,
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
    int key_bias_stride) {
  return runGqaFlashDecode(
      stream_ptr, Q, Kcache, Vcache, O, partials_workspace, B, H, G, d, skv,
      max_seq, max_splits, scale, seqlens_k, local_window_size, head_sink,
      use_smooth_softmax, kv_dtype, k_scale, v_scale, use_wmma, splits, bkv,
      /*allow_autotune=*/false, key_bias, key_bias_stride);
}

extern "C" int hip_gqa_flash_decode_fused_copy(
    void* stream_ptr, const void* Q, const void* past_k, const void* past_v,
    const void* new_k, const void* new_v, void* present_k, void* present_v,
    void* O, void* partials_workspace, int B, int H, int G, int d,
    int past_len, int past_seq, int present_seq, int max_splits, int splits,
    float scale, const void* head_sink, int use_smooth_softmax,
    const void* key_bias, int key_bias_stride) {
  const int hpg = (G > 0 && H % G == 0) ? H / G : 0;
  const bool hpg_ok = hpg == 4 || hpg == 5 || hpg == 6 || hpg == 8;
  int cap = max_splits < kFlashDecodeMaxSplits ? max_splits
                                               : kFlashDecodeMaxSplits;
  if (splits <= 0 && cap >= 1)
    splits = flashDecodeFusedCopySplits(B, G, past_len + 1, cap);
  if (const int v = envGqaDecodeSplits(); v >= 1)
    splits = v > cap ? cap : v;
  auto aligned = [](const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
  };
  if (B != 1 || !hpg_ok || d != 128 || past_len < 1 ||
      past_len > past_seq || past_len + 1 > present_seq || splits < 1 ||
      splits > cap || !aligned(past_k) || !aligned(past_v) ||
      !aligned(new_k) || !aligned(new_v) || !aligned(present_k) ||
      !aligned(present_v)) {
    fprintf(stderr,
            "hip_gqa_flash_decode_fused_copy: unsupported B=%d H=%d G=%d d=%d "
            "past_len=%d past_seq=%d present_seq=%d splits=%d\n",
            B, H, G, d, past_len, past_seq, present_seq, splits);
    return -1;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  const __half* hQ = static_cast<const __half*>(Q);
  float* hP = static_cast<float*>(partials_workspace);
  const FlashDecodeCopyArgs cp{
      static_cast<const __half*>(past_k), static_cast<const __half*>(past_v),
      static_cast<const __half*>(new_k),  static_cast<const __half*>(new_v),
      static_cast<__half*>(present_k),    static_cast<__half*>(present_v),
      past_len, past_seq};
  const __half* kb = static_cast<const __half*>(key_bias);
  dim3 grid_main(B * G, splits);
  (void)hipGetLastError();
#define LAUNCH_COPY_KB(HPG_, KB_)                                              \
  gqa_flash_decode_kernel<128, HPG_, KvDtype::kF16, KB_, true>                 \
      <<<grid_main, (HPG_) * WAVE_SIZE, 0, stream>>>(                          \
          hQ, nullptr, nullptr, nullptr, nullptr, hP, H, G, present_seq,       \
          scale, nullptr, 0, splits, kb, key_bias_stride, cp)
#define LAUNCH_COPY(HPG_)                                                      \
  do {                                                                         \
    if (kb) LAUNCH_COPY_KB(HPG_, true);                                        \
    else LAUNCH_COPY_KB(HPG_, false);                                          \
  } while (0)
  switch (hpg) {
    case 4: LAUNCH_COPY(4); break;
    case 5: LAUNCH_COPY(5); break;
    case 6: LAUNCH_COPY(6); break;
    case 8: LAUNCH_COPY(8); break;
    default: break;
  }
#undef LAUNCH_COPY
#undef LAUNCH_COPY_KB
  launchFlashDecodeReduce(stream, hP, static_cast<__half*>(O), B, H, d,
                          static_cast<const __half*>(head_sink),
                          use_smooth_softmax, splits);
  return hipGetLastError();
}

//===----------------------------------------------------------------------===//
// Fused FA-2 WMMA prefill kernels: v6x (d64 / d96 / d128) and v8x (d256)
//
// fp16 in/out, fp32 accumulate, causal, GQA. Q [B,sq,Hq,D]; K/V cache
// [B,G,max_seq,D]. Both kernels compute transposed scores (S^T = K Q^T) and
// stage each K/V tile in LDS once for several query heads of one KV group:
//   v6x: a block is HB heads x QW 16*M_TILES-row Q subtiles (4 or 8 waves)
//   v8x: a block is HB heads x ND waves that split the head dim
// The unified entries tune the block layout per shape on first use, or take it
// from the offline LUT (hip_gqa_flash_prefill_v3_configured).
//===----------------------------------------------------------------------===//

// 1 in a code object whose WMMA fragments are 8 halves (codeObjectHasWmmaFrag8).
__device__ int g_gqa_prefill_wmma_frag8 = HIPDNN_WMMA_FRAG_ELEMS == 8;

namespace {
// half16_t is a WMMA A/B fragment; width matches HIPDNN_WMMA_FRAG_ELEMS (see
// the shared WMMA block above). half8_t is unrelated: a genuinely fixed
// 8-wide fp16 vector used for O storage further below, not a WMMA operand.
typedef _Float16 half16_t __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS)));
typedef _Float16 half8_t __attribute__((ext_vector_type(8)));
typedef float float8_t __attribute__((ext_vector_type(8)));
#ifndef HALF16_LOAD
// Loads one fragment of HIPDNN_WMMA_FRAG_ELEMS contiguous K-major elements
// starting at `ptr`, offset by this lane's pair-half (see HALF16 above).
#define HALF16_LOAD(ptr, pair)                                                 \
  (*reinterpret_cast<const half16_t*>((ptr) + hipdnn_wmma_k_off(pair)))
#endif
// Always-16-wide vector, for coalesced bulk copies of a 16-element D-chunk
// from global into LDS staging (e.g. the V tile below). This is plain memory
// movement, not a WMMA operand, so unlike half16_t its width must NOT track
// HIPDNN_WMMA_FRAG_ELEMS.
typedef _Float16 half16_raw_t __attribute__((ext_vector_type(16)));
#define HALF16_RAW_LOAD(ptr) (*reinterpret_cast<const half16_raw_t*>(ptr))

// ---------------------------------------------------------------------
// Transposed-score core shared by v6x and v8x.
// Computes S^T = K Q^T by swapping the WMMA operands, so in the accumulator
// layout a lane owns one query and holds keys along its registers. The row
// max/sum then reduce in registers plus one cross-half exchange instead of a
// 4-step shuffle per row, the running m/l/corr are one value per lane, and P^T
// becomes the B operand of O^T = V^T P^T directly from registers (gfx11 needs
// a half-wave swap to fill the K range; gfx12's layout already matches), so
// there is no P round-trip through LDS. V is staged transposed so each V^T
// fragment is one contiguous LDS read.
// ---------------------------------------------------------------------

// Exchanges a value with lane ^ 16 on the VALU (__shfl_xor goes through
// ds_bpermute and the LDS queue). Archs without WMMA only need this to
// compile, since the kernel traps there.
__device__ __forceinline__ int v6_swap_halves(int x) {
#if HIPDNN_HAS_WMMA && HIPDNN_WMMA_FRAG_ELEMS != 8
    // The "old" operand is never read (every lane is active), but it is tied
    // to the result, so the compiler copies x into the result register first
    // and the swap then reads that copy. On gfx11 / gfx11.5 the copy can be
    // dual-issued (VOPD) with an unrelated move, and a VOPD pair whose two
    // sources in the same slot are distinct VGPRs of the same parity can lose
    // the interlock on a source written by the instruction before it (LLVM
    // #220348, not fixed in the SDKs we use). The swap then exchanges a stale
    // value: the previous SDK paired `v4 = v3` with `v105 = v101` right after
    // `v3 = v4 + v3` in the v8x d256 ND=4 row-sum swap, and that kernel wrote
    // inf / NaN rows, different ones on every run, at a 4K-query x 64K-key
    // prefill; with the current SDK the d64 block of 8 heads did the same from 128
    // tokens up. An inline-asm copy is never paired and fixes both. (Passing
    // 0 as "old" avoids it too, but the zeros all get hoisted ahead of the
    // swaps.) gfx1170 does not have the hazard.
    int old;
    asm("v_mov_b32 %0, %1" : "=v"(old) : "v"(x));
    return __builtin_amdgcn_permlanex16(old, x, 0x76543210u, 0xfedcba98u, false, false);
#elif HIPDNN_HAS_WMMA
    return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
#else
    return __shfl_xor(x, 16);
#endif
}
__device__ __forceinline__ float v6_swap_halves(float x) {
    return __builtin_bit_cast(float, v6_swap_halves(__builtin_bit_cast(int, x)));
}
__device__ __forceinline__ bool v6_wave_any(bool p) {
#if HIPDNN_HAS_WMMA
    return __builtin_amdgcn_ballot_w32(p) != 0;
#else
    return __any(p);
#endif
}

// ---------------------------------------------------------------------
// K/V tile staging for the blocks of more than one wave.
//
// A tile is BKV * D / 16 16-element chunks of K and as many of V, each set
// spread over the block's NT threads: chunk r of thread tid is element
// i = tid + r * NT. K is row-major in the cache, so K chunk i is simply the
// tile's i-th 32 bytes; it lands in K_lds row i / D_TILES. V chunk j is key
// j % BKV of head-dim chunk j / BKV, so the lanes of a wave stage consecutive
// keys of one V^T row and their scalar LDS writes stay on distinct banks.
//
// Every address is a per-lane base computed once plus a compile-time offset
// per chunk, and whether a thread has chunk r is a compile-time fact (or a
// wave-uniform one when NT does not divide the chunk count, which is a
// multiple of 32). Written per element instead (row = i / D_TILES, a K-or-V
// test on i), the compiler hoisted each chunk's addresses out of the KV loop
// -- up to 16 V^T addresses per chunk, about 50 VGPRs at d128 -- and, not
// bounding tid by the launch bounds, kept a dead K or V path for every chunk.
//
// K and V are loaded and committed separately so that the kernels can keep
// only one of them in flight at a time where the registers require it
// (kGqaSplitKv below).
// ---------------------------------------------------------------------
template <int BKV, int D, int NT, int VT_STR, int K_STR>
struct KvStage {
    static constexpr int D_TILES = D / 16;
    static constexpr int kChunks = BKV * D_TILES;              // per K or V tile
    static constexpr int kPerThr = (kChunks + NT - 1) / NT;    // per thread
    static_assert(kChunks % 32 == 0 && NT % 32 == 0 && NT % BKV == 0,
                  "chunk ownership must be wave-uniform");
    static_assert(K_STR == D + 8, "K_lds rows are the head dim plus 8 halves");
    // A block with at least twice as many threads as chunks per tile (8 waves
    // at d64 / BKV=32) hands the K chunks to its first waves and the V chunks
    // to the next ones, so no wave stages both while others stage nothing.
    static constexpr int kVThread0 = NT >= 2 * kChunks ? kChunks : 0;

    int tid;
    int vtid;            // tid - kVThread0: this thread's position among the V stagers
    int wave_lo;         // 32 * wave id (uniform)
    unsigned v_off;      // this lane's element offset in a V tile (chunk 0)
    int vt0, vt1;        // V_lds offsets of its even / odd head-dim rows

    __device__ KvStage(int tid_, int wave_id) : tid(tid_), wave_lo(32 * wave_id) {
        vtid = tid >= kVThread0 ? tid - kVThread0 : tid;
        const int key = vtid % BKV;
        v_off = static_cast<unsigned>(key * D + (vtid / BKV) * 16);
        const int row0 = (vtid / BKV) * 16 * VT_STR;
#if HIPDNN_WMMA_FRAG_ELEMS != 8
        // V_lds is V^T, head-dim row dd at dd * VT_STR. On gfx11 each 16-key
        // block of a row holds the 8 keys of parity dd & 1 first, then the
        // other 8, which is the K order the P^T operand uses for that row; dd
        // and the element index c have the same parity, so a lane has one
        // offset per parity.
        const int kb = (key & ~15) | ((key & 15) >> 1);
        vt0 = row0 + kb + ((key & 1) << 3);
        vt1 = row0 + kb + (((key & 1) ^ 1) << 3);
#else
        vt0 = vt1 = row0 + key;
#endif
    }

    // Whether this thread owns K chunk r / V chunk r (wave-uniform).
    __device__ bool has(int r) const {
        if ((r + 1) * NT <= kChunks) return true;
        return r * NT + wave_lo < kChunks;
    }
    __device__ bool hasV(int r) const {
        if constexpr (kVThread0 > 0) return r == 0 && wave_lo >= kVThread0;
        else return has(r);
    }

    // Chunk r of the tiles whose rows start at Kt / Vt. A tail tile (one
    // reaching past skv) reads its rows past the end from the last valid key,
    // so no lane needs a predicated load. K needs nothing more (those keys are
    // masked to -inf); V is zeroed there as before: a finite V times the exact
    // zero probability still moved the WMMA result by an ulp now and then.
    template <bool TAIL>
    __device__ half16_raw_t loadK(const _Float16* Kt, int r, int k_last) const {
        if (!has(r)) return half16_raw_t{};
        // min(tid + r * NT, k_last), written so that only tid is per lane.
        if constexpr (TAIL)
            return HALF16_RAW_LOAD(Kt + static_cast<unsigned>(min(tid, k_last - r * NT) + r * NT) * 16u);
        return HALF16_RAW_LOAD(Kt + r * NT * 16 + static_cast<unsigned>(tid) * 16u);
    }
    template <bool TAIL>
    __device__ half16_raw_t loadV(const _Float16* Vt, int r, int v_last) const {
        if (!hasV(r)) return half16_raw_t{};
        if constexpr (TAIL) {
            const int key = vtid % BKV;
            const half16_raw_t v = HALF16_RAW_LOAD(
                Vt + r * (NT / BKV) * 16 +
                static_cast<unsigned>(min(key, v_last) * D + (vtid / BKV) * 16));
            return key <= v_last ? v : half16_raw_t{};
        }
        return HALF16_RAW_LOAD(Vt + r * (NT / BKV) * 16 + v_off);
    }

    __device__ half16_raw_t loadPagedK(const _Float16* pool, GqaPagedArgs pg,
        int b, int h, int kv0, int len, int r, GqaPagedTile tile = {}) const {
        if (!has(r)) return half16_raw_t{};
        const int i = tid + r * NT;
        if(tile.continuous) return HALF16_RAW_LOAD(pool+tile.base+size_t(i/D_TILES)*pg.kv_heads*D+(i%D_TILES)*16);
        const int64_t pos = int64_t(kv0) + i / D_TILES;
        return pos < len ? HALF16_RAW_LOAD(pool + pg.offset(b,pos,h,D) + (i % D_TILES)*16)
                         : half16_raw_t{};
    }
    __device__ half16_raw_t loadPagedV(const _Float16* pool, GqaPagedArgs pg,
        int b, int h, int kv0, int len, int r, GqaPagedTile tile = {}) const {
        if (!hasV(r)) return half16_raw_t{};
        if(tile.continuous) return HALF16_RAW_LOAD(pool+tile.base+size_t(vtid%BKV)*pg.kv_heads*D+(vtid/BKV+r*(NT/BKV))*16);
        const int64_t pos = int64_t(kv0) + vtid % BKV;
        return pos < len ? HALF16_RAW_LOAD(pool + pg.offset(b,pos,h,D) +
                              (vtid / BKV + r * (NT/BKV))*16)
                         : half16_raw_t{};
    }

    __device__ void storeK(_Float16* K_lds, int r, const half16_raw_t& v) const {
        if (!has(r)) return;
        int off;
        if constexpr (NT % D_TILES == 0) {
            off = tid * 16 + (tid / D_TILES) * 8 + r * NT * 16 + r * (NT / D_TILES) * 8;
        } else {
            const int i = tid + r * NT;
            off = i * 16 + (i / D_TILES) * 8;
        }
        *reinterpret_cast<half16_raw_t*>(&K_lds[off]) = v;
    }
    __device__ void storeV(_Float16* V_lds, int r, const half16_raw_t& v) const {
        if (!hasV(r)) return;
        const int o = r * (NT / BKV) * 16 * VT_STR;
        #pragma unroll
        for (int c = 0; c < 16; ++c)
            V_lds[((c & 1) ? vt1 : vt0) + o + c * VT_STR] = v[c];
    }
};

// Feeds NF WMMA operand fragments to use(f, frag) in order, with at most RING
// reads issued ahead of the WMMA consuming them. Left to itself the scheduler
// issues every LDS read of a GEMM step up front -- up to 16 fragments, 128
// VGPRs -- and fills whatever register budget the kernel has; the
// sched_barrier after each step keeps the next reads from moving above it.
// RING = 0 leaves the order to the compiler.
// The ring holds the fragments as dwords (see the P^T operand in v6x below:
// a half vector carried across a join makes the current compiler rebuild every odd
// element with a no-op v_lshrrev_b32 / v_mov_b16 pair).
template <int NF, typename Frag, int RING, typename Load, typename Use>
__device__ __forceinline__ void v6_frag_stream(Load&& load, Use&& use) {
    if constexpr (RING == 0) {
        #pragma unroll
        for (int f = 0; f < NF; ++f) use(f, load(f));
    } else {
        constexpr int R = RING < NF ? RING : NF;
        typedef int dw_t __attribute__((ext_vector_type(sizeof(Frag) / 4)));
        dw_t ring[R];
        #pragma unroll
        for (int f = 0; f < R; ++f) ring[f] = __builtin_bit_cast(dw_t, load(f));
        #pragma unroll
        for (int f = 0; f < NF; ++f) {
            dw_t x = ring[f % R];
            if (f + R < NF) ring[f % R] = __builtin_bit_cast(dw_t, load(f + R));
            asm("" : "+v"(x));
            use(f, __builtin_bit_cast(Frag, x));
#if HIPDNN_HAS_WMMA
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    }
}

// How the v6x and v8x prefill blocks of more than one wave stage K/V and
// stream their LDS fragments: one rule per WMMA encoding, the same for every
// tile (the tiles sit close to the 256-VGPR limit of a wave: GQA asks for at
// most 2 waves per SIMD, so the register file size does not help).
// - gfx11 encoding (gfx11-generic, gfx1150 / 1151 / 1152): a fragment is 16
//   halves, twice the gfx1170 one. The tiles fit without scratch only
//   when the next tile's K and V are prefetched one after the other, not both
//   across the whole tile (both in flight, 3 to 14 of them spill with the
//   current SDK), with at most 2 fragment reads ahead of the WMMA using them.
// - gfx1170 encoding (8-half fragments): the registers are there,
//   so the next K and V are both in flight across the tile (staging them one
//   at a time only gives up prefetch: 7-10% slower on gfx1170), with 3
//   fragment reads ahead.
#if HIPDNN_WMMA_FRAG_ELEMS == 8
constexpr bool kGqaSplitKv  = false;
constexpr int  kGqaFragRing = 3;
#else
constexpr bool kGqaSplitKv  = true;
constexpr int  kGqaFragRing = 2;
#endif

// ---------------------------------------------------------------------
// v6x, d <= 128. A block is HB query heads of one KV group x QW consecutive
// 16*M_TILES-row Q subtiles, one wave each; all HB*QW waves share every staged
// K/V tile, so a group of 1 or 2 heads (MHA, Gemma-3) still fills a 4-wave
// block. A wave skips the compute of tiles past its own causal range (or below
// its window) but keeps staging them for the rest of the block. With QW == 1
// every wave covers the block's rows and that per-wave test compiles out. A
// single-wave block (HB == QW == 1) has nothing to share: it reads K straight
// from global and stages only V.
// ---------------------------------------------------------------------
template <int M_TILES, int BKV, int D, bool HAS_WINDOW, int HB, int QW, bool HAS_KB, bool PAGED = false>
__device__ __forceinline__ void gqa_flash_prefill_v6x_body(
    const _Float16* __restrict__ Q,       // [B, sq, Hq, D]
    const _Float16* __restrict__ Kcache,  // [B, G, max_seq, D]
    const _Float16* __restrict__ Vcache,  // [B, G, max_seq, D]
    _Float16* __restrict__ O,             // [B, sq, Hq, D]
    int B_count, int Hq, int G, int sq, int skv, int max_seq, int past_len,
    float scale,
    const _Float16* __restrict__ head_sink,  // [num_heads] or null
    int num_heads, int smooth_softmax,
    int local_window_size,                   // <= 0 for full attention
    const _Float16* __restrict__ key_bias,   // [B, key_bias_stride] or null
    int key_bias_stride, GqaPagedArgs pg = {})
{
    static_assert(D <= 128, "v6x keeps Q in registers; d256 runs v8x");
    constexpr int NW        = HB * QW;
    constexpr int kWmmaTile = 16;
    constexpr int ROWS      = M_TILES * kWmmaTile;   // rows per wave
    constexpr int BROWS     = QW * ROWS;             // rows per block
    constexpr int S_TILES_J = BKV / kWmmaTile;
    constexpr int D_TILES   = D / kWmmaTile;
    constexpr int VT_STR    = BKV + 8;           // keeps 16-byte row alignment
    constexpr int K_STR     = D + 8;
    constexpr int kAcc      = 8;                 // accumulator floats per lane
    constexpr float kLog2e  = 1.4426950408889634f;

    // Dispatch order. The query heads of one KV group are always adjacent, so
    // they stream the same K/V through L2 together; a Q-tile-major order
    // re-fetches it per head long after eviction. With a window every block
    // touches only a few KV tiles, so all heads of a Q tile go together. Full
    // attention walks the whole prefix per block, so it runs one KV group at a
    // time over all Q tiles instead, which bounds the live K/V working set
    // (all heads together measured 9% slower at 16k). Q tiles run last-first:
    // under the causal mask they walk the most keys and should not form the
    // tail.
    using Position = std::conditional_t<PAGED, int64_t, int>;
    const int num_q_tiles = int((Position(sq) + BROWS - 1) / BROWS);
    const int nqb = PAGED ? num_q_tiles + B_count - 1 : num_q_tiles * B_count;
    const int hpg = Hq / G;
    const int cpg = hpg / HB;                    // head chunks per KV group
    const int bid = static_cast<int>(blockIdx.x);
    int qb, chunk;
    if constexpr (HAS_WINDOW) {
        qb = bid / (G * cpg);
        chunk = bid % (G * cpg);
    } else {
        qb = (bid / cpg) % nqb;
        chunk = (bid / (cpg * nqb)) * cpg + bid % cpg;
    }
    const int wave_id     = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
    // With QW == 1, wave_id < HB; spelled out because the compiler cannot
    // see that bound and would keep the split.
    const int hb          = QW == 1 ? wave_id : wave_id % HB;
    const int qw          = QW == 1 ? 0 : wave_id / HB;
    int q_tile_idx  = __builtin_amdgcn_readfirstlane(
        num_q_tiles - 1 - qb % num_q_tiles);
    int batch       = __builtin_amdgcn_readfirstlane(qb / num_q_tiles);
    if constexpr (PAGED) {
        if (*pg.status || !pg.phase_active()) return;
        int slot=qb;batch=-1;
        // Sum ceil(q_len/rows) <= ceil(T/rows)+B-1. The host launches
        // that bound; only its few unused tail slots return without work.
        for(int request=0;request<B_count;++request) {
            const int length=pg.cum[request+1]-pg.cum[request];
            const int count=int((int64_t(length)+BROWS-1)/BROWS);
            if(slot<count){batch=request;q_tile_idx=count-1-slot;break;}
            slot-=count;
        }
        if(batch<0)return;
        batch=__builtin_amdgcn_readfirstlane(batch);
        q_tile_idx=__builtin_amdgcn_readfirstlane(q_tile_idx);
        sq = __builtin_amdgcn_readfirstlane(pg.cum[batch+1] - pg.cum[batch]);
        skv = __builtin_amdgcn_readfirstlane(pg.post[batch]);
        past_len = __builtin_amdgcn_readfirstlane(pg.past[batch]);
        if (q_tile_idx * BROWS >= sq) return;
    }
    const int head_q      = __builtin_amdgcn_readfirstlane(chunk * HB + hb);
    const int head_kv     = __builtin_amdgcn_readfirstlane(chunk / cpg);
    const int blk_q_start = q_tile_idx * BROWS;
    const int q_start     = blk_q_start + qw * ROWS;

    const int tid       = threadIdx.x;
    const int lane_id   = tid % 32;
    const int wmma_lane = lane_id % kWmmaTile;
    const int pair      = lane_id / kWmmaTile;

    extern __shared__ char smem_v6x[];
    _Float16* V_lds = reinterpret_cast<_Float16*>(smem_v6x);
    _Float16* K_lds = V_lds + D * VT_STR;        // used only when NW > 1
    // BKV key-bias floats, NW > 1 with HAS_KB only (see kb_slot below).
    float* KB_lds = reinterpret_cast<float*>(K_lds + BKV * K_STR);

    const size_t kv_base =
        PAGED ? 0 : (static_cast<size_t>(batch) * G + head_kv) * max_seq * D;
    const _Float16* kb_row =
        HAS_KB ? key_bias + static_cast<size_t>(batch) * key_bias_stride : nullptr;
    const float inv_scale = 1.0f / scale;

    half16_t Q_reg[M_TILES][D_TILES];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int q_pos = q_start + mi * 16 + wmma_lane;
        const bool valid = q_pos < sq;
        const size_t q_row_base =
            ((PAGED ? size_t(pg.cum[batch]) + (valid ? q_pos : 0) : static_cast<size_t>(batch * sq + (valid ? q_pos : 0))) * Hq + head_q) * D;
        #pragma unroll
        for (int tk = 0; tk < D_TILES; ++tk)
            Q_reg[mi][tk] = valid ? HALF16_LOAD(&Q[q_row_base + tk * 16], pair) : half16_t{};
    }

    // O^T accumulators: lane's column is query mi*16+wmma_lane, element e is
    // head-dim row tj*16 + acc_row(pair, e).
    float8_t O_frag[M_TILES][D_TILES] = {};
    float m_reg[M_TILES], l_reg[M_TILES];
    Position abs_q[M_TILES];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        m_reg[mi] = -INFINITY;
        l_reg[mi] = 0.0f;
        abs_q[mi] = Position(past_len) + q_start + mi * 16 + wmma_lane;
    }

    // The block walks every tile any of its waves needs; each wave computes
    // only the tiles inside its own range.
    const Position kv_max    = (skv - 1 < Position(past_len) + blk_q_start + BROWS - 1)
                              ? (skv - 1) : (Position(past_len) + blk_q_start + BROWS - 1);
    const int num_tiles = kv_max / BKV + 1;
    const Position wave_kv_max = (skv - 1 < Position(past_len) + q_start + ROWS - 1)
                                ? (skv - 1) : (Position(past_len) + q_start + ROWS - 1);
    const bool wave_rows  = q_start < sq;
    int t_start = 0;
    int wave_kv_lo = 0;
    if constexpr (HAS_WINDOW) {
        const Position kv_lo_tile = Position(past_len) + blk_q_start - local_window_size + 1;
        t_start = (kv_lo_tile > 0) ? (kv_lo_tile / BKV) : 0;
        wave_kv_lo = Position(past_len) + q_start - local_window_size + 1;
    }

    // Group staging (KvStage): the K and V tiles are copied in 16-element
    // chunks spread over the block and prefetched into registers. With
    // kGqaSplitKv one of them is in flight at a time: the next tile's K while
    // this tile's scores are computed, into K_lds once every wave is past
    // them; its V then through the softmax and the value GEMM, into V_lds
    // after the closing barrier (holding both costs 16 * kPerThr VGPRs, 32 at
    // d128 with four waves). Otherwise both are in flight across the tile and
    // go in after the closing barrier. A single-wave block does not stage (the
    // NT it is instantiated with there is a placeholder).
    using Stage = KvStage<BKV, D, (NW > 1 ? 32 * NW : 64), VT_STR, K_STR>;
    constexpr int kPerThr = Stage::kPerThr;
    const Stage st(tid, wave_id);
    typedef half16_raw_t Chunks[kPerThr];
    auto load_k = [&](Chunks& dst, int kv0) {
        const _Float16* Kt = Kcache + kv_base + static_cast<size_t>(kv0) * D;
        if constexpr (PAGED) {
            const auto tile=pg.tile(batch,head_kv,kv0,BKV,D,skv);
            #pragma unroll
            for (int r=0;r<kPerThr;++r) dst[r]=st.loadPagedK(Kcache,pg,batch,head_kv,kv0,skv,r,tile);
        } else if (kv0 + BKV <= skv) {
            #pragma unroll
            for (int r = 0; r < kPerThr; ++r) dst[r] = st.template loadK<false>(Kt, r, 0);
        } else {
            const int k_last = (skv - kv0) * D_TILES - 1;
            #pragma unroll
            for (int r = 0; r < kPerThr; ++r) dst[r] = st.template loadK<true>(Kt, r, k_last);
        }
    };
    auto load_v = [&](Chunks& dst, int kv0) {
        const _Float16* Vt = Vcache + kv_base + static_cast<size_t>(kv0) * D;
        if constexpr (PAGED) {
            const auto tile=pg.tile(batch,head_kv,kv0,BKV,D,skv);
            #pragma unroll
            for (int r=0;r<kPerThr;++r) dst[r]=st.loadPagedV(Vcache,pg,batch,head_kv,kv0,skv,r,tile);
        } else if (kv0 + BKV <= skv) {
            #pragma unroll
            for (int r = 0; r < kPerThr; ++r) dst[r] = st.template loadV<false>(Vt, r, 0);
        } else {
            #pragma unroll
            for (int r = 0; r < kPerThr; ++r)
                dst[r] = st.template loadV<true>(Vt, r, skv - kv0 - 1);
        }
    };
    auto commit_k = [&](const Chunks& src) {
        #pragma unroll
        for (int r = 0; r < kPerThr; ++r) st.storeK(K_lds, r, src[r]);
    };
    auto commit_v = [&](const Chunks& src) {
        #pragma unroll
        for (int r = 0; r < kPerThr; ++r) st.storeV(V_lds, r, src[r]);
    };
    // The key bias of a tile is the same for every wave, so a staged block
    // reads it once: thread k < BKV fetches key kv0 + k with the K prefetch
    // and commits it, pre-scaled, with the K tile. kb_slot stores it in the
    // lane's accumulator order (8 contiguous floats per 16-key block and lane
    // half), which every wave reads back as vectors before its score GEMM.
    // Each commit follows a barrier that the previous tile's reads precede
    // and precedes one that the next tile's reads follow, so one buffer
    // suffices.
    auto kb_load = [&](int kv0) -> float {
        const int kv = kv0 + tid;
        return (tid < BKV && kv < skv)
            ? key_bias_value(static_cast<float>(kb_row[kv])) * inv_scale : 0.0f;
    };
    auto kb_commit = [&](float v) {
        if (tid >= BKV) return;
        const int r = tid % 16;
#if HIPDNN_WMMA_GFX12
        const int kb_slot = (tid & ~15) + r;                         // pair * 8 + e
#else
        const int kb_slot = (tid & ~15) + (r & 1) * 8 + (r >> 1);    // e * 2 + pair
#endif
        KB_lds[kb_slot] = v;
    };
    constexpr bool kSplitKv = kGqaSplitKv;
    Chunks pf, pv;
    float kb_pf = 0.0f;
    if constexpr (NW > 1) {
        load_k(pf, t_start * BKV);
        load_v(pv, t_start * BKV);
        if constexpr (HAS_KB) kb_pf = kb_load(t_start * BKV);
        commit_k(pf);
        commit_v(pv);
        if constexpr (HAS_KB) kb_commit(kb_pf);
        __syncthreads();
        if (t_start + 1 < num_tiles) {
            load_k(pf, (t_start + 1) * BKV);
            if constexpr (!kSplitKv) load_v(pv, (t_start + 1) * BKV);
            if constexpr (HAS_KB) kb_pf = kb_load((t_start + 1) * BKV);
        }
    }

    for (int t = t_start; t < num_tiles; ++t) {
        const int kv0 = t * BKV;

        if constexpr (NW == 1) {
            // Stage V transposed (Vt[d][kv]) so each V^T A-fragment is one
            // contiguous run of keys. Lane l takes key l + 32 * (m % KB) of
            // head-dim chunk m / KB, which keeps the scalar LDS writes on
            // distinct banks; keys past skv read the last one and are zeroed,
            // as in KvStage.
            constexpr int KB = BKV / 32;
            const _Float16* Vt = Vcache + kv_base + static_cast<size_t>(kv0) * D;
            const int v_last = skv - kv0 - 1;
            #pragma unroll
            for (int m = 0; m < BKV * D_TILES / 32; ++m) {
                const int key = min(lane_id, v_last - 32 * (m % KB)) + 32 * (m % KB);
                const _Float16* vp;
                if constexpr (PAGED) vp = Vcache + pg.offset(batch, kv0 + key, head_kv, D) + (m / KB) * 16;
                else vp = Vt + static_cast<unsigned>(key) * static_cast<unsigned>(D) + (m / KB) * 16;
                half16_raw_t vv = HALF16_RAW_LOAD(vp);
                if (lane_id + 32 * (m % KB) > v_last) vv = half16_raw_t{};
                const int o = (m / KB) * 16 * VT_STR + 32 * (m % KB);
                #pragma unroll
                for (int c = 0; c < 16; ++c)
                    V_lds[((c & 1) ? st.vt1 : st.vt0) + o + c * VT_STR] = vv[c];
            }
#if HIPDNN_HAS_WMMA
            // Keeps the score GEMM's K reads below the V tile's: hoisted above
            // it they doubled the reads in flight (255 VGPRs at d128).
            __builtin_amdgcn_sched_barrier(0);
#endif
        }

        // With one Q subtile per block every walked tile is active for every
        // wave, so the test is not even compiled there.
        bool active = true;
        if constexpr (QW > 1) {
            active = wave_rows && kv0 <= wave_kv_max;
            if constexpr (HAS_WINDOW) active = active && (Position(kv0) + BKV - 1 >= wave_kv_lo);
        }
        // S^T[mi][sj]: rows are keys kv0+sj*16+acc_row(pair,e), column query.
        // Set outside the branch: left undefined on the inactive path, the
        // scores crossing the barrier below became an undef value that the
        // previous SDK kept in registers around the whole loop (36 more VGPRs at MT2).
        // The per-key bias is additive in the ONNX (scaled, natural-log)
        // domain while these scores are unscaled, so it enters as b/scale, as
        // the accumulator the score GEMM starts from. A lane's accumulator rows
        // are keys, the same for every query subtile.
        float8_t S_reg[M_TILES][S_TILES_J];
        #pragma unroll
        for (int sj = 0; sj < S_TILES_J; ++sj) {
            float8_t s0 = {};
            if constexpr (HAS_KB) {
                if constexpr (NW > 1) {
                    const float4* src =
                        reinterpret_cast<const float4*>(&KB_lds[sj * 16 + pair * 8]);
                    const float4 lo = src[0], hi = src[1];
                    s0 = float8_t{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                } else {
                    #pragma unroll
                    for (int e = 0; e < kAcc; ++e) {
                        const int kv_pos = kv0 + sj * 16 + hipdnn_wmma_acc_row(pair, e);
                        s0[e] = kv_pos < skv
                            ? key_bias_value(static_cast<float>(kb_row[kv_pos])) * inv_scale
                            : 0.0f;
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) S_reg[mi][sj] = s0;
        }
        if (active) {
            if constexpr (NW > 1) {
                // Head-dim chunk outer, key block inner: consecutive WMMAs
                // accumulate into different S tiles (the stream fixes the order).
                v6_frag_stream<S_TILES_J * D_TILES, half16_t, kGqaFragRing>(
                    [&](int f) {
                        return HALF16_LOAD(&K_lds[((f % S_TILES_J) * 16 + wmma_lane) * K_STR +
                                                  (f / S_TILES_J) * 16], pair);
                    },
                    [&](int f, const half16_t& k_frag) {
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi)
                            S_reg[mi][f % S_TILES_J] = HIPDNN_WMMA_F32_16X16X16_F16(
                                k_frag, Q_reg[mi][f / S_TILES_J], S_reg[mi][f % S_TILES_J]);
                    });
            } else {
                // Single wave: K straight from global, keys past skv clamped to
                // the last one (masked below); more reads in flight than from
                // LDS for the longer latency.
                const _Float16* Kt = Kcache + kv_base + static_cast<size_t>(kv0) * D;
                v6_frag_stream<S_TILES_J * D_TILES, half16_t, 4>(
                    [&](int f) {
                        const int sj = f % S_TILES_J;
                        const int key = min(wmma_lane, skv - 1 - kv0 - sj * 16) + sj * 16;
                        if constexpr (PAGED)
                            return HALF16_LOAD(Kcache + pg.offset(batch, kv0 + key, head_kv, D) + (f / S_TILES_J) * 16, pair);
                        else
                            return HALF16_LOAD(&Kt[static_cast<unsigned>(key) * static_cast<unsigned>(D) +
                                                   (f / S_TILES_J) * 16], pair);
                    },
                    [&](int f, const half16_t& k_frag) {
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi)
                            S_reg[mi][f % S_TILES_J] = HIPDNN_WMMA_F32_16X16X16_F16(
                                k_frag, Q_reg[mi][f / S_TILES_J], S_reg[mi][f % S_TILES_J]);
                    });
            }

        }
        if constexpr (NW > 1 && kSplitKv) {
            // Every wave is past this tile's K: the next K goes in, and the
            // next V is fetched while this tile finishes.
            __syncthreads();
            if (t + 1 < num_tiles) {
                commit_k(pf);
                if constexpr (HAS_KB) kb_commit(kb_pf);
                load_v(pf, kv0 + BKV);
            }
        }
        if (active) {
            // Only tiles crossing the causal diagonal, the window's lower edge
            // or skv need a mask; every key of an interior tile is visible to
            // every query of this wave's rows.
            bool need_mask = (Position(kv0) + BKV > skv) || (Position(kv0) + BKV - 1 > Position(past_len) + q_start);
            if constexpr (HAS_WINDOW)
                need_mask = need_mask ||
                            (kv0 < Position(past_len) + q_start + ROWS - local_window_size);
            if (need_mask) {
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    int kv_lo = 0;
                    if constexpr (HAS_WINDOW) kv_lo = abs_q[mi] - local_window_size + 1;
                    #pragma unroll
                    for (int sj = 0; sj < S_TILES_J; ++sj)
                        #pragma unroll
                        for (int e = 0; e < kAcc; ++e) {
                            const int kv_pos = kv0 + sj * 16 + hipdnn_wmma_acc_row(pair, e);
                            bool masked = (kv_pos >= skv || kv_pos > abs_q[mi]);
                            if constexpr (HAS_WINDOW) masked = masked || (kv_pos < kv_lo);
                            if (masked) S_reg[mi][sj][e] = -INFINITY;
                        }
                }
            }
            // Scores stay unscaled; m_reg is kept in scaled log2 units, so
            // p = exp2(s * c - m). c > 0, so the max commutes with the scaling.
            const float c = scale * kLog2e;
#if HIPDNN_WMMA_GFX12
            half16_t Pb[M_TILES][S_TILES_J];
#else
            // gfx11 builds P^T as packed fp16 pairs (see below) and keeps them
            // as 32-bit lanes until the WMMA reads them. The loop is rotated, so
            // Pb is carried across the back edge into the next tile's value
            // GEMM; carried as half16, ROCm 7.16's 16-bit-register codegen
            // rebuilds every odd element at the join with a no-op pair
            // (v_lshrrev_b32 then v_mov_b16 back into the same .h half): 32
            // extra dependent VALU per KV step at d128 BKV32, 9-15% slower for
            // the 8-wave blocks. 7.14 kept the dwords.
            typedef int int8v_t __attribute__((ext_vector_type(8)));
            int8v_t Pb[M_TILES][S_TILES_J];
#endif
            float corr[M_TILES];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                float rmax = -INFINITY;
                #pragma unroll
                for (int sj = 0; sj < S_TILES_J; ++sj)
                    #pragma unroll
                    for (int e = 0; e < kAcc; ++e) rmax = fmaxf(rmax, S_reg[mi][sj][e]);
                rmax = fmaxf(rmax, v6_swap_halves(rmax));

                // Every exponent here is <= 0, so the result is in (0, 1] and
                // the raw v_exp_f32 needs none of exp2f's denormal-range fixup:
                // anything below 2^-126 rounds to zero in the fp16 P anyway.
                const float m_old = m_reg[mi];
                const float m_new = fmaxf(m_old, rmax * c);
                bool empty = false;
                if constexpr (HAS_WINDOW) empty = (m_new == -INFINITY);
                corr[mi] = empty ? 1.0f : __builtin_amdgcn_exp2f(m_old - m_new);

                float rsum = 0.0f;
                #pragma unroll
                for (int sj = 0; sj < S_TILES_J; ++sj) {
                    _Float16 own[kAcc];
                    #pragma unroll
                    for (int e = 0; e < kAcc; ++e) {
                        const float p = empty ? 0.0f
                                              : __builtin_amdgcn_exp2f(fmaf(S_reg[mi][sj][e], c, -m_new));
                        rsum += p;
                        own[e] = static_cast<_Float16>(p);
                    }
#if HIPDNN_WMMA_GFX12
                    #pragma unroll
                    for (int e = 0; e < kAcc; ++e) Pb[mi][sj][e] = own[e];
#else
                    // Lane holds keys 2e+pair; the B operand needs all 16 keys
                    // of the block, so the other parity comes from lane ^ 16.
                    // The gfx11 WMMA computes each half's accumulator rows
                    // (parity pair) from that half's own B lanes and A rows
                    // only, so the halves may order K differently: each takes
                    // its own 8 keys first, and KvStage stages the V^T rows to
                    // match. That leaves one swap per packed pair and no
                    // per-half select.
                    typedef _Float16 half2v_t __attribute__((ext_vector_type(2)));
                    int8v_t pk;
                    #pragma unroll
                    for (int j = 0; j < kAcc / 2; ++j)
                        pk[j] = __builtin_bit_cast(int, half2v_t{own[2 * j], own[2 * j + 1]});
                    #pragma unroll
                    for (int j = 0; j < kAcc / 2; ++j) pk[kAcc / 2 + j] = v6_swap_halves(pk[j]);
                    Pb[mi][sj] = pk;
#endif
                }
                rsum += v6_swap_halves(rsum);
                m_reg[mi] = m_new;
                l_reg[mi] = corr[mi] * l_reg[mi] + rsum;
            }

            // Once the running max stops moving every corr is exactly 1, so
            // the rescale is an identity and the wave can skip it.
            bool rescale = false;
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) rescale = rescale || corr[mi] != 1.0f;
            if (v6_wave_any(rescale)) {
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi)
                    #pragma unroll
                    for (int tj = 0; tj < D_TILES; ++tj)
                        #pragma unroll
                        for (int e = 0; e < kAcc; ++e)
                            O_frag[mi][tj][e] *= corr[mi];
            }

            if constexpr (NW == 1) __syncthreads();   // single wave: V_lds visible
            // A operand V^T: row d = tj*16+wmma_lane, K = keys. Key block
            // outer, head-dim tile inner, so consecutive WMMAs accumulate into
            // different O tiles.
            v6_frag_stream<D_TILES * S_TILES_J, half16_t, kGqaFragRing>(
                [&](int f) {
                    return HALF16_LOAD(&V_lds[((f % D_TILES) * 16 + wmma_lane) * VT_STR +
                                              (f / D_TILES) * 16], pair);
                },
                [&](int f, const half16_t& v_frag) {
                    const int tj = f % D_TILES, tk = f / D_TILES;
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
#if HIPDNN_WMMA_GFX12
                        const half16_t p_frag = Pb[mi][tk];
#else
                        // The empty asm emits nothing; it keeps the carried value
                        // typed as dwords so it is not re-split into halves.
                        int8v_t p_dw = Pb[mi][tk];
                        asm("" : "+v"(p_dw));
                        const half16_t p_frag = __builtin_bit_cast(half16_t, p_dw);
#endif
                        O_frag[mi][tj] = HIPDNN_WMMA_F32_16X16X16_F16(
                            v_frag, p_frag, O_frag[mi][tj]);
                    }
                });
        }
        __syncthreads();   // WAR: V_lds reused by the next tile
        if constexpr (NW > 1 && kSplitKv) {
            if (t + 1 < num_tiles) {
                commit_v(pf);
                if (t + 2 < num_tiles) {
                    load_k(pf, kv0 + 2 * BKV);
                    if constexpr (HAS_KB) kb_pf = kb_load(kv0 + 2 * BKV);
                }
            }
        } else if constexpr (NW > 1) {
            if (t + 1 < num_tiles) {
                commit_k(pf);
                commit_v(pv);
                if constexpr (HAS_KB) kb_commit(kb_pf);
                __syncthreads();   // RAW: the next tile's K and V
                if (t + 2 < num_tiles) {
                    load_k(pf, kv0 + 2 * BKV);
                    load_v(pv, kv0 + 2 * BKV);
                    if constexpr (HAS_KB) kb_pf = kb_load(kv0 + 2 * BKV);
                }
            }
        }
    }

    const bool apply_sink = (head_sink != nullptr) || (smooth_softmax != 0);
    float sink_logit = 0.0f;
    if (head_sink != nullptr)
        sink_logit = static_cast<float>(
            head_sink[num_heads > 0 ? (head_q % num_heads) : head_q]);
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        float l = l_reg[mi];
        if (apply_sink && m_reg[mi] > -INFINITY)
            l += exp2f(sink_logit * kLog2e - m_reg[mi]);
        const float inv_l = 1.0f / fmaxf(l, 1e-6f);
        const int q_pos = q_start + mi * 16 + wmma_lane;
        if (q_pos < sq) {
            _Float16* o_row = &O[((PAGED ? size_t(pg.cum[batch]) + q_pos : static_cast<size_t>(batch * sq + q_pos)) * Hq + head_q) * D];
            #pragma unroll
            for (int tj = 0; tj < D_TILES; ++tj)
                #pragma unroll
                for (int e = 0; e < kAcc; ++e)
                    o_row[tj * 16 + hipdnn_wmma_acc_row(pair, e)] =
                        static_cast<_Float16>(O_frag[mi][tj][e] * inv_l);
        }
    }
}

// M_TILES=2 with BKV=64 is built only for the gfx1170 WMMA encoding and not
// as a 2-wave block (prefillV6xMt2Bkv64Built). Elsewhere no launcher picks it,
// and the stub keeps its spilling body out of the code object.
template <int M_TILES, int BKV, int D, bool HAS_WINDOW, int HB, int QW, bool HAS_KB>
__global__ void __launch_bounds__(32 * HB * QW)
gqa_flash_prefill_v6x_kernel(
    const _Float16* __restrict__ Q, const _Float16* __restrict__ Kcache,
    const _Float16* __restrict__ Vcache, _Float16* __restrict__ O,
    int B_count, int Hq, int G, int sq, int skv, int max_seq, int past_len,
    float scale, const _Float16* __restrict__ head_sink, int num_heads,
    int smooth_softmax, int local_window_size,
    const _Float16* __restrict__ key_bias, int key_bias_stride)
{
    if constexpr (M_TILES == 2 && BKV == 64 && (HIPDNN_WMMA_FRAG_ELEMS != 8 || HB * QW == 2))
        __builtin_trap();
    else
        gqa_flash_prefill_v6x_body<M_TILES, BKV, D, HAS_WINDOW, HB, QW, HAS_KB, false>(
            Q, Kcache, Vcache, O, B_count, Hq, G, sq, skv, max_seq, past_len,
            scale, head_sink, num_heads, smooth_softmax, local_window_size,
            key_bias, key_bias_stride);
}

// Page carries its own launch payload; the device math remains shared.
template <int M_TILES, int BKV, int D, bool HAS_WINDOW, int HB, int QW, bool HAS_KB>
__global__ void __launch_bounds__(32 * HB * QW)
gqa_paged_flash_prefill_v6x_kernel(
    const _Float16* __restrict__ Q, const _Float16* __restrict__ Kcache,
    const _Float16* __restrict__ Vcache, _Float16* __restrict__ O,
    int B_count, int Hq, int G, int sq, int skv, int max_seq, int past_len,
    float scale, const _Float16* __restrict__ head_sink, int num_heads,
    int smooth_softmax, int local_window_size,
    const _Float16* __restrict__ key_bias, int key_bias_stride, GqaPagedArgs pg)
{
    if constexpr (M_TILES == 2 && BKV == 64 && (HIPDNN_WMMA_FRAG_ELEMS != 8 || HB * QW == 2))
        __builtin_trap();
    else
        gqa_flash_prefill_v6x_body<M_TILES, BKV, D, HAS_WINDOW, HB, QW, HAS_KB, true>(
            Q, Kcache, Vcache, O, B_count, Hq, G, sq, skv, max_seq, past_len,
            scale, head_sink, num_heads, smooth_softmax, local_window_size,
            key_bias, key_bias_stride, pg);
}

// ---------------------------------------------------------------------
// v8x, d == 256: the transposed-score core plus an output-D split. A block is
// HB query heads of one KV group x ND waves per head; the ND waves of a head
// own the same 16 queries and D/ND of the head dim each, which halves (ND=2)
// the per-wave Q and O^T registers that bound occupancy at d256. Each wave
// computes the partial S^T over its D slice from its own Q slice; the ND
// partials are summed through LDS, every wave then runs the in-register
// softmax itself and keeps P^T in registers for O^T = V^T P^T over its own D
// rows. K and V tiles are staged once per block for all HB heads.
// ---------------------------------------------------------------------
struct GqaPrefillSliceArgs { float *partial = nullptr; int splits = 1, keys = 0; };
template <int BKV, int ND, int HB, int D = 256, bool PAGED = false,
          bool HAS_WINDOW = false, bool SLICED = PAGED>
__device__ __forceinline__ void gqa_flash_prefill_v8x_body(
    const _Float16* __restrict__ Q,       // [B, sq, Hq, D]
    const _Float16* __restrict__ Kcache,  // [B, G, max_seq, D]
    const _Float16* __restrict__ Vcache,  // [B, G, max_seq, D]
    _Float16* __restrict__ O,             // [B, sq, Hq, D]
    int B_count, int Hq, int G, int sq, int skv, int max_seq, int past_len,
    float scale,
    const _Float16* __restrict__ head_sink,  // [num_heads] or null
    int num_heads, int smooth_softmax, int local_window_size, GqaPagedArgs pg = {},
    GqaPrefillSliceArgs dense_slice = {})
{
    constexpr int NW        = ND * HB;
    constexpr int kWmmaTile = 16;
    constexpr int ROWS      = kWmmaTile;
    constexpr int S_TILES_J = BKV / kWmmaTile;
    constexpr int D_TILES   = D / kWmmaTile;
    constexpr int DT        = D_TILES / ND;       // this wave's D tiles
    static_assert(DT * ND == D_TILES, "ND must divide the head dim's 16-wide tiles");
    constexpr int VT_STR    = BKV + 8;
    constexpr int K_STR     = D + 8;
    constexpr int kAcc      = 8;
    constexpr float kLog2e  = 1.4426950408889634f;

    // Same dispatch order as v6x without a window: the heads of one KV group
    // adjacent, one KV group at a time, Q tiles last-first.
    using Position = std::conditional_t<PAGED || SLICED, int64_t, int>;
    const GqaPrefillSliceArgs slice = PAGED ?
        GqaPrefillSliceArgs{pg.prefill_partial, pg.prefill_splits, pg.prefill_split_keys} : dense_slice;
    const int num_q_tiles = int((Position(sq) + ROWS - 1) / ROWS);
    const int nqb   = PAGED ? num_q_tiles + B_count - 1 : num_q_tiles * B_count;
    const int cpg   = (Hq / G) / HB;
    int bid         = static_cast<int>(blockIdx.x);
    // Page key-range slicing replicates the grid once per slice; the slice is
    // the slowest-varying index so the blocks resident together share keys.
    int split = 0;
    if constexpr (SLICED) {
        if (slice.splits > 1) {
            const int base_grid = G * cpg * nqb;
            split = __builtin_amdgcn_readfirstlane(bid / base_grid);
            bid -= split * base_grid;
        }
    }
    const int qb    = (bid / cpg) % nqb;
    const int chunk = (bid / (cpg * nqb)) * cpg + bid % cpg;
    const int wave_id    = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
    const int g          = wave_id % ND;
    const int hb         = wave_id / ND;
    int q_tile_idx = __builtin_amdgcn_readfirstlane(num_q_tiles - 1 - qb % num_q_tiles);
    int batch      = __builtin_amdgcn_readfirstlane(qb / num_q_tiles);
    if constexpr (PAGED) {
        if (*pg.status || !pg.phase_active()) return;
        int slot=qb;batch=-1;
        // Sum ceil(q_len/rows) <= ceil(T/rows)+B-1. The host launches
        // that bound; only its few unused tail slots return without work.
        for(int request=0;request<B_count;++request) {
            const int length=pg.cum[request+1]-pg.cum[request];
            const int count=int((int64_t(length)+ROWS-1)/ROWS);
            if(slot<count){batch=request;q_tile_idx=count-1-slot;break;}
            slot-=count;
        }
        if(batch<0)return;
        batch=__builtin_amdgcn_readfirstlane(batch);
        q_tile_idx=__builtin_amdgcn_readfirstlane(q_tile_idx);
        sq = __builtin_amdgcn_readfirstlane(pg.cum[batch+1] - pg.cum[batch]);
        skv = __builtin_amdgcn_readfirstlane(pg.post[batch]);
        past_len = __builtin_amdgcn_readfirstlane(pg.past[batch]);
        if (q_tile_idx * ROWS >= sq) return;
    }
    const int head_q     = __builtin_amdgcn_readfirstlane(chunk * HB + hb);
    const int head_kv    = __builtin_amdgcn_readfirstlane(chunk / cpg);
    const int q_start    = q_tile_idx * ROWS;
    const int dt0        = g * DT;

    const int tid       = threadIdx.x;
    const int lane_id   = tid % 32;
    const int wmma_lane = lane_id % kWmmaTile;
    const int pair      = lane_id / kWmmaTile;

    extern __shared__ char smem_v8x[];
    _Float16* V_lds = reinterpret_cast<_Float16*>(smem_v8x);
    _Float16* K_lds = V_lds + D * VT_STR;
    float*    Sp    = reinterpret_cast<float*>(K_lds + BKV * K_STR);   // ND > 1

    const size_t kv_base =
        PAGED ? 0 : (static_cast<size_t>(batch) * G + head_kv) * max_seq * D;

    half16_t Q_reg[DT];
    {
        const int q_pos = q_start + wmma_lane;
        const bool valid = q_pos < sq;
        const size_t q_row_base =
            ((PAGED ? size_t(pg.cum[batch]) + (valid ? q_pos : 0) : static_cast<size_t>(batch * sq + (valid ? q_pos : 0))) * Hq + head_q) * D;
        #pragma unroll
        for (int tk = 0; tk < DT; ++tk)
            Q_reg[tk] = valid ? HALF16_LOAD(&Q[q_row_base + (dt0 + tk) * 16], pair) : half16_t{};
    }

    float8_t O_frag[DT] = {};
    float m_reg = -INFINITY, l_reg = 0.0f;
    const Position abs_q = Position(past_len) + q_start + wmma_lane;

    const Position kv_max    = (skv - 1 < Position(past_len) + q_start + ROWS - 1)
                              ? (skv - 1) : (Position(past_len) + q_start + ROWS - 1);
    const int num_tiles = kv_max / BKV + 1;
    int t_begin = 0, t_end = num_tiles;
    if constexpr (SLICED) {
        if (slice.splits > 1) {
            const int split_tiles = slice.keys / BKV;
            t_begin = split * split_tiles;
            if (t_begin >= num_tiles) return;   // no visible key in this slice
            t_end = num_tiles - t_begin < split_tiles ? num_tiles : t_begin + split_tiles;
        }
    }
    if constexpr (HAS_WINDOW) {
        // Tiles wholly below the window of this Q tile's first row hold no visible key;
        // a slice that lies entirely below it runs no tile.
        const Position kv_lo_tile = Position(past_len) + q_start - local_window_size + 1;
        const int t_window = kv_lo_tile > 0 ? int(kv_lo_tile / BKV) : 0;
        if (t_window > t_begin) t_begin = t_window;
    }

    // K/V staging (KvStage) as in v6x (kGqaSplitKv: the next tile's K in
    // flight through the scores, its V through the softmax and the value
    // GEMM; otherwise both across the tile), except that at most 4 chunks per
    // thread are prefetched and the rest load at commit: with BKV=32 and two
    // waves a thread would otherwise hold 8 chunks of K in flight.
    using Stage = KvStage<BKV, D, 32 * NW, VT_STR, K_STR>;
    constexpr int kPerThr = Stage::kPerThr;
    constexpr int kPf     = kPerThr > 4 ? 4 : kPerThr;
    const Stage st(tid, wave_id);
    typedef half16_raw_t Chunks[kPf];
    auto tile_k = [&](int kv0) { return Kcache + kv_base + static_cast<size_t>(kv0) * D; };
    auto tile_v = [&](int kv0) { return Vcache + kv_base + static_cast<size_t>(kv0) * D; };
    auto load_k = [&](Chunks& dst, int kv0) {
        if constexpr (PAGED) {
            const auto tile=pg.tile(batch,head_kv,kv0,BKV,D,skv);
            #pragma unroll
            for (int r=0;r<kPf;++r) dst[r]=st.loadPagedK(Kcache,pg,batch,head_kv,kv0,skv,r,tile);
        } else if (kv0 + BKV <= skv) {
            #pragma unroll
            for (int r = 0; r < kPf; ++r) dst[r] = st.template loadK<false>(tile_k(kv0), r, 0);
        } else {
            const int k_last = (skv - kv0) * D_TILES - 1;
            #pragma unroll
            for (int r = 0; r < kPf; ++r) dst[r] = st.template loadK<true>(tile_k(kv0), r, k_last);
        }
    };
    auto load_v = [&](Chunks& dst, int kv0) {
        if constexpr (PAGED) {
            const auto tile=pg.tile(batch,head_kv,kv0,BKV,D,skv);
            #pragma unroll
            for (int r=0;r<kPf;++r) dst[r]=st.loadPagedV(Vcache,pg,batch,head_kv,kv0,skv,r,tile);
        } else if (kv0 + BKV <= skv) {
            #pragma unroll
            for (int r = 0; r < kPf; ++r) dst[r] = st.template loadV<false>(tile_v(kv0), r, 0);
        } else {
            #pragma unroll
            for (int r = 0; r < kPf; ++r)
                dst[r] = st.template loadV<true>(tile_v(kv0), r, skv - kv0 - 1);
        }
    };
    auto commit_k = [&](const Chunks& src, int kv0) {
        #pragma unroll
        for (int r = 0; r < kPf; ++r) st.storeK(K_lds, r, src[r]);
        if constexpr (kPerThr > kPf) {
            const bool tail = Position(kv0) + BKV > skv;
            const int k_last = (skv - kv0) * D_TILES - 1;
            #pragma unroll
            for (int r = kPf; r < kPerThr; ++r) {
                if constexpr (PAGED) st.storeK(K_lds, r, st.loadPagedK(Kcache, pg, batch, head_kv, kv0, skv, r));
                else st.storeK(K_lds, r, tail ? st.template loadK<true>(tile_k(kv0), r, k_last)
                                             : st.template loadK<false>(tile_k(kv0), r, 0));
            }
        }
    };
    auto commit_v = [&](const Chunks& src, int kv0) {
        #pragma unroll
        for (int r = 0; r < kPf; ++r) st.storeV(V_lds, r, src[r]);
        if constexpr (kPerThr > kPf) {
            const bool tail = Position(kv0) + BKV > skv;
            #pragma unroll
            for (int r = kPf; r < kPerThr; ++r) {
                if constexpr (PAGED) st.storeV(V_lds, r, st.loadPagedV(Vcache, pg, batch, head_kv, kv0, skv, r));
                else st.storeV(V_lds, r, tail ? st.template loadV<true>(tile_v(kv0), r, skv - kv0 - 1)
                                             : st.template loadV<false>(tile_v(kv0), r, 0));
            }
        }
    };
    // This wave's fragment rows start at a runtime column (dt0); taking its
    // base once leaves every fragment a compile-time offset from it. Indexed
    // as V_lds[((dt0 + tj) * 16 + lane) * VT_STR + ...] the per-fragment
    // address kept its own register (8 of them at BKV16).
    const _Float16* K_frag_base = &K_lds[wmma_lane * K_STR + dt0 * 16];
    const _Float16* V_frag_base = &V_lds[(dt0 * 16 + wmma_lane) * VT_STR];
    Chunks pf, pv;
    // Only a windowed slice can start past its last tile; other instances keep the unconditional prologue.
    if (!HAS_WINDOW || t_begin < t_end) {
        load_k(pf, t_begin * BKV);
        load_v(pv, t_begin * BKV);
        commit_k(pf, t_begin * BKV);
        commit_v(pv, t_begin * BKV);
    }
    __syncthreads();
    if (t_begin + 1 < t_end) {
        load_k(pf, (t_begin + 1) * BKV);
        if constexpr (!kGqaSplitKv) load_v(pv, (t_begin + 1) * BKV);
    }

    for (int t = t_begin; t < t_end; ++t) {
        const int kv0 = t * BKV;

        float8_t S_reg[S_TILES_J];
        #pragma unroll
        for (int sj = 0; sj < S_TILES_J; ++sj) S_reg[sj] = float8_t{};
        v6_frag_stream<S_TILES_J * DT, half16_t, kGqaFragRing>(
            [&](int f) {
                return HALF16_LOAD(&K_frag_base[(f % S_TILES_J) * 16 * K_STR + (f / S_TILES_J) * 16],
                                   pair);
            },
            [&](int f, const half16_t& k_frag) {
                S_reg[f % S_TILES_J] = HIPDNN_WMMA_F32_16X16X16_F16(
                    k_frag, Q_reg[f / S_TILES_J], S_reg[f % S_TILES_J]);
            });

        // Sum the ND partial scores of this head (same accumulator layout in
        // every wave, so the sum is element-wise). The barrier that publishes
        // them also means every wave is past this tile's K: with kGqaSplitKv
        // the next K goes in, and the next V is fetched while this tile
        // finishes.
        if constexpr (ND > 1) {
            #pragma unroll
            for (int sj = 0; sj < S_TILES_J; ++sj)
                *reinterpret_cast<float8_t*>(
                    &Sp[(((hb * ND + g) * S_TILES_J + sj) * 32 + lane_id) * kAcc]) = S_reg[sj];
        }
        __syncthreads();
        if constexpr (kGqaSplitKv) {
            if (t + 1 < t_end) {
                commit_k(pf, kv0 + BKV);
                load_v(pf, kv0 + BKV);
            }
        }
        if constexpr (ND > 1) {
            #pragma unroll
            for (int g2 = 0; g2 < ND; ++g2) {
                if (g2 == g) continue;
                #pragma unroll
                for (int sj = 0; sj < S_TILES_J; ++sj) {
                    const float8_t o = *reinterpret_cast<const float8_t*>(
                        &Sp[(((hb * ND + g2) * S_TILES_J + sj) * 32 + lane_id) * kAcc]);
                    S_reg[sj] += o;
                }
            }
        }

        bool need_mask = (Position(kv0) + BKV > skv) || (Position(kv0) + BKV - 1 > Position(past_len) + q_start);
        if constexpr (HAS_WINDOW)
            need_mask = need_mask ||
                        (kv0 < Position(past_len) + q_start + ROWS - local_window_size);
        if (need_mask) {
            #pragma unroll
            for (int sj = 0; sj < S_TILES_J; ++sj)
                #pragma unroll
                for (int e = 0; e < kAcc; ++e) {
                    const int kv_pos = kv0 + sj * 16 + hipdnn_wmma_acc_row(pair, e);
                    bool masked = (kv_pos >= skv || kv_pos > abs_q);
                    if constexpr (HAS_WINDOW) masked = masked || (kv_pos < abs_q - local_window_size + 1);
                    if (masked) S_reg[sj][e] = -INFINITY;
                }
        }

        // Softmax and P^T packing as in v6x.
        const float c = scale * kLog2e;
        half16_t Pb[S_TILES_J];
        float rmax = -INFINITY;
        #pragma unroll
        for (int sj = 0; sj < S_TILES_J; ++sj)
            #pragma unroll
            for (int e = 0; e < kAcc; ++e) rmax = fmaxf(rmax, S_reg[sj][e]);
        rmax = fmaxf(rmax, v6_swap_halves(rmax));
        const float m_new = fmaxf(m_reg, rmax * c);
        // A sliced row can see no key of its slice yet; keep it at zero.
        float m_ref = m_new;
        if constexpr (PAGED || SLICED || HAS_WINDOW) { if (m_new == -INFINITY) m_ref = 0.0f; }
        const float corr  = __builtin_amdgcn_exp2f(m_reg - m_ref);
        float rsum = 0.0f;
        #pragma unroll
        for (int sj = 0; sj < S_TILES_J; ++sj) {
            _Float16 own[kAcc];
            #pragma unroll
            for (int e = 0; e < kAcc; ++e) {
                const float p = __builtin_amdgcn_exp2f(fmaf(S_reg[sj][e], c, -m_ref));
                rsum += p;
                own[e] = static_cast<_Float16>(p);
            }
#if HIPDNN_WMMA_GFX12
            #pragma unroll
            for (int e = 0; e < kAcc; ++e) Pb[sj][e] = own[e];
#else
            typedef _Float16 half2v_t __attribute__((ext_vector_type(2)));
            typedef int int8v_t __attribute__((ext_vector_type(8)));
            int8v_t pk;
            #pragma unroll
            for (int j = 0; j < kAcc / 2; ++j)
                pk[j] = __builtin_bit_cast(int, half2v_t{own[2 * j], own[2 * j + 1]});
            #pragma unroll
            for (int j = 0; j < kAcc / 2; ++j) pk[kAcc / 2 + j] = v6_swap_halves(pk[j]);
            Pb[sj] = __builtin_bit_cast(half16_t, pk);
#endif
        }
        rsum += v6_swap_halves(rsum);
        m_reg = m_new;
        l_reg = corr * l_reg + rsum;

        if (v6_wave_any(corr != 1.0f)) {
            #pragma unroll
            for (int tj = 0; tj < DT; ++tj)
                #pragma unroll
                for (int e = 0; e < kAcc; ++e) O_frag[tj][e] *= corr;
        }

        v6_frag_stream<DT * S_TILES_J, half16_t, kGqaFragRing>(
            [&](int f) {
                return HALF16_LOAD(&V_frag_base[(f % DT) * 16 * VT_STR + (f / DT) * 16], pair);
            },
            [&](int f, const half16_t& v_frag) {
                O_frag[f % DT] = HIPDNN_WMMA_F32_16X16X16_F16(v_frag, Pb[f / DT], O_frag[f % DT]);
            });
        __syncthreads();   // WAR: V_lds and Sp reused by the next tile
        if constexpr (kGqaSplitKv) {
            if (t + 1 < t_end) {
                commit_v(pf, kv0 + BKV);
                if (t + 2 < t_end) load_k(pf, kv0 + 2 * BKV);
            }
        } else {
            if (t + 1 < t_end) {
                commit_k(pf, kv0 + BKV);
                commit_v(pv, kv0 + BKV);
                __syncthreads();   // RAW: the next tile's K and V
                if (t + 2 < t_end) {
                    load_k(pf, kv0 + 2 * BKV);
                    load_v(pv, kv0 + 2 * BKV);
                }
            }
        }
    }

    if constexpr (SLICED) {
        if (slice.splits > 1) {
            // Unnormalized slice partial in the softmax's log2 units; the
            // reduce merges the slices that can hold a visible key of the row.
            const int q_pos = q_start + wmma_lane;
            if (q_pos < sq) {
                float* dst = slice.partial +
                    ((PAGED ? size_t(pg.cum[batch]) + q_pos : size_t(batch) * sq + q_pos) * Hq + head_q) * size_t(slice.splits) * (D + 2) +
                    size_t(split) * (D + 2);
                if (g == 0 && pair == 0) { dst[0] = m_reg; dst[1] = l_reg; }
                #pragma unroll
                for (int tj = 0; tj < DT; ++tj)
                    #pragma unroll
                    for (int e = 0; e < kAcc; ++e)
                        dst[2 + (dt0 + tj) * 16 + hipdnn_wmma_acc_row(pair, e)] = O_frag[tj][e];
            }
            return;
        }
    }
    const bool apply_sink = (head_sink != nullptr) || (smooth_softmax != 0);
    float l = l_reg;
    if (apply_sink && m_reg > -INFINITY) {
        const float sink_logit = head_sink != nullptr
            ? static_cast<float>(head_sink[num_heads > 0 ? (head_q % num_heads) : head_q])
            : 0.0f;
        l += exp2f(sink_logit * kLog2e - m_reg);
    }
    const float inv_l = 1.0f / fmaxf(l, 1e-6f);
    const int q_pos = q_start + wmma_lane;
    if (q_pos < sq) {
        _Float16* o_row = &O[((PAGED ? size_t(pg.cum[batch]) + q_pos : static_cast<size_t>(batch * sq + q_pos)) * Hq + head_q) * D];
        #pragma unroll
        for (int tj = 0; tj < DT; ++tj)
            #pragma unroll
            for (int e = 0; e < kAcc; ++e)
                o_row[(dt0 + tj) * 16 + hipdnn_wmma_acc_row(pair, e)] =
                    static_cast<_Float16>(O_frag[tj][e] * inv_l);
    }
}


// Stable merge of unnormalized log2 partials, shared by dense and Page.
template <int D>
__device__ __forceinline__ void gqa_prefill_slice_merge(const float *base,
    __half *out, int used) {
  float global_m = -INFINITY;
  for(int s=0;s<used;++s)global_m=fmaxf(global_m,base[size_t(s)*(D+2)]);
  float denominator=0.f,value=0.f;
  if(global_m!=-INFINITY)for(int s=0;s<used;++s) {
    const float *p=base+size_t(s)*(D+2);
    if(p[0]==-INFINITY)continue;
    const float w=exp2f(p[0]-global_m);
    denominator+=w*p[1];value+=w*p[2+threadIdx.x];
  }
  out[threadIdx.x]=__float2half(value/fmaxf(denominator,1e-6f));
}
template <int D>
__global__ void __launch_bounds__(D) gqa_dense_prefill_slice_reduce(
    __half *out,int H,int sq,int skv,int past,GqaPrefillSliceArgs slice) {
  const int token=__builtin_amdgcn_readfirstlane(blockIdx.x);
  const int head=__builtin_amdgcn_readfirstlane(blockIdx.y);
  const int64_t position=min(int64_t(skv)-1,int64_t(past)+token%sq);
  const int used=int(min(int64_t(slice.splits),position/slice.keys+1));
  const size_t row=size_t(token)*H+head;
  gqa_prefill_slice_merge<D>(slice.partial+row*size_t(slice.splits)*(D+2),out+row*D,used);
}

template <int BKV, int ND, int HB, int D = 256>
__global__ void __launch_bounds__(32 * ND * HB)
gqa_flash_prefill_v8x_kernel(
    const _Float16* __restrict__ Q,       // [B, sq, Hq, D]
    const _Float16* __restrict__ Kcache,  // [B, G, max_seq, D]
    const _Float16* __restrict__ Vcache,  // [B, G, max_seq, D]
    _Float16* __restrict__ O,             // [B, sq, Hq, D]
    int B_count, int Hq, int G, int sq, int skv, int max_seq, int past_len,
    float scale,
    const _Float16* __restrict__ head_sink,  // [num_heads] or null
    int num_heads, int smooth_softmax)
{
  gqa_flash_prefill_v8x_body<BKV, ND, HB, D, false, false>(Q,Kcache,Vcache,O,B_count,Hq,G,
      sq,skv,max_seq,past_len,scale,head_sink,num_heads,smooth_softmax,0);
}

// Extended entry keeps the established dense kernel ABI unchanged.
template <int BKV, int ND, int HB, int D = 256, bool HAS_WINDOW = false, bool SLICED = false>
__global__ void __launch_bounds__(32 * ND * HB)
gqa_flash_prefill_v8x_extended_kernel(
    const _Float16* __restrict__ Q,       // [B, sq, Hq, D]
    const _Float16* __restrict__ Kcache,  // [B, G, max_seq, D]
    const _Float16* __restrict__ Vcache,  // [B, G, max_seq, D]
    _Float16* __restrict__ O,             // [B, sq, Hq, D]
    int B_count, int Hq, int G, int sq, int skv, int max_seq, int past_len,
    float scale,
    const _Float16* __restrict__ head_sink,  // [num_heads] or null
    int num_heads, int smooth_softmax, int window, GqaPrefillSliceArgs slice)
{
  gqa_flash_prefill_v8x_body<BKV, ND, HB, D, false, HAS_WINDOW, SLICED>(Q,Kcache,Vcache,O,B_count,Hq,G,
      sq,skv,max_seq,past_len,scale,head_sink,num_heads,smooth_softmax,window,{},slice);
}

// Page carries its own launch payload; the device math remains shared.
template <int BKV, int ND, int HB, int D = 256, bool HAS_WINDOW = false>
__global__ void __launch_bounds__(32 * ND * HB)
gqa_paged_flash_prefill_v8x_kernel(
    const _Float16* __restrict__ Q,       // [B, sq, Hq, D]
    const _Float16* __restrict__ Kcache,  // [B, G, max_seq, D]
    const _Float16* __restrict__ Vcache,  // [B, G, max_seq, D]
    _Float16* __restrict__ O,             // [B, sq, Hq, D]
    int B_count, int Hq, int G, int sq, int skv, int max_seq, int past_len,
    float scale,
    const _Float16* __restrict__ head_sink,  // [num_heads] or null
    int num_heads, int smooth_softmax, int local_window_size, GqaPagedArgs pg)
{
  gqa_flash_prefill_v8x_body<BKV, ND, HB, D, true, HAS_WINDOW>(Q,Kcache,Vcache,O,B_count,Hq,G,
      sq,skv,max_seq,past_len,scale,head_sink,num_heads,smooth_softmax,local_window_size,pg);
}

// ---------------------------------------------------------------------
// Host side: candidate sets, launchers, online autotune.
// ---------------------------------------------------------------------

// v6x launch knobs: hb heads of one KV group x qw Q subtiles of 16*mt rows per
// block, bkv keys per staged K/V tile.
struct PrefillV6xCfg { int hb; int qw; int mt; int bkv; };

// The v6x configs built for a shape (hb must divide the group): 1-wave and
// 2-wave blocks (hb x qw = 1x1, 2x1), 4-wave blocks (1x4, 2x2, 4x1) and,
// without a window, 8-wave blocks (1x8, 2x4, 4x2, 8x1). At d64 M_TILES 1/2 x
// BKV 32/64, except M_TILES=2 with BKV=64 where it does not fit
// (prefillV6xMt2Bkv64Built). At d96 and d128 M_TILES=2 spills. d96 builds 4- and 8-wave
// blocks only, at BKV 32/64. At d128 2 heads per block (2x1) spill, and so does
// BKV=64 with 4 waves (592 bytes/lane); 8 waves halve the per-thread staging
// and do run BKV=64.
// Whether the code object this process runs has 8-half WMMA fragments (the
// gfx1170 encoding). Read once from the device, like the tile shapes it
// decides, so it follows the compile target.
static bool codeObjectHasWmmaFrag8() {
    static const bool v = [] {
        int x = 0;
        if (hipMemcpyFromSymbol(&x, HIP_SYMBOL(g_gqa_prefill_wmma_frag8), sizeof(x)) != hipSuccess) {
            (void)hipGetLastError();
            x = 0;
        }
        return x != 0;
    }();
    return v;
}

// M_TILES=2 with BKV=64 holds Q, S and O of 32 rows (192 VGPRs) next to a
// 64-key tile. With the gfx11 encoding's 16-half fragments it needs 251-256
// VGPRs and spills 8-132 bytes/lane; with the gfx1170 encoding it fits as
// a 4- or 8-wave block (243-246 and 226 VGPRs, no scratch), is not built as a
// 2-wave block, and the gfx1170 table picks it for long-KV points at 4 and 8
// waves.
static inline bool prefillV6xMt2Bkv64Built(int nw) {
    return nw != 2 && codeObjectHasWmmaFrag8();
}

static inline int prefillV6xCandidates(int d, int Hq, int G, int local_window_size,
                                       PrefillV6xCfg* out, bool paged = false) {
    if ((d != 64 && d != 96 && d != 128) || G <= 0 || Hq % G != 0) return 0;
    static const int kLayouts[][2] = {{1, 1}, {2, 1}, {1, 4}, {2, 2}, {4, 1},
                                      {1, 8}, {2, 4}, {4, 2}, {8, 1}};
    const int hpg = Hq / G;
    int n = 0;
    for (const auto& lay : kLayouts) {
        const int hb = lay[0], qw = lay[1], nw = hb * qw;
        if (hpg % hb != 0 || (local_window_size > 0 && nw > 4)) continue;
        if ((d == 128 && nw == 2) || (d == 96 && nw < 4)) continue;
        for (int mt = 1; mt <= (d == 64 ? 2 : 1); ++mt)
            for (int bkv : {32, 64}) {
                if (d == 128 && bkv == 64 && nw != 8) continue;
                if (mt == 2 && bkv == 64 && (paged || !prefillV6xMt2Bkv64Built(nw))) continue;
                out[n++] = {hb, qw, mt, bkv};
            }
    }
    return n;
}
static constexpr int kPrefillV6xMaxCandidates = 36;

static inline bool prefillV6xBuilt(int d, int Hq, int G, int local_window_size,
                                   const PrefillV6xCfg& c) {
    PrefillV6xCfg cands[kPrefillV6xMaxCandidates];
    const int n = prefillV6xCandidates(d, Hq, G, local_window_size, cands);
    for (int i = 0; i < n; ++i)
        if (cands[i].hb == c.hb && cands[i].qw == c.qw && cands[i].mt == c.mt &&
            cands[i].bkv == c.bkv)
            return true;
    return false;
}

// Callers pass a config prefillV6xBuilt accepts for this shape. Candidate
// probes disable config output so host I/O cannot enter their event intervals.
template <bool PAGED = false>
static inline void dispatchPrefillV6x(
    const PrefillV6xCfg& cfg, int d, hipStream_t stream,
    const _Float16* Q, const _Float16* Kcache, const _Float16* Vcache,
    _Float16* O, int B, int Hq, int G, int sq, int skv, int max_seq,
    int past_len, float scale,
    const _Float16* head_sink, int num_heads, int smooth_softmax,
    int local_window_size, const _Float16* key_bias, int key_bias_stride,
    bool log_config = true, GqaPagedArgs pg = {})
{
    static const bool s_log_cfg = gqa_autotune_log_enabled() || custom_kernels_debug_enabled();
    if (s_log_cfg && (!PAGED || log_config))
        fprintf(stderr,
                "[gqa-cfg] prefill v6x B=%d H=%d G=%d d=%d sq=%d skv=%d -> "
                "hb=%d qw=%d mt=%d bkv=%d key_bias=%d\n",
                B, Hq, G, d, sq, skv, cfg.hb, cfg.qw, cfg.mt, cfg.bkv,
                key_bias != nullptr);
    const int hb = cfg.hb, nw = cfg.hb * cfg.qw;
    const int brows = 16 * cfg.mt * cfg.qw;
    const int num_q_tiles = (sq + brows - 1) / brows;
    dim3 grid((Hq / hb) * (PAGED ? num_q_tiles+B-1 : num_q_tiles*B));
    const size_t smem = (size_t)d * (cfg.bkv + 8) * sizeof(_Float16) +
                        (nw > 1 ? (size_t)cfg.bkv * (d + 8) * sizeof(_Float16) : 0) +
                        (nw > 1 && key_bias ? (size_t)cfg.bkv * sizeof(float) : 0);
    // Only d128 builds a key-bias variant; the entries decline the others.
    #define LAUNCH_V6X_KB(MT_, BKV_, D_, HW_, HB_, QW_, KB_)                   \
            do { \
                if constexpr (PAGED) { \
                    gqa_paged_flash_prefill_v6x_kernel<MT_, BKV_, D_, HW_, HB_, QW_, KB_> \
                    <<<grid, 32 * HB_ * QW_, smem, stream>>>( \
                    Q, Kcache, Vcache, O, B, Hq, G, sq, skv, max_seq, past_len, \
                    scale, head_sink, num_heads, smooth_softmax, local_window_size, \
                    key_bias, key_bias_stride, pg); \
                } else { \
                    gqa_flash_prefill_v6x_kernel<MT_, BKV_, D_, HW_, HB_, QW_, KB_> \
                    <<<grid, 32 * HB_ * QW_, smem, stream>>>( \
                    Q, Kcache, Vcache, O, B, Hq, G, sq, skv, max_seq, past_len, \
                    scale, head_sink, num_heads, smooth_softmax, local_window_size, \
                    key_bias, key_bias_stride); \
                } \
            } while (0)
    #define LAUNCH_V6X(MT_, BKV_, D_, HW_, HB_, QW_)                           \
        do {                                                                    \
            if (key_bias) LAUNCH_V6X_KB(MT_, BKV_, D_, HW_, HB_, QW_, (D_ == 128)); \
            else          LAUNCH_V6X_KB(MT_, BKV_, D_, HW_, HB_, QW_, false);   \
        } while (0)
    #define V6X_4W(MT_, BKV_, D_, HW_)                                         \
        do {                                                                    \
            if (hb == 1)      LAUNCH_V6X(MT_, BKV_, D_, HW_, 1, 4);             \
            else if (hb == 2) LAUNCH_V6X(MT_, BKV_, D_, HW_, 2, 2);             \
            else              LAUNCH_V6X(MT_, BKV_, D_, HW_, 4, 1);             \
        } while (0)
    #define V6X_8W(MT_, BKV_, D_)                                              \
        do {                                                                    \
            if (hb == 1)      LAUNCH_V6X(MT_, BKV_, D_, false, 1, 8);           \
            else if (hb == 2) LAUNCH_V6X(MT_, BKV_, D_, false, 2, 4);           \
            else if (hb == 4) LAUNCH_V6X(MT_, BKV_, D_, false, 4, 2);           \
            else              LAUNCH_V6X(MT_, BKV_, D_, false, 8, 1);           \
        } while (0)
    #define V6X_LE4(MT_, BKV_, D_, HW_)                                        \
        do {                                                                    \
            if (nw == 1)      LAUNCH_V6X(MT_, BKV_, D_, HW_, 1, 1);             \
            else if (nw == 2) LAUNCH_V6X(MT_, BKV_, D_, HW_, 2, 1);             \
            else              V6X_4W(MT_, BKV_, D_, HW_);                       \
        } while (0)
    #define V6X_ANY(MT_, BKV_, D_)                                             \
        do {                                                                    \
            if (nw == 8)                    V6X_8W(MT_, BKV_, D_);              \
            else if (local_window_size > 0) V6X_LE4(MT_, BKV_, D_, true);       \
            else                            V6X_LE4(MT_, BKV_, D_, false);      \
        } while (0)
    // d128 builds no 2-wave block; its 1-wave and 4-wave blocks run BKV=32.
    #define V6X_D128_LE4(HW_)                                                  \
        do {                                                                    \
            if (nw == 1) LAUNCH_V6X(1, 32, 128, HW_, 1, 1);                     \
            else         V6X_4W(1, 32, 128, HW_);                               \
        } while (0)
    // d96 builds 4- and 8-wave blocks only.
    #define V6X_D96(BKV_)                                                      \
        do {                                                                    \
            if (nw == 8)                    V6X_8W(1, BKV_, 96);                \
            else if (local_window_size > 0) V6X_4W(1, BKV_, 96, true);          \
            else                            V6X_4W(1, BKV_, 96, false);         \
        } while (0)
    if (d == 64) {
        if (cfg.mt == 2 && cfg.bkv == 64) V6X_ANY(2, 64, 64);
        else if (cfg.mt == 2)             V6X_ANY(2, 32, 64);
        else if (cfg.bkv == 64)           V6X_ANY(1, 64, 64);
        else                              V6X_ANY(1, 32, 64);
    } else if (d == 96) {
        if (cfg.bkv == 64) V6X_D96(64);
        else               V6X_D96(32);
    } else {
        if (nw == 8 && cfg.bkv == 64)   V6X_8W(1, 64, 128);
        else if (nw == 8)               V6X_8W(1, 32, 128);
        else if (local_window_size > 0) V6X_D128_LE4(true);
        else                            V6X_D128_LE4(false);
    }
    #undef V6X_D96
    #undef V6X_D128_LE4
    #undef V6X_ANY
    #undef V6X_LE4
    #undef V6X_8W
    #undef V6X_4W
    #undef LAUNCH_V6X
    #undef LAUNCH_V6X_KB
}

// v8x launch knobs: nd waves per head splitting the head dim, hb heads of one
// KV group per block, bkv keys per staged K/V tile.
struct PrefillV8xCfg { int nd; int hb; int bkv; };

static inline size_t prefillV8xSmemBytes(const PrefillV8xCfg& c) {
    return (size_t)256 * (c.bkv + 8) * sizeof(_Float16) +
           (size_t)c.bkv * (256 + 8) * sizeof(_Float16) +
           (c.nd > 1 ? (size_t)c.hb * c.nd * c.bkv * 16 * sizeof(float) : 0);
}

// The v8x configs built for a shape: (nd, hb) in (2,1) (2,2) (2,3) (2,4) (4,1)
// (4,2) with hb dividing the group, BKV 16/32. nd=2 hb=1 runs any group.
static inline int prefillV8xCandidates(int d, int Hq, int G, PrefillV8xCfg* out) {
    if (d != 256 || G <= 0 || Hq % G != 0) return 0;
    static const int kLayouts[][2] = {{2, 1}, {2, 2}, {2, 3}, {2, 4}, {4, 1}, {4, 2}, {2, 6}};
    const int hpg = Hq / G;
    int n = 0;
    for (const auto& lay : kLayouts)
        for (int bkv : {16, 32}) {
            const PrefillV8xCfg c{lay[0], lay[1], bkv};
            if (hpg % c.hb == 0 && prefillV8xSmemBytes(c) <= 65536) out[n++] = c;
        }
    return n;
}
static constexpr int kPrefillV8xMaxCandidates = 14;

static inline bool prefillV8xBuilt(int d, int Hq, int G, const PrefillV8xCfg& c) {
    PrefillV8xCfg cands[kPrefillV8xMaxCandidates];
    const int n = prefillV8xCandidates(d, Hq, G, cands);
    for (int i = 0; i < n; ++i)
        if (cands[i].nd == c.nd && cands[i].hb == c.hb && cands[i].bkv == c.bkv)
            return true;
    return false;
}

// Callers pass a config prefillV8xBuilt accepts for this shape. Candidate
// probes disable config output; the selected dispatch retains diagnostics.
template <bool PAGED = false, int D = 256>
static inline void dispatchPrefillV8x(
    const PrefillV8xCfg& cfg, hipStream_t stream,
    const _Float16* Q, const _Float16* Kcache, const _Float16* Vcache,
    _Float16* O, int B, int Hq, int G, int sq, int skv, int max_seq,
    int past_len, float scale,
    const _Float16* head_sink, int num_heads, int smooth_softmax,
    int local_window_size = 0, bool log_config = true, GqaPagedArgs pg = {},
    GqaPrefillSliceArgs dense_slice = {})
{
    static const bool s_log_cfg = gqa_autotune_log_enabled() || custom_kernels_debug_enabled();
    if (s_log_cfg && (!PAGED || log_config))
        fprintf(stderr,
                "[gqa-cfg] prefill v8x B=%d H=%d G=%d d=256 sq=%d skv=%d -> "
                "nd=%d hb=%d bkv=%d\n",
                B, Hq, G, sq, skv, cfg.nd, cfg.hb, cfg.bkv);
    const int num_q_tiles = (sq + 15) / 16;
    dim3 grid((Hq / cfg.hb) * (PAGED ? (num_q_tiles+B-1) * pg.prefill_splits : num_q_tiles*B*dense_slice.splits));
    const size_t smem = size_t(D)*(cfg.bkv+8)*sizeof(_Float16)+size_t(cfg.bkv)*(D+8)*sizeof(_Float16)+size_t(cfg.hb)*cfg.nd*cfg.bkv*16*sizeof(float);
    const int layout = cfg.nd * 10 + cfg.hb;
    #define LAUNCH_V8X(BKV_, ND_, HB_)                                          \
            do { \
                if constexpr (PAGED) { \
                    if (D == 256 && local_window_size > 0) { \
                        gqa_paged_flash_prefill_v8x_kernel<BKV_, ND_, HB_, D, (D == 256)> \
                        <<<grid, 32 * ND_ * HB_, smem, stream>>>( \
                        Q, Kcache, Vcache, O, B, Hq, G, sq, skv, max_seq, past_len, \
                        scale, head_sink, num_heads, smooth_softmax, local_window_size, pg); \
                    } else { \
                        gqa_paged_flash_prefill_v8x_kernel<BKV_, ND_, HB_, D, false> \
                        <<<grid, 32 * ND_ * HB_, smem, stream>>>( \
                        Q, Kcache, Vcache, O, B, Hq, G, sq, skv, max_seq, past_len, \
                        scale, head_sink, num_heads, smooth_softmax, 0, pg); \
                    } \
                } else { \
                    if (local_window_size > 0) { \
                        gqa_flash_prefill_v8x_extended_kernel<BKV_, ND_, HB_, D, true, false> \
                        <<<grid,32*ND_*HB_,smem,stream>>>(Q,Kcache,Vcache,O,B,Hq,G,sq,skv,max_seq,past_len,scale,head_sink,num_heads,smooth_softmax,local_window_size,dense_slice); \
                    } else if (dense_slice.splits > 1) { \
                        gqa_flash_prefill_v8x_extended_kernel<BKV_, ND_, HB_, D, false, true> \
                        <<<grid,32*ND_*HB_,smem,stream>>>(Q,Kcache,Vcache,O,B,Hq,G,sq,skv,max_seq,past_len,scale,head_sink,num_heads,smooth_softmax,0,dense_slice); \
                    } else { \
                        gqa_flash_prefill_v8x_kernel<BKV_, ND_, HB_, D> \
                        <<<grid,32*ND_*HB_,smem,stream>>>(Q,Kcache,Vcache,O,B,Hq,G,sq,skv,max_seq,past_len,scale,head_sink,num_heads,smooth_softmax); \
                    } \
                } \
            } while (0)
    #define V8X_LAYOUT(BKV_)                                                    \
        do {                                                                    \
            if      (layout == 22) LAUNCH_V8X(BKV_, 2, 2);                      \
            else if (layout == 23) LAUNCH_V8X(BKV_, 2, 3);                      \
            else if (layout == 24) LAUNCH_V8X(BKV_, 2, 4);                      \
            else if (layout == 41) LAUNCH_V8X(BKV_, 4, 1);                      \
            else if (layout == 42) LAUNCH_V8X(BKV_, 4, 2);                      \
            else if constexpr (D == 256) {                                     \
                if (layout == 26) LAUNCH_V8X(BKV_, 2, 6);                       \
                else              LAUNCH_V8X(BKV_, 2, 1);                       \
            }                                                                   \
            else                   LAUNCH_V8X(BKV_, 2, 1);                      \
        } while (0)
    if (cfg.bkv == 32) V8X_LAYOUT(32);
    else               V8X_LAYOUT(16);
    #undef V8X_LAYOUT
    #undef LAUNCH_V8X
}

// Online autotune: kWarmup launches cycling the candidates, one timed probe
// launch per candidate, then kRounds timed batches per candidate, min over
// rounds. A batch is kIters launches, cut down for long kernels to about
// kBatchMs of work: a long prompt has up to 36 candidates and would otherwise
// spend minutes tuning, while a short one keeps the full batch the event timer
// needs. Returns the index of the fastest. Callers launch without the sink: it
// is one FMA per row in the epilogue, so it cannot change the winner. The
// window is passed through, because it changes how many KV tiles a block
// walks.
template <typename LaunchFn, typename NameFn>
static int tunePrefillCandidates(hipStream_t stream, int nc, LaunchFn&& launch,
                                 NameFn&& name, int d, int sq, int skv)
{
    if (nc <= 1) return 0;
    constexpr int kWarmup = 30, kRounds = 4, kIters = 30;
    constexpr float kBatchMs = 25.0f;
    for (int w = 0; w < kWarmup; ++w) launch(w % nc);
    (void)hipDeviceSynchronize();

    hipEvent_t ev0, ev1;
    (void)hipEventCreate(&ev0);
    (void)hipEventCreate(&ev1);
    std::vector<int> iters(nc, kIters);
    for (int idx = 0; idx < nc; ++idx) {
        (void)hipEventRecord(ev0, stream);
        launch(idx);
        (void)hipEventRecord(ev1, stream);
        (void)hipEventSynchronize(ev1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, ev0, ev1);
        if (ms > 0.0f)
            iters[idx] = std::max(1, std::min(kIters, static_cast<int>(kBatchMs / ms)));
    }
    std::vector<float> best_ms(nc, 1.0e30f);
    for (int r = 0; r < kRounds; ++r) {
        for (int idx = 0; idx < nc; ++idx) {
            launch(idx);
            (void)hipEventRecord(ev0, stream);
            for (int i = 0; i < iters[idx]; ++i) launch(idx);
            (void)hipEventRecord(ev1, stream);
            (void)hipEventSynchronize(ev1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, ev0, ev1);
            ms /= iters[idx];
            if (ms < best_ms[idx]) best_ms[idx] = ms;
        }
    }
    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);

    if (envPrefillTuneDebug()) {
        for (int i = 0; i < nc; ++i)
            fprintf(stderr, "[prefill-tune] d=%d sq=%d skv=%d %-26s : %.5f ms/call\n",
                    d, sq, skv, name(i).c_str(), best_ms[i]);
    }
    int best = 0;
    for (int i = 1; i < nc; ++i) if (best_ms[i] < best_ms[best]) best = i;
    return best;
}

// A short kernel can finish before the host has submitted the next launch.
// Queue each timed batch behind the same bounded coherent hold used by the
// native timing path, then release it before waiting for the stop event. This
// excludes host submission gaps without changing the candidate set/statistic.
__global__ void paged_prefill_tune_hold(const volatile int* release) {
  for (int spin = 0; spin < (1 << 16) && *release == 0; ++spin)
    __builtin_amdgcn_s_sleep(127);
}

class PagedPrefillTuneBatchGate {
 public:
  explicit PagedPrefillTuneBatchGate(hipStream_t stream) : stream_(stream) {
    void* host = nullptr;
    if (hipHostMalloc(&host, sizeof(int),
                      hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess)
      return;
    void* device = nullptr;
    if (hipHostGetDevicePointer(&device, host, 0) != hipSuccess) {
      (void)hipHostFree(host);
      return;
    }
    host_ = static_cast<int*>(host);
    device_ = static_cast<const int*>(device);
    *host_ = 1;
  }
  ~PagedPrefillTuneBatchGate() {
    if (!host_) return;
    open();
    (void)hipStreamSynchronize(stream_);
    (void)hipHostFree(const_cast<int*>(host_));
  }
  PagedPrefillTuneBatchGate(const PagedPrefillTuneBatchGate&) = delete;
  PagedPrefillTuneBatchGate& operator=(const PagedPrefillTuneBatchGate&) = delete;
  void close() {
    if (!host_) return;
    *host_ = 0;
    paged_prefill_tune_hold<<<1, 1, 0, stream_>>>(device_);
  }
  void open() { if (host_) *host_ = 1; }
  bool available() const { return host_ != nullptr; }
 private:
  hipStream_t stream_;
  volatile int* host_ = nullptr;
  const int* device_ = nullptr;
};

// Queue bounded timed batches before releasing the stream hold. A lone
// positive low timestamp can still understate a short batch, so compare the
// median of four complete rounds instead of its minimum. Keep every valid
// sample, including slow ones. Nonpositive/nonfinite event durations require
// fresh event resources, as in the native timing path; retries are bounded.
// prune_ratio > 0 (Page only) drops candidates whose single probe exceeds that
// multiple of the fastest probe before the median rounds, and warmup < 0 runs
// one launch per candidate instead of the fixed warm-up. Dense uses the
// unchanged tunePrefillCandidates implementation above.
template <typename LaunchFn, typename NameFn>
static int tunePagedPrefillCandidates(hipStream_t stream, int nc, LaunchFn&& launch,
                                 NameFn&& name, int d, int sq, int skv,
                                 float prune_ratio = 0.0f, int warmup = 30)
{
    if (nc <= 1) return 0;
    constexpr int kRounds = 4, kIters = 30;
    const int kWarmup = warmup < 0 ? nc : warmup;
    constexpr int kInvalidRetries = 2;
    constexpr float kBatchMs = 25.0f;
    for (int w = 0; w < kWarmup; ++w) launch(w % nc);
    (void)hipDeviceSynchronize();

    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    auto destroyEvents = [&]() {
        if (ev0) (void)hipEventDestroy(ev0);
        if (ev1) (void)hipEventDestroy(ev1);
        ev0 = ev1 = nullptr;
    };
    auto renewEvents = [&]() {
        destroyEvents();
        if (hipEventCreate(&ev0) != hipSuccess ||
            hipEventCreate(&ev1) != hipSuccess) {
            destroyEvents();
            return false;
        }
        return true;
    };
    if (!renewEvents()) return -1;
    PagedPrefillTuneBatchGate gate(stream);
    int invalid = 0;
    auto measure = [&](int idx, int count, float& ms) {
        for (int retry = 0; retry <= kInvalidRetries; ++retry) {
            if (!ev0 || !ev1) return false;
            gate.close();
            const hipError_t start = hipEventRecord(ev0, stream);
            for (int i = 0; i < count; ++i) launch(idx);
            const hipError_t stop = hipEventRecord(ev1, stream);
            gate.open();
            const hipError_t waited = hipEventSynchronize(ev1);
            const hipError_t elapsed = hipEventElapsedTime(&ms, ev0, ev1);
            if (start != hipSuccess || stop != hipSuccess ||
                waited != hipSuccess || elapsed != hipSuccess) return false;
            if (ms > 0.0f && std::isfinite(ms)) return true;
            ++invalid;
            (void)hipStreamSynchronize(stream);
            if (!renewEvents()) return false;
        }
        return false;
    };
    std::vector<int> iters(nc, kIters);
    std::vector<float> probe(nc, 0.0f);
    for (int idx = 0; idx < nc; ++idx) {
        float ms = 0.0f;
        if (measure(idx, 1, ms)) {
            iters[idx] = std::max(1, std::min(kIters, static_cast<int>(kBatchMs / ms)));
            probe[idx] = ms;
        }
    }
    std::vector<bool> raced(nc, true);
    if (prune_ratio > 0.0f) {
        float best_probe = 0.0f;
        for (float ms : probe) if (ms > 0.0f && (best_probe == 0.0f || ms < best_probe)) best_probe = ms;
        if (best_probe > 0.0f)
            for (int idx = 0; idx < nc; ++idx)
                raced[idx] = probe[idx] > 0.0f && probe[idx] <= prune_ratio * best_probe;
    }
    std::vector<std::vector<float>> samples(nc);
    for (auto& row : samples) row.reserve(kRounds);
    for (int r = 0; r < kRounds; ++r) {
        for (int idx = 0; idx < nc; ++idx) {
            if (!raced[idx]) continue;
            launch(idx);
            float ms = 0.0f;
            if (measure(idx, iters[idx], ms)) samples[idx].push_back(ms / iters[idx]);
        }
    }
    destroyEvents();

    std::vector<float> median_ms(nc, 1.0e30f);
    for (int idx = 0; idx < nc; ++idx) {
        // Incomplete timing cannot become a cached winner. The caller retains
        // its existing fallback if no candidate has four valid rounds.
        if (samples[idx].size() != kRounds) continue;
        auto sorted = samples[idx];
        std::sort(sorted.begin(), sorted.end());
        median_ms[idx] = sorted[kRounds / 2];
    }
    if (envPrefillTuneDebug()) {
        fprintf(stderr, "[prefill-tune] submission=%s statistic=median invalid=%d\n",
                gate.available() ? "queued" : "direct", invalid);
        for (int idx = 0; idx < nc; ++idx) {
            fprintf(stderr, "[prefill-tune] d=%d sq=%d skv=%d %-26s : %.9g ms/call rounds=",
                    d, sq, skv, name(idx).c_str(), median_ms[idx]);
            for (size_t r = 0; r < samples[idx].size(); ++r)
                fprintf(stderr, "%s%.9g", r ? "," : "", samples[idx][r]);
            if (prune_ratio > 0.0f)
                fprintf(stderr, " probe=%.9g raced=%d", probe[idx], int(raced[idx]));
            fprintf(stderr, "\n");
        }
    }
    int best = -1;
    for (int idx = 0; idx < nc; ++idx)
        if (median_ms[idx] < 1.0e30f &&
            (best < 0 || median_ms[idx] < median_ms[best])) best = idx;
    return best;
}

static std::string prefillV6xName(const PrefillV6xCfg& c) {
    char buf[64];
    snprintf(buf, sizeof(buf), "v6x hb%d qw%d mt%d bkv%d", c.hb, c.qw, c.mt, c.bkv);
    return buf;
}
static std::string prefillV8xName(const PrefillV8xCfg& c) {
    char buf[64];
    snprintf(buf, sizeof(buf), "v8x nd%d hb%d bkv%d", c.nd, c.hb, c.bkv);
    return buf;
}

// Tuned configs, keyed per (d, sq, skv bucket, Hq, G, window, key bias). skv
// is bucketed by power of two, not exact: keying on the exact length re-tunes
// on every call of a loop that grows its context (a speculative verify pass at
// sq=k+1 re-tuned once per generated token). The window belongs in the key: it
// caps how many KV tiles a block walks, a different work profile. A key bias
// selects the HAS_KB instantiation, which times differently.
static std::mutex g_prefill_cfg_mutex;
static std::unordered_map<std::string, PrefillV6xCfg> g_v6x_cfg_cache;
static std::unordered_map<std::string, PrefillV8xCfg> g_v8x_cfg_cache;

static std::string prefillTuneKey(int d, int sq, int skv, int Hq, int G, int window,
                                  bool has_key_bias) {
    return std::to_string(d) + "_" + std::to_string(sq) + "_b" +
           std::to_string(skvLog2Bucket(skv)) + "_" + std::to_string(Hq) + "_" +
           std::to_string(G) + "_w" + std::to_string(window > 0 ? window : 0) +
           (has_key_bias ? "_kb" : "");
}

// Self-tuning launch: v6x at d64 / d96 / d128, v8x at d256 (no window).
// Returns -1 for a shape neither kernel is built for, so the caller can fall
// back.
static int prefillTunedRun(
    hipStream_t stream,
    const _Float16* Q, const _Float16* Kcache, const _Float16* Vcache,
    _Float16* O, int B, int Hq, int G, int sq, int skv, int d, int max_seq,
    int past_len, float scale,
    const _Float16* head_sink, int num_heads, int smooth_softmax,
    int local_window_size, const _Float16* key_bias, int key_bias_stride)
{
    if (key_bias != nullptr && d != 128) return -1;
    const std::string key =
        prefillTuneKey(d, sq, skv, Hq, G, local_window_size, key_bias != nullptr);
    if (d == 256) {
        if (local_window_size > 0 || key_bias != nullptr) return -1;
        PrefillV8xCfg cands[kPrefillV8xMaxCandidates];
        const int nc = prefillV8xCandidates(d, Hq, G, cands);
        if (nc == 0) return -1;
        PrefillV8xCfg cfg;
        {
            std::lock_guard<std::mutex> lk(g_prefill_cfg_mutex);
            auto it = g_v8x_cfg_cache.find(key);
            if (it != g_v8x_cfg_cache.end()) {
                cfg = it->second;
            } else {
                const int best = tunePrefillCandidates(
                    stream, nc,
                    [&](int i) {
                        dispatchPrefillV8x(cands[i], stream, Q, Kcache, Vcache, O, B, Hq,
                                           G, sq, skv, max_seq, past_len, scale,
                                           nullptr, Hq, 0);
                    },
                    [&](int i) { return prefillV8xName(cands[i]); }, d, sq, skv);
                cfg = cands[best];
                g_v8x_cfg_cache[key] = cfg;
            }
        }
        dispatchPrefillV8x(cfg, stream, Q, Kcache, Vcache, O, B, Hq, G, sq, skv,
                           max_seq, past_len, scale, head_sink, num_heads, smooth_softmax);
        return 0;
    }
    PrefillV6xCfg cands[kPrefillV6xMaxCandidates];
    const int nc = prefillV6xCandidates(d, Hq, G, local_window_size, cands);
    if (nc == 0) return -1;
    PrefillV6xCfg cfg;
    {
        std::lock_guard<std::mutex> lk(g_prefill_cfg_mutex);
        auto it = g_v6x_cfg_cache.find(key);
        if (it != g_v6x_cfg_cache.end()) {
            cfg = it->second;
        } else {
            const int best = tunePrefillCandidates(
                stream, nc,
                [&](int i) {
                    dispatchPrefillV6x(cands[i], d, stream, Q, Kcache, Vcache, O, B, Hq, G,
                                       sq, skv, max_seq, past_len, scale, nullptr, Hq, 0,
                                       local_window_size, key_bias, key_bias_stride);
                },
                [&](int i) { return prefillV6xName(cands[i]); }, d, sq, skv);
            cfg = cands[best];
            g_v6x_cfg_cache[key] = cfg;
        }
    }
    dispatchPrefillV6x(cfg, d, stream, Q, Kcache, Vcache, O, B, Hq, G, sq, skv, max_seq,
                       past_len, scale, head_sink, num_heads, smooth_softmax,
                       local_window_size, key_bias, key_bias_stride);
    return 0;
}

}  // namespace (fused prefill v6x/v8x)


// Unified fused flash-prefill entry, tuned online on first use per shape: v6x
// at d64, d96 and d128, v8x at d256. The runtime only has to call this one
// symbol for any eligible (fp16, causal, GQA) prefill and gets the right
// kernel. Returns -1 for unsupported head dims so the caller can fall back.
extern "C" int hip_gqa_flash_prefill_v2(
    void* stream_ptr,
    const void* Q, const void* Kcache, const void* Vcache, void* O,
    int B, int Hq, int G, int sq, int skv, int d, int max_seq, int past_len,
    float scale)
{
    if (d != 64 && d != 96 && d != 128 && d != 256) return -1;
    return prefillTunedRun(static_cast<hipStream_t>(stream_ptr),
                           static_cast<const _Float16*>(Q),
                           static_cast<const _Float16*>(Kcache),
                           static_cast<const _Float16*>(Vcache),
                           static_cast<_Float16*>(O), B, Hq, G, sq, skv, d,
                           max_seq, past_len, scale, nullptr, Hq, 0, 0,
                           nullptr, 0);
}

// Wide fused flash-prefill entry: adds attention sinks and the sliding window
// on top of v2. v2 stays the narrow ABI so the standalone harnesses and shim
// headers that redeclare it keep linking unchanged.
//
// Attention sinks are implemented for d == 64 and d == 96, sliding-window
// attention for d == 64, 96 and 128, and the per-key bias for d == 128 (all
// by v6x).
// Unsupported feature/head combinations return -1 rather than silently
// dropping the requested feature. key_bias is an fp16 row per batch entry,
// key_bias_stride elements apart (0 shares one row), added to every query's
// scores in the ONNX mask's units.
extern "C" int hip_gqa_flash_prefill(
    void* stream_ptr,
    const void* Q, const void* Kcache, const void* Vcache, void* O,
    int B, int Hq, int G, int sq, int skv, int d, int max_seq, int past_len,
    float scale, int local_window_size, const void* head_sink,
    int num_heads, int smooth_softmax, const void* key_bias,
    int key_bias_stride)
{
    const bool wants_sink   = (head_sink != nullptr) || (smooth_softmax != 0);
    const bool wants_window = local_window_size > 0;
    if (wants_sink && d != 64 && d != 96) return -1;
    if (wants_window && d != 64 && d != 96 && d != 128) return -1;
    if (key_bias != nullptr && d != 128) return -1;
    if (d != 64 && d != 96 && d != 128 && d != 256) return -1;
    (void)hipGetLastError();
    if (prefillTunedRun(static_cast<hipStream_t>(stream_ptr),
                        static_cast<const _Float16*>(Q),
                        static_cast<const _Float16*>(Kcache),
                        static_cast<const _Float16*>(Vcache),
                        static_cast<_Float16*>(O), B, Hq, G, sq, skv, d,
                        max_seq, past_len, scale,
                        static_cast<const _Float16*>(head_sink), num_heads,
                        smooth_softmax, local_window_size,
                        static_cast<const _Float16*>(key_bias),
                        key_bias_stride) != 0)
        return -1;
    return hipGetLastError();
}

// Lookup-only prefill entry. Unlike v2, every launch parameter comes from a
// runtime-validated offline LUT or deterministic heuristic, so this path never
// enters the online tuner. A config the kernels are not built for returns -1.
extern "C" int hip_gqa_flash_prefill_v3_configured(
    void* stream_ptr,
    const void* Q, const void* Kcache, const void* Vcache, void* O,
    int B, int Hq, int G, int sq, int skv, int d, int max_seq, int past_len,
    float scale, int local_window_size, const void* head_sink,
    int num_heads, int smooth_softmax,
    int hb, int qw, int mt, int bkv, int nd,
    const void* key_bias, int key_bias_stride)
{
    const bool wants_sink = head_sink != nullptr || smooth_softmax != 0;
    const bool wants_window = local_window_size > 0;
    if (wants_sink && d != 64 && d != 96) return -1;
    if (wants_window && d != 64 && d != 96 && d != 128) return -1;
    if (key_bias != nullptr && d != 128) return -1;

    hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
    const _Float16* Q_ptr = static_cast<const _Float16*>(Q);
    const _Float16* K_ptr = static_cast<const _Float16*>(Kcache);
    const _Float16* V_ptr = static_cast<const _Float16*>(Vcache);
    _Float16* O_ptr = static_cast<_Float16*>(O);

    if (d == 64 || d == 96 || d == 128) {
        // Tables measured before M_TILES=2 BKV=64 stopped being built on gfx11
        // name it; the same blocks at BKV=32 are the nearest config that is.
        const bool mt2_bkv64_gone = mt == 2 && bkv == 64 && !prefillV6xMt2Bkv64Built(hb * qw);
        const PrefillV6xCfg cfg{hb, qw, mt, mt2_bkv64_gone ? 32 : bkv};
        if (!prefillV6xBuilt(d, Hq, G, local_window_size, cfg)) return -1;
        (void)hipGetLastError();
        dispatchPrefillV6x(cfg, d, stream, Q_ptr, K_ptr, V_ptr, O_ptr, B, Hq, G, sq,
                           skv, max_seq, past_len, scale,
                           static_cast<const _Float16*>(head_sink), num_heads,
                           smooth_softmax, local_window_size,
                           static_cast<const _Float16*>(key_bias), key_bias_stride);
        return hipGetLastError();
    }
    if (d == 256) {
        const PrefillV8xCfg cfg{nd, hb, bkv};
        if (!prefillV8xBuilt(d, Hq, G, cfg)) return -1;
        (void)hipGetLastError();
        dispatchPrefillV8x(cfg, stream, Q_ptr, K_ptr, V_ptr, O_ptr, B, Hq, G, sq, skv,
                           max_seq, past_len, scale,
                           static_cast<const _Float16*>(head_sink), num_heads,
                           smooth_softmax);
        return hipGetLastError();
    }
    return -1;
}

//===----------------------------------------------------------------------===//
extern "C" int hip_gqa_prefill_workspace_size_v2(int B,int H,int d,int sq,
    int capacity,int window,size_t *bytes) {
  if(!bytes||B<1||H<1||d!=256||sq<1||capacity<sq||
      uint64_t(B)*sq>uint64_t(INT32_MAX))return -1;
  const int splits=gqa_prefill_slices(capacity,uint64_t(B)*sq,H,d,window,nullptr);
  *bytes=splits>1?size_t(B)*sq*H*(d+2)*sizeof(float)*splits:0;
  return 0;
}
extern "C" int hip_gqa_flash_prefill_configured_v2(void *stream_ptr,
    const void *Q,const void *K,const void *V,void *O,void *workspace,size_t workspace_bytes,
    int B,int H,int G,int sq,int skv,int d,int capacity,int past,float scale,
    int window,const hip_gqa_prefill_config_v2 *config,size_t config_size) {
  if(!config||config_size!=sizeof(*config)||d!=256||B<1||H<1||G<1||H%G||
      sq<2||sq>INT32_MAX-15||skv<1||capacity<skv||past<0||int64_t(past)+sq>skv||
      !Q||!K||!V||!O||!std::isfinite(scale)||scale<=0||config->qw||config->mt||
      (config->sliced!=0&&config->sliced!=1)||
      (reinterpret_cast<uintptr_t>(Q)|reinterpret_cast<uintptr_t>(K)|reinterpret_cast<uintptr_t>(V))%16)
    return -1;
  const PrefillV8xCfg cfg{config->nd,config->hb,config->bkv};
  if(!prefillV8xBuilt(d,H,G,cfg))return -1;
  GqaPrefillSliceArgs slice;
  if(config->sliced) {
    int keys=0;
    const int splits=gqa_prefill_slices(capacity,uint64_t(B)*sq,H,d,window,&keys);
    size_t bytes=0;
    if(splits<=1||hip_gqa_prefill_workspace_size_v2(B,H,d,sq,capacity,window,&bytes)||
        !workspace||workspace_bytes<bytes||reinterpret_cast<uintptr_t>(workspace)%16)return -1;
    slice={static_cast<float*>(workspace),splits,keys};
  }
  if(uint64_t(B)*H*((uint64_t(sq)+15)/16)*slice.splits>uint64_t(INT32_MAX))return -1;
  auto stream=static_cast<hipStream_t>(stream_ptr);
  (void)hipGetLastError();
  dispatchPrefillV8x(cfg,stream,static_cast<const _Float16*>(Q),
      static_cast<const _Float16*>(K),static_cast<const _Float16*>(V),
      static_cast<_Float16*>(O),B,H,G,sq,skv,capacity,past,scale,nullptr,H,0,
      window,true,{},slice);
  if(slice.splits>1)gqa_dense_prefill_slice_reduce<256><<<dim3(B*sq,H),256,0,stream>>>(
      static_cast<__half*>(O),H,sq,skv,past,slice);
  return hipGetLastError();
}
static std::unordered_map<std::string,hip_gqa_prefill_config_v2> g_prefill_v2_cache;
static std::mutex g_prefill_v2_mutex;
extern "C" int hip_gqa_flash_prefill_online_v2(void *stream_ptr,
    const void *Q,const void *K,const void *V,void *O,void *workspace,size_t workspace_bytes,
    int B,int H,int G,int sq,int skv,int d,int capacity,int past,float scale,
    int window,hip_gqa_prefill_config_v2 *selected,size_t selected_size) {
  if(!selected||selected_size!=sizeof(*selected)||d!=256)return -1;
  PrefillV8xCfg common[kPrefillV8xMaxCandidates];
  const int count=prefillV8xCandidates(d,H,G,common);
  if(!count)return -1;
  const int splits=gqa_prefill_slices(capacity,uint64_t(std::max(B,0))*std::max(sq,0),H,d,window,nullptr);
  std::vector<hip_gqa_prefill_config_v2> configs;
  for(int mode=0;mode<(splits>1 && skv>kPagedPrefillSliceKeys?2:1);++mode)
    for(int i=0;i<count;++i)configs.push_back({common[i].hb,0,0,common[i].bkv,common[i].nd,mode});
  int device = -1;
  if (hipGetDevice(&device) != hipSuccess) return -1;
  const std::string key=prefillTuneKey(d,sq,skv,H,G,window,false)+
      "_capacity"+std::to_string(capacity)+"_batch"+std::to_string(B)+
      "_device"+std::to_string(device)+"_past"+std::to_string(past);
  auto launch=[&](const hip_gqa_prefill_config_v2 &c) {
    return hip_gqa_flash_prefill_configured_v2(stream_ptr,Q,K,V,O,workspace,workspace_bytes,
        B,H,G,sq,skv,d,capacity,past,scale,window,&c,sizeof(c));
  };
  std::lock_guard<std::mutex> lock(g_prefill_v2_mutex);
  const auto found=g_prefill_v2_cache.find(key);
  if(found!=g_prefill_v2_cache.end())*selected=found->second;
  else {
    int error=0;
    const int best=tunePrefillCandidates(static_cast<hipStream_t>(stream_ptr),int(configs.size()),
        [&](int i){const int rc=launch(configs[i]);if(rc&&!error)error=rc;},
        [&](int i){return prefillV8xName({configs[i].nd,configs[i].hb,configs[i].bkv})+
          " sliced"+std::to_string(configs[i].sliced);},d,sq,skv);
    if(error||best<0)return error?error:-1;
    *selected=configs[best];g_prefill_v2_cache.emplace(key,*selected);
  }
  return launch(*selected);
}

// Legacy decode kernel (folded in from the retired gqa_kernel_legacy.hip).
//
// The production decode path is hip_gqa_flash_decode above; it is the SINGLE
// decode kernel the runtime dispatches for every fp16 causal GQA/MHA decode --
// sliding window and head sink folded in, split count autotuned per shape.
// This one retired entry backs gqa.cpp::gqa_forward_hipblaslt (the decomposed
// fallback) for the only decode case v2 does not template:
//   * hip_gqa_fused_decode : one-block-per-(batch,head_q), d in {64,128,256},
//                            arbitrary HpG -- the general odd-geometry decode
//                            the fallback uses. It carries neither window nor
//                            sink; those cases route to the decomposed pipeline.
// The kernel carries a legacy_ prefix so it coexists with the v2 decode kernels
// above; it reuses this TU's WAVE_SIZE / LOG2E / GQA_RETURN_LAUNCH_STATUS.
//===----------------------------------------------------------------------===//

// Fused GQA decode (sq == 1, d in {64,128,256}). One block per (batch,head_q),
// D threads; LDS-tiles TILE=8 KV rows to drive memory-level parallelism.
template <int D>
__global__ void __launch_bounds__(D)
legacy_fused_gqa_decode_kernel(
    const __half* __restrict__ Q_roped,
    const __half* __restrict__ Kcache,
    const __half* __restrict__ Vcache,
    __half* __restrict__ O,
    int H, int G, int d, int skv, int max_seq,
    float scale,
    const int* __restrict__ seqlens_k)
{
    constexpr int NUM_WAVES = D / WAVE_SIZE;
    constexpr int TILE = 8;

    const int head_q  = __builtin_amdgcn_readfirstlane(blockIdx.x % H);
    const int batch   = __builtin_amdgcn_readfirstlane(blockIdx.x / H);
    const int head_kv = __builtin_amdgcn_readfirstlane(head_q / (H / G));
    const int tid     = threadIdx.x;
    const int wave_id = tid / WAVE_SIZE;
    const int lane_id = tid % WAVE_SIZE;

    const int raw_skv = seqlens_k
        ? __builtin_amdgcn_readfirstlane(seqlens_k[batch] + 1) : skv;
    const int clamp_hi = raw_skv < max_seq ? raw_skv : max_seq;
    const int eff_skv = clamp_hi > 0 ? clamp_hi : 0;

    __shared__ float smem[NUM_WAVES];
    __shared__ _Float16 K_tile[TILE * D];
    __shared__ _Float16 V_tile[TILE * D];

    const float scale_log2e = scale * LOG2E;

    const float Q_val = __half2float(Q_roped[(batch * H + head_q) * d + tid]);

    const size_t kv_base = (size_t)__builtin_amdgcn_readfirstlane(
        (unsigned)((batch * G + head_kv) * max_seq)) * d;

    float m = -INFINITY;
    float l = 0.0f;
    float O_acc = 0.0f;

    for (int t_base = 0; t_base < eff_skv; t_base += TILE) {
        const int tile_n = (t_base + TILE <= eff_skv) ? TILE : (eff_skv - t_base);

        #pragma unroll
        for (int i = 0; i < TILE; ++i) {
            if (i < tile_n) {
                K_tile[i * D + tid] = Kcache[kv_base + (size_t)(t_base + i) * d + tid];
                V_tile[i * D + tid] = Vcache[kv_base + (size_t)(t_base + i) * d + tid];
            }
        }

        for (int t_off = 0; t_off < tile_n; ++t_off) {
            float dot = Q_val * __half2float(K_tile[t_off * D + tid]);

#pragma unroll
            for (int offset = WAVE_SIZE >> 1; offset > 0; offset >>= 1)
                dot += __shfl_xor(dot, offset);

            if (lane_id == 0)
                smem[wave_id] = dot;
            __syncthreads();

            float score = 0.0f;
            for (int w = 0; w < NUM_WAVES; ++w)
                score += smem[w];
            score *= scale_log2e;

            __syncthreads();

            float m_new = fmaxf(m, score);
            float correction = exp2f(m - m_new);
            float p = exp2f(score - m_new);
            l = correction * l + p;

            float V_val = __half2float(V_tile[t_off * D + tid]);
            O_acc = correction * O_acc + p * V_val;
            m = m_new;
        }
    }

    O_acc /= fmaxf(l, 1e-6f);
    O[(batch * H + head_q) * d + tid] = __float2half(O_acc);
}

extern "C" int hip_gqa_fused_decode(
    void* stream_ptr, const void* Q, const void* Kcache, const void* Vcache,
    void* O, int B, int H, int G, int d, int skv, int max_seq,
    float scale, const void* seqlens_k) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  dim3 grid(B * H, 1);
  const __half* hQ = static_cast<const __half*>(Q);
  const __half* hK = static_cast<const __half*>(Kcache);
  const __half* hV = static_cast<const __half*>(Vcache);
  __half* hO = static_cast<__half*>(O);
  const int* iSeqlensK = static_cast<const int*>(seqlens_k);
  (void)hipGetLastError();  // clear stale error for correct attribution
  switch (d) {
    case 64:
      legacy_fused_gqa_decode_kernel<64><<<grid, 64, 0, stream>>>(
          hQ, hK, hV, hO, H, G, d, skv, max_seq, scale, iSeqlensK);
      break;
    case 128:
      legacy_fused_gqa_decode_kernel<128><<<grid, 128, 0, stream>>>(
          hQ, hK, hV, hO, H, G, d, skv, max_seq, scale, iSeqlensK);
      break;
    case 256:
      legacy_fused_gqa_decode_kernel<256><<<grid, 256, 0, stream>>>(
          hQ, hK, hV, hO, H, G, d, skv, max_seq, scale, iSeqlensK);
      break;
    default:
      fprintf(stderr, "hip_gqa_fused_decode: unsupported d=%d "
              "(must be 64, 128, or 256)\n", d);
      return -1;
  }
  GQA_RETURN_LAUNCH_STATUS();
}

// Large heads have a long scalar softmax dependency chain. Split keys over
// sixteen independent 16-lane groups and reuse each register K/V row across
// HB query heads. The usual GQA partial layout/reducer, page view and guard
// stay shared; the dense entries and the original Page scalar configs remain.
template <int D>
__device__ __forceinline__ void gqa_decode_load_dims(const __half *src,
                                                   float (&out)[D / 16]) {
  constexpr int words = D / 32;
  const auto *vectors = reinterpret_cast<const uint4 *>(src);
#pragma unroll
  for (int block = 0; block < words / 4; ++block) {
    const uint4 v = vectors[block];
    const uint32_t packed[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(__builtin_bit_cast(__half2, packed[j]));
      out[block * 8 + 2 * j] = f.x;
      out[block * 8 + 2 * j + 1] = f.y;
    }
  }
}

template <int D, int HB>
__global__ void __launch_bounds__(256) gqa_paged_decode_grouped_kernel(
    const __half *q, const __half *k, const __half *v, float *partial,
    int H, int G, float scale, int window, int splits, GqaPagedArgs pg) {
  static_assert(D == 256, "grouped decode uses one output element per thread");
  constexpr int lanes = 16, groups = 16, dims = D / lanes;
  const int blocks_per_kv = (H / G) / HB;
  const int blocks_per_batch = G * blocks_per_kv;
  const int batch = __builtin_amdgcn_readfirstlane(blockIdx.x / blocks_per_batch);
  const int head_block = __builtin_amdgcn_readfirstlane(blockIdx.x % blocks_per_batch);
  const int kv_head = head_block / blocks_per_kv;
  const int head0 = kv_head * (H / G) + (head_block % blocks_per_kv) * HB;
  if (!pg.active(batch)) return;
  const int split = __builtin_amdgcn_readfirstlane(blockIdx.y);
  const int stride = splits;
  const int length = __builtin_amdgcn_readfirstlane(pg.post[batch]);
  const int lo = window > 0 && length > window ? length - window : 0;
  if (pg.adaptive_decode) {
    splits = GqaPagedArgs::effective_splits(length - lo, 0, stride, pg.decode_min_splits);
    if (split >= splits) return;
  }
  const int64_t chunk = (int64_t(length - lo) + splits - 1) / splits;
  const int64_t first = int64_t(lo) + chunk * split;
  const int64_t end = first + chunk < int64_t(length) ? first + chunk : int64_t(length);
  const int tid = threadIdx.x, lane = tid % lanes, group = tid / lanes;
  const int dim0 = lane * dims;
  float query[HB][dims], acc[HB][dims], maximum[HB], denominator[HB];
#pragma unroll
  for (int h = 0; h < HB; ++h) {
    gqa_decode_load_dims<D>(q + (size_t(pg.cum[batch]) * H + head0 + h) * D + dim0, query[h]);
#pragma unroll
    for (int i = 0; i < dims; ++i) acc[h][i] = 0.f;
    maximum[h] = -INFINITY; denominator[h] = 0.f;
  }
  const float scale_log2e = scale * LOG2E;
  for (int64_t pos = first + group; pos < end; pos += groups) {
    const size_t row = pg.offset(batch, int(pos), kv_head, D) + dim0;
    float key[dims], value[dims];
    gqa_decode_load_dims<D>(k + row, key);
    gqa_decode_load_dims<D>(v + row, value);
#pragma unroll
    for (int h = 0; h < HB; ++h) {
      float score = 0.f;
#pragma unroll
      for (int i = 0; i < dims; i += 2)
        score += query[h][i] * key[i] + query[h][i + 1] * key[i + 1];
#pragma unroll
      for (int offset = lanes / 2; offset; offset /= 2)
        score += __shfl_xor(score, offset, lanes);
      score *= scale_log2e;
      const float next = fmaxf(maximum[h], score);
      const float correction = exp2f(maximum[h] - next);
      const float weight = exp2f(score - next);
      denominator[h] = correction * denominator[h] + weight;
#pragma unroll
      for (int i = 0; i < dims; ++i)
        acc[h][i] = correction * acc[h][i] + weight * value[i];
      maximum[h] = next;
    }
  }
  __shared__ float values[HB * groups * D];
  __shared__ float maxima[HB * groups], denominators[HB * groups];
#pragma unroll
  for (int h = 0; h < HB; ++h) {
#pragma unroll
    for (int i = 0; i < dims; ++i)
      values[(h * groups + group) * D + dim0 + i] = acc[h][i];
    if (!lane) {maxima[h * groups + group] = maximum[h]; denominators[h * groups + group] = denominator[h];}
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < HB; ++h) {
    float m = -INFINITY, l = 0.f, value = 0.f;
    for (int g = 0; g < groups; ++g) m = fmaxf(m, maxima[h * groups + g]);
    if (isfinite(m)) {
      for (int g = 0; g < groups; ++g) {
        const float gm = maxima[h * groups + g];
        if (isfinite(gm)) {
          const float correction = exp2f(gm - m);
          l += correction * denominators[h * groups + g];
          value += correction * values[(h * groups + g) * D + tid];
        }
      }
    }
    float *dst = partial + flash_decode_partial_offset(batch, head0 + h, split, H, stride, D);
    if (!tid) {dst[0] = m; dst[1] = l;}
    dst[2 + tid] = value;
  }
}

// Page-only streaming decode (decode configs with mt == 1). One 256-thread
// block covers HB query heads of one KV head (the whole GQA group when it
// fits), so each K/V byte of a split is read once per block. Each lane holds 8
// dims (one 16-byte load per K and per V row); D128 uses 16-lane key groups,
// D256 full-wave key groups. Keys are walked in STEP = groups * U steps and
// the next step's K/V rows are loaded into registers while the current step
// is scored (no LDS staging or per-step barrier in the KV loop). When a page
// holds whole key groups, a wave-uniform page id is read ahead of its K/V
// loads. This is one lookup per step, not a persistent page-table cache.
// The split count is the grid's y extent (any value up
// to kPagedDecodeSplits); every split writes a partial, the neutral one when
// empty, so the standard reducer merges a fixed split count.
template <int LANES>
__device__ __forceinline__ float paged_stream_lane_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
  v += d96_row_xor<8>(v);
  v += d96_row_xor<4>(v);
  v += d96_row_xor<2>(v);
  v += d96_row_xor<1>(v);
  if constexpr (LANES == 32) v += d96_swap_halves(v);
#else
#pragma unroll
  for (int offset = LANES / 2; offset; offset /= 2) v += __shfl_xor(v, offset, LANES);
#endif
  return v;
}

__device__ __forceinline__ void paged_stream_unpack(const uint4 &v, float (&out)[8]) {
  const uint32_t packed[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __half22float2(__builtin_bit_cast(__half2, packed[j]));
    out[2 * j] = f.x;
    out[2 * j + 1] = f.y;
  }
}

typedef _Float16 paged_stream_h2 __attribute__((ext_vector_type(2)));
// Exact fp16 products accumulated in fp32 (v_dot2_f32_f16 where available).
__device__ __forceinline__ float paged_stream_dot(const uint4 &a, const uint4 &b) {
  const uint32_t x[4] = {a.x, a.y, a.z, a.w}, y[4] = {b.x, b.y, b.z, b.w};
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
  float s0 = 0.f, s1 = 0.f;
  s0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(paged_stream_h2, x[0]), __builtin_bit_cast(paged_stream_h2, y[0]), s0, false);
  s1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(paged_stream_h2, x[1]), __builtin_bit_cast(paged_stream_h2, y[1]), s1, false);
  s0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(paged_stream_h2, x[2]), __builtin_bit_cast(paged_stream_h2, y[2]), s0, false);
  s1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(paged_stream_h2, x[3]), __builtin_bit_cast(paged_stream_h2, y[3]), s1, false);
  return s0 + s1;
#else
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 p = __half22float2(__builtin_bit_cast(__half2, x[j]));
    const float2 r = __half22float2(__builtin_bit_cast(__half2, y[j]));
    s += p.x * r.x + p.y * r.y;
  }
  return s;
#endif
}

// Dense production lengths are inclusive final indices (past at decode),
// while Page post lengths count keys. Clamp before addition/narrowing.
struct GqaDenseStreamArgs {
  static constexpr bool stream_paged = false;
  const int32_t* lengths;
  int capacity, skv;
  __device__ __forceinline__ int stream_length(int b) const {
    const int64_t n = lengths ? int64_t(lengths[b]) + 1 : int64_t(skv);
    return int(n < 0 ? 0 : n > capacity ? capacity : n);
  }
  __device__ __forceinline__ bool active(int) const { return true; }
  __device__ __forceinline__ size_t stream_query_row(int b) const { return size_t(b); }
};
template <int D, int HB, int U, typename Reader>
__device__ __forceinline__ void gqa_decode_stream_body(
    const __half *__restrict__ q, const __half *__restrict__ k, const __half *__restrict__ v,
    float *__restrict__ partial, int H, int G, float scale, int window, Reader pg) {
  static_assert(D == 128 || D == 256, "8 dims per lane over a 16- or 32-lane key group");
  constexpr int DIMS = 8, LANES = D / DIMS, GROUPS = 256 / LANES, STEP = GROUPS * U;
  const int hpg = H / G;
  const int blocks_per_kv = hpg / HB;
  const int blocks_per_batch = G * blocks_per_kv;
  const int batch = __builtin_amdgcn_readfirstlane(blockIdx.x / blocks_per_batch);
  const int head_block = __builtin_amdgcn_readfirstlane(blockIdx.x % blocks_per_batch);
  const int kv_head = head_block / blocks_per_kv;
  const int head0 = kv_head * hpg + (head_block % blocks_per_kv) * HB;
  if (!pg.active(batch)) return;
  const int split = __builtin_amdgcn_readfirstlane(blockIdx.y);
  const int splits = __builtin_amdgcn_readfirstlane(gridDim.y);
  const int length = __builtin_amdgcn_readfirstlane(pg.stream_length(batch));
  const int lo = window > 0 && length > window ? length - window : 0;
  // STEP-aligned split ranges, clipped to the visible [lo, length).
  const int64_t base0 = int64_t(lo) & ~int64_t(STEP - 1);
  int64_t chunk = (int64_t(length) - base0 + splits - 1) / splits;
  chunk = (chunk + STEP - 1) / STEP * STEP;
  const int64_t sfirst = base0 + chunk * split;
  const int64_t send = sfirst + chunk < int64_t(length) ? sfirst + chunk : int64_t(length);
  const int64_t clipped_start = sfirst > lo ? sfirst : int64_t(lo);
  const int start = int(clipped_start < length ? clipped_start : int64_t(length));
  const int end = int(send);

  const int tid = threadIdx.x, lane = tid % LANES, group = tid / LANES;
  const int dim0 = lane * DIMS;
  uint4 query[HB];
  float acc[HB][DIMS], maximum[HB], denominator[HB];
  const float scale_log2e = scale * LOG2E;
#pragma unroll
  for (int h = 0; h < HB; ++h) {
    query[h] = *reinterpret_cast<const uint4 *>(q + (pg.stream_query_row(batch) * H + head0 + h) * D + dim0);
#pragma unroll
    for (int i = 0; i < DIMS; ++i) acc[h][i] = 0.f;
    maximum[h] = -INFINITY; denominator[h] = 0.f;
  }

  // Scores one step of U key rows per group into the running softmax state.
  auto consume = [&](unsigned base, const uint4 (&kc)[U], const uint4 (&vc)[U]) {
    float score[U][HB];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int h = 0; h < HB; ++h) score[u][h] = paged_stream_dot(query[h], kc[u]);
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const unsigned pos = base + u * GROUPS + group;
      const bool visible = pos >= unsigned(start) && pos < unsigned(end);
#pragma unroll
      for (int h = 0; h < HB; ++h) {
        const float s = paged_stream_lane_sum<LANES>(score[u][h]) * scale_log2e;
        score[u][h] = visible ? s : -INFINITY;
      }
    }
    float value[U][DIMS];
#pragma unroll
    for (int u = 0; u < U; ++u) paged_stream_unpack(vc[u], value[u]);
#pragma unroll
    for (int h = 0; h < HB; ++h) {
      float top = maximum[h];
#pragma unroll
      for (int u = 0; u < U; ++u) top = fmaxf(top, score[u][h]);
      // top == -inf only while this group has seen no visible key.
      const float safe = top == -INFINITY ? 0.f : top;
      const float correction = exp2f(maximum[h] - safe);
      float weight[U];
      float l = correction * denominator[h];
#pragma unroll
      for (int u = 0; u < U; ++u) { weight[u] = exp2f(score[u][h] - safe); l += weight[u]; }
      denominator[h] = l;
#pragma unroll
      for (int i = 0; i < DIMS; ++i) {
        float a = correction * acc[h][i];
#pragma unroll
        for (int u = 0; u < U; ++u) a += weight[u] * value[u][i];
        acc[h][i] = a;
      }
      maximum[h] = top;
    }
  };

  if (start < end) {
    const unsigned first_step = unsigned(sfirst);  // STEP aligned, <= start
    // A prefetch may overshoot an int32 length by a few STEP rows. Unsigned
    // loop/index arithmetic keeps that overshoot defined; all loads clamp
    // back into [start,end) before narrowing. D <= 256 and U == 1 bound it
    // far below UINT32_MAX, including lengths near INT32_MAX.
    auto clamp_pos = [&](unsigned p) {
      return int(p < unsigned(start) ? unsigned(start) :
          p >= unsigned(end) ? unsigned(end - 1) : p);
    };
    if constexpr (!Reader::stream_paged) {
      // BHSD has one contiguous token row per KV head. Use the same
      // register ping-pong schedule and arithmetic as the Page fast reader.
      const size_t head_base = (size_t(batch) * G + kv_head) * pg.capacity * D + dim0;
      auto load = [&](unsigned base, uint4 (&kr)[U], uint4 (&vr)[U]) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const size_t off = head_base + size_t(clamp_pos(base + u * GROUPS + group)) * D;
          kr[u] = *reinterpret_cast<const uint4 *>(k + off);
          vr[u] = *reinterpret_cast<const uint4 *>(v + off);
        }
      };
      uint4 ka[U], va[U], kz[U], vz[U];
      load(first_step, ka, va);
      for (unsigned base = first_step; base < unsigned(end); base += 2 * STEP) {
        load(base + STEP, kz, vz);
        __builtin_amdgcn_sched_barrier(0);
        consume(base, ka, va);
        __builtin_amdgcn_sched_barrier(0);
        load(base + 2 * STEP, ka, va);
        __builtin_amdgcn_sched_barrier(0);
        consume(base + STEP, kz, vz);
        __builtin_amdgcn_sched_barrier(0);
      }
    } else {
    if (pg.page_shift >= 0 && pg.page_size >= GROUPS) {
      // Every key group of a group-aligned sub-step lies in one page, so its
      // page id is one wave-uniform (scalar) table read. Page ids are read a
      // step ahead and K/V rows ping-pong between two register sets: the next
      // step's rows are in flight while the current step is scored.
      const int shift = pg.page_shift, page_mask = pg.page_size - 1;
      const int32_t *table = pg.table + size_t(batch) * pg.columns;
      const size_t row_stride = size_t(pg.kv_heads) * D;
      const __half *kb = k + size_t(kv_head) * D + dim0;
      const __half *vb = v + size_t(kv_head) * D + dim0;
      auto pages = [&](unsigned base, int (&page)[U]) {
#pragma unroll
        for (int u = 0; u < U; ++u)
          page[u] = __builtin_amdgcn_readfirstlane(table[clamp_pos(base + u * GROUPS) >> shift]);
      };
      auto load = [&](unsigned base, const int (&page)[U], uint4 (&kr)[U], uint4 (&vr)[U]) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const int row = clamp_pos(base + u * GROUPS + group) & page_mask;
          const size_t off = (size_t(page[u]) * pg.page_size + row) * row_stride;
          kr[u] = *reinterpret_cast<const uint4 *>(kb + off);
          vr[u] = *reinterpret_cast<const uint4 *>(vb + off);
        }
      };
      uint4 ka[U], va[U], kz[U], vz[U];
      int pa[U], pz[U];
      pages(first_step, pa);
      load(first_step, pa, ka, va);
      pages(first_step + STEP, pz);
      // Two steps per iteration with no exit in between: a conditional exit
      // would let the compiler sink each prefetch next to its consumer. A
      // trailing step past `end` is fully masked and leaves the state as is.
      // The scheduling barriers keep each prefetch ahead of the scoring code
      // (the scheduler would otherwise sink loads next to their first use).
      for (unsigned base = first_step; base < unsigned(end); base += 2 * STEP) {
        load(base + STEP, pz, kz, vz);
        pages(base + 2 * STEP, pa);
        __builtin_amdgcn_sched_barrier(0);
        consume(base, ka, va);
        __builtin_amdgcn_sched_barrier(0);
        load(base + 2 * STEP, pa, ka, va);
        pages(base + 3 * STEP, pz);
        __builtin_amdgcn_sched_barrier(0);
        consume(base + STEP, kz, vz);
        __builtin_amdgcn_sched_barrier(0);
      }
    } else {
      for (unsigned base = first_step; base < unsigned(end); base += STEP) {
        uint4 kc[U], vc[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const size_t off = pg.offset(batch, clamp_pos(base + u * GROUPS + group), kv_head, D) + dim0;
          kc[u] = *reinterpret_cast<const uint4 *>(k + off);
          vc[u] = *reinterpret_cast<const uint4 *>(v + off);
        }
        consume(base, kc, vc);
      }
    }
    }
  }

  // Merge the key groups one head at a time through an 8 KiB LDS tile.
  __shared__ float values[GROUPS * D];
  __shared__ float maxima[HB * GROUPS], denominators[HB * GROUPS];
  if (!lane) {
#pragma unroll
    for (int h = 0; h < HB; ++h) {
      maxima[h * GROUPS + group] = maximum[h];
      denominators[h * GROUPS + group] = denominator[h];
    }
  }
#pragma unroll
  for (int h = 0; h < HB; ++h) {
    if (h) __syncthreads();
#pragma unroll
    for (int i = 0; i < DIMS; i += 4)
      *reinterpret_cast<float4 *>(&values[group * D + dim0 + i]) =
          make_float4(acc[h][i], acc[h][i + 1], acc[h][i + 2], acc[h][i + 3]);
    __syncthreads();
    for (int e = tid; e < D; e += 256) {
      float m = -INFINITY;
#pragma unroll
      for (int g = 0; g < GROUPS; ++g) m = fmaxf(m, maxima[h * GROUPS + g]);
      float l = 0.f, value = 0.f;
      if (m != -INFINITY) {
#pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
          const float c = exp2f(maxima[h * GROUPS + g] - m);
          l += c * denominators[h * GROUPS + g];
          value += c * values[g * D + e];
        }
      }
      float *dst = partial + flash_decode_partial_offset(batch, head0 + h, split, H, splits, D);
      if (!e) { dst[0] = m; dst[1] = l; }
      dst[2 + e] = value;
    }
  }
}
template <int D, int HB, int U>
__global__ void __launch_bounds__(256) gqa_paged_decode_stream_kernel(
    const __half* q, const __half* k, const __half* v, float* partial,
    int H, int G, float scale, int window, GqaPagedArgs pg) {
  gqa_decode_stream_body<D, HB, U>(q, k, v, partial, H, G, scale, window, pg);
}
template <int D, int HB, int U>
__global__ void __launch_bounds__(256) gqa_dense_decode_stream_kernel(
    const __half* q, const __half* k, const __half* v, float* partial,
    int H, int G, float scale, int window, GqaDenseStreamArgs dense) {
  gqa_decode_stream_body<D, HB, U>(q, k, v, partial, H, G, scale, window, dense);
}

template <int D, int HB, int U>
static void launchPagedStream(hipStream_t stream, const hip_paged_attention_f16_desc &d,
    const void *q, float *partial, float scale, GqaPagedArgs pg, int splits) {
  const dim3 grid(unsigned(d.batch * (d.num_heads / HB)), unsigned(splits));
  gqa_paged_decode_stream_kernel<D, HB, U><<<grid, 256, 0, stream>>>(
      static_cast<const __half *>(q), static_cast<const __half *>(d.k_pool),
      static_cast<const __half *>(d.v_pool), partial, d.num_heads, d.kv_num_heads, scale,
      d.local_window_size, pg);
}
// Head-block sizes instantiated for the streaming decode (one key row per
// group per step; the ping-pong prefetch keeps the next step in flight).
static bool pagedStreamSupported(int head_dim, int hb) {
  if (head_dim != 128 && head_dim != 256) return false;
  return hb == 1 || hb == 2 || hb == 3 || hb == 4 || hb == 6 || hb == 8;
}
template <int D>
static void dispatchPagedStream(hipStream_t stream, const hip_paged_attention_f16_desc &d,
    const void *q, float *partial, float scale, GqaPagedArgs pg, int splits, int hb) {
  switch (hb) {
    case 1: launchPagedStream<D, 1, 1>(stream, d, q, partial, scale, pg, splits); break;
    case 2: launchPagedStream<D, 2, 1>(stream, d, q, partial, scale, pg, splits); break;
    case 3: launchPagedStream<D, 3, 1>(stream, d, q, partial, scale, pg, splits); break;
    case 4: launchPagedStream<D, 4, 1>(stream, d, q, partial, scale, pg, splits); break;
    case 6: launchPagedStream<D, 6, 1>(stream, d, q, partial, scale, pg, splits); break;
    case 8: launchPagedStream<D, 8, 1>(stream, d, q, partial, scale, pg, splits); break;
  }
}

// Runtime-reported scheduling units; never substitute a physical-CU constant.
static int pagedStreamDeviceUnits() {
  // Catalog queries may alternate devices, and a failed first query must not
  // permanently suppress the optional candidates for this host thread.
  static thread_local int cached_device=-1, cached_units=0;
  int device=0;
  if(hipGetDevice(&device)!=hipSuccess) return 0;
  if(device!=cached_device) {
    hipDeviceProp_t prop{};
    if(hipGetDeviceProperties(&prop,device)!=hipSuccess || prop.multiProcessorCount<=0)
      return 0;
    cached_units=prop.multiProcessorCount;
    cached_device=device;
  }
  return cached_units;
}
// Both access policies use the same arithmetic and grid targets. The bound
// is the Page table capacity or the dense effective range, respectively.
static int streamDecodeConfigs(int B,int H,int G,int D,int64_t bound,int cap,
    hip_gqa_decode_config_v2* out) {
  if(B<1||G<1||H<1||H%G||bound<1||cap<1||(D!=128&&D!=256))return 0;
  const int hpg=H/G,groups=256/(D/8);
  int hb=0;for(int c:{8,6,4,3,2,1})if(hpg%c==0){hb=c;break;}
  const int64_t units=pagedStreamDeviceUnits(),per_split=int64_t(B)*(H/hb);
  int n=0,last=0;
  for(int64_t blocks:{(units+1)/2,units}) {
    int64_t splits=(blocks+per_split-1)/per_split;
    if(splits>cap)splits=cap;
    if(splits<=last||(splits>1&&splits*groups*2>bound))continue;
    last=int(splits);out[n++]={HIP_GQA_DECODE_STREAM,0,last,0,hb};
  }
  return n;
}
extern "C" int hip_gqa_decode_stream_candidates(int B,int H,int G,int D,int length,
    int max_splits,hip_gqa_decode_config_v2* out,int capacity) {
  hip_gqa_decode_config_v2 configs[2];
  const int cap=std::min(max_splits,kFlashDecodeMaxSplits);
  const int n=streamDecodeConfigs(B,H,G,D,length,cap,configs);
  if(!out)return n;
  if(capacity<n)return -1;
  std::copy(configs,configs+n,out);return n;
}

template <int D, int HB>
static void launchDenseStream(hipStream_t stream, const __half* q, const __half* k,
    const __half* v, float* partial, int B, int H, int G, float scale, int window,
    GqaDenseStreamArgs dense, int splits) {
  const dim3 grid(unsigned(B * (H / HB)), unsigned(splits));
  gqa_dense_decode_stream_kernel<D, HB, 1><<<grid, 256, 0, stream>>>(
      q, k, v, partial, H, G, scale, window, dense);
}
template <int D>
static void dispatchDenseStream(hipStream_t stream, const __half* q, const __half* k,
    const __half* v, float* partial, int B, int H, int G, float scale, int window,
    GqaDenseStreamArgs dense, int splits, int hb) {
#define DENSE_STREAM(HB) case HB: launchDenseStream<D, HB>(stream, q, k, v, partial, B, H, G, scale, window, dense, splits); break
  switch (hb) {
    DENSE_STREAM(1); DENSE_STREAM(2); DENSE_STREAM(3);
    DENSE_STREAM(4); DENSE_STREAM(6); DENSE_STREAM(8);
  }
#undef DENSE_STREAM
}
extern "C" int hip_gqa_flash_decode_configured_v2(
    void* stream_ptr, const void* Q, const void* K, const void* V, void* O,
    void* partial, int B, int H, int G, int d, int skv, int capacity, int max_splits,
    float scale, const void* lengths, int window, const void* sink, int smooth,
    int kv_dtype, const void* k_scale, const void* v_scale, const void* key_bias,
    int key_bias_stride, const hip_gqa_decode_config_v2* config, size_t config_size) {
  if (!config || config_size != sizeof(*config)) return -1;
  if (config->route == HIP_GQA_DECODE_LEGACY) {
    if (config->hb != 0 || (config->use_wmma != 0 && config->use_wmma != 1)) return -1;
    return hip_gqa_flash_decode_configured(stream_ptr, Q, K, V, O, partial, B, H,
        G, d, skv, capacity, max_splits, scale, lengths, window, sink, smooth,
        kv_dtype, k_scale, v_scale, config->use_wmma, config->splits, config->bkv,
        key_bias, key_bias_stride);
  }
  // New route has explicit meanings. Unsupported features use the existing
  // public/legacy entry; an explicit streaming request never changes route.
  if (config->route != HIP_GQA_DECODE_STREAM || !pagedStreamSupported(d, config->hb) ||
      B < 1 || G < 1 || H < 1 || H % G || (H / G) % config->hb || capacity < 1 ||
      skv < 1 || skv > capacity || config->splits < 1 || config->splits > max_splits ||
      config->splits > kFlashDecodeMaxSplits || config->use_wmma || config->bkv ||
      kv_dtype != HIP_KV_DTYPE_FP16 || sink || smooth || key_bias ||
      !Q || !K || !V || !O || !partial || !std::isfinite(scale) || scale <= 0 ||
      (reinterpret_cast<uintptr_t>(Q) | reinterpret_cast<uintptr_t>(K) |
       reinterpret_cast<uintptr_t>(V) | reinterpret_cast<uintptr_t>(partial)) % 16 ||
      uint64_t(B) * H > uint64_t(INT32_MAX)) return -1;
  auto stream = static_cast<hipStream_t>(stream_ptr);
  GqaDenseStreamArgs dense{static_cast<const int32_t*>(lengths), capacity, skv};
  (void)hipGetLastError();
  if (d == 128) dispatchDenseStream<128>(stream, static_cast<const __half*>(Q),
      static_cast<const __half*>(K), static_cast<const __half*>(V), static_cast<float*>(partial),
      B, H, G, scale, window, dense, config->splits, config->hb);
  else dispatchDenseStream<256>(stream, static_cast<const __half*>(Q),
      static_cast<const __half*>(K), static_cast<const __half*>(V), static_cast<float*>(partial),
      B, H, G, scale, window, dense, config->splits, config->hb);
  launchFlashDecodeReduce(stream, static_cast<const float*>(partial), static_cast<__half*>(O),
      B, H, d, nullptr, 0, config->splits);
  return hipGetLastError();
}

// Versioned online selection for the supported FP16 shared-stream class.
// Legacy tables and the established configured entry retain their meanings.
struct GqaStreamTuneKey {
  uint64_t legacy;
  int device, capacity, cap, window, has_lengths;
  bool operator==(const GqaStreamTuneKey& b) const {
    return legacy==b.legacy&&device==b.device&&capacity==b.capacity&&cap==b.cap&&
        window==b.window&&has_lengths==b.has_lengths;
  }
};
struct GqaStreamTuneHash {
  size_t operator()(const GqaStreamTuneKey& k) const {
    size_t h=std::hash<uint64_t>{}(k.legacy);
    for(int v:{k.device,k.capacity,k.cap,k.window,k.has_lengths})
      h^=std::hash<int>{}(v)+size_t(0x9e3779b9)+(h<<6)+(h>>2);
    return h;
  }
};
static std::unordered_map<GqaStreamTuneKey,hip_gqa_decode_config_v2,GqaStreamTuneHash> g_stream_decode_cache;
static std::mutex g_stream_decode_mutex;
extern "C" int hip_gqa_flash_decode_online_v2(
    void* stream_ptr,const void* Q,const void* K,const void* V,void* O,void* partial,
    int B,int H,int G,int d,int skv,int capacity,int max_splits,float scale,
    const void* lengths,int window,hip_gqa_decode_config_v2* selected,size_t size) {
  const int hpg=G>0?H/G:0;
  if(!selected||size!=sizeof(*selected)||B<1||G<1||H<1||H%G||
      (d!=128&&d!=256)||(hpg!=1&&hpg!=2&&hpg!=3&&hpg!=4&&hpg!=5&&
      hpg!=6&&hpg!=8&&hpg!=16&&!(hpg==9&&d==128))||
      capacity<1||skv<1||skv>capacity||max_splits<1||uint64_t(B)*H>uint64_t(INT32_MAX)||
      !Q||!K||!V||!O||!partial||!std::isfinite(scale)||scale<=0||
      (reinterpret_cast<uintptr_t>(Q)|reinterpret_cast<uintptr_t>(K)|
       reinterpret_cast<uintptr_t>(V)|reinterpret_cast<uintptr_t>(partial))%16)
    return -1;
  const int cap=std::min(max_splits,kFlashDecodeMaxSplits);
  const int length=window>0?std::min(skv,window):skv;
  auto stream=static_cast<hipStream_t>(stream_ptr);
  auto launch=[&](const hip_gqa_decode_config_v2& c) {
    return hip_gqa_flash_decode_configured_v2(stream_ptr,Q,K,V,O,partial,B,H,G,d,
        skv,capacity,cap,scale,lengths,window,nullptr,0,HIP_KV_DTYPE_FP16,
        nullptr,nullptr,nullptr,0,&c,sizeof(c));
  };
  // Preserve the existing explicit/no-online controls. No streaming selection
  // is inserted into a bool or the shipped legacy LUT representation.
  const bool default_wmma=flash_decode_wmma_supported(d,hpg)&&(d==64);
  hip_gqa_decode_config_v2 config{HIP_GQA_DECODE_LEGACY,int(default_wmma),
      flashDecodeDefaultSplits(default_wmma,B,H,G,length,cap),16,0};
  const bool forced=envGqaDecodeScalar()||envGqaDecodeWmma()||
      envGqaDecodeSplits()>=1||envGqaDecodeBkv()==16||envGqaDecodeBkv()==32||
      envGqaDecodeNoAutotune();
  if(forced) {
    if(envGqaDecodeScalar())config.use_wmma=0;
    if(envGqaDecodeWmma())config.use_wmma=1;
    if(envGqaDecodeSplits()>=1)config.splits=std::min(envGqaDecodeSplits(),cap);
    if(envGqaDecodeBkv()==16||envGqaDecodeBkv()==32)config.bkv=envGqaDecodeBkv();
    *selected=config;return launch(config);
  }
  int device=0;if(hipGetDevice(&device)!=hipSuccess)return -1;
  const GqaStreamTuneKey key{flashDecodeKey(B,H,G,d,length,false),device,
      capacity,cap,window,lengths?1:0};
  std::lock_guard<std::mutex> lock(g_stream_decode_mutex);
  const auto found=g_stream_decode_cache.find(key);
  if(found!=g_stream_decode_cache.end())config=found->second;
  else {
    // Obtain the unchanged legacy online winner, then rank that complete
    // producer+reducer against the shared streaming catalog with the existing
    // production timer. Formal qualification remains in the owning native UT.
    int rc=hip_gqa_flash_decode(stream_ptr,Q,K,V,O,partial,B,H,G,d,skv,capacity,
        cap,scale,lengths,window,nullptr,0,HIP_KV_DTYPE_FP16,nullptr,nullptr,nullptr,0);
    if(rc)return rc;
    {
      std::lock_guard<std::mutex> legacy_lock(g_flash_decode_mutex);
      const auto old=g_flash_decode_cache.find(key.legacy);
      if(old==g_flash_decode_cache.end())return -1;
      config={HIP_GQA_DECODE_LEGACY,int(old->second.use_wmma),
          std::min(old->second.splits,cap),old->second.bkv,0};
    }
    int error=0;
    auto timed=[&](const hip_gqa_decode_config_v2& c) {
      return timeDecodeCandidate(stream,[&] {const int r=launch(c);if(r&&!error)error=r;});
    };
    float best=timed(config);if(error)return error;
    hip_gqa_decode_config_v2 candidates[2];
    const int n=hip_gqa_decode_stream_candidates(B,H,G,d,length,cap,candidates,2);
    if(n<0)return -1;
    for(int i=0;i<n;++i) {
      const float ms=timed(candidates[i]);if(error)return error;
      CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] shared decode online route=%d splits=%d hb=%d ms=%.6f\n",
          candidates[i].route,candidates[i].splits,candidates[i].hb,ms);
      if(ms<best){best=ms;config=candidates[i];}
    }
    g_stream_decode_cache.emplace(key,config);
  }
  *selected=config;return launch(config);
}

// Paged launch adapters instantiate the same bodies as the dense kernels.
// The public entry has already validated metadata and appended K/V on stream.
template <int D>
__global__ void __launch_bounds__(D) paged_decode_reduce(
    const float* partial, __half* o, int H, int splits, GqaPagedArgs pg) {
  gqa_flash_decode_reduce_body<D,true>(partial,o,H,nullptr,0,0,splits,pg);
}
// Merges the key-range slices of a sliced Page prefill (v8x). Partials are in
// the producer's log2 softmax units. Slices beyond a row's position hold no
// visible key and were not written; the sticky status suppresses every write.
template <int D>
__global__ void __launch_bounds__(D) paged_prefill_slice_reduce(
    __half* o, int H, int B, GqaPagedArgs pg) {
  if (*pg.status || !pg.phase_active()) return;
  const int token = __builtin_amdgcn_readfirstlane(blockIdx.x);
  const int head = __builtin_amdgcn_readfirstlane(blockIdx.y);
  int request = 0;
  while (request + 1 < B && pg.cum[request + 1] <= token) ++request;
  const int64_t position = int64_t(pg.past[request]) + (token - pg.cum[request]);
  const int used = int(min(int64_t(pg.prefill_splits), position / pg.prefill_split_keys + 1));
  const float* base = pg.prefill_partial + (size_t(token) * H + head) * size_t(pg.prefill_splits) * (D + 2);
  gqa_prefill_slice_merge<D>(base,o+(size_t(token)*H+head)*D,used);
}
template <int D, int HPG>
static void launchPagedDecode(hipStream_t stream, const hip_paged_attention_f16_desc& d,
    const void* q, float* partial, float scale, GqaPagedArgs pg, int splits) {
  gqa_flash_decode_kernel<D,HPG,KvDtype::kF16,false,false,true><<<dim3(d.batch*d.kv_num_heads,splits),HPG*WAVE_SIZE,0,stream>>>(
      static_cast<const __half*>(q),static_cast<const __half*>(d.k_pool),
      static_cast<const __half*>(d.v_pool),nullptr,nullptr,partial,d.num_heads,
      d.kv_num_heads,1,scale,nullptr,d.local_window_size,splits,nullptr,0,pg);
}
template <int D>
static void dispatchPagedDecode(hipStream_t stream, const hip_paged_attention_f16_desc& d,
    const void* q, float* partial, float scale, GqaPagedArgs pg, int splits) {
#define PAGED_HPG(N) case N: launchPagedDecode<D,N>(stream,d,q,partial,scale,pg,splits); break
  switch (d.num_heads/d.kv_num_heads) {
    PAGED_HPG(1); PAGED_HPG(2); PAGED_HPG(3); PAGED_HPG(4); PAGED_HPG(5);
    PAGED_HPG(6); PAGED_HPG(8); PAGED_HPG(16);
    case 9: if constexpr (D==128) launchPagedDecode<D,9>(stream,d,q,partial,scale,pg,splits); break;
  }
#undef PAGED_HPG
  paged_decode_reduce<D><<<d.batch*d.num_heads,D,0,stream>>>(partial,static_cast<__half*>(d.o),d.num_heads,splits,pg);
}
template <int D, int BKV, bool WINDOW>
__global__ void __launch_bounds__(64) paged_prefill_legacy(
    const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o,
    int B, int H, int G, int T, float scale, int window, GqaPagedArgs pg) {
  gqa_flash_prefill_v6x_body<1,BKV,D,WINDOW,1,2,false,true>(q,k,v,o,B,H,G,T,1,1,0,
      scale,nullptr,0,0,window,nullptr,0,pg);
}
template <int D, int BKV>
static void launchPagedLegacy(hipStream_t stream, const hip_paged_attention_f16_desc& d,
    const void* q, float scale, GqaPagedArgs pg) {
  const size_t lds=(D*(BKV+8)+BKV*(D+8))*sizeof(_Float16);
  const unsigned grid=unsigned(((size_t(d.tokens)+31)/32+size_t(d.batch)-1)*d.num_heads);
  const auto* Q=static_cast<const _Float16*>(q);
  const auto* K=static_cast<const _Float16*>(d.k_pool);
  const auto* V=static_cast<const _Float16*>(d.v_pool);
  auto* O=static_cast<_Float16*>(d.o);
  if(d.local_window_size>0) paged_prefill_legacy<D,BKV,true><<<grid,64,lds,stream>>>(Q,K,V,O,d.batch,d.num_heads,d.kv_num_heads,d.tokens,scale,d.local_window_size,pg);
  else paged_prefill_legacy<D,BKV,false><<<grid,64,lds,stream>>>(Q,K,V,O,d.batch,d.num_heads,d.kv_num_heads,d.tokens,scale,0,pg);
}

static bool pagedEqual(GqaPagedConfig a,GqaPagedConfig b) {
  return a.splits==b.splits&&a.bkv==b.bkv&&a.hb==b.hb&&a.qw==b.qw&&a.mt==b.mt&&a.nd==b.nd;
}
GqaPagedConfig gqa_paged_legacy(const hip_paged_attention_f16_desc& d, hip_paged_attention_f16_config c) {
  if(d.phase==HIP_PAGED_ATTENTION_DECODE) return {c.splits,c.bkv,0,0,0,0};
  return {c.splits,c.bkv,1,d.head_dim==256?0:2,1,d.head_dim==256?2:0};
}
// Decode 32 + 2 streaming, D256 prefill 2 x 14 (sliced and not), D128 prefill 36 v6x + 3
// legacy + 2 x 12 ND.
// Streaming decode (mt == 1) adds up to 2 entries (grid sizes).
constexpr int kPagedMaxConfigs = 64;
// The streaming decode covers the whole GQA group per block (the largest
// instantiated divisor), reusing each split's K/V rows across its query heads.
// Two grid targets use half/all runtime-reported scheduling units. These are
// optional measured candidates, not a claim about physical CU count or a
// bandwidth guarantee. The normal tuner still compares them with old routes.
static int pagedStreamConfigs(const hip_paged_attention_f16_desc& d,GqaPagedConfig* out) {
  hip_gqa_decode_config_v2 configs[2];
  const int n=streamDecodeConfigs(d.batch,d.num_heads,d.kv_num_heads,d.head_dim,
      int64_t(d.table_columns)*d.page_size,kPagedDecodeSplits,configs);
  const int groups=(d.head_dim==128||d.head_dim==256)?256/(d.head_dim/8):0;
  for(int i=0;i<n;++i)out[i]={configs[i].splits,groups,configs[i].hb,0,1,0};
  return n;
}
static int pagedConfigs(const hip_paged_attention_f16_desc& d,GqaPagedConfig* out) {
  int n=0;
  if(d.phase==HIP_PAGED_ATTENTION_DECODE) {
    for(int splits:{0,1,2,4,8,16,32,64}) out[n++]={splits,0,0,0,0,0};
    if (d.head_dim == 256) {
      for (int hb : {1, 2, 3}) if ((d.num_heads / d.kv_num_heads) % hb == 0)
        for (int splits : {0, 1, 2, 4, 8, 16, 32, 64}) out[n++] = {splits, 0, hb, 0, 0, 0};
    }
    n+=pagedStreamConfigs(d,out+n);
  } else if(d.head_dim==256) {
    PrefillV8xCfg configs[kPrefillV8xMaxCandidates];
    const int count=prefillV8xCandidates(d.head_dim,d.num_heads,d.kv_num_heads,configs);
    const int total=count; // Common catalog preserves Page's original final HB6 order.
    for(int i=0;i<total;++i){auto c=configs[i];out[n++]={0,c.bkv,c.hb,0,1,c.nd};}
    if(gqa_paged_prefill_slices(d,nullptr)>1)
      for(int i=0;i<total;++i){auto c=configs[i];out[n++]={1,c.bkv,c.hb,0,1,c.nd};}
  } else {
    PrefillV6xCfg configs[kPrefillV6xMaxCandidates];
    const int count=prefillV6xCandidates(d.head_dim,d.num_heads,d.kv_num_heads,d.local_window_size,configs,true);
    for(int i=0;i<count;++i){auto c=configs[i];out[n++]={0,c.bkv,c.hb,c.qw,c.mt,0};}
    for(int bkv:{16,32,64}) out[n++]=gqa_paged_legacy(d,{0,bkv});
    if(d.head_dim==128&&d.local_window_size<=0){
      // The existing ND math is templated in D. Reuse its legal head/wave
      // layouts; at D128 its K/V footprint is smaller than at D256.
      PrefillV8xCfg nd_configs[kPrefillV8xMaxCandidates];
      const int all_nd=prefillV8xCandidates(256,d.num_heads,d.kv_num_heads,nd_configs);
      int nd_count=0;
      for(int i=0;i<all_nd;++i)if(nd_configs[i].hb!=6)nd_configs[nd_count++]=nd_configs[i];
      for(int i=0;i<nd_count;++i){const auto c=nd_configs[i];out[n++]={0,c.bkv,c.hb,0,1,c.nd};}
      if(gqa_paged_prefill_slices(d,nullptr)>1)
        for(int i=0;i<nd_count;++i){const auto c=nd_configs[i];out[n++]={1,c.bkv,c.hb,0,1,c.nd};}
    }
  }
  return n;
}
GqaPagedConfig gqa_paged_default(const hip_paged_attention_f16_desc& d) {
  if(d.phase==HIP_PAGED_ATTENTION_DECODE) {
    const int hpg = d.num_heads / std::max(1, d.kv_num_heads);
    const int hb = d.head_dim == 256 ? (hpg % 3 == 0 ? 3 : hpg % 2 == 0 ? 2 : 1) : 0;
    return {0,0,hb,0,0,0};
  }
  const int hpg=d.kv_num_heads>0?d.num_heads/d.kv_num_heads:1;
  int hb=hpg%4==0?4:hpg%2==0?2:1;
  if(d.head_dim==256) return {0,32,hb,0,1,2};
  const bool long_query=d.tokens/std::max(1,d.batch)>=512;
  if(d.head_dim==128&&long_query&&d.local_window_size<=0) return {0,64,hb,8/hb,1,0};
  return {0,d.head_dim==96?64:32,hb,4/hb,d.head_dim==64&&long_query?2:1,0};
}
bool gqa_paged_config_valid(const hip_paged_attention_f16_desc& d,GqaPagedConfig c) {
  // Explicit common configurations may use a split count outside the tuning
  // ladder (for example a legal legacy LUT answer). The launch supports every
  // positive count through the existing cap; enumeration stays unchanged.
  if(d.phase==HIP_PAGED_ATTENTION_DECODE&&d.batch>0&&d.num_heads>0&&d.kv_num_heads>0&&
      d.num_heads%d.kv_num_heads==0&&gqa_paged_fast_geometry(d)&&
      c.splits>=1&&c.splits<=kPagedDecodeSplits&&!c.qw&&!c.nd) {
    if(!c.mt&&!c.bkv) {
      if(!c.hb)return true;
      if(d.head_dim==256&&(c.hb==1||c.hb==2||c.hb==3)&&d.kv_num_heads>0&&
          d.num_heads%d.kv_num_heads==0&&(d.num_heads/d.kv_num_heads)%c.hb==0)return true;
    }
    if(c.mt==1&&pagedStreamSupported(d.head_dim,c.hb)&&d.kv_num_heads>0&&
        d.num_heads%d.kv_num_heads==0&&(d.num_heads/d.kv_num_heads)%c.hb==0&&
        c.bkv==256/(d.head_dim/8))return true;
  }
  GqaPagedConfig configs[kPagedMaxConfigs];const int n=pagedConfigs(d,configs);
  for(int i=0;i<n;++i) if(pagedEqual(c,configs[i])) return true;
  return false;
}
int gqa_paged_candidate_count(const hip_paged_attention_f16_desc& d) {
  GqaPagedConfig configs[kPagedMaxConfigs];return pagedConfigs(d,configs);
}
GqaPagedConfig gqa_paged_candidate(const hip_paged_attention_f16_desc& d,int id) {
  GqaPagedConfig configs[kPagedMaxConfigs];const int n=pagedConfigs(d,configs);
  const auto def=gqa_paged_default(d);if(id==0)return def;
  int at=1;
  for(int i=0;i<n;++i)if(!pagedEqual(configs[i],def)){if(at++==id)return configs[i];}
  return {};
}
int gqa_paged_attention_f16_launch(void* stream_ptr, const hip_paged_attention_f16_desc& d,
    const void* q, float* partial, GqaPagedArgs pg, GqaPagedConfig config) {
  const auto stream=static_cast<hipStream_t>(stream_ptr);
  const float scale=d.scale==0 ? 1.0f/std::sqrt(float(d.head_dim)) : d.scale;
  if (d.phase==HIP_PAGED_ATTENTION_DECODE) {
    pg.runtime_decode=true;
    const int adaptive_cap=pg.runtime_adaptive_decode && config.splits>0 ? config.splits : 64;
    pg.adaptive_decode=pg.runtime_adaptive_decode || config.splits==0;
    pg.decode_window=d.local_window_size;
    if (config.mt == 1) {
      // Streaming decode: a fixed split count; each split derives its key
      // range from the device length, so the reducer merges all of them.
      pg.adaptive_decode=false;
      if (d.head_dim == 128) {
        dispatchPagedStream<128>(stream,d,q,partial,scale,pg,config.splits,config.hb);
        paged_decode_reduce<128><<<d.batch*d.num_heads,128,0,stream>>>(partial,static_cast<__half*>(d.o),d.num_heads,config.splits,pg);
      } else {
        dispatchPagedStream<256>(stream,d,q,partial,scale,pg,config.splits,config.hb);
        paged_decode_reduce<256><<<d.batch*d.num_heads,256,0,stream>>>(partial,static_cast<__half*>(d.o),d.num_heads,config.splits,pg);
      }
      return hipGetLastError();
    }
    if(pg.adaptive_decode) {
      // Reuse the production device wave-slot target. Effective lengths are
      // read on device; physical pool/table capacity never sets useful work.
      const int64_t waves_per_split=int64_t(d.batch)*d.num_heads;
      const int target=flashDecodeTargetWaves();
      int floor=1;
      while(floor<adaptive_cap && waves_per_split*floor<target)floor*=2;
      pg.decode_min_splits=floor;
      config.splits=GqaPagedArgs::effective_splits(INT32_MAX,d.local_window_size,adaptive_cap,floor);
    }
    if (config.hb > 0) {
      const dim3 grid(d.batch * (d.num_heads / config.hb), config.splits);
#define PAGED_GROUPED(HB_) gqa_paged_decode_grouped_kernel<256, HB_><<<grid, 256, 0, stream>>>(static_cast<const __half*>(q), static_cast<const __half*>(d.k_pool), static_cast<const __half*>(d.v_pool), partial, d.num_heads, d.kv_num_heads, scale, d.local_window_size, config.splits, pg)
      if (config.hb == 3) PAGED_GROUPED(3);
      else if (config.hb == 2) PAGED_GROUPED(2);
      else PAGED_GROUPED(1);
#undef PAGED_GROUPED
      paged_decode_reduce<256><<<d.batch*d.num_heads,256,0,stream>>>(partial,static_cast<__half*>(d.o),d.num_heads,config.splits,pg);
      return hipGetLastError();
    }
    switch (d.head_dim) {
      case 64: dispatchPagedDecode<64>(stream,d,q,partial,scale,pg,config.splits); break;
      case 96: dispatchPagedDecode<96>(stream,d,q,partial,scale,pg,config.splits); break;
      case 128: dispatchPagedDecode<128>(stream,d,q,partial,scale,pg,config.splits); break;
      case 256: dispatchPagedDecode<256>(stream,d,q,partial,scale,pg,config.splits); break;
    }
  } else {
    pg.runtime_decode=false;
    const auto* Q=static_cast<const _Float16*>(q);const auto* K=static_cast<const _Float16*>(d.k_pool);
    const auto* V=static_cast<const _Float16*>(d.v_pool);auto* O=static_cast<_Float16*>(d.o);
    if(d.head_dim==256||(d.head_dim==128&&config.nd>0)) {
      // splits == 1 selects key-range slicing for a long table (see
      // gqa_paged_prefill_slices); the workspace partial region holds them.
      GqaPagedArgs sliced=pg;
      int slice_keys=0;
      const int slices=config.splits==1?gqa_paged_prefill_slices(d,&slice_keys):1;
      if(slices>1){sliced.prefill_partial=partial;sliced.prefill_splits=slices;sliced.prefill_split_keys=slice_keys;}
      if(d.head_dim==256)
        dispatchPrefillV8x<true>({config.nd,config.hb,config.bkv},stream,Q,K,V,O,d.batch,d.num_heads,d.kv_num_heads,d.tokens,1,1,0,scale,nullptr,0,0,d.local_window_size,false,sliced);
      else
        dispatchPrefillV8x<true,128>({config.nd,config.hb,config.bkv},stream,Q,K,V,O,d.batch,d.num_heads,d.kv_num_heads,d.tokens,1,1,0,scale,nullptr,0,0,0,false,sliced);
      if(slices>1){
        if(hipGetLastError()!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
        const dim3 grid(unsigned(d.tokens),unsigned(d.num_heads));
        if(d.head_dim==256) paged_prefill_slice_reduce<256><<<grid,256,0,stream>>>(static_cast<__half*>(d.o),d.num_heads,d.batch,sliced);
        else paged_prefill_slice_reduce<128><<<grid,128,0,stream>>>(static_cast<__half*>(d.o),d.num_heads,d.batch,sliced);
      }
    }
    else if(config.hb==1&&config.qw==2&&config.mt==1) {
#define LEGACY_D(D_) case D_: if(config.bkv==16)launchPagedLegacy<D_,16>(stream,d,q,scale,pg);else if(config.bkv==32)launchPagedLegacy<D_,32>(stream,d,q,scale,pg);else launchPagedLegacy<D_,64>(stream,d,q,scale,pg);break
      switch(d.head_dim){LEGACY_D(64);LEGACY_D(96);LEGACY_D(128);}
#undef LEGACY_D
    } else
      dispatchPrefillV6x<true>({config.hb,config.qw,config.mt,config.bkv},d.head_dim,stream,Q,K,V,O,d.batch,d.num_heads,d.kv_num_heads,d.tokens,1,1,0,scale,nullptr,0,0,d.local_window_size,nullptr,0,false,pg);
  }
  return hipGetLastError();
}

int gqa_paged_attention_f16_tune(void* stream_ptr,const hip_paged_attention_f16_desc& d,
    const void* q,float* partial,GqaPagedArgs pg,GqaPagedConfig* selected) {
  int launch_error=0;
  const bool adaptive=pg.runtime_adaptive_decode && d.phase==HIP_PAGED_ATTENTION_DECODE;
  GqaPagedConfig candidates[kPagedMaxConfigs]; int count=0;
  if(adaptive) {
    // Tune a bounded split policy as well as head grouping. The cap is a
    // maximum; GPU current lengths still choose the useful split count.
    // Exact LUT/native positive splits keep their original fixed semantics.
    for(int id=0;id<gqa_paged_candidate_count(d);++id) {
      auto c=gqa_paged_candidate(d,id);
      if(c.splits==0)c.splits=64;
      bool duplicate=false;
      for(int i=0;i<count;++i)if(pagedEqual(c,candidates[i]))duplicate=true;
      if(!duplicate && gqa_paged_config_valid(d,c))candidates[count++]=c;
    }
  }
  const auto candidate=[&](int id){return adaptive?candidates[id]:gqa_paged_candidate(d,id);};
  const auto launch=[&](int id){
    const int rc=gqa_paged_attention_f16_launch(stream_ptr,d,q,partial,pg,candidate(id));
    if(rc)launch_error=rc;
  };
  const auto name=[&](int id){const auto c=candidate(id);
    return std::to_string(c.splits)+"/"+std::to_string(c.bkv)+"/"+std::to_string(c.hb)+"/"+
      std::to_string(c.qw)+"/"+std::to_string(c.mt)+"/"+std::to_string(c.nd);};
  // A long-context Page candidate costs up to a second per launch, and
  // layouts that re-stream every key per query head are several times slower
  // there. One warm-up launch per candidate, then race only the candidates
  // whose probe is within 2x of the fastest.
  const int id=tunePagedPrefillCandidates(static_cast<hipStream_t>(stream_ptr),adaptive?count:gqa_paged_candidate_count(d),launch,name,d.head_dim,d.tokens,0,2.0f,-1);
  if(launch_error||hipStreamSynchronize(static_cast<hipStream_t>(stream_ptr))!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
  if(id<0)return HIP_PAGED_ATTENTION_HIP_ERROR;
  *selected=candidate(id);
  return HIP_PAGED_ATTENTION_SUCCESS;
}

//===----------------------------------------------------------------------===//
// Native FP32 Scalar Split-K Flash-Decode (no WMMA, no hipBLASLt)
//===----------------------------------------------------------------------===//

template <int D, int HPG>
__global__ void __launch_bounds__(HPG * WAVE_SIZE)
gqa_flash_decode_f32_kernel(
    const float* __restrict__ Q_roped,   // [B, 1, H, D] (BSHD with sq=1)
    const float* __restrict__ Kcache,    // [B, G, max_seq, D] (BNSD)
    const float* __restrict__ Vcache,    // [B, G, max_seq, D] (BNSD)
    float* __restrict__ partials,        // [B, H, K_SPLITS, D+2]
    int H, int G, int skv, int max_seq,
    float scale,
    const int* __restrict__ seqlens_k,
    int local_window_size,
    int K_SPLITS) {
  constexpr int BKV = (D >= 256) ? 4
                    : (D == 128 || D == 96) ? 16
                                            : 32;
  constexpr int THREADS = HPG * WAVE_SIZE;
  constexpr int EPT = D / WAVE_SIZE;

  static_assert(D % WAVE_SIZE == 0 || WAVE_SIZE != 32,
                "D must be a multiple of WAVE_SIZE");
  static_assert(EPT >= 1 && EPT <= 8, "EPT must be 1..8");
  if constexpr (D % WAVE_SIZE != 0) __builtin_trap();

  const int batch     = __builtin_amdgcn_readfirstlane(blockIdx.x / G);
  const int head_kv   = __builtin_amdgcn_readfirstlane(blockIdx.x % G);
  const int split_idx = __builtin_amdgcn_readfirstlane(blockIdx.y);
  const int tid       = threadIdx.x;
  const int wave_id   = tid / WAVE_SIZE;
  const int lane_id   = tid % WAVE_SIZE;
  const int head_q    = head_kv * HPG + wave_id;

  const int raw_skv = seqlens_k
      ? __builtin_amdgcn_readfirstlane(
            seqlens_k[batch] < 0 ? 1 : seqlens_k[batch] + 1)
      : skv;
  const int eff_skv = (raw_skv > 0)
      ? (raw_skv < max_seq ? raw_skv : max_seq) : 0;

  int kv_lo = 0;
  if (local_window_size > 0 && eff_skv > local_window_size) {
    kv_lo = eff_skv - local_window_size;
  }
  const int kv_range = eff_skv - kv_lo;

  const int chunk    = (kv_range + K_SPLITS - 1) / K_SPLITS;
  const int kv_start = kv_lo + chunk * split_idx;
  int kv_end_tmp     = kv_start + chunk;
  if (kv_end_tmp > eff_skv) kv_end_tmp = eff_skv;
  const int kv_end   = kv_end_tmp;

  float* partial_dst = partials +
      flash_decode_partial_offset(batch, head_q, split_idx, H, K_SPLITS, D);

  if (kv_start >= kv_end) {
    if (lane_id == 0) {
      partial_dst[0] = -INFINITY;
      partial_dst[1] = 0.0f;
    }
    #pragma unroll
    for (int e = 0; e < EPT; ++e)
      partial_dst[2 + lane_id * EPT + e] = 0.0f;
    return;
  }

  constexpr bool kStage = (HPG > 1);
  constexpr int kShElems = kStage ? (BKV * D) : 1;
  __shared__ __align__(16) float K_lds[kShElems];
  __shared__ __align__(16) float V_lds[kShElems];

  float Q_f[EPT];
  {
    const float* Q_ptr = Q_roped + (size_t)(batch * H + head_q) * D;
    #pragma unroll
    for (int e = 0; e < EPT; ++e)
      Q_f[e] = Q_ptr[lane_id * EPT + e];
  }

  const size_t kv_base = (size_t)__builtin_amdgcn_readfirstlane(
      (unsigned)((batch * G + head_kv) * max_seq)) * (size_t)D;
  const float scale_log2e = scale * LOG2E;

  float m_acc = -INFINITY;
  float l_acc = 0.0f;
  float O_acc[EPT];
  #pragma unroll
  for (int e = 0; e < EPT; ++e) O_acc[e] = 0.0f;

  for (int tile_start = kv_start; tile_start < kv_end; tile_start += BKV) {
    const int tile_n = (tile_start + BKV <= kv_end)
        ? BKV : (kv_end - tile_start);

    const float* Kt;
    const float* Vt;
    if constexpr (kStage) {
      const int total_vec = (tile_n * D) / 4;
      const float4* Kv = reinterpret_cast<const float4*>(
          Kcache + kv_base + (size_t)tile_start * D);
      const float4* Vv = reinterpret_cast<const float4*>(
          Vcache + kv_base + (size_t)tile_start * D);
      float4* Ksv = reinterpret_cast<float4*>(K_lds);
      float4* Vsv = reinterpret_cast<float4*>(V_lds);
      for (int i = tid; i < total_vec; i += THREADS) {
        Ksv[i] = Kv[i];
        Vsv[i] = Vv[i];
      }
      __syncthreads();
      Kt = K_lds;
      Vt = V_lds;
    } else {
      Kt = Kcache + kv_base + (size_t)tile_start * D;
      Vt = Vcache + kv_base + (size_t)tile_start * D;
    }

    for (int t = 0; t < tile_n; ++t) {
      float dot_partial = 0.0f;
      #pragma unroll
      for (int e = 0; e < EPT; ++e)
        dot_partial += Q_f[e] * Kt[t * D + lane_id * EPT + e];

      #pragma unroll
      for (int offset = WAVE_SIZE >> 1; offset > 0; offset >>= 1)
        dot_partial += __shfl_xor(dot_partial, offset);

      const float score = dot_partial * scale_log2e;
      const float m_new = fmaxf(m_acc, score);
      const float correction = exp2f(m_acc - m_new);
      const float p = exp2f(score - m_new);
      const float l_old_scaled = correction * l_acc;
      const float l_new = l_old_scaled + p;
      const float inv_l_new = 1.0f / l_new;
      const float alpha = l_old_scaled * inv_l_new;
      const float beta = p * inv_l_new;

      #pragma unroll
      for (int e = 0; e < EPT; ++e)
        O_acc[e] = alpha * O_acc[e] + beta * Vt[t * D + lane_id * EPT + e];

      l_acc = l_new;
      m_acc = m_new;
    }
    if constexpr (kStage) __syncthreads();
  }

  if (lane_id == 0) {
    partial_dst[0] = m_acc;
    partial_dst[1] = l_acc;
  }
  #pragma unroll
  for (int e = 0; e < EPT; ++e)
    partial_dst[2 + lane_id * EPT + e] = O_acc[e];
}

template <int D>
__global__ void __launch_bounds__(D)
gqa_flash_decode_reduce_f32_kernel(
    const float* __restrict__ partials,    // [B, H, K_SPLITS, D+2]
    float* __restrict__ O,                 // [B, 1, H, D] (BSHD with sq=1)
    int H,
    const float* __restrict__ head_sink,   // [num_heads] or null
    int num_heads,
    int use_smooth_softmax,
    int K_SPLITS) {
  const int linear = __builtin_amdgcn_readfirstlane(blockIdx.x);
  const int batch  = __builtin_amdgcn_readfirstlane(linear / H);
  const int head_q = __builtin_amdgcn_readfirstlane(linear % H);
  const int tid    = threadIdx.x;

  float global_m = -INFINITY;
  for (int k = 0; k < K_SPLITS; ++k) {
    const float* p = partials +
        flash_decode_partial_offset(batch, head_q, k, H, K_SPLITS, D);
    global_m = fmaxf(global_m, p[0]);
  }

  if (!isfinite(global_m)) {
    O[(batch * H + head_q) * D + tid] = 0.0f;
    return;
  }

  float l_sum = 0.0f;
  for (int k = 0; k < K_SPLITS; ++k) {
    const float* p = partials +
        flash_decode_partial_offset(batch, head_q, k, H, K_SPLITS, D);
    const float scale_k = exp2f(p[0] - global_m);
    l_sum += scale_k * p[1];
  }

  if (head_sink != nullptr) {
    const int actual_head = head_q % num_heads;
    const float s = head_sink[actual_head];
    l_sum += exp2f(s * (float)LOG2E - global_m);
  } else if (use_smooth_softmax) {
    l_sum += exp2f(-global_m);
  }

  const float inv_l = 1.0f / fmaxf(l_sum, 1e-6f);
  float O_sum = 0.0f;
  for (int k = 0; k < K_SPLITS; ++k) {
    const float* p = partials +
        flash_decode_partial_offset(batch, head_q, k, H, K_SPLITS, D);
    const float weight_k = (exp2f(p[0] - global_m) * p[1]) * inv_l;
    O_sum += weight_k * p[2 + tid];
  }
  O[(batch * H + head_q) * D + tid] = O_sum;
}

extern "C" int hip_gqa_flash_decode_f32(
    void* stream_ptr,
    const void* Q, const void* Kcache, const void* Vcache,
    void* O,
    void* partials_workspace,
    int B, int H, int G, int d, int skv, int max_seq, int max_splits,
    float scale,
    const void* seqlens_k,
    int local_window_size,
    const void* head_sink,
    int use_smooth_softmax) {
  if (G <= 0 || H % G != 0) {
    fprintf(stderr, "hip_gqa_flash_decode_f32: H=%d not divisible by G=%d\n",
            H, G);
    return -1;
  }
  const int hpg = H / G;
  if (hpg != 1 && hpg != 2 && hpg != 3 && hpg != 4 && hpg != 5 && hpg != 6 &&
      hpg != 8 && hpg != 16) {
    fprintf(stderr,
            "hip_gqa_flash_decode_f32: unsupported HPG=%d (H=%d, G=%d)\n",
            hpg, H, G);
    return -1;
  }
  if (d != 64 && d != 96 && d != 128 && d != 256) {
    fprintf(stderr,
            "hip_gqa_flash_decode_f32: unsupported d=%d (must be 64/96/128/256)\n",
            d);
    return -1;
  }

  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  const float* fQ    = static_cast<const float*>(Q);
  const float* fK    = static_cast<const float*>(Kcache);
  const float* fV    = static_cast<const float*>(Vcache);
  float* fO          = static_cast<float*>(O);
  float* fP          = static_cast<float*>(partials_workspace);
  const int* iSeq    = static_cast<const int*>(seqlens_k);
  const float* fSink = static_cast<const float*>(head_sink);

  int cap = max_splits;
  if (cap < 1) cap = 1;
  if (cap > kFlashDecodeMaxSplits) cap = kFlashDecodeMaxSplits;
  const int eff_skv = skv > 0 ? skv : max_seq;
  const int tune_len = (local_window_size > 0 && eff_skv > local_window_size)
                           ? local_window_size
                           : eff_skv;
  const int splits =
      flashDecodeDefaultSplits(/*use_wmma=*/false, B, H, G, tune_len, cap);

  (void)hipGetLastError();

  dim3 grid_main(B * G, splits);
  #define LAUNCH_F32_D(D_, HPG_)                                               \
    gqa_flash_decode_f32_kernel<D_, HPG_>                                      \
        <<<grid_main, (HPG_) * WAVE_SIZE, 0, stream>>>(                        \
            fQ, fK, fV, fP, H, G, eff_skv, max_seq, scale, iSeq,               \
            local_window_size, splits)
  #define LAUNCH_F32(HPG_)                                                     \
    do {                                                                       \
      if (d == 256)      LAUNCH_F32_D(256, HPG_);                              \
      else if (d == 128) LAUNCH_F32_D(128, HPG_);                              \
      else if (d == 96)  LAUNCH_F32_D(96, HPG_);                               \
      else               LAUNCH_F32_D(64, HPG_);                               \
    } while (0)
  switch (hpg) {
    case 1:  LAUNCH_F32(1);  break;
    case 2:  LAUNCH_F32(2);  break;
    case 3:  LAUNCH_F32(3);  break;
    case 4:  LAUNCH_F32(4);  break;
    case 5:  LAUNCH_F32(5);  break;
    case 6:  LAUNCH_F32(6);  break;
    case 8:  LAUNCH_F32(8);  break;
    case 16: LAUNCH_F32(16); break;
    default: break;
  }
  #undef LAUNCH_F32
  #undef LAUNCH_F32_D

  dim3 grid_reduce(B * H);
  if (d == 256)
    gqa_flash_decode_reduce_f32_kernel<256><<<grid_reduce, 256, 0, stream>>>(
        fP, fO, H, fSink, H, use_smooth_softmax, splits);
  else if (d == 128)
    gqa_flash_decode_reduce_f32_kernel<128><<<grid_reduce, 128, 0, stream>>>(
        fP, fO, H, fSink, H, use_smooth_softmax, splits);
  else if (d == 96)
    gqa_flash_decode_reduce_f32_kernel<96><<<grid_reduce, 96, 0, stream>>>(
        fP, fO, H, fSink, H, use_smooth_softmax, splits);
  else
    gqa_flash_decode_reduce_f32_kernel<64><<<grid_reduce, 64, 0, stream>>>(
        fP, fO, H, fSink, H, use_smooth_softmax, splits);

  GQA_RETURN_LAUNCH_STATUS();
}

//===----------------------------------------------------------------------===//
// Native FP32 Scalar Causal Flash-Prefill (no WMMA, no hipBLASLt)
//===----------------------------------------------------------------------===//

// Sixteen floats at an address every lane of the wave shares. The constant
// address space makes this a scalar load: one fetch into SGPRs, which all 32
// lanes then use as an FMA operand.
typedef float gqa_f32x16 __attribute__((ext_vector_type(16), aligned(4)));
static __device__ __forceinline__ gqa_f32x16 gqa_load_uniform16(
    const float* p) {
  return *reinterpret_cast<const __attribute__((address_space(4)))
                               gqa_f32x16*>(reinterpret_cast<uintptr_t>(p));
}

// Tiled prefill. A lane is one query position, so a K or V element is loaded
// once for 32 queries and the dot product needs no cross-lane reduction. The
// head dim is split over WAVES waves of at most 64 dims, which keeps the Q and
// O slices in registers; the waves add their partial scores through LDS. The
// running softmax is rescaled once per tile of kKeys keys.
//
// The keys are divided between SPLITS groups of waves in the same block, which
// merge their softmax states through LDS at the end. Without that, few queries
// over a long cache would leave most of the GPU idle.
template <int D, int SPLITS>
__global__ void __launch_bounds__(((D + 63) / 64) * SPLITS * WAVE_SIZE)
gqa_flash_prefill_f32_kernel(
    const float* __restrict__ Q,          // [B, sq, H, D] (BSHD)
    const float* __restrict__ Kcache,     // [B, G, max_seq, D] (BNSD)
    const float* __restrict__ Vcache,     // [B, G, max_seq, D] (BNSD)
    float* __restrict__ O,                // [B, sq, H, D] (BSHD)
    int H, int G, int sq, int skv, int max_seq, int past_len,
    float scale, int local_window_size,
    const float* __restrict__ head_sink,  // [num_heads] or null
    int num_heads, int use_smooth_softmax) {
  constexpr int WAVES = (D + 63) / 64;
  constexpr int DW = D / WAVES;
  constexpr int kChunks = DW / 16;
  constexpr int kKeys = 16;
  static_assert(DW % 16 == 0 && DW <= 64, "slice must be 16..64 dims");
  if constexpr (WAVE_SIZE != 32) {
    __builtin_trap();
  } else {
    const int lane = threadIdx.x % WAVE_SIZE;
    const int block_wave =
        __builtin_amdgcn_readfirstlane(threadIdx.x / WAVE_SIZE);
    const int split = block_wave / WAVES;
    const int wave = block_wave % WAVES;
    const int q_tile = __builtin_amdgcn_readfirstlane(blockIdx.x) * WAVE_SIZE;
    const int bh = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const int batch = __builtin_amdgcn_readfirstlane(bh / H);
    const int head_q = __builtin_amdgcn_readfirstlane(bh % H);
    const int head_kv = __builtin_amdgcn_readfirstlane(head_q / (H / G));

    // Lanes past the last query repeat it and do not write, so that control
    // flow and the K/V addresses stay uniform.
    const int q_raw = q_tile + lane;
    const int q_pos = q_raw < sq ? q_raw : sq - 1;
    int limit = skv < max_seq ? skv : max_seq;
    int kv_hi = past_len + q_pos + 1;
    if (kv_hi > limit) kv_hi = limit;
    int kv_lo = 0;
    if (local_window_size > 0 && kv_hi > local_window_size)
      kv_lo = kv_hi - local_window_size;

    // Range of keys any lane needs: the first lane has the lowest bound, the
    // last lane the highest.
    const int q_last = q_tile + WAVE_SIZE - 1 < sq ? q_tile + WAVE_SIZE - 1
                                                   : sq - 1;
    int wave_hi = past_len + q_last + 1;
    if (wave_hi > limit) wave_hi = limit;
    int first_hi = past_len + q_tile + 1;
    if (first_hi > limit) first_hi = limit;
    int wave_lo = 0;
    if (local_window_size > 0 && first_hi > local_window_size)
      wave_lo = first_hi - local_window_size;
    wave_hi = __builtin_amdgcn_readfirstlane(wave_hi);
    wave_lo = __builtin_amdgcn_readfirstlane(wave_lo);

    const size_t q_off =
        ((size_t)(batch * sq + q_pos) * (size_t)H + (size_t)head_q) *
            (size_t)D + (size_t)(wave * DW);
    float Q_f[DW];
    float O_acc[DW];
    #pragma unroll
    for (int e = 0; e < DW; ++e) {
      Q_f[e] = Q[q_off + e];
      O_acc[e] = 0.0f;
    }

    const size_t kv_base =
        (size_t)((batch * G + head_kv) * max_seq) * (size_t)D +
        (size_t)(wave * DW);
    const float* K_head = Kcache + kv_base;
    const float* V_head = Vcache + kv_base;
    const float scale_log2e = scale * LOG2E;

    // Holds the per-tile partial scores, then the states being merged.
    constexpr int kSlot = 16 * WAVE_SIZE;
    static_assert(kKeys <= 16, "a slot holds one tile of scores");
    __shared__ float lds[WAVES * SPLITS * kSlot];

    // Every split runs the same number of tiles, so the barriers match. Tiles
    // past the range are fully masked.
    const int tiles = (wave_hi - wave_lo + kKeys - 1) / kKeys;
    const int split_tiles = (tiles + SPLITS - 1) / SPLITS;
    const int split_lo = wave_lo + split * split_tiles * kKeys;

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    for (int i = 0; i < split_tiles; ++i) {
      const int tile = split_lo + i * kKeys;
      float score[kKeys];
      #pragma unroll
      for (int k = 0; k < kKeys; ++k) {
        // Keys past the range repeat the last one and are masked below.
        const int t = tile + k < wave_hi ? tile + k : wave_hi - 1;
        const float* Kt = K_head + (size_t)t * D;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < kChunks; ++c) {
          const gqa_f32x16 kv = gqa_load_uniform16(Kt + c * 16);
          #pragma unroll
          for (int e = 0; e < 16; ++e)
            dot = __builtin_fmaf(Q_f[c * 16 + e], kv[e], dot);
        }
        score[k] = dot;
      }
      if constexpr (WAVES > 1) {
        #pragma unroll
        for (int k = 0; k < kKeys; ++k)
          lds[block_wave * kSlot + k * WAVE_SIZE + lane] = score[k];
        __syncthreads();
        // Same order in every wave, so all of them get identical scores.
        #pragma unroll
        for (int k = 0; k < kKeys; ++k) {
          float sum = 0.0f;
          #pragma unroll
          for (int w = 0; w < WAVES; ++w)
            sum += lds[(split * WAVES + w) * kSlot + k * WAVE_SIZE + lane];
          score[k] = sum;
        }
        __syncthreads();
      }

      float m_new = m_acc;
      #pragma unroll
      for (int k = 0; k < kKeys; ++k) {
        const int t = tile + k;
        score[k] = (t >= kv_lo && t < kv_hi) ? score[k] * scale_log2e
                                             : -INFINITY;
        m_new = fmaxf(m_new, score[k]);
      }
      // No visible key yet: keep every weight at zero instead of inf - inf.
      const float m_ref = m_new == -INFINITY ? 0.0f : m_new;
      const float correction = exp2f(m_acc - m_ref);
      const float l_old_scaled = l_acc * correction;
      float p_tile[kKeys];
      float l_tile = 0.0f;
      #pragma unroll
      for (int k = 0; k < kKeys; ++k) {
        p_tile[k] = exp2f(score[k] - m_ref);
        l_tile += p_tile[k];
      }
      const float l_new = l_old_scaled + l_tile;
      if (l_new > 0.0f) {
        const float inv_l_new = 1.0f / l_new;
        const float alpha = l_old_scaled * inv_l_new;
        #pragma unroll
        for (int e = 0; e < DW; ++e) O_acc[e] *= alpha;
        #pragma unroll
        for (int k = 0; k < kKeys; ++k) {
          const float w = p_tile[k] * inv_l_new;
          const int t = tile + k < wave_hi ? tile + k : wave_hi - 1;
          const float* Vt = V_head + (size_t)t * D;
          #pragma unroll
          for (int c = 0; c < kChunks; ++c) {
            const gqa_f32x16 vv = gqa_load_uniform16(Vt + c * 16);
            #pragma unroll
            for (int e = 0; e < 16; ++e)
              O_acc[c * 16 + e] = __builtin_fmaf(w, vv[e], O_acc[c * 16 + e]);
          }
        }
      }
      l_acc = l_new;
      m_acc = m_new;
    }

    lds[block_wave * kSlot + lane] = m_acc;
    lds[block_wave * kSlot + WAVE_SIZE + lane] = l_acc;
    __syncthreads();
    float m_all = -INFINITY;
    #pragma unroll
    for (int p = 0; p < SPLITS; ++p)
      m_all = fmaxf(m_all, lds[(p * WAVES + wave) * kSlot + lane]);
    const float m_ref = m_all == -INFINITY ? 0.0f : m_all;
    float l_all = 0.0f;
    #pragma unroll
    for (int p = 0; p < SPLITS; ++p) {
      const float* st = lds + (p * WAVES + wave) * kSlot + lane;
      l_all += st[WAVE_SIZE] * exp2f(st[0] - m_ref);
    }
    if (head_sink != nullptr) {
      l_all += exp2f(head_sink[head_q % num_heads] * (float)LOG2E - m_ref);
    } else if (use_smooth_softmax) {
      l_all += exp2f(-m_ref);
    }
    const float inv_l_all = l_all > 0.0f ? (1.0f / fmaxf(l_all, 1e-6f)) : 0.0f;
    const float weight = (l_acc * exp2f(m_acc - m_ref)) * inv_l_all;
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      #pragma unroll
      for (int e = 0; e < 16; ++e)
        lds[block_wave * kSlot + e * WAVE_SIZE + lane] =
            O_acc[c * 16 + e] * weight;
      __syncthreads();
      if (split == 0) {
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
          float sum = 0.0f;
          #pragma unroll
          for (int p = 0; p < SPLITS; ++p)
            sum += lds[(p * WAVES + wave) * kSlot + e * WAVE_SIZE + lane];
          O_acc[c * 16 + e] = sum;
        }
      }
      __syncthreads();
    }
    if (split != 0) return;

    if (q_raw >= sq) return;
    #pragma unroll
    for (int e = 0; e < DW; ++e) O[q_off + e] = O_acc[e];
  }
}

extern "C" int hip_gqa_flash_prefill_f32(
    void* stream_ptr, const void* Q, const void* Kcache, const void* Vcache,
    void* O, int B, int Hq, int G, int sq, int skv, int d, int max_seq,
    int past_len, float scale, int local_window_size, const void* head_sink,
    int num_heads, int smooth_softmax) {
  if (G <= 0 || Hq % G != 0) {
    fprintf(stderr, "hip_gqa_flash_prefill_f32: Hq=%d not divisible by G=%d\n",
            Hq, G);
    return -1;
  }
  if (d != 64 && d != 96 && d != 128 && d != 256) {
    fprintf(stderr,
            "hip_gqa_flash_prefill_f32: unsupported d=%d (must be 64/96/128/256)\n",
            d);
    return -1;
  }
  if (B <= 0 || sq <= 0)
    return 0;

  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  const float* fQ    = static_cast<const float*>(Q);
  const float* fK    = static_cast<const float*>(Kcache);
  const float* fV    = static_cast<const float*>(Vcache);
  float* fO          = static_cast<float*>(O);
  const float* fSink = static_cast<const float*>(head_sink);
  const int nh       = num_heads > 0 ? num_heads : Hq;

  (void)hipGetLastError();
  // More splits help until the blocks alone fill the GPU. Heads of 96 dims and
  // up use several waves per split, so they get there with fewer blocks.
  const int blocks_x = (sq + WAVE_SIZE - 1) / WAVE_SIZE;
  const bool few_blocks = blocks_x * B * Hq < 64;
  dim3 grid(blocks_x, B * Hq);
  #define LAUNCH_PREFILL_F32(D_, S_)                                           \
    gqa_flash_prefill_f32_kernel<D_, S_>                                       \
        <<<grid, (((D_) + 63) / 64) * (S_) * WAVE_SIZE, 0, stream>>>(          \
            fQ, fK, fV, fO, Hq, G, sq, skv, max_seq, past_len, scale,          \
            local_window_size, fSink, nh, smooth_softmax)
  if (d == 64)                     LAUNCH_PREFILL_F32(64, 8);
  else if (d == 96 && few_blocks)  LAUNCH_PREFILL_F32(96, 8);
  else if (d == 96)                LAUNCH_PREFILL_F32(96, 4);
  else if (d == 128 && few_blocks) LAUNCH_PREFILL_F32(128, 8);
  else if (d == 128)               LAUNCH_PREFILL_F32(128, 4);
  // Four waves per split: eight splits would need 64 KB of LDS.
  else                             LAUNCH_PREFILL_F32(256, 4);
  #undef LAUNCH_PREFILL_F32
  GQA_RETURN_LAUNCH_STATUS();
}
#endif // !defined(HIP_EP_DEVICE_ONLY)
