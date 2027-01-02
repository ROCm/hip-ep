/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// GQA runtime wrapper (self-contained: optimized fused fast path + legacy
// decomposed hipBLASLt fallback).
//
// The generated IR calls `wrap_group_query_attention_host_length`, or
// `wrap_group_query_attention_ring_f16` for proven FP16 Ring candidates.
// Path selection:
//
//   * Common fp16 causal GQA (head_dim in {64,96,128,256}, templated decode
//     geometry) -> optimized fused custom kernels:
//       prefill (sq > 1): [split] -> [rope] -> kv-cache update ->
//                         hip_gqa_flash_prefill
//       decode  (sq == 1): [split] -> [rope] -> kv-cache update ->
//                         hip_gqa_flash_decode
//     Decode additionally covers the sliding window and the head sink /
//     smooth softmax: hip_gqa_flash_decode clamps kv_lo to
//     max(0, total_seq - window) in the split kernel and folds the sink into
//     the reduce denominator, and it autotunes (impl, split-count) per shape --
//     keying sliding layers on the window rather than the full context. Prefill
//     applies sinks through hip_gqa_flash_prefill for head_dim 64 and 96, and
//     sliding windows for head_dim 64, 96 and 128; unsupported prefill
//     geometries route to decomposed.
//
//   * Everything else the fused kernels do not implement (fp32, no_causal /
//     bidirectional, additive attention bias, other head_dim, untemplated
//     decode geometry) -> the feature-complete legacy decomposed hipBLASLt
//     pipeline gqa_forward_hipblaslt below. This is a verbatim port of the
//     proven gqa_back.cpp strategy (the read-only backup stays out of the
//     build); it keeps hip_gqa_fused_decode for decode geometries the v2
//     kernels do not template.
//
//   * The additive attention bias (onnx.Attention attn_mask) IS supported, but
//     only by the decomposed path (Step 8b adds it; a causal op then masks the
//     triangle in Step 9), so its presence forces the decomposed path.
//   * Symmetric per-channel INT8 KV cache (k/v_quant_type=PER_CHANNEL,
//     kv_cache_bit_width=8, static fp32 k/v_scale [G,d]) IS supported on the
//     fused path: new tokens are quantize-appended into the int8 cache; decode
//     reads int8 directly (bandwidth win), prefill dequantizes the cache
//     to fp16 once and reuses the tuned fp16 prefill (compute-bound ->
//     ~parity). fp32 activations (W4A32) reach that path through a per-call
//     fp32->fp16 cast of QKV / RoPE tables and an fp16->fp32 cast of the
//     output; fused kernels stay fp16-only.
//   * Inputs NEITHER path supports (other KV quantization, position ids,
//     qk_output) are rejected up front.
//===----------------------------------------------------------------------===//

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../op_state.h"
#include "../runtime_state_internal.h"
#include "cache_utils.h"
#include "error_check_macros.h"
#include "gqa_autotune.h"
#include "gqa_fused.h"
#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"
#include "kv_mirror.h"
#include "runtime_types.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <unordered_map>
#include <vector>

#define HIP_CHECK(cmd) HIP_CHECK_GOTO(cmd, cleanup)
#define HIPBLAS_CHECK(cmd) HIPBLAS_CHECK_GOTO(cmd, cleanup)

//===----------------------------------------------------------------------===//
// Legacy fast-path decode kernel (folded into gqa_kernel.hip as a legacy_*
// device kernel) backs the decomposed hipBLASLt fallback below. Its entry
// hip_gqa_fused_decode is declared (and HIP_KERNEL_API exported) in
// hip_custom_kernels.h, so the EP resolves it out of custom_kernels_<arch> at
// JIT link / native import.
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Dispatch helpers (shared by the fused and decomposed paths)
//===----------------------------------------------------------------------===//

// Env-var gate to cache seqlens_k_val across the GQA layers in a single
// forward pass. Default ON. Caching skips the per-layer
// hipMemcpyAsync(D2H) + hipStreamSynchronize on both paths after the first
// GQA call -- a 32-layer Llama decode then issues one D2H instead of 32,
// eliminating ~30-45 ms/token of pipeline stalls on Strix Halo. Set
// HIPDNN_EP_GQA_CACHE_SEQLENS=0 to disable (escape hatch for running against
// an older per-model bitcode without the begin_compute export, or for A/B
// measurement).
//
// Correctness depends on the EP-side MlirCustomOp::Compute() invoking
// hipdnn_ep_runtime_begin_compute(state) at the start of each forward pass to
// invalidate the cache. Older per-model bitcode without that symbol exported
// is detected at session creation and produces a LOG(WARNING) directing the
// user to set HIPDNN_EP_GQA_CACHE_SEQLENS=0 (otherwise the cache would survive
// across forward passes and return stale total_seq values).
static bool gqa_cache_seqlens_enabled() {
  static const bool enabled = [] {
    const char *v = std::getenv("HIPDNN_EP_GQA_CACHE_SEQLENS");
    // Default on; explicit "0" disables.
    return !v || std::strcmp(v, "0") != 0;
  }();
  return enabled;
}

// Sentinel returned by read_seqlens_k_for_dispatch when the pre-dispatch read
// is not applicable (multi-batch or missing seqlens_k_ptr) or failed (D2H copy
// / stream sync error). Outside the valid range of real seqlens_k values (-1 is
// the "no past" mark below; 0..max_seq are real). Callers must treat this as
// "no pre-read available" and fall back to the legacy per-call D2H readback
// site they already implement.
static constexpr int32_t kSeqlensKNotRead = -2;

// Read seqlens_k_val from device (or the per-Compute() cache, which is on
// unless HIPDNN_EP_GQA_CACHE_SEQLENS=0) once per call before the
// fused/decomposed dispatch decision. Two purposes:
//   1. Give the smart-dispatch heuristic access to total_seq for the decode
//      case (sq == 1) so it can compare against gqa_fused_decode_max_t().
//   2. Populate the per-Compute() cache for B == 1 so subsequent GQA layers
//      within the same forward pass reuse the value with zero D2H.
//
// Applies to B == 1 regardless of sq (both prefill and decode share the same
// seqlens_k pointer and benefit from caching). On B != 1 we return
// kSeqlensKNotRead because per-batch validation in the multi-batch path
// requires reading every entry; the legacy readback site there handles it.
//
// Behaviour:
//   - cache enabled and hit:  zero D2H, return cached value.
//   - cache enabled and miss: one D2H + sync, populate cache, return.
//   - cache disabled:         one D2H + sync, return (no cache write).
//   - B != 1, !seqlens_k_ptr, or D2H/sync failure: return kSeqlensKNotRead.
//
// The returned int32_t is the raw device value: 0..max_seq is the live
// (total_seq - 1). -1 is an older mark for "no past", which callers map to
// total_seq=sq, past_len=0. ONNX Runtime refuses it as out of range.
//
// no_past_length: sq for a causal call without a past, else 0. Without a past
// it is the only valid total_seq. The cache knows a buffer by its address, and
// a pooled buffer can hold the length of another attention later in the pass,
// so a cached value that does not match it is not used.
static int32_t read_seqlens_k_for_dispatch(hipStream_t stream,
                                           const void *seqlens_k_ptr, int64_t B,
                                           RuntimeState *state,
                                           std::optional<int32_t> host_length,
                                           int64_t no_past_length = 0) {
  if (!seqlens_k_ptr || B != 1)
    return kSeqlensKNotRead;

  // This value is local to the call. Do not read or update the pointer cache.
  // The compiler proves that the buffer contains the same value.
  if (host_length)
    return *host_length;

  if (gqa_cache_seqlens_enabled() && state && state->seqlens_k_cached_valid &&
      state->seqlens_k_cached_ptr == seqlens_k_ptr &&
      (no_past_length == 0 || state->seqlens_k_cached_val < 0 ||
       state->seqlens_k_cached_val + int64_t{1} == no_past_length))
    return state->seqlens_k_cached_val;

  int32_t seqlens_k_val = 0;
  if (hipMemcpyAsync(&seqlens_k_val, seqlens_k_ptr, sizeof(int32_t),
                     hipMemcpyDeviceToHost, stream) != hipSuccess)
    return kSeqlensKNotRead;
  if (hipStreamSynchronize(stream) != hipSuccess)
    return kSeqlensKNotRead;

  if (gqa_cache_seqlens_enabled() && state) {
    state->seqlens_k_cached_val = seqlens_k_val;
    state->seqlens_k_cached_ptr = seqlens_k_ptr;
    state->seqlens_k_cached_valid = true;
  }
  return seqlens_k_val;
}

// FA-2 split-K decode workspace capacity, in splits (matches gqa_kernel.hip).
static constexpr int kFlashDecodeMaxSplits = 64;

// Geometry gate for the flash_decode kernel template instantiations. The scalar
// decode kernel is templated for HpG in {1,2,3,4,5,6,8,16} and 9 at d=128 (so
// it covers MHA and the common GQA ratios, incl. Qwen2.5-14B's 40:8=5 and the
// Qwen3.6/3.8-27B 24:4=6) at d in {64,96,128,256} (d=96 covers Phi-3-mini
// 32:32, d=256 Qwen3-family 16:4 heads); WMMA is layered on top inside the
// kernel where it helps (d 64/128 only). Anything outside this set has no
// decode kernel. v_from_k says the K and V caches are one buffer, which the
// wide kernel needs at d=576.
static inline bool flash_decode_geometry_ok(int64_t H, int64_t G, int64_t d,
                                            bool v_from_k) {
  if (G <= 0)
    return false;
  // Absorbed multi-head latent attention (gqa_flash_decode_wide_kernel).
  if ((d == 320 && H == 32 * G) || (d == 576 && H == 20 * G && v_from_k))
    return true;
  if (d != 64 && d != 96 && d != 128 && d != 256)
    return false;
  int64_t hpg = H / G;
  if (hpg * G != H)
    return false;
  // HpG=9 is instantiated at d=128 only.
  if (hpg == 9)
    return d == 128;
  return hpg == 1 || hpg == 2 || hpg == 3 || hpg == 4 || hpg == 5 || hpg == 6 ||
         hpg == 8 || hpg == 16;
}

// Head dims and query heads per KV head the native fp32 kernels are built for.
// Decode is narrower than the fp16 set: no HpG 9 and no d 320.
static bool fp32_flash_geometry_ok(int64_t H, int64_t G, int64_t d,
                                   bool is_decode) {
  if (d != 64 && d != 96 && d != 128 && d != 256)
    return false;
  return !is_decode || (flash_decode_geometry_ok(H, G, d, false) && H / G != 9);
}

// HIPDNN_EP_GQA_FP32_DECOMPOSED=1 sends fp32 GQA to the decomposed hipBLASLt
// pipeline instead of the native fp32 kernels, to compare the two.
static bool gqa_fp32_decomposed_forced() {
  static const bool forced = [] {
    const char *v = std::getenv("HIPDNN_EP_GQA_FP32_DECOMPOSED");
    return v && std::strcmp(v, "0") != 0;
  }();
  return forced;
}

// Logical storage format of the KV cache the fused path must read/write. This
// is the single vocabulary the rest of gqa.cpp branches on; adding a new
// quantized cache (e.g. INT4 per-channel, FP8) means adding an entry here, a
// branch in classify_kv_cache(), a case in kv_dtype_abi() and the matching
// kernel specialization downstream -- NOT a new boolean threaded through every
// signature, and not scattering `k_quant_type == N` checks through wrap_*.
enum class KvCacheFormat {
  Fp16,           // unquantized (default path)
  Int8PerChannel, // symmetric per-channel int8, static fp32 scales [G,d]
};

// Map the runtime KvCacheFormat onto the kernel ABI dtype code (hip_kv_dtype_t
// in hip_custom_kernels.h). Single choke point: one case per format, so the
// kernel entries stay dtype-driven (switch) rather than
// boolean/pointer-sniffing.
static inline int kv_dtype_abi(KvCacheFormat f) {
  switch (f) {
  case KvCacheFormat::Int8PerChannel:
    return HIP_KV_DTYPE_INT8;
  case KvCacheFormat::Fp16:
  default:
    return HIP_KV_DTYPE_FP16;
  }
}

// Granule the sliding-window write-skip is rounded down to. The windowed v6x
// prefill loads whole BKV-key tiles from floor(lo / BKV) * BKV, so the keys of
// its first tile below lo are masked but still read, and a masked key still
// multiplies its V row by 0, which keeps a NaN a NaN. Every windowed v6x BKV
// (32, 64) divides this, so a tile never straddles the write bound.
constexpr int64_t kWindowCopyAlign = 64;

// First past position a sliding-window call (window > 0) copies into a
// separate present buffer. A call's query rows sit at [past_len, past_len +
// sq), so the oldest key any of them attends to is past_len - window + 1, the
// same bound the decode kernels clamp kv_lo to and the decomposed pipeline
// narrows its GEMMs to. Rounding it down covers the v6x tile reads above.
//
// It holds across calls too: the next call has a larger past_len, so its bound
// is at least this one, and whichever path serves it -- fused or decomposed,
// prefill or decode -- reads only what this call wrote. Every separate-buffer
// concat of a windowed call must take its bound from here for that to hold.
static int64_t window_copy_lo(int64_t past_len, int64_t window) {
  if (window <= 0)
    return 0;
  const int64_t lo = past_len - window + 1;
  return lo > 0 ? lo / kWindowCopyAlign * kWindowCopyAlign : 0;
}

//===----------------------------------------------------------------------===//
// KV cache update: concat past+new, append new tokens in place, or (no_causal)
// the bidirectional copy/append branch used by the decomposed pipeline.
//===----------------------------------------------------------------------===//
// past_buf_seq is the buffer dim of past_key (may exceed past_len for
// pre-allocated caches). seqlens_k_ptr: when non-null on the append path the
// kernel reads past_len from device memory (zero D2H). The fused path calls
// this with the default no_causal=false / skv=-1 / kv_bnsd=false; the
// decomposed pipeline passes them for the no_causal cases, where kv_bnsd states
// whether new_key/new_value are rank-4 BNSD (MultiHeadAttention cross-attn) or
// rank-3 BSHD (onnx.Attention / GQA). Returns 0 on success.
//
// kv_format: for any quantized format (Int8PerChannel today, INT4/FP8 later)
// the (causal) concat/append quantizes the incoming fp16 K/V with the static
// per-channel k_scale/v_scale into the quantized present cache instead of a
// plain copy. Only the causal concat/append tail honours it (the no_causal
// Whisper branches are fp16/fp32-only), so the format decision lives here
// rather than in a separate helper or at each call site.
//
// copy_lo bounds the separate-buffer concat from below: past positions
// [0, copy_lo) are not copied into present and are left whatever the allocator
// held. A sliding-window call passes window_copy_lo() below, which no read of
// this call or any later one goes beneath; everyone else passes 0. It is
// required rather than defaulted so that a new call site has to say which it
// is. The append branches ignore it: they only ever write the new tokens, and
// an in-place cache has no prefix to copy in the first place.
static int update_kv_cache(hipStream_t stream, const void *past_key,
                           const void *past_value, const void *new_key,
                           const void *new_value, void *present_key,
                           void *present_value, int B, int past_len, int sq,
                           int G, int d, int past_buf_seq, int present_seq,
                           const void *seqlens_k_ptr, int elem_sz, int copy_lo,
                           bool no_causal = false, int skv = -1,
                           KvCacheFormat kv_format = KvCacheFormat::Fp16,
                           const void *k_scale = nullptr,
                           const void *v_scale = nullptr,
                           bool kv_bnsd = false) {
  // no_causal: bidirectional attention with no past KV (Whisper encoder /
  // cross-attn, and Gemma-3n-style KV-cache-sharing decoder layers). The KV to
  // attend over is the FULL `new_key`/`new_value` (Skv tokens), not `sq`
  // newly-appended ones, and it must be staged into the BNSD present cache the
  // GEMMs read. Which staging is correct depends on the SOURCE LAYOUT, not on
  // sq vs Skv:
  //   * kv_bnsd (MultiHeadAttention cross-attn): `key`/`value` are rank-4 BNSD
  //     [B, G, Skv, d], already in the present_key layout, so a straight D2D
  //     copy of all Skv tokens populates present_*.
  //   * otherwise (onnx.Attention / GQA lowerings): `key`/`value` are BSHD
  //     [B, Skv, G, d], so the append kernel transposes all Skv tokens to
  //     offset 0 -- past_len forced to 0 and seqlens_k=nullptr so it does NOT
  //     apply the +1 PAST-token convention.
  //
  // This used to key on sq != Skv, which held only by coincidence: the BNSD
  // producer happened to be the one with sq != Skv. A KV-sharing decode (sq=1,
  // Skv=history) is BSHD but took the copy, and since BSHD and BNSD are
  // byte-identical only at G == 1 that silently interleaved the KV heads across
  // the sequence for any G > 1 (Gemma 4 E4B, kv_num_heads=2), time-warping the
  // history each head saw.
  if (no_causal && skv >= 0 && kv_bnsd) {
    // Rank-4 BNSD source: layouts already match; straight D2D copy.
    // elem_sz is 2 (fp16) or 4 (fp32); the decomposed pipeline supports both.
    size_t bytes = static_cast<size_t>(B) * G * static_cast<size_t>(skv) * d *
                   static_cast<size_t>(elem_sz);
    if (hipMemcpyAsync(present_key, new_key, bytes, hipMemcpyDeviceToDevice,
                       stream) != hipSuccess)
      return -1;
    if (hipMemcpyAsync(present_value, new_value, bytes, hipMemcpyDeviceToDevice,
                       stream) != hipSuccess)
      return -1;
    return 0;
  }
  if (no_causal) {
    // BSHD source: transpose all the KV to offset 0. `src_tokens` is Skv when
    // the caller supplied it (KV-sharing decode hands us the full history with
    // Skv != sq) and sq otherwise (encoder self-attn, where they are equal).
    // no_causal is fp16/fp32 only (decomposed pipeline), never quantized.
    const int src_tokens = (skv >= 0) ? skv : sq;
    OP_ROCTX_MARK("hip_ep.op.gqa.kv.append");
    if (hip_gqa_kv_cache_append(stream, new_key, present_key, B, src_tokens, G,
                                d, present_seq, /*past_len=*/0,
                                /*seqlens_k_ptr=*/nullptr, elem_sz,
                                HIP_KV_DTYPE_FP16, /*scale=*/nullptr) != 0)
      return -1;
    if (hip_gqa_kv_cache_append(stream, new_value, present_value, B, src_tokens,
                                G, d, present_seq, /*past_len=*/0,
                                /*seqlens_k_ptr=*/nullptr, elem_sz,
                                HIP_KV_DTYPE_FP16, /*scale=*/nullptr) != 0)
      return -1;
    return 0;
  }
  // Quantized cache: pass the per-channel scale so the kernel quantizes on
  // write; fp16/fp32: pass nullptr for a plain copy. The append/concat entries
  // dispatch on kv_dtype, so no separate per-format code path is needed here.
  const int kv_dtype = kv_dtype_abi(kv_format);
  const bool quantized = (kv_format != KvCacheFormat::Fp16);
  const void *k_sc = quantized ? k_scale : nullptr;
  const void *v_sc = quantized ? v_scale : nullptr;
  if (past_key && past_len > 0 && past_key != present_key) {
    // Separate-buffer concat: needs host-side past_len for stride computation.
    OP_ROCTX_MARK("hip_ep.op.gqa.kv.concat");
    if (hip_gqa_kv_cache_concat(stream, past_key, new_key, present_key, B,
                                past_len, sq, G, d, past_buf_seq, present_seq,
                                elem_sz, kv_dtype, k_sc, copy_lo) != 0)
      return -1;
    if (hip_gqa_kv_cache_concat(stream, past_value, new_value, present_value, B,
                                past_len, sq, G, d, past_buf_seq, present_seq,
                                elem_sz, kv_dtype, v_sc, copy_lo) != 0)
      return -1;
  } else {
    // In-place append: kernel can read past_len from device via seqlens_k_ptr.
    OP_ROCTX_MARK("hip_ep.op.gqa.kv.append");
    if (hip_gqa_kv_cache_append(stream, new_key, present_key, B, sq, G, d,
                                present_seq, past_len, seqlens_k_ptr, elem_sz,
                                kv_dtype, k_sc) != 0)
      return -1;
    if (hip_gqa_kv_cache_append(stream, new_value, present_value, B, sq, G, d,
                                present_seq, past_len, seqlens_k_ptr, elem_sz,
                                kv_dtype, v_sc) != 0)
      return -1;
  }
  return 0;
}

//===----------------------------------------------------------------------===//
// Fused-only forward: fp16, causal, GQA. No hipBLASLt, no decomposed fallback.
//===----------------------------------------------------------------------===//

#if HIP_EP_RING_ENABLED != 0
// Set before starting inference. Only an explicit "1" opts into Ring;
// compiling the implementation never changes the default GQA selection.
static bool gqa_ring_requested() {
  static const bool enabled = [] {
    const char *value = std::getenv("HIPDNN_EP_USE_RING_ATTENTION");
    return value && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}

// Return 1 for a valid call outside Ring's context bound, 0 on success, and
// -1 on failure. Validate every writable range before updating either cache.
static int gqa_forward_ring(RuntimeState *state, hipStream_t stream,
                            const void *query, const void *key,
                            const void *value, const void *past_key,
                            const void *past_value, const void *seqlens_k,
                            void *output, void *present_key,
                            void *present_value, int64_t sq, int64_t capacity,
                            int64_t past_capacity,
                            std::optional<int32_t> host_length) {
  int32_t last =
      read_seqlens_k_for_dispatch(stream, seqlens_k, 1, state, host_length);
  if (last < -1) {
    fprintf(stderr, "Ring GQA: failed or invalid sequence-length read\n");
    return -1;
  }
  int64_t total = last == -1 ? sq : int64_t(last) + 1;
  int64_t past = total - sq;
  if (past < 0 || total > capacity || capacity > INT32_MAX ||
      past_capacity < 0 || past_capacity > INT32_MAX ||
      (past && (!past_key || !past_value || past > past_capacity)) ||
      ((past_key == present_key) != (past_value == present_value)) ||
      (past_key == present_key && past_capacity != capacity)) {
    fprintf(stderr,
            "Ring GQA: invalid cache lengths or inconsistent cache aliases\n");
    return -1;
  }
  if (total > HIP_EP_RING_MAX_KV_LENGTH)
    return 1;

  struct Range {
    const void *ptr;
    size_t bytes;
  };
  auto overlaps = [](Range a, Range b) {
    if (!a.ptr || !b.ptr || !a.bytes || !b.bytes)
      return false;
    uintptr_t x = reinterpret_cast<uintptr_t>(a.ptr);
    uintptr_t y = reinterpret_cast<uintptr_t>(b.ptr);
    if (a.bytes > UINTPTR_MAX - x || b.bytes > UINTPTR_MAX - y)
      return true;
    return x < y + b.bytes && y < x + a.bytes;
  };
  const size_t qbytes = size_t(sq) * 24 * 256 * 2;
  const size_t newbytes = size_t(sq) * 4 * 256 * 2;
  const size_t cachebytes = size_t(capacity) * 4 * 256 * 2;
  const size_t pastbytes = size_t(past_capacity) * 4 * 256 * 2;
  Range q{query, qbytes}, k{key, newbytes}, v{value, newbytes},
      o{output, qbytes};
  Range pk{present_key, cachebytes}, pv{present_value, cachebytes};
  Range oldk{past_key, pastbytes}, oldv{past_value, pastbytes};
  bool invalid = overlaps(pk, pv) || overlaps(pk, oldv) || overlaps(pv, oldk) ||
                 (past_key != present_key && overlaps(pk, oldk)) ||
                 (past_value != present_value && overlaps(pv, oldv));
  for (Range input : {q, k, v, o})
    invalid |= overlaps(pk, input) || overlaps(pv, input);
  for (Range input : {q, k, v, oldk, oldv})
    invalid |= overlaps(o, input);
  if (invalid) {
    fprintf(stderr, "Ring GQA: overlapping input/output/cache buffers\n");
    return -1;
  }
  const size_t bytes = hip_gqa_ring_workspace(int(sq), int(total));
  if (bytes && hipdnn_ep_state_ensure_workspace(state, bytes) != 0)
    return -1;
  void *workspace = bytes ? hipdnn_ep_state_get_workspace(state) : nullptr;
  if (bytes && !workspace)
    return -1;
  for (Range input : {q, k, v, o, pk, pv, oldk, oldv}) {
    if (overlaps({workspace, bytes}, input)) {
      fprintf(stderr, "Ring GQA: workspace overlaps an input or output\n");
      return -1;
    }
  }
  // Pass the validated host length to the same cache-update helper used by
  // existing GQA; append exactly once and avoid a second device length read.
  if (update_kv_cache(stream, past_key, past_value, key, value, present_key,
                      present_value, 1, int(past), int(sq), 4, 256,
                      int(past_capacity), int(capacity), nullptr, 2, 0) != 0)
    return -1;
  RUNTIME_DEBUG_LOG("[REAL] Ring GQA q=%lld past=%lld capacity=%lld\n",
                    (long long)sq, (long long)past, (long long)capacity);
  return hip_gqa_ring_attention(stream, query, present_key, present_value,
                                output, int(sq), int(past), int(capacity),
                                workspace, bytes) == 0
             ? 0
             : -1;
}
#endif

static int gqa_forward_fused(
    RuntimeState *state, hipStream_t stream,
    const void *query,    // BSHD [B, sq, H, d] or packed [B, sq, (H+2G)*d]
    const void *key,      // BSHD [B, sq, G, d] or null (packed QKV)
    const void *value,    // BSHD [B, sq, G, d] or null (packed QKV)
    const void *past_key, // BNSD [B, G, past_buf_seq, d] or null
    const void *past_value, const void *seqlens_k_ptr, const void *cos_cache,
    const void *sin_cache, void *output, void *present_key, void *present_value,
    int64_t B, int64_t sq, int64_t skv, int64_t past_buf_seq, int64_t H,
    int64_t G, int64_t d, float scale, int64_t do_rotary, int64_t rotary_dim,
    const void *k_scale = nullptr, const void *v_scale = nullptr,
    KvCacheFormat kv_format = KvCacheFormat::Fp16,
    const void *head_sink = nullptr, bool use_smooth_softmax = false,
    int local_window_size = -1,
    std::optional<int32_t> host_length = std::nullopt,
    // [key_bias_batch, key_bias_len] fp16 per-key additive bias, or null.
    const void *key_bias = nullptr, int64_t key_bias_batch = 0,
    int64_t key_bias_len = 0, bool reuse_past_kv = false,
    int64_t element_size_bytes = 2) {
  // One row per batch entry, or one row shared by all of them.
  const int key_bias_stride =
      key_bias && key_bias_batch > 1 ? static_cast<int>(key_bias_len) : 0;

  // reuse_past_kv: attend over the given fp16 past (stride past_buf_seq) with
  // no new key/value to append, no rope and no present to fill.
  if (reuse_past_kv) {
    if (kv_format != KvCacheFormat::Fp16 || key || value || present_key ||
        present_value || (do_rotary && cos_cache && sin_cache))
      return -1;
    present_key = const_cast<void *>(past_key);
    present_value = const_cast<void *>(past_value);
    skv = past_buf_seq;
  }

  // Any non-fp16 cache reads/writes quantized bytes on the concat/append/decode
  // path; the specific scheme is carried by kv_format (extensible to INT4/FP8).
  const bool kv_quantized = (kv_format != KvCacheFormat::Fp16);
  const int64_t present_seq = skv; // present_key buffer stride (may be max_seq)
  const size_t elem_sz = static_cast<size_t>(element_size_bytes);
  const bool is_fp32 = (elem_sz == 4);
  const bool need_rope = do_rotary && cos_cache && sin_cache;
  const bool packed_qkv = (!key && !value) && !reuse_past_kv;

  // B==1 pre-read (cached per Compute) feeds host past_len where needed.
  const int32_t seqlens_k_pre =
      read_seqlens_k_for_dispatch(stream, seqlens_k_ptr, B, state, host_length,
                                  /*no_past_length=*/past_key ? 0 : sq);

  const size_t Q_full_bytes = static_cast<size_t>(B) * sq * H * d * elem_sz;
  const size_t K_full_bytes = static_cast<size_t>(B) * sq * G * d * elem_sz;

  //===------------------------------------------------------------------===//
  // Decode (sq == 1)
  //===------------------------------------------------------------------===//
  if (sq == 1) {
    const void *qSrc = query;
    const void *kSrc = key;
    const void *vSrc = value;

    // past_len only needed host-side for the concat branch (separate buffers);
    // in-place caches let the kernels read it from device. For fp32, also
    // normalize the ORT prefill sentinel (seqlens_k == -1 -> past_len=0,
    // total_seq=1) when seqlens_k_pre is already cached.
    int64_t past_len = 0;
    int64_t decode_skv = skv;
    const void *decode_seqlens_k = seqlens_k_ptr;
    const bool need_host_past_len =
        seqlens_k_ptr && ((past_key && past_key != present_key) ||
                          (is_fp32 && seqlens_k_pre != kSeqlensKNotRead));
    if (need_host_past_len) {
      int32_t seqlens_k_val = 0;
      if (seqlens_k_pre != kSeqlensKNotRead) {
        seqlens_k_val = seqlens_k_pre;
      } else if (B > 1) {
        std::vector<int32_t> seqlens_k_host(B);
        if (hipMemcpyAsync(seqlens_k_host.data(), seqlens_k_ptr,
                           B * sizeof(int32_t), hipMemcpyDeviceToHost,
                           stream) != hipSuccess)
          return -1;
        if (hipStreamSynchronize(stream) != hipSuccess)
          return -1;
        seqlens_k_val = seqlens_k_host[0];
        for (int64_t b = 1; b < B; ++b) {
          if (seqlens_k_host[b] != seqlens_k_val) {
            fprintf(stderr,
                    "gqa_forward_fused (decode): per-batch seqlens_k not "
                    "supported with separate past/present buffers "
                    "(batch %lld has %d, batch 0 has %d)\n",
                    (long long)b, seqlens_k_host[b], seqlens_k_val);
            return -1;
          }
        }
      } else {
        if (hipMemcpyAsync(&seqlens_k_val, seqlens_k_ptr, sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess)
          return -1;
        if (hipStreamSynchronize(stream) != hipSuccess)
          return -1;
      }
      if (seqlens_k_val < 0) {
        past_len = 0; // ORT prefill sentinel
        if (is_fp32) {
          decode_skv = sq;
          decode_seqlens_k = nullptr;
        }
      } else {
        int64_t total_seq = static_cast<int64_t>(seqlens_k_val) + 1;
        int64_t past_len_check = total_seq - sq;
        if (total_seq < 1 || past_len_check < 0 || total_seq > present_seq ||
            past_len_check > past_buf_seq) {
          fprintf(stderr,
                  "gqa_forward_fused (decode): invalid seqlens_k[0]+1=%lld "
                  "(sq=%lld, past_len=%lld, present_seq=%lld, "
                  "past_buf_seq=%lld)\n",
                  (long long)total_seq, (long long)sq,
                  (long long)past_len_check, (long long)present_seq,
                  (long long)past_buf_seq);
          return -1;
        }
        past_len = past_len_check;
      }
    } else if (!seqlens_k_ptr) {
      past_len = skv - sq;
    }
    if (past_len < 0)
      past_len = 0;

    // Decode has a SINGLE path: hip_gqa_flash_decode. It selects WMMA (D64/
    // HpG>=8) vs scalar internally and serves GQA and MHA (HpG==1) alike, by
    // GEOMETRY only -- never by KV depth. There is no legacy fused fallback;
    // geometries the kernel cannot template are rejected here.
    if (!flash_decode_geometry_ok(H, G, d, present_key == present_value)) {
      fprintf(stderr,
              "gqa_forward_fused (decode): unsupported geometry H=%lld G=%lld "
              "d=%lld (HpG must be 1/2/3/4/5/6/8/16 and d 64/96/128/256, "
              "HpG 9 at d 128, HpG 32 at d 320, or HpG 20 at d 576 with V "
              "read from the K cache)\n",
              (long long)H, (long long)G, (long long)d);
      return -1;
    }

    // One combined workspace request: [split? | rope-temp? | flash-partials].
    const size_t split_bytes =
        packed_qkv ? (Q_full_bytes + K_full_bytes + K_full_bytes) : 0;
    const size_t rope_temp_bytes =
        need_rope ? (Q_full_bytes + K_full_bytes) : 0;
    const size_t flash_partials_bytes = static_cast<size_t>(B) * H *
                                        kFlashDecodeMaxSplits * (d + 2) *
                                        sizeof(float);
    const size_t total_ws_bytes =
        split_bytes + rope_temp_bytes + flash_partials_bytes;
    if (total_ws_bytes > 0 &&
        hipdnn_ep_state_ensure_workspace(state, total_ws_bytes) != 0)
      return -1;

    const size_t off_split = 0;
    const size_t off_rope = off_split + split_bytes;
    const size_t off_partials = off_rope + rope_temp_bytes;

    if (packed_qkv) {
      char *ws = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
      void *d_Qsplit = ws + off_split;
      void *d_Ksplit = ws + off_split + Q_full_bytes;
      void *d_Vsplit = ws + off_split + Q_full_bytes + K_full_bytes;
      OP_ROCTX_MARK("hip_ep.op.gqa.prep.split_qkv");
      if (hip_gqa_split_qkv(
              stream, query, d_Qsplit, d_Ksplit, d_Vsplit, static_cast<int>(B),
              static_cast<int>(sq), static_cast<int>(H), static_cast<int>(G),
              static_cast<int>(d), static_cast<int>(elem_sz)) != 0)
        return -1;
      qSrc = d_Qsplit;
      kSrc = d_Ksplit;
      vSrc = d_Vsplit;
    }

    if (need_rope) {
      char *ws = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
      void *d_Qroped = ws + off_rope;
      void *d_Kroped = ws + off_rope + Q_full_bytes;
      int half_rot = static_cast<int>(rotary_dim / 2);
      OP_ROCTX_MARK("hip_ep.op.gqa.prep.rope");
      if (hip_gqa_rope(stream, qSrc, d_Qroped, cos_cache, sin_cache,
                       static_cast<int>(B), static_cast<int>(sq),
                       static_cast<int>(H), static_cast<int>(d), half_rot,
                       static_cast<int>(past_len), decode_seqlens_k,
                       static_cast<int>(elem_sz)) != 0)
        return -1;
      if (hip_gqa_rope(stream, kSrc, d_Kroped, cos_cache, sin_cache,
                       static_cast<int>(B), static_cast<int>(sq),
                       static_cast<int>(G), static_cast<int>(d), half_rot,
                       static_cast<int>(past_len), decode_seqlens_k,
                       static_cast<int>(elem_sz)) != 0)
        return -1;
      qSrc = d_Qroped;
      kSrc = d_Kroped; // V is never RoPE'd.
    }

    // A growing present (an onnx.Attention export whose present is past +
    // seq) needs the separate-buffer concat every step. On a full-attention
    // layer the scalar decode kernel does that copy itself while staging its
    // tiles, so past is read once: one read and one write of the cache
    // against concat + decode's two reads and a write, which no decode
    // config (WMMA included) recovers. The copy also makes it bandwidth-bound
    // at far fewer splits than the table's decode entries, so it sizes its
    // own. The window case keeps the concat: it copies from a rounded-down
    // bound that the decode's exact kv_lo would not cover.
    const bool online_tune =
        hip_gqa_autotune_mode(state->gqa_autotune_policy) ==
        static_cast<int>(hipdnn_ep::GqaAutotuneMode::Online);
    const int64_t hpg = H / G;
    auto aligned16 = [](const void *p) {
      return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
    };
    const bool fused_copy =
        !online_tune && !is_fp32 && !kv_quantized && B == 1 && past_key &&
        past_value && past_len > 0 && past_key != present_key &&
        local_window_size <= 0 && d == 128 &&
        (hpg == 4 || hpg == 5 || hpg == 6 || hpg == 8) &&
        past_len <= past_buf_seq && past_len + 1 <= present_seq &&
        aligned16(past_key) && aligned16(past_value) && aligned16(kSrc) &&
        aligned16(vSrc) && aligned16(present_key) && aligned16(present_value);

    // Append the new token to the KV cache. Quantized cache:
    // quantize-and-append with the static per-channel scale; fp16 cache: plain
    // append. update_kv_cache dispatches on kv_format internally. On a
    // sliding-window layer the prefix below the window is never read again,
    // so it is not copied.
    if (!fused_copy && !reuse_past_kv &&
        update_kv_cache(
            stream, past_key, past_value, kSrc, vSrc, present_key,
            present_value, static_cast<int>(B), static_cast<int>(past_len),
            static_cast<int>(sq), static_cast<int>(G), static_cast<int>(d),
            static_cast<int>(past_buf_seq), static_cast<int>(present_seq),
            decode_seqlens_k, static_cast<int>(elem_sz),
            static_cast<int>(window_copy_lo(past_len, local_window_size)),
            /*no_causal=*/false, /*skv=*/-1, kv_format, k_scale, v_scale) != 0)
      return -1;

    {
      char *ws = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
      void *partials = ws + off_partials;
      // Decode is bandwidth-bound: a quantized cache is read directly (e.g.
      // int8 halves the DRAM traffic). One entry serves every format --
      // kv_dtype selects the code path inside the kernel; scales feed dequant.
      //
      // Decode structurally clamps kv_lo to the requested local window. Keep
      // the window in the LUT key: it changes the range the split-K kernels
      // scan and therefore the split count that wins.
      const int kv_dtype = kv_dtype_abi(kv_format);
      int drc;
      OP_ROCTX_MARK("hip_ep.op.gqa.attn.flash_decode");
      if (is_fp32) {
        drc = hip_gqa_flash_decode_f32(
            stream, qSrc, present_key, present_value, output, partials,
            static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
            static_cast<int>(d), static_cast<int>(decode_skv),
            static_cast<int>(present_seq), kFlashDecodeMaxSplits, scale,
            decode_seqlens_k, static_cast<int>(local_window_size), head_sink,
            use_smooth_softmax ? 1 : 0);
      } else if (fused_copy) {
        drc = hip_gqa_flash_decode_fused_copy(
            stream, qSrc, past_key, past_value, kSrc, vSrc, present_key,
            present_value, output, partials, static_cast<int>(B),
            static_cast<int>(H), static_cast<int>(G), static_cast<int>(d),
            static_cast<int>(past_len), static_cast<int>(past_buf_seq),
            static_cast<int>(present_seq), kFlashDecodeMaxSplits,
            /*splits=*/0, scale, head_sink, use_smooth_softmax ? 1 : 0,
            key_bias, key_bias_stride);
        RUNTIME_DEBUG_LOG("[REAL] GQA decode fused KV copy: past_len=%lld "
                          "hpg=%lld key_bias=%d\n",
                          (long long)past_len, (long long)hpg,
                          static_cast<int>(key_bias != nullptr));
      } else if (online_tune && std::isfinite(scale) && scale > 0 &&
                 !kv_quantized && !head_sink && !use_smooth_softmax &&
                 !key_bias && (d == 128 || d == 256) && aligned16(qSrc) &&
                 aligned16(present_key) && aligned16(present_value) &&
                 aligned16(partials)) {
        hip_gqa_decode_config_v2 selected{};
        drc = hip_gqa_flash_decode_online_v2(
            stream, qSrc, present_key, present_value, output, partials,
            static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
            static_cast<int>(d), static_cast<int>(skv),
            static_cast<int>(present_seq), kFlashDecodeMaxSplits, scale,
            seqlens_k_ptr, static_cast<int>(local_window_size), &selected,
            sizeof(selected));
        RUNTIME_DEBUG_LOG("[REAL] GQA decode online route=%d wmma=%d splits=%d "
                          "bkv=%d hb=%d\n",
                          selected.route, selected.use_wmma, selected.splits,
                          selected.bkv, selected.hb);
      } else if (online_tune) {
        drc = hip_gqa_flash_decode(
            stream, qSrc, present_key, present_value, output, partials,
            static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
            static_cast<int>(d), static_cast<int>(skv),
            static_cast<int>(present_seq), kFlashDecodeMaxSplits, scale,
            seqlens_k_ptr, static_cast<int>(local_window_size), head_sink,
            use_smooth_softmax ? 1 : 0, kv_dtype,
            kv_quantized ? k_scale : nullptr, kv_quantized ? v_scale : nullptr,
            key_bias, key_bias_stride);
      } else {
        // B==1 already paid (and caches) the seqlens_k read above, so the LUT
        // sees the length the kernel will actually scan without adding a sync.
        // For B>1 this is the host-known shape length, which is the upper
        // bound; the nearest-neighbour lookup answers it from the closest
        // measured length either way.
        int effective_skv = static_cast<int>(skv);
        if (seqlens_k_pre != kSeqlensKNotRead && seqlens_k_pre >= 0)
          effective_skv = seqlens_k_pre + 1;
        const hipdnn_ep::GqaDecodeRequest request{
            kv_dtype,
            static_cast<int>(B),
            static_cast<int>(H),
            static_cast<int>(G),
            static_cast<int>(d),
            effective_skv,
            kFlashDecodeMaxSplits,
            static_cast<int>(local_window_size)};
        if (std::isfinite(scale) && scale > 0 && !kv_quantized && !head_sink &&
            !use_smooth_softmax && !key_bias && (d == 128 || d == 256) &&
            aligned16(qSrc) && aligned16(present_key) &&
            aligned16(present_value) && aligned16(partials)) {
          hipdnn_ep::GqaDecodeResultV2 selected{};
          hip_gqa_autotune_resolve_decode_v2(state->gqa_autotune_policy,
                                             &request, &selected);
          if (selected.source == hipdnn_ep::GqaTuneSource::Heuristic) {
            // A true absent/incompatible-table miss uses the existing online
            // candidate selection. Valid legacy table answers stay table
            // answers.
            drc = hip_gqa_flash_decode_online_v2(
                stream, qSrc, present_key, present_value, output, partials,
                static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
                static_cast<int>(d), effective_skv,
                static_cast<int>(present_seq), kFlashDecodeMaxSplits, scale,
                seqlens_k_ptr, static_cast<int>(local_window_size),
                &selected.config, sizeof(selected.config));
          } else {
            drc = hip_gqa_flash_decode_configured_v2(
                stream, qSrc, present_key, present_value, output, partials,
                static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
                static_cast<int>(d), effective_skv,
                static_cast<int>(present_seq), kFlashDecodeMaxSplits, scale,
                seqlens_k_ptr, static_cast<int>(local_window_size), nullptr, 0,
                kv_dtype, nullptr, nullptr, nullptr, 0, &selected.config,
                sizeof(selected.config));
          }
          RUNTIME_DEBUG_LOG("[REAL] GQA decode v2 source=%s route=%d wmma=%d "
                            "splits=%d bkv=%d hb=%d\n",
                            hipdnn_ep::gqa_tune_source_name(selected.source),
                            selected.config.route, selected.config.use_wmma,
                            selected.config.splits, selected.config.bkv,
                            selected.config.hb);
        } else {
          hipdnn_ep::GqaDecodeResult selected;
          hip_gqa_autotune_resolve_decode(state->gqa_autotune_policy, &request,
                                          &selected);
          drc = hip_gqa_flash_decode_configured(
              stream, qSrc, present_key, present_value, output, partials,
              static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
              static_cast<int>(d), effective_skv, static_cast<int>(present_seq),
              kFlashDecodeMaxSplits, scale, seqlens_k_ptr,
              static_cast<int>(local_window_size), head_sink,
              use_smooth_softmax ? 1 : 0, kv_dtype,
              kv_quantized ? k_scale : nullptr,
              kv_quantized ? v_scale : nullptr,
              selected.config.use_wmma ? 1 : 0, selected.config.splits,
              selected.config.bkv, key_bias, key_bias_stride);
          RUNTIME_DEBUG_LOG(
              "[REAL] GQA decode config source=%s impl=%s splits=%d bkv=%d "
              "effective_skv=%d\n",
              hipdnn_ep::gqa_tune_source_name(selected.source),
              selected.config.use_wmma ? "wmma" : "scalar",
              selected.config.splits, selected.config.bkv, effective_skv);
        }
      }
      if (drc != 0)
        return -1;
      RUNTIME_DEBUG_LOG(
          "[REAL] flash GQA decode (%s): B=%lld skv=%lld H=%lld G=%lld "
          "d=%lld max_splits=%d window=%lld sink=%d smooth=%d\n",
          kv_quantized ? "quant" : (is_fp32 ? "fp32" : "fp16"), (long long)B,
          (long long)skv, (long long)H, (long long)G, (long long)d,
          kFlashDecodeMaxSplits, (long long)local_window_size,
          static_cast<int>(head_sink != nullptr),
          static_cast<int>(use_smooth_softmax));
    }
    return 0;
  }

  //===------------------------------------------------------------------===//
  // Prefill (sq > 1)
  //===------------------------------------------------------------------===//
  int64_t total_seq = skv;
  int64_t past_len = skv - sq;
  bool seqlens_k_sentinel = false;
  if (seqlens_k_ptr) {
    int32_t seqlens_k_val = 0;
    if (seqlens_k_pre != kSeqlensKNotRead) {
      seqlens_k_val = seqlens_k_pre;
    } else if (B > 1) {
      std::vector<int32_t> seqlens_k_host(B);
      if (hipMemcpyAsync(seqlens_k_host.data(), seqlens_k_ptr,
                         B * sizeof(int32_t), hipMemcpyDeviceToHost,
                         stream) != hipSuccess)
        return -1;
      if (hipStreamSynchronize(stream) != hipSuccess)
        return -1;
      seqlens_k_val = seqlens_k_host[0];
      for (int64_t b = 1; b < B; ++b) {
        if (seqlens_k_host[b] != seqlens_k_val) {
          fprintf(stderr,
                  "gqa_forward_fused: per-batch seqlens_k not supported "
                  "(batch %lld has %d, batch 0 has %d)\n",
                  (long long)b, seqlens_k_host[b], seqlens_k_val);
          return -1;
        }
      }
    } else {
      if (hipMemcpyAsync(&seqlens_k_val, seqlens_k_ptr, sizeof(int32_t),
                         hipMemcpyDeviceToHost, stream) != hipSuccess)
        return -1;
      if (hipStreamSynchronize(stream) != hipSuccess)
        return -1;
    }
    if (seqlens_k_val < 0) {
      total_seq = sq; // ORT prefill sentinel
      past_len = 0;
      seqlens_k_sentinel = true;
    } else {
      total_seq = static_cast<int64_t>(seqlens_k_val) + 1;
      past_len = total_seq - sq;
      if (total_seq < 1 || past_len < 0 || total_seq > present_seq ||
          past_len > past_buf_seq) {
        fprintf(
            stderr,
            "gqa_forward_fused (prefill): invalid seqlens_k[0]+1=%lld "
            "(sq=%lld, past_len=%lld, present_seq=%lld, past_buf_seq=%lld)\n",
            (long long)total_seq, (long long)sq, (long long)past_len,
            (long long)present_seq, (long long)past_buf_seq);
        return -1;
      }
    }
  }
  if (past_len < 0)
    past_len = 0;

  const void *qSrc = query;
  const void *kSrc = key;
  const void *vSrc = value;

  // Workspace: [split? | rope-temp? | i8-dequant K/V?]. The fp16 flash_prefill
  // reads the BNSD present cache + BSHD roped Q directly, so it needs no extra
  // scratch. For the INT8 cache we additionally dequantize the [0,total_seq)
  // cache range ONCE into an fp16 BNSD scratch (K and V) and run the tuned fp16
  // prefill on it -- prefill is compute-bound, so dequantizing per WMMA
  // fragment (re-done for every query tile) would be pure overhead; a single
  // dequant pass amortizes to ~parity with fp16.
  const size_t split_bytes =
      packed_qkv ? (Q_full_bytes + K_full_bytes + K_full_bytes) : 0;
  const size_t rope_temp_bytes = need_rope ? (Q_full_bytes + K_full_bytes) : 0;
  // 2 bytes/elem (fp16) x 2 (K and V).
  const size_t deq_kv_bytes =
      kv_quantized ? static_cast<size_t>(B) * G * total_seq * d * 2 * 2 : 0;
  // The versioned route is FP16-only; fp32 runs its own scalar kernels.
  const bool prefill_v2 = d == 256 && !is_fp32 && !kv_quantized && !head_sink &&
                          !use_smooth_softmax && !key_bias &&
                          std::isfinite(scale) && scale > 0;
  hipdnn_ep::GqaPrefillResultV2 prefill_selection{};
  bool prefill_online = false;
  if (prefill_v2) {
    const hipdnn_ep::GqaPrefillRequest request{
        hipdnn_ep::GqaPrefillVariant::V8x,
        static_cast<int>(B),
        static_cast<int>(H),
        static_cast<int>(G),
        static_cast<int>(d),
        static_cast<int>(sq),
        static_cast<int>(total_seq),
        local_window_size};
    hip_gqa_autotune_resolve_prefill_v2(state->gqa_autotune_policy, &request,
                                        &prefill_selection);
    prefill_online =
        hip_gqa_autotune_mode(state->gqa_autotune_policy) ==
            static_cast<int>(hipdnn_ep::GqaAutotuneMode::Online) ||
        prefill_selection.source == hipdnn_ep::GqaTuneSource::Heuristic;
  }
  size_t prefill_partial_bytes = 0;
  // A fixed unsliced LUT hit needs no partial storage. Online selection needs
  // the maximum scratch to evaluate both producer forms outside timed calls.
  if (prefill_v2 && total_seq > 8192 &&
      (prefill_online || prefill_selection.sliced) &&
      hip_gqa_prefill_workspace_size_v2(
          static_cast<int>(B), static_cast<int>(H), static_cast<int>(d),
          static_cast<int>(sq), static_cast<int>(present_seq),
          local_window_size, &prefill_partial_bytes))
    return -1;
  const size_t total_ws_bytes =
      split_bytes + rope_temp_bytes + deq_kv_bytes + prefill_partial_bytes;
  if (total_ws_bytes > 0 &&
      hipdnn_ep_state_ensure_workspace(state, total_ws_bytes) != 0)
    return -1;
  const size_t off_split = 0;
  const size_t off_rope = off_split + split_bytes;
  const size_t off_deq = off_rope + rope_temp_bytes;
  const size_t off_prefill_partial = off_deq + deq_kv_bytes;

  if (packed_qkv) {
    char *ws = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
    void *d_Qsplit = ws + off_split;
    void *d_Ksplit = ws + off_split + Q_full_bytes;
    void *d_Vsplit = ws + off_split + Q_full_bytes + K_full_bytes;
    OP_ROCTX_MARK("hip_ep.op.gqa.prep.split_qkv");
    if (hip_gqa_split_qkv(stream, query, d_Qsplit, d_Ksplit, d_Vsplit,
                          static_cast<int>(B), static_cast<int>(sq),
                          static_cast<int>(H), static_cast<int>(G),
                          static_cast<int>(d), static_cast<int>(elem_sz)) != 0)
      return -1;
    qSrc = d_Qsplit;
    kSrc = d_Ksplit;
    vSrc = d_Vsplit;
  }

  if (need_rope) {
    char *ws = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
    void *d_Qroped = ws + off_rope;
    void *d_Kroped = ws + off_rope + Q_full_bytes;
    int half_rot = static_cast<int>(rotary_dim / 2);
    OP_ROCTX_MARK("hip_ep.op.gqa.prep.rope");
    if (hip_gqa_rope(stream, qSrc, d_Qroped, cos_cache, sin_cache,
                     static_cast<int>(B), static_cast<int>(sq),
                     static_cast<int>(H), static_cast<int>(d), half_rot,
                     static_cast<int>(past_len), nullptr,
                     static_cast<int>(elem_sz)) != 0)
      return -1;
    if (hip_gqa_rope(stream, kSrc, d_Kroped, cos_cache, sin_cache,
                     static_cast<int>(B), static_cast<int>(sq),
                     static_cast<int>(G), static_cast<int>(d), half_rot,
                     static_cast<int>(past_len), nullptr,
                     static_cast<int>(elem_sz)) != 0)
      return -1;
    qSrc = d_Qroped;
    kSrc = d_Kroped; // V is never RoPE'd.
  }

  if (present_key && present_value && !reuse_past_kv) {
    // Quantized cache: quantize-and-append/concat; fp16: plain. update_kv_cache
    // dispatches on kv_format internally. The windowed v6x prefill starts at
    // the tile holding past_len - window + 1, which window_copy_lo covers.
    if (update_kv_cache(
            stream, past_key, past_value, kSrc, vSrc, present_key,
            present_value, static_cast<int>(B), static_cast<int>(past_len),
            static_cast<int>(sq), static_cast<int>(G), static_cast<int>(d),
            static_cast<int>(past_buf_seq), static_cast<int>(present_seq),
            seqlens_k_sentinel ? nullptr : seqlens_k_ptr,
            static_cast<int>(elem_sz),
            static_cast<int>(window_copy_lo(past_len, local_window_size)),
            /*no_causal=*/false, /*skv=*/-1, kv_format, k_scale, v_scale) != 0)
      return -1;
  }

  // Choose the KV the prefill attends over. fp16 cache: read present directly.
  // Quantized cache: dequantize [0,total_seq) into a compact fp16 BNSD scratch
  // ONCE and feed the tuned fp16 prefill (max_seq = total_seq). This attends
  // over the exact rounded values decode will later read, so prefill/decode
  // stay numerically consistent, and keeps prefill at ~fp16 speed (no
  // per-fragment dequant). (INT8 today; a new quantized format adds its dequant
  // here.)
  const void *kAttn = present_key;
  const void *vAttn = present_value;
  int attn_max_seq = static_cast<int>(present_seq);
  if (kv_quantized) {
    char *ws = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
    void *d_Kf16 = ws + off_deq;
    void *d_Vf16 =
        ws + off_deq + static_cast<size_t>(B) * G * total_seq * d * 2;
    OP_ROCTX_MARK("hip_ep.op.gqa.kv.dequant");
    if (hip_gqa_dequant_kv_i8_to_fp16(
            stream, present_key, d_Kf16, k_scale, static_cast<int>(B),
            static_cast<int>(total_seq), static_cast<int>(G),
            static_cast<int>(d), static_cast<int>(present_seq),
            static_cast<int>(total_seq)) != 0)
      return -1;
    if (hip_gqa_dequant_kv_i8_to_fp16(
            stream, present_value, d_Vf16, v_scale, static_cast<int>(B),
            static_cast<int>(total_seq), static_cast<int>(G),
            static_cast<int>(d), static_cast<int>(present_seq),
            static_cast<int>(total_seq)) != 0)
      return -1;
    kAttn = d_Kf16;
    vAttn = d_Vf16;
    attn_max_seq = static_cast<int>(total_seq);
  }

  // d64, d96 and d128 run v6x; d256 uses v8x. The versioned
  // d256 entry below also supports a positive window without a sink.
  const bool v8x_prefill = d == 256;
  const char *fused_prefill_kernel =
      is_fp32 ? "f32" : (v8x_prefill ? "v8x" : "v6x");
  int fp_rc;
  OP_ROCTX_MARK("hip_ep.op.gqa.attn.flash_prefill");
  if (is_fp32) {
    fp_rc = hip_gqa_flash_prefill_f32(
        stream, qSrc, kAttn, vAttn, output, static_cast<int>(B),
        static_cast<int>(H), static_cast<int>(G), static_cast<int>(sq),
        static_cast<int>(total_seq), static_cast<int>(d), attn_max_seq,
        static_cast<int>(past_len), scale, static_cast<int>(local_window_size),
        head_sink, static_cast<int>(H), use_smooth_softmax ? 1 : 0);
  } else if (prefill_v2) {
    const auto &resolved = prefill_selection;
    hip_gqa_prefill_config_v2 selected{resolved.config.hb, resolved.config.qw,
                                       resolved.config.mt, resolved.config.bkv,
                                       resolved.config.nd, resolved.sliced};
    char *ws = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
    void *partial = prefill_partial_bytes ? ws + off_prefill_partial : nullptr;
    const bool online = prefill_online;
    if (online)
      fp_rc = hip_gqa_flash_prefill_online_v2(
          stream, qSrc, kAttn, vAttn, output, partial, prefill_partial_bytes,
          static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
          static_cast<int>(sq), static_cast<int>(total_seq),
          static_cast<int>(d), attn_max_seq, static_cast<int>(past_len), scale,
          local_window_size, &selected, sizeof(selected));
    else
      fp_rc = hip_gqa_flash_prefill_configured_v2(
          stream, qSrc, kAttn, vAttn, output, partial, prefill_partial_bytes,
          static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
          static_cast<int>(sq), static_cast<int>(total_seq),
          static_cast<int>(d), attn_max_seq, static_cast<int>(past_len), scale,
          local_window_size, &selected, sizeof(selected));
    RUNTIME_DEBUG_LOG("[REAL] GQA prefill v2 source=%s online=%d nd=%d hb=%d "
                      "bkv=%d sliced=%d\n",
                      hipdnn_ep::gqa_tune_source_name(resolved.source), online,
                      selected.nd, selected.hb, selected.bkv, selected.sliced);
  } else if (hip_gqa_autotune_mode(state->gqa_autotune_policy) ==
             static_cast<int>(hipdnn_ep::GqaAutotuneMode::Online)) {
    fp_rc = hip_gqa_flash_prefill(
        stream, qSrc, kAttn, vAttn, output, static_cast<int>(B),
        static_cast<int>(H), static_cast<int>(G), static_cast<int>(sq),
        static_cast<int>(total_seq), static_cast<int>(d), attn_max_seq,
        static_cast<int>(past_len), scale, local_window_size, head_sink,
        static_cast<int>(H), use_smooth_softmax ? 1 : 0, key_bias,
        key_bias_stride);
  } else {
    const hipdnn_ep::GqaPrefillVariant variant =
        v8x_prefill ? hipdnn_ep::GqaPrefillVariant::V8x
                    : hipdnn_ep::GqaPrefillVariant::V6x;
    const hipdnn_ep::GqaPrefillRequest request{variant,
                                               static_cast<int>(B),
                                               static_cast<int>(H),
                                               static_cast<int>(G),
                                               static_cast<int>(d),
                                               static_cast<int>(sq),
                                               static_cast<int>(total_seq),
                                               local_window_size};
    hipdnn_ep::GqaPrefillResult selected;
    hip_gqa_autotune_resolve_prefill(state->gqa_autotune_policy, &request,
                                     &selected);
    auto launch_configured = [&](const hipdnn_ep::GqaPrefillConfig &config) {
      return hip_gqa_flash_prefill_v3_configured(
          stream, qSrc, kAttn, vAttn, output, static_cast<int>(B),
          static_cast<int>(H), static_cast<int>(G), static_cast<int>(sq),
          static_cast<int>(total_seq), static_cast<int>(d), attn_max_seq,
          static_cast<int>(past_len), scale, local_window_size, head_sink,
          static_cast<int>(H), use_smooth_softmax ? 1 : 0, config.hb, config.qw,
          config.mt, config.bkv, config.nd, key_bias, key_bias_stride);
    };
    fp_rc = launch_configured(selected.config);
    if (fp_rc != 0 && selected.source != hipdnn_ep::GqaTuneSource::Heuristic) {
      // Ask for the compiled-in heuristic directly. Re-running resolve_* would
      // just hand back the same neighbourhood's nearest point that was already
      // rejected.
      RUNTIME_DEBUG_LOG(
          "[REAL] rejected GQA prefill config (source=%s); using heuristic\n",
          hipdnn_ep::gqa_tune_source_name(selected.source));
      hipdnn_ep::GqaPrefillConfig heuristic;
      hip_gqa_autotune_fallback_prefill(&request, &heuristic);
      selected = {heuristic, hipdnn_ep::GqaTuneSource::Heuristic, 0.0f};
      fp_rc = launch_configured(selected.config);
    }
    RUNTIME_DEBUG_LOG("[REAL] GQA prefill config source=%s %s "
                      "hb=%d qw=%d mt=%d bkv=%d nd=%d\n",
                      hipdnn_ep::gqa_tune_source_name(selected.source),
                      fused_prefill_kernel, selected.config.hb,
                      selected.config.qw, selected.config.mt,
                      selected.config.bkv, selected.config.nd);
  }
  // window is logged because it selects the HAS_WINDOW instantiation, so a
  // dispatch that looks identical here can be two different kernels.
  RUNTIME_DEBUG_LOG(
      "[REAL] GQA fused prefill (%s d=%lld -> %s): B=%lld sq=%lld "
      "total_seq=%lld H=%lld G=%lld past_len=%lld sink=%d smooth=%d window=%d "
      "rc=%d\n",
      kv_quantized ? "quant" : (is_fp32 ? "fp32" : "fp16"), (long long)d,
      fused_prefill_kernel, (long long)B, (long long)sq, (long long)total_seq,
      (long long)H, (long long)G, (long long)past_len,
      static_cast<int>(head_sink != nullptr),
      static_cast<int>(use_smooth_softmax), local_window_size, fp_rc);
  return fp_rc != 0 ? -1 : 0;
}

//===----------------------------------------------------------------------===//
// Legacy decomposed hipBLASLt pipeline (verbatim port of gqa_back.cpp's
// strategy). Reached from wrap_group_query_attention for every case the
// optimized fused path does not implement. The read-only backup gqa_back.cpp
// stays out of the build; this is the production copy.
//===----------------------------------------------------------------------===//

// Env-var gate for the group-batched "no-expand" hipBLASLt GQA pipeline.
// When HIPDNN_EP_GQA_NO_EXPAND=1 (default) the Score and Value GEMMs read
// K and V directly from the BNSD [B, G, skv, d] present cache using
// strided-batched mode with batch = B*G and per-operand batch strides:
//   A (K or V):  stride = present_seq * d       (one BNSD group matrix)
//   B (Q or S):  stride = HPG * sq * d          (score)
//                         HPG * sq * total_seq  (value)
//   C (S or O):  stride = HPG * sq * total_seq  (score)
//                         HPG * sq * d          (value)
// This eliminates the explicit expand_kv_k / expand_kv_v kernels and the
// B*H*total_seq*d fp16 scratch buffers they wrote into.
//
// At sq == 1 (decode) BSHD [B, 1, H, d] and BNSD [B, H, 1, d] share the
// same memory, so Q and O are also read / written in place (no
// Q-transpose / O-transpose kernels). At sq > 1 (prefill) the Q-transpose
// and O-transpose kernels still run because the two layouts diverge.
//
// Output is S / O bit-identical (modulo fp16 rounding in a different GEMM
// tile schedule) to the expand + transpose path. Set
// HIPDNN_EP_GQA_NO_EXPAND=0 to fall back fully for A/B testing.
static bool gqa_no_expand_enabled() {
  static const bool enabled = [] {
    const char *v = std::getenv("HIPDNN_EP_GQA_NO_EXPAND");
    return !v || std::strcmp(v, "0") != 0;
  }();
  return enabled;
}

// Env-var gate for enabling the no-expand path on prefill (sq > 1). Default
// off: today only decode (sq == 1) takes the no-expand fast path, matching the
// verified pre-step-2 behaviour. Set HIPDNN_EP_GQA_NO_EXPAND_PREFILL=1 to opt
// prefill into the same group-batched pipeline -- same strides as decode, but
// with Q/O transpose kernels kept in place because BSHD and BNSD diverge at
// sq > 1.
//
// Keeping this behind a separate flag lets us A/B just the new prefill
// behaviour without touching decode. Once verified across model families
// (Mistral / Llama / GPT-OSS / ...), this can be folded into the main
// HIPDNN_EP_GQA_NO_EXPAND flag.
static bool gqa_no_expand_prefill_enabled() {
  static const bool enabled = [] {
    const char *v = std::getenv("HIPDNN_EP_GQA_NO_EXPAND_PREFILL");
    return v && std::strcmp(v, "0") != 0;
  }();
  return enabled;
}

// Byte budget for the pair of score matrices the decomposed prefill holds. Once
// the pair would exceed this, the prefill is tiled over query rows instead (see
// the chunking comment in gqa_forward_hipblaslt). Set
// HIPDNN_EP_GQA_SCORE_BUDGET_MB=0 to restore the untiled single-shot behaviour
// for A/B testing.
//
// The default is deliberately far above any shape that already runs well: at
// 1 GiB nothing tiles below roughly 3.5K tokens on a 16-head model, so short
// and medium sequences keep their existing kernel launch counts and descriptor
// cache entries exactly, and only the lengths whose score matrices are already
// tens of gigabytes change behaviour.
static size_t gqa_score_budget_bytes() {
  static const size_t budget = [] {
    const char *v = std::getenv("HIPDNN_EP_GQA_SCORE_BUDGET_MB");
    long long mb = 1024;
    if (v && *v) {
      char *end = nullptr;
      long long parsed = std::strtoll(v, &end, 10);
      if (end != v && parsed >= 0)
        mb = parsed;
    }
    return static_cast<size_t>(mb) * 1024u * 1024u;
  }();
  return budget;
}

// Query rows per chunk are rounded down to a multiple of this so the Score and
// Value GEMMs see a tile-friendly n. Only applied when it does not cost an
// extra chunk, since a ragged n on one chunk is cheaper than a whole extra
// pass.
static constexpr int64_t kScoreChunkAlign = 128;

// Chunk height for a windowed prefill, where chunking is worth doing for the
// key narrowing rather than to fit a byte budget (see the window clause in
// gqa_forward_hipblaslt).
//
// One alignment quantum, which is where a sweep puts the optimum. TTFT against
// the unchunked path, averaged over two reversed arm orders, every arm sharing
// one binary and differing only in this height:
//
//                  gemma-4-26B      gemma-4-12b       gemma3-4b
//   height        2K      16K      2K      16K      2K      16K
//    128       -8.8%    -5.9%   -10.2%   -6.1%   -4.9%   -4.5%   <-- here
//    256       -8.2%    -4.7%    -9.2%   -4.6%   -4.7%   -4.3%
//    384       -6.7%    -2.6%    -7.8%   -2.8%   -4.6%   -4.1%
//    512       -5.6%     0.0%    -6.4%   -0.6%   -4.5%   -3.4%
//    640       -5.1%    +0.7%    -5.8%   +0.9%   -4.0%   -2.5%
//
// Monotonic in all six columns, so a shorter chunk scoring fewer keys per row
// outweighs the extra passes and the smaller n it hands the GEMMs, at least
// down to the quantum. 128 is the floor worth testing: below it the chunk stops
// being a multiple of kScoreChunkAlign, which is what that constant is for. The
// two swept heights that are not multiples of it, 192 and 320, sit off the
// trend in four of the six columns, which is the same effect from the other
// side.
//
// The 640 row is a control rather than a candidate. At 16K the byte budget
// already chunks to about that height on its own, and forcing it there measures
// within 1% of not chunking at all -- which is what says the 16K gain here
// comes from going below the budget's choice, not from chunking per se.
//
// An earlier single-point sweep on the 12B at 2283 tokens read 128 as 0.7%
// worse than 256, and this constant was 2 x the quantum on that basis. The
// wider sweep reverses it: 128 is the argmin in 11 of 12 model/length/order
// cells and wins on the mean in all 12, by 0.7-1.6% on the Gemma-4 pair.
// gemma3-4b gains 0.2%, so its curve is flat and the choice does not matter
// there.
static constexpr int64_t kWindowChunkRows = kScoreChunkAlign;

// Env-var gate to force decode through the decomposed hipBLASLt pipeline
// instead of the fused custom kernel hip_gqa_fused_decode. Default off
// (fused path is preferred). Set HIPDNN_EP_GQA_DISABLE_FUSED_DECODE=1 to
// A/B against decomposed at sq==1 -- useful for measuring whether the custom
// fused kernel is actually faster than hipBLASLt's auto-tuned GEMMs at decode
// shapes.
static bool gqa_fused_decode_disabled() {
  static const bool disabled = [] {
    const char *v = std::getenv("HIPDNN_EP_GQA_DISABLE_FUSED_DECODE");
    return v && std::strcmp(v, "0") != 0;
  }();
  return disabled;
}

// Smart-dispatch threshold for the legacy GQA decode (sq == 1). When total_seq
// exceeds this value, dispatch routes through the decomposed hipBLASLt pipeline
// instead of the fused custom kernel hip_gqa_fused_decode. The fused kernel
// uses a serial-over-time scheme with cross-wave reductions on the critical
// path of every iteration, so it loses to the GEMM-based decomposed path on
// long sequences (measured ~12x slower at total_seq~=2048 on Strix Halo). When
// flash_decode is eligible we keep the fused branch active even at long
// total_seq -- flash_decode is exactly what this threshold was working around.
//
// Default 256 is a starter value pending a full threshold sweep. Set
// HIPDNN_EP_GQA_FUSED_DECODE_MAX_T=N to override (or a very large value like
// 999999 to effectively disable smart-dispatch and preserve the always-fused-
// when-eligible behaviour for A/B testing).
static int gqa_fused_decode_max_t() {
  static const int max_t = [] {
    const char *v = std::getenv("HIPDNN_EP_GQA_FUSED_DECODE_MAX_T");
    if (!v || !*v)
      return 256;
    char *end = nullptr;
    long parsed = std::strtol(v, &end, 10);
    if (end == v || parsed <= 0)
      return 256;
    return static_cast<int>(parsed);
  }();
  return max_t;
}

//===----------------------------------------------------------------------===//
// hipBLASLt layout helper
//===----------------------------------------------------------------------===//
static hipblasStatus_t setLayoutBatch(hipblasLtMatrixLayout_t layout,
                                      int32_t batchCount, int64_t stride) {
  hipblasStatus_t status;
  status = hipblasLtMatrixLayoutSetAttribute(
      layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount,
      sizeof(batchCount));
  if (status != HIPBLAS_STATUS_SUCCESS)
    return status;
  status = hipblasLtMatrixLayoutSetAttribute(
      layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
      sizeof(stride));
  return status;
}

//===----------------------------------------------------------------------===//
// GQA GEMM descriptor cache
//===----------------------------------------------------------------------===//
//
// hipBLASLt descriptors and heuristic-selected algorithms are created once per
// unique (m, n, k, batch, transA, ...) shape and reused for the process
// lifetime. This avoids repeated descriptor creation and heuristic queries on
// every GQA inference call in the decomposed (prefill) path.
struct GqaGemmKey {
  int64_t m, n, k, batch;
  // true = Score GEMM (K^T * Q); false = Value GEMM (V * S)
  bool transA;
  // true = HIP_R_32F C/D layouts (Score GEMM always accumulates fp32)
  bool outputFp32;
  // true = fp32 A/B inputs (Whisper no_causal); false = fp16
  bool inputFp32;
  // Explicit per-operand batch strides (elements); 0 = default dense stride
  // (m*k for A, n*k for B, n*m for C/D). Non-zero enables the no-expand layout
  // where K/V are shared across HPG heads (stride = present_seq*d over G
  // groups) while Q/O advance by HPG entries per group.
  int64_t strideA;
  int64_t strideB;
  int64_t strideC;
  bool operator==(const GqaGemmKey &o) const {
    return m == o.m && n == o.n && k == o.k && batch == o.batch &&
           transA == o.transA && outputFp32 == o.outputFp32 &&
           inputFp32 == o.inputFp32 && strideA == o.strideA &&
           strideB == o.strideB && strideC == o.strideC;
  }
};

struct GqaGemmKeyHash {
  size_t operator()(const GqaGemmKey &k) const {
    size_t h = 0;
    hash_combine_val(h, k.m);
    hash_combine_val(h, k.n);
    hash_combine_val(h, k.k);
    hash_combine_val(h, k.batch);
    hash_combine_val(h, k.transA);
    hash_combine_val(h, k.outputFp32);
    hash_combine_val(h, k.inputFp32);
    hash_combine_val(h, k.strideA);
    hash_combine_val(h, k.strideB);
    hash_combine_val(h, k.strideC);
    return h;
  }
};

/// Cached hipBLASLt state for a single GEMM shape.
/// Ownership: descriptors are created in queryOrCreateGemmState() and live for
/// the process lifetime (destroyed together when the owning op-state slot is
/// torn down, in GqaGemmCache's destructor).
struct GqaGemmCacheEntry {
  hipblasLtMatmulDesc_t desc;                     // matmul operation descriptor
  hipblasLtMatrixLayout_t layA, layB, layC, layD; // matrix layouts
  hipblasLtMatmulAlgo_t algo; // heuristic-selected algorithm
  size_t workspace_size;      // workspace bytes required by algo
};

struct GqaGemmCache {
  std::unordered_map<GqaGemmKey, GqaGemmCacheEntry, GqaGemmKeyHash> entries;
  // Destroys every cached hipBLASLt descriptor/layout entry. Defined
  // out-of-line below. Runs when the owning op-state slot is torn down
  // (GqaState's deleter), or in gqa_gemm_cache_destroy.
  ~GqaGemmCache();
};

// Per-instance GQA op-state (see op-state-slots-design.md): owns this
// instance's per-GEMM-shape hipBLASLt descriptor/algorithm cache. Replaces the
// former shared RuntimeState::gqa_gemm_cache, so concurrent sessions (and
// distinct GQA layers) no longer share one descriptor map.
struct GqaState : OpStateT<GqaState> {
  RuntimeState *tq4_owner = nullptr;
  float *tq4_constants = nullptr;
  int tq4_load_status = 0;
  ~GqaState() {
    if (tq4_constants)
      (void)hipdnn_ep_state_device_free(tq4_owner, tq4_constants);
  }
  GqaGemmCache cache;
};

// Resolve this GQA instance's descriptor cache from its op-state slot. Returns
// nullptr when the slot is unconstructed (init failure) -- callers propagate
// the error rather than lazily allocating, since the slot is built at session
// init.
static GqaGemmCache *get_gemm_cache(RuntimeState *state, int op_state_slot) {
  GqaState *gs = GqaState::get_op_state(state, op_state_slot);
  return gs ? &gs->cache : nullptr;
}

// `cache`, when given, is the caller's own descriptor cache and takes the
// place of the op-state slot's.
static const GqaGemmCacheEntry *
queryOrCreateGemmState(RuntimeState *state, hipblasLtHandle_t handle,
                       const GqaGemmKey &key, int op_state_slot,
                       GqaGemmCache *cache = nullptr) {
  assert(handle && "queryOrCreateGemmState: null handle");
  if (!cache)
    cache = get_gemm_cache(state, op_state_slot);
  if (!cache) {
    fprintf(stderr, "queryOrCreateGemmState: no GqaState at slot %d\n",
            op_state_slot);
    return nullptr;
  }
  auto it = cache->entries.find(key);
  if (it != cache->entries.end())
    return &it->second;

  int64_t m = key.m, n = key.n, k = key.k;
  int32_t batch = static_cast<int32_t>(key.batch);

  GqaGemmCacheEntry entry = {};

  hipblasLtMatmulPreference_t pref = nullptr;
  hipblasStatus_t st;

#define GQA_CACHE_CHECK(call)                                                  \
  do {                                                                         \
    st = (call);                                                               \
    if (st != HIPBLAS_STATUS_SUCCESS)                                          \
      goto cache_fail;                                                         \
  } while (0)

  GQA_CACHE_CHECK(
      hipblasLtMatmulDescCreate(&entry.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  {
    hipblasOperation_t opA = key.transA ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasOperation_t opN = HIPBLAS_OP_N;
    GQA_CACHE_CHECK(hipblasLtMatmulDescSetAttribute(
        entry.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
    GQA_CACHE_CHECK(hipblasLtMatmulDescSetAttribute(
        entry.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
  }

  {
    int64_t strideA = key.strideA != 0 ? key.strideA : m * k;
    int64_t strideB = key.strideB != 0 ? key.strideB : n * k;
    int64_t strideC = key.strideC != 0 ? key.strideC : n * m;

    // Input operand element type: HIP_R_16F (fp16 GQA) or HIP_R_32F (fp32
    // GQA, e.g. Whisper no_causal). Compute is HIPBLAS_COMPUTE_32F either way.
    hipDataType inType = key.inputFp32 ? HIP_R_32F : HIP_R_16F;
    int64_t a_rows = key.transA ? k : m;
    int64_t a_cols = key.transA ? m : k;
    GQA_CACHE_CHECK(hipblasLtMatrixLayoutCreate(&entry.layA, inType, a_rows,
                                                a_cols, a_rows));
    GQA_CACHE_CHECK(setLayoutBatch(entry.layA, batch, strideA));

    GQA_CACHE_CHECK(hipblasLtMatrixLayoutCreate(&entry.layB, inType, k, n, k));
    GQA_CACHE_CHECK(setLayoutBatch(entry.layB, batch, strideB));

    hipDataType outType = key.outputFp32 ? HIP_R_32F : HIP_R_16F;
    GQA_CACHE_CHECK(hipblasLtMatrixLayoutCreate(&entry.layC, outType, m, n, m));
    GQA_CACHE_CHECK(setLayoutBatch(entry.layC, batch, strideC));
    GQA_CACHE_CHECK(hipblasLtMatrixLayoutCreate(&entry.layD, outType, m, n, m));
    GQA_CACHE_CHECK(setLayoutBatch(entry.layD, batch, strideC));
  }

  GQA_CACHE_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
  {
    const size_t max_ws = kMaxWorkspaceBytes;
    GQA_CACHE_CHECK(hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
        sizeof(max_ws)));
  }

  {
    hipblasLtMatmulHeuristicResult_t heur;
    int returned = 0;
    GQA_CACHE_CHECK(hipblasLtMatmulAlgoGetHeuristic(
        handle, entry.desc, entry.layA, entry.layB, entry.layC, entry.layD,
        pref, 1, &heur, &returned));
    hipblasLtMatmulPreferenceDestroy(pref);
    pref = nullptr;

    if (returned == 0) {
      fprintf(stderr,
              "GQA: no algorithm found for GEMM m=%lld n=%lld k=%lld "
              "batch=%lld\n",
              (long long)m, (long long)n, (long long)k, (long long)key.batch);
      goto cache_fail;
    }

    entry.algo = heur.algo;
    entry.workspace_size = heur.workspaceSize;
  }

#undef GQA_CACHE_CHECK
  goto cache_done;

cache_fail:
  if (pref)
    hipblasLtMatmulPreferenceDestroy(pref);
  if (entry.layD)
    hipblasLtMatrixLayoutDestroy(entry.layD);
  if (entry.layC)
    hipblasLtMatrixLayoutDestroy(entry.layC);
  if (entry.layB)
    hipblasLtMatrixLayoutDestroy(entry.layB);
  if (entry.layA)
    hipblasLtMatrixLayoutDestroy(entry.layA);
  if (entry.desc)
    hipblasLtMatmulDescDestroy(entry.desc);
  return nullptr;

cache_done:
  auto [ins, _] = cache->entries.emplace(key, entry);
  return &ins->second;
}

//===----------------------------------------------------------------------===//
// 12-step hipBLASLt GQA pipeline (Step 0 + Steps 1-11; fp16 + fp32)
//===----------------------------------------------------------------------===//
static int gqa_forward_hipblaslt(
    RuntimeState *state, hipStream_t stream, hipblasLtHandle_t ltHandle,
    const void *query, const void *key, const void *value, const void *past_key,
    const void *past_value, const void *seqlens_k_ptr, const void *cos_cache,
    const void *sin_cache, void *head_sink, bool use_smooth_softmax,
    // onnx.Attention external additive mask [B,H,S,T] (broadcastable on the
    // batch / head dims); null for plain GQA.
    const void *attention_bias, int64_t attn_bias_batch,
    int64_t attn_bias_num_heads, void *output, void *present_key,
    void *present_value, int64_t B, int64_t sq, int64_t skv,
    int64_t past_buf_seq, int64_t H, int64_t G, int64_t d, float scale,
    int64_t do_rotary, int64_t rotary_dim, int64_t local_window_size,
    bool no_causal, int64_t element_size_bytes, int op_state_slot, bool kv_bnsd,
    bool reuse_past_kv = false,
    std::optional<int32_t> host_length = std::nullopt,
    // The bias's own query extent, row stride and element size; 0 means sq,
    // total_seq and element_size_bytes. A query extent of 1 is a per-key row
    // that every query row shares (hip.gqa's key_bias).
    int64_t attn_bias_sq = 0, int64_t attn_bias_total = 0,
    int64_t attn_bias_elem = 0,
    // Descriptor cache to use instead of op_state_slot's GqaState.
    GqaGemmCache *gemm_cache = nullptr) {

  void *const out_present_key = present_key;
  void *const out_present_value = present_value;
  const int64_t out_present_seq = skv;
  if (reuse_past_kv) {
    present_key = const_cast<void *>(past_key);
    present_value = const_cast<void *>(past_value);
    skv = past_buf_seq;
  }

  // Bidirectional no-past path. The discriminator is the ABSENCE of a past KV
  // operand, not the absence of an external mask: an additive mask is
  // orthogonal (Step 8b adds it on either path). With a past cache, is_causal=0
  // still follows the ORT decode convention (total_seq = seqlens_k+1). With no
  // past cache, `key`/`value` ARE the full Skv-length KV -- Whisper encoder /
  // cross-attn, and Gemma-3n-style KV-cache-sharing layers, which re-read an
  // earlier layer's complete cache behind an external mask -- so total_seq is
  // exactly skv and past_len is 0. Gating this on the mask instead sent those
  // sharing layers down the decode path, where seqlens_k+1 (the full history)
  // exceeds present_seq and the call was rejected outright.
  const bool bidirectional_no_past = no_causal && (past_key == nullptr);

  int64_t HPG = H / G;
  int64_t present_seq = skv;
  size_t elem_sz = static_cast<size_t>(element_size_bytes);
  bool gemm_fp32 = (elem_sz == 4);
  bool need_rope = do_rotary && cos_cache && sin_cache;

  // Pre-dispatch read of seqlens_k (or per-Compute() cache lookup for B==1
  // unless HIPDNN_EP_GQA_CACHE_SEQLENS=0). Applies to both prefill (sq>1) and
  // decode (sq==1) for B==1 -- both share the same seqlens_k pointer and
  // benefit from caching. The result is reused by the fused-path
  // need_host_past_len block (eliminating its inline D2H) and the
  // decomposed-path readback site (consumed unconditionally instead of issuing
  // its own D2H). On B>1 this returns kSeqlensKNotRead and both downstream
  // paths fall back to their legacy per-call reads. Stored in seqlens_k_pre;
  // total_seq_pre is the derived total_seq (-1 means unknown / not applicable).
  int32_t seqlens_k_pre = read_seqlens_k_for_dispatch(
      stream, seqlens_k_ptr, B, state, host_length,
      /*no_past_length=*/(past_key || no_causal) ? 0 : sq);
  int64_t total_seq_pre = -1;
  if (bidirectional_no_past) {
    // bidirectional_no_past (Whisper encoder / cross-attn): seqlens_k = skv
    // means "all skv keys valid", there is no past. total_seq is exactly skv --
    // do NOT apply the +1 decode convention (would over-count and trip the
    // smart-dispatch size check / fused validation). See the matching exemption
    // at the decomposed-path total_seq derivation below.
    total_seq_pre = skv;
  } else if (seqlens_k_pre != kSeqlensKNotRead) {
    // -1 is ORT's prefill sentinel: total_seq=sq, past_len=0. Real values are
    // 0..max_seq; total_seq = seqlens_k_val + 1.
    total_seq_pre =
        (seqlens_k_pre < 0) ? sq : static_cast<int64_t>(seqlens_k_pre) + 1;
  }

  bool fused_d = (d == 64 || d == 128 || d == 256);

  // Smart dispatch: the legacy fused decode kernel (hip_gqa_fused_decode)
  // serializes over the time dimension (cross-wave reduction tree on the
  // critical path of every iteration). For total_seq above
  // gqa_fused_decode_max_t() the GEMM-based decomposed path wins (~12x at
  // total_seq=2048 on Strix Halo), so route long sequences there. When we can't
  // read total_seq (B>1, no seqlens_k, or D2H failure) default to permitting
  // fused -- preserves behaviour on workloads that pass the predicate today.
  bool size_ok_for_fused =
      (total_seq_pre < 0) ||
      (total_seq_pre <= static_cast<int64_t>(gqa_fused_decode_max_t()));

  // hip_gqa_fused_decode implements neither the sliding window nor the head
  // sink / smooth softmax, so a windowed or sink decode cannot use it -- gate
  // it out here and let the decomposed pipeline below own those cases.
  //
  // NOTE: fp16 causal decode is the domain of hip_gqa_flash_decode, which
  // wrap_group_query_attention keeps on the fused path (it implements window +
  // sink and autotunes its split count). This function only sees the decodes v2
  // rejects for other reasons (fp32, no_causal, attention_bias, or a geometry
  // v2 does not template); the fused_decode branch below serves just the last
  // of those, and only when there is no window / sink.
  bool sliding_ok_for_fused = (local_window_size <= 0);
  bool sink_ok_for_fused = (!head_sink && !use_smooth_softmax);
  // Packed-QKV inputs (gpt-oss-20b style: query is the [B,sq,(H+2G)*d]
  // qkv_proj output, key and value are null) are supported by the fused branch
  // by routing through hip_gqa_split_qkv into workspace before rope and
  // KV-append.
  bool fused_packed_qkv = (!key && !value);
  bool kv_inputs_ok = (key && value) || fused_packed_qkv;
  // hip_gqa_fused_decode is __half-only (its Q/K/V/O pointers are
  // `const __half*`). It is correct for the fp16 causal decode of Llama /
  // gpt-oss (elem_size==2).
  // The fp32 GQA path (Whisper decoder self-attn, elem_size==4) must NOT reach
  // them: feeding fp32 buffers to a __half kernel reinterprets the bytes and
  // produces garbage. The decomposed hipBLASLt pipeline below IS fp32-capable,
  // so route fp32 decode there. This is the decode-side analogue of the
  // no_causal exemption (prefill sq>1 fp32 already used decomposed).
  bool fused_fp16 = (element_size_bytes == 2);
  // no_causal (Whisper encoder / cross-attn) always takes the decomposed
  // hipBLASLt path. hip_gqa_fused_decode is decode-only (sq==1) and reads
  // seqlens_k with the +1 PAST-token convention, plus assumes the KV cache
  // is appended in BSHD->BNSD layout from `sq` new tokens. Neither holds for
  // bidirectional no-past attention where `key` is the full Skv-length KV
  // (cross-attn ships it as rank-4 BNSD with Skv != sq). Routing no_causal to
  // the decomposed path keeps a single correct code path for these models.
  bool fused_predicate =
      (!gqa_fused_decode_disabled() && !no_causal && !reuse_past_kv &&
       !attention_bias && fused_fp16 && fused_d && sq == 1 && kv_inputs_ok &&
       present_key && present_value && sliding_ok_for_fused &&
       sink_ok_for_fused && size_ok_for_fused);

  //===--------------------------------------------------------------------===//
  // Fused GQA decode fallback (sq == 1, d in {64,128,256}, KV cache on).
  //
  // Collapses Steps 3 and 6-11 of the decomposed pipeline into a single kernel
  // that reads Q in BSHD and KV from the BNSD cache, producing O in BSHD.
  // Steps 0 (split), 1-2 (RoPE) and 4-5 (KV cache update) still run as separate
  // kernels below before the fused dispatch.
  //
  // When seqlens_k is provided, the device pointer is passed directly to each
  // kernel so they can read the actual sequence length on-device, eliminating
  // the D2H copy + hipStreamSynchronize stall entirely for the decode hot path.
  //
  // All prefill (sq > 1) goes through the decomposed hipBLASLt path below where
  // auto-tuned GEMMs outperform fixed WMMA tiling and all ORT GQA features
  // (sliding window, smooth softmax, head sink) are supported.
  //===--------------------------------------------------------------------===//
  if (fused_predicate) {
    const void *qSrc = query;
    const void *kSrc = key;
    const void *vSrc = value;

    // For fused decode, kernels read seqlens_k from device memory directly.
    // past_len is only needed on host for the concat branch (separate buffers);
    // for in-place caches (past_key == present_key) it is unused on host.
    int64_t past_len = 0;
    bool need_host_past_len =
        seqlens_k_ptr && past_key && past_key != present_key;
    if (need_host_past_len) {
      // Reuse the value the pre-dispatch helper already read above. Fall back
      // to a per-call D2H + sync only when the pre-read was not applicable
      // (multi-batch, or copy/sync failure). For the asym Llama decode hot path
      // (B==1, sq==1) the pre-read is always applicable, so this branch becomes
      // pure host arithmetic.
      int32_t seqlens_k_val = 0;
      if (seqlens_k_pre != kSeqlensKNotRead) {
        seqlens_k_val = seqlens_k_pre;
      } else {
        if (hipMemcpyAsync(&seqlens_k_val, seqlens_k_ptr, sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess) {
          return -1;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
          return -1;
        }
      }

      // ORT prefill sentinel: when there is no past KV yet, the producer
      // initialises seqlens_k[b] to -1 (so seqlens_k[b]+1 == 0). Treat that as
      // a fresh prefill (past_len=0) instead of rejecting it as invalid.
      if (seqlens_k_val < 0) {
        past_len = 0;
      } else {
        int64_t total_seq = static_cast<int64_t>(seqlens_k_val) + 1;
        int64_t past_len_check = total_seq - sq;
        if (total_seq < 1 || past_len_check < 0 || total_seq > present_seq ||
            past_len_check > past_buf_seq) {
          fprintf(stderr,
                  "gqa_forward_hipblaslt (fused decode): invalid "
                  "seqlens_k[0]+1=%lld (sq=%lld, past_len=%lld, "
                  "present_seq=%lld, past_buf_seq=%lld)\n",
                  (long long)total_seq, (long long)sq,
                  (long long)past_len_check, (long long)present_seq,
                  (long long)past_buf_seq);
          return -1;
        }
        past_len = past_len_check;
      }
    } else if (!seqlens_k_ptr) {
      past_len = skv - sq;
    }
    if (past_len < 0)
      past_len = 0;

    // Sum split + rope-temp in a single ensure_workspace call. ensure_workspace
    // does NOT preserve data on grow (free + malloc), so one combined request
    // avoids clobbering earlier writes; the offsets below match the call order
    // so each step's input region stays live while consumed. Region order:
    // split (Q/K/V), then rope-temp (Q/K) -- each present only when its feature
    // is active. hip_gqa_fused_decode needs no scratch of its own.
    const size_t Q_full_bytes = static_cast<size_t>(B) * sq * H * d * elem_sz;
    const size_t K_full_bytes = static_cast<size_t>(B) * sq * G * d * elem_sz;
    const size_t split_bytes =
        fused_packed_qkv ? (Q_full_bytes + K_full_bytes + K_full_bytes) : 0;
    const size_t rope_temp_bytes =
        need_rope ? (Q_full_bytes + K_full_bytes) : 0;
    const size_t total_ws_bytes = split_bytes + rope_temp_bytes;

    if (total_ws_bytes > 0) {
      if (hipdnn_ep_state_ensure_workspace(state, total_ws_bytes) != 0)
        return -1;
    }

    const size_t off_split = 0;
    const size_t off_rope = off_split + split_bytes;

    // ---- Step 0: Split packed QKV (if needed) ----
    if (fused_packed_qkv) {
      char *ws = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
      void *d_Qsplit = ws + off_split;
      void *d_Ksplit = ws + off_split + Q_full_bytes;
      void *d_Vsplit = ws + off_split + Q_full_bytes + K_full_bytes;
      OP_ROCTX_MARK("hip_ep.op.gqa.prep.split_qkv");
      if (hip_gqa_split_qkv(
              stream, query, d_Qsplit, d_Ksplit, d_Vsplit, static_cast<int>(B),
              static_cast<int>(sq), static_cast<int>(H), static_cast<int>(G),
              static_cast<int>(d), static_cast<int>(elem_sz)) != 0)
        return -1;
      qSrc = d_Qsplit;
      kSrc = d_Ksplit;
      vSrc = d_Vsplit;
    }

    // ---- Steps 1-2: RoPE (optional) ----
    if (need_rope) {
      char *ws = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
      void *d_Qroped = ws + off_rope;
      void *d_Kroped = ws + off_rope + Q_full_bytes;

      int half_rot = static_cast<int>(rotary_dim / 2);
      OP_ROCTX_MARK("hip_ep.op.gqa.prep.rope");
      if (hip_gqa_rope(stream, qSrc, d_Qroped, cos_cache, sin_cache,
                       static_cast<int>(B), static_cast<int>(sq),
                       static_cast<int>(H), static_cast<int>(d), half_rot,
                       static_cast<int>(past_len), seqlens_k_ptr,
                       static_cast<int>(elem_sz)) != 0)
        return -1;
      if (hip_gqa_rope(stream, kSrc, d_Kroped, cos_cache, sin_cache,
                       static_cast<int>(B), static_cast<int>(sq),
                       static_cast<int>(G), static_cast<int>(d), half_rot,
                       static_cast<int>(past_len), seqlens_k_ptr,
                       static_cast<int>(elem_sz)) != 0)
        return -1;

      qSrc = d_Qroped;
      kSrc = d_Kroped;
      // vSrc is intentionally NOT updated: V is never RoPE'd.
    }

    // ---- Steps 4-5: KV cache update ----
    if (update_kv_cache(
            stream, past_key, past_value, kSrc, vSrc, present_key,
            present_value, static_cast<int>(B), static_cast<int>(past_len),
            static_cast<int>(sq), static_cast<int>(G), static_cast<int>(d),
            static_cast<int>(past_buf_seq), static_cast<int>(present_seq),
            seqlens_k_ptr, static_cast<int>(elem_sz), /*copy_lo=*/0) != 0)
      return -1;

    // hip_gqa_flash_decode owns every geometry it templates; this fallback
    // only runs for the odd geometries it does not, and fused_predicate already
    // gated out window / sink (sliding_ok_for_fused / sink_ok_for_fused above).
    // Keep the defensive asserts so a future predicate change cannot silently
    // feed an unsupported feature to the __half-only kernel.
    if (local_window_size > 0) {
      fprintf(stderr,
              "gqa_forward_hipblaslt: BUG -- hip_gqa_fused_decode cannot "
              "handle local_window_size=%lld\n",
              (long long)local_window_size);
      return -1;
    }
    if (head_sink != nullptr || use_smooth_softmax) {
      fprintf(stderr,
              "gqa_forward_hipblaslt: BUG -- hip_gqa_fused_decode cannot "
              "handle head_sink=%p smooth=%d\n",
              head_sink, static_cast<int>(use_smooth_softmax));
      return -1;
    }
    // skv is passed as a fallback; kernel reads seqlens_k[b]+1 when available.
    OP_ROCTX_MARK("hip_ep.op.gqa.attn.fused_decode");
    if (hip_gqa_fused_decode(
            stream, qSrc, present_key, present_value, output,
            static_cast<int>(B), static_cast<int>(H), static_cast<int>(G),
            static_cast<int>(d), static_cast<int>(skv),
            static_cast<int>(present_seq), scale, seqlens_k_ptr) != 0)
      return -1;
    RUNTIME_DEBUG_LOG("[REAL] fused GQA decode (legacy fallback): B=%lld "
                      "sq=%lld skv=%lld H=%lld G=%lld d=%lld\n",
                      (long long)B, (long long)sq, (long long)skv, (long long)H,
                      (long long)G, (long long)d);
    return 0;
  }

  //===--------------------------------------------------------------------===//
  // Decomposed hipBLASLt pipeline (all prefill sq > 1, unsupported d, or
  // features requiring sliding window / smooth softmax / head sink / fp32)
  //===--------------------------------------------------------------------===//

  // D2H readback of seqlens_k is required here because hipBLASLt descriptor
  // creation and workspace sizing are host-side APIs that need total_seq. For
  // B == 1 the value was already read (and cached unless
  // HIPDNN_EP_GQA_CACHE_SEQLENS=0) by the pre-dispatch helper above; we just
  // consume seqlens_k_pre. The B > 1 branch keeps the legacy per-call read
  // because per-batch validation requires reading every entry and we have no
  // validated multi-batch decode workload yet.
  int64_t total_seq = skv;
  int64_t past_len = skv - sq;
  // no_causal (Whisper encoder self-attn + decoder cross-attn) is bidirectional
  // with NO past KV: the converters emit a compile-time seqlens_k = skv meaning
  // "all skv keys are valid". The ORT decode convention below (seqlens_k[b] =
  // PAST tokens => total_seq = seqlens_k+1) does NOT apply here -- it would
  // give total_seq = skv+1 > present_seq = skv -> rc=-1 -> zeroed output, and
  // past_len = total_seq - sq is invalid when sq != skv (cross-attn has sq=1,
  // skv=1500 => bogus past_len=1499). Gated on bidirectional_no_past (not raw
  // no_causal): an onnx.Attention that DOES carry a past KV cache keeps the
  // standard seqlens_k path below regardless of is_causal. For the no-past case
  // total_seq = skv (== present_seq) and past_len = 0; skip the readback.
  if (bidirectional_no_past) {
    total_seq = skv;
    past_len = 0;
  } else if (seqlens_k_ptr) {
    int32_t seqlens_k_val = 0;

    if (seqlens_k_pre != kSeqlensKNotRead) {
      seqlens_k_val = seqlens_k_pre;
    } else if (B > 1) {
      std::vector<int32_t> seqlens_k_host(B);
      if (hipMemcpyAsync(seqlens_k_host.data(), seqlens_k_ptr,
                         B * sizeof(int32_t), hipMemcpyDeviceToHost,
                         stream) != hipSuccess)
        return -1;
      if (hipStreamSynchronize(stream) != hipSuccess)
        return -1;
      seqlens_k_val = seqlens_k_host[0];
      for (int64_t b = 1; b < B; ++b) {
        if (seqlens_k_host[b] != seqlens_k_val) {
          fprintf(stderr,
                  "gqa_forward_hipblaslt: per-batch seqlens_k not yet "
                  "supported (batch %lld has %d, batch 0 has %d)\n",
                  (long long)b, seqlens_k_host[b], seqlens_k_val);
          return -1;
        }
      }
    } else {
      // Defensive fallback for B == 1 when the pre-dispatch helper bailed out
      // (D2H or sync failure). Rare path; not cached because the same failure
      // mode would have prevented the helper from caching too.
      //
      // Both failures are reported rather than returned bare: this is the one
      // place the decomposed path can fail before it has done any work, and a
      // silent -1 here surfaces only as a zero-filled attention output, which
      // looks like a kernel bug rather than a seqlens_k that could not be read.
      hipError_t cp =
          hipMemcpyAsync(&seqlens_k_val, seqlens_k_ptr, sizeof(int32_t),
                         hipMemcpyDeviceToHost, stream);
      if (cp != hipSuccess) {
        fprintf(stderr,
                "gqa_forward_hipblaslt: could not read seqlens_k from %p: %s\n",
                seqlens_k_ptr, hipGetErrorString(cp));
        return -1;
      }
      hipError_t sy = hipStreamSynchronize(stream);
      if (sy != hipSuccess) {
        fprintf(stderr,
                "gqa_forward_hipblaslt: sync after seqlens_k read failed: %s\n",
                hipGetErrorString(sy));
        return -1;
      }
    }

    // ORT prefill sentinel: when there is no past KV yet, the producer
    // initialises seqlens_k[b] to -1. Treat that as a fresh prefill
    // (past_len=0, total_seq=sq) instead of rejecting it as invalid.
    if (seqlens_k_val < 0) {
      total_seq = sq;
      past_len = 0;
    } else {
      total_seq = static_cast<int64_t>(seqlens_k_val) + 1;
      past_len = total_seq - sq;
      if (total_seq < 1 || past_len < 0 || total_seq > present_seq ||
          past_len > past_buf_seq) {
        fprintf(stderr,
                "gqa_forward_hipblaslt: invalid seqlens_k[0]+1=%lld "
                "(sq=%lld, past_len=%lld, present_seq=%lld, "
                "past_buf_seq=%lld)\n",
                (long long)total_seq, (long long)sq, (long long)past_len,
                (long long)present_seq, (long long)past_buf_seq);
        return -1;
      }
    }
  }
  if (past_len < 0)
    past_len = 0;
  if (reuse_past_kv && out_present_seq != 0 && out_present_seq < total_seq) {
    fprintf(stderr,
            "gqa_forward_hipblaslt: present holds %lld tokens but the reused "
            "past KV prefix is total_seq=%lld\n",
            (long long)out_present_seq, (long long)total_seq);
    return -1;
  }

  // A zero-length key/value may arrive as null pointers; that is not packed
  // QKV.
  bool packed_qkv = (key == nullptr && value == nullptr) && !reuse_past_kv;

  //===--------------------------------------------------------------------===//
  // Unified hipBLASLt GQA pipeline (shared by expand and no-expand paths).
  //
  // Two orthogonal knobs control the layout choices for the two GEMMs:
  //
  //   use_no_expand : when true, Score reads K and Value reads V directly from
  //                   the BNSD cache (present_key / present_value) and both
  //                   GEMMs use strided-batched mode with batch = B*G plus
  //                   per-operand strides to broadcast each KV group across its
  //                   HPG queries. When false (original path) expand_kv_*
  //                   duplicates the G groups into H heads in d_Kexp / d_Vexp
  //                   and both GEMMs run with dense batch = B*H. The no-expand
  //                   flavour skips two kernels and two B*H*total_seq*d fp16
  //                   scratch buffers.
  //
  //   need_transpose: true when sq > 1. The BSHD (Q, output) and BNSD
  //                   (GEMM-native) layouts only coincide when sq == 1, so for
  //                   prefill we still need a Q-transpose before Score and an
  //                   O-transpose after Value. For decode (sq == 1) both
  //                   transposes are pure pointer reinterpretations, skipped.
  //
  // Prefill (sq > 1) is additionally guarded by HIPDNN_EP_GQA_NO_EXPAND_PREFILL
  // (default off) so the new behaviour can be verified in isolation.
  //
  // Pointer plumbing:
  //   Score A (K):  use_no_expand ? present_key  : d_Kexp
  //   Score B (Q):  need_transpose ? d_Qtrans    : qSrc  (BSHD == BNSD @sq=1)
  //   Value A (V):  use_no_expand ? present_value: d_Vexp
  //   Value C (O):  need_transpose ? d_O         : output
  //===--------------------------------------------------------------------===//
  bool use_no_expand = gqa_no_expand_enabled() && present_key &&
                       present_value &&
                       (sq == 1 || gqa_no_expand_prefill_enabled());
  bool need_transpose = (sq > 1);
  // hip_gqa_expand_kv takes the cache's per-group stride, present_seq * d, as
  // an int; kv_span * d, its other int argument, is no larger.
  if (!use_no_expand && present_seq * d > INT32_MAX) {
    fprintf(stderr,
            "GQA: %lld cache rows of head dim %lld exceed the KV expand's int "
            "stride\n",
            (long long)present_seq, (long long)d);
    return -1;
  }

  //===--------------------------------------------------------------------===//
  // Sliding-window narrowing of the decode key range
  //
  // A windowed layer can only attend to the last `window` key positions, but
  // this path scored all of them and then had hip_gqa_causal_mask_f32 write
  // -inf over everything older. On Gemma-4 at 16K that is 16x the KV traffic
  // the layer needs: 25 of its 30 layers have a 1024-token window, and their
  // measured gqa time scaled 7.3x from 2K to 16K as if the window did not
  // exist.
  //
  // Dropping the out-of-window keys is exact rather than an approximation. The
  // entries being dropped are -INFINITY: the softmax takes a max then
  // exp2f(x - max), so they never win the max and add exactly 0 to the
  // denominator, and the Value GEMM runs alpha=1/beta=0 so they contribute
  // exactly 0 to the output. What is left is a difference in GEMM tile
  // reassociation, the same standard as use_no_expand.
  //
  // The KV cache is BNSD [B, G, present_seq, d] with d fastest, so a run of key
  // positions is contiguous at + kv_lo * d and the batch stride stays
  // present_seq * d whatever the offset. The A pointer is a hipblasLtMatmul
  // call argument rather than part of the descriptor, so the offset costs
  // nothing.
  //
  // The bound is one global lower bound per call rather than a band per query
  // row. A call's query rows occupy absolute positions
  // [past_len, past_len + sq), so the oldest key any row of it may attend to is
  // past_len - local_window_size + 1, and that single value serves the whole
  // call: rows above the first simply have keys they do not use left in range,
  // where the mask below drops them exactly as it did before. A true band would
  // save more on a long windowed prefill, but it needs a per-row score offset
  // and is a separate effort; this bound needs no per-row state at all.
  //
  // At sq == 1 this reduces to total_seq - local_window_size, since past_len is
  // then total_seq - 1. At a first prefill past_len is 0, the bound is
  // non-positive, and nothing narrows -- so initial prefill and TTFT are
  // bit-identical by construction and only continuation prefill changes.
  //
  // Applying it to prefill as well as decode is what closes the invariant
  // rather than just widening the optimisation. The KV copy below skips writing
  // [0, kv_lo) rounded down (window_copy_lo), so some prefix of `present` is
  // never written on a narrowed step. Every subsequent call reads from its own
  // kv_lo, and because past_len' == total_seq > past_len, its kv_lo is strictly
  // greater than this call's: each read range is a strict subset of the
  // previous write range, for decode and prefill alike. Leaving prefill
  // unnarrowed would break exactly that -- a continuation prefill would read
  // from 0 into memory a narrowed decode never wrote, and unwritten memory can
  // hold a non-finite bit pattern that no finite mask suppresses (the softmax's
  // first pass reduces with fmaxf, which ignores NaN, but the second pass
  // accumulates it, so one such key poisons its whole output row).
  //
  // Restrictions:
  //  - Not under bidirectional_no_past, which is the one branch where
  //    total_seq != past_len + sq (there total_seq == skv and past_len == 0, a
  //    Whisper encoder / cross-attention shape with no past at all). The bound
  //    above is derived from that identity, so without it kv_lo would be
  //    computed against the wrong absolute query position.
  //
  //    This pairing is reachable, and on the shape that matters most: #882
  //    redefined bidirectional_no_past as no_causal && !past_key, so a windowed
  //    Gemma-4 PREFILL now sets it (no_causal, and no past cache on the first
  //    call) where the older no_causal && !attention_bias did not. It stays a
  //    correct guard for the op-level bound below, which is taken at past_len
  //    and is inert at a prefill anyway, but it is the wrong question to ask of
  //    the per-chunk bound -- see chunk_narrow_ok below, which tests the
  //    identity this restriction is really about instead of a flag that now
  //    happens to imply more than it did.
  //  - Only with a present cache. kv_lo indexes key positions by their absolute
  //    position in a BNSD cache page; without present_key / present_value the
  //    GEMMs read the raw key / value operands, where a past_len derived from
  //    skv - sq does not describe an offset into anything.
  //
  // A positive local_window_size is a promise that the window is ENFORCED
  // somewhere, and narrowing is exact only because of that. Both of the ways it
  // can reach us keep that promise, by different mechanisms:
  //
  //  - !no_causal: the ONNX attribute, forwarded from
  //    com.microsoft.GroupQueryAttention. hip_gqa_causal_mask_f32 below applies
  //    the window itself, so narrowing is provably the same arithmetic.
  //
  //  - no_causal: recovered from the additive mask by the converter's
  //    AttentionWindowFold, which matched `And(q >= k, q - k < W)` in the
  //    mask's own keep-condition. The mask is then the enforcer -- the entries
  //    being dropped are exactly the ones it already set to its large-negative
  //    value. This is the shape that needs it: onnx.Attention gained a window
  //    attribute only in opset 25, so a windowed export below that arrives with
  //    is_causal=0 and the window in the mask (Gemma-4's 25 local layers are
  //    exactly this).
  //
  // So no_causal is deliberately NOT a gate here. It was one while the window
  // could only arrive as an attribute, because a bidirectional op's window was
  // being ignored rather than applied; now that a window can also come from the
  // mask, gating on no_causal would reject the only case that needs narrowing.
  // What no_causal does still gate is bidirectional_no_past below, which is the
  // shape whose sequence lengths the bound cannot be derived from.

  // Number of key positions actually scored, and the first one. kv_span ==
  // total_seq and kv_lo == 0 whenever narrowing is inactive, which keeps every
  // downstream expression below identical to what it was.
  //
  // This is the OP-LEVEL range: the union over every query row in the call.
  // The KV copy, the K/V expand and the score buffers are all sized against it,
  // and copy_lo's write-skip invariant above is stated in terms of it, so it
  // has to stay the union even though individual chunks below read less than
  // it.
  const bool kv_narrow_ok =
      !bidirectional_no_past && present_key && present_value;
  int64_t kv_span = total_seq;
  int64_t kv_lo = 0;
  if (local_window_size > 0 && kv_narrow_ok) {
    const int64_t lo = past_len - local_window_size + 1;
    if (lo > 0) {
      kv_lo = lo;
      kv_span = total_seq - kv_lo;
    }
  }

  // The bound above is taken at past_len, the absolute position of the FIRST
  // query row of the call. That is why it does nothing at a fresh prefill:
  // past_len is 0, so `lo` is negative and every chunk goes on scoring all
  // total_seq keys even when the window is known. Narrowing per chunk instead,
  // from the chunk's own query range, is what makes a recovered window pay at
  // prefill rather than only at decode.
  //
  // Dropping keys ABOVE a chunk's last query row needs the op to be causal,
  // and only the is_causal attribute establishes that. hip_gqa_causal_mask_f32
  // below then masks exactly the entries being dropped, so narrowing is
  // provably the same arithmetic. An additive mask cannot reinstate any of them
  // either, since the causal mask is applied on top of it.
  //
  // A recovered window does NOT establish it. That is worth stating outright,
  // because the shape of the match invites the opposite reading: the window
  // comes from AttentionWindowFold matching `And(q >= k, q - k < W)`, whose
  // first conjunct is the causal predicate. But the fold matches that as one
  // DISJUNCT of the keep-condition, not as the whole of it. Gemma-4's windowed
  // mask is `And(pad, Or(win, seg))`, and the fold accepts it because the
  // same-image-block leg `seg` cannot reach further BACK than the window: 256
  // soft tokens per image block against a window of 1024. That argument bounds
  // the range below and says nothing about above. `seg` is bidirectional, so it
  // reaches one image block ABOVE the diagonal, and it keeps those entries at a
  // bias of 0 -- they are attended, and a diagonal bound would drop them. Text
  // prompts hide this: `seg` is identically false with no image, which leaves
  // the keep-condition causal after all and the diagonal bound exact.
  //
  // So no_causal takes its upper bound from the mask instead, whether or not a
  // window was recovered -- see mask_chunk_hi below. That scan floors at the
  // diagonal, so wherever nothing above it is attended it returns this same
  // bound and nothing is given up. Whisper's encoder self-attention and decoder
  // cross-attention have no mask to read and keep their full range, as before.
  //
  // The window still supplies the LOWER bound in chunkKeyRange, which is where
  // the fold's reach-back argument actually applies.
  const bool causal_narrow_ok = !no_causal;

  // Whether a chunk's row range can be placed in absolute key coordinates at
  // all. Every bound above is of the form past_len + q0, so it says exactly one
  // thing: query row q0 of this call sits at absolute position past_len + q0,
  // and therefore the last row of the call sits at total_seq - 1.
  //
  // That is stated as the identity rather than as !bidirectional_no_past, which
  // is the flag the op-level bound uses. The two agreed until #882 redefined
  // the flag from no_causal && !attention_bias to no_causal && !past_key, which
  // set it on windowed Gemma-4 prefills -- shapes where sq == skv and past_len
  // == 0, so the identity holds perfectly and narrowing is exact. Testing the
  // flag there silently disabled the narrowing on the only shape that needs it
  // while looking entirely correct.
  //
  // The identity is what actually fails on the shapes that must be excluded: a
  // Whisper cross-attention has sq == 1 against skv == 1500, so past_len + q0
  // addresses nothing, and a KV-cache-sharing decode re-reads a full history it
  // did not produce. Both are caught, and both are also no_causal, so
  // causal_narrow_ok already refuses them the diagonal bound.
  const bool chunk_narrow_ok =
      present_key && present_value && total_seq == past_len + sq;

  //===--------------------------------------------------------------------===//
  // Query-row chunking of the score matrix
  //
  // This path materialises the whole [B*H, sq, total_seq] score matrix twice --
  // once in fp32 for the bias add, the causal mask and the softmax reduction,
  // and once in the GEMM input dtype as the probabilities the Value GEMM
  // consumes. Both are quadratic in sequence length, and together they dominate
  // every other allocation the runtime makes: at 16K on a 16-head model they
  // are 96 bytes per S^2, or 23.6 GiB, which is 97.9% of the workspace.
  //
  // The softmax here reduces along total_seq, so each query row is independent
  // of every other. A block of rows can therefore be scored, biased, masked,
  // softmaxed and multiplied by V to completion before the next block starts --
  // this is a tiling of the same arithmetic, not an approximation, and it needs
  // no running maximum or rescaling because every row sees its full key range
  // within one chunk.
  //
  // Mathematically equivalent is not bitwise identical, though, and it is worth
  // being precise about which one this is. Chunking changes the score GEMM's n
  // from sq to sq_chunk, so hipBLASLt's heuristic can select a different kernel
  // and a different tile accumulates in a different order. Measured on
  // gemma-4-12b at 2283 tokens: the same build run twice is byte-identical, and
  // chunked against unchunked agrees for ~45 greedy tokens before a near-tie
  // flips. Treat a change here as a kernel retune, not as a no-op.
  //
  // Only the two score buffers shrink. Q, K, V and O are linear in sq and stay
  // whole, so Q is read and O is written through a per-chunk offset while their
  // batch strides continue to describe the full sq.
  //
  // Chunking is skipped entirely unless the score pair exceeds the budget, in
  // which case sq_chunk == sq, the loop below runs once, the GEMM keys keep
  // their dense default strides and the behaviour is exactly what it was.
  //
  // The no-expand flavour is excluded: its Q and O operands are laid out
  // [B, G, HPG, sq, d] with n = HPG*sq, so a range of query rows is not a
  // contiguous range of n and the same offset trick does not apply. That path
  // is off by default for prefill.
  //===--------------------------------------------------------------------===//
  int64_t sq_chunk = sq;
  if (sq > 1 && !use_no_expand) {
    // kv_span, matching what the score buffers are actually sized to below: on
    // a narrowed windowed prefill a row is cheaper, so more rows fit per chunk
    // and the loop runs fewer times.
    const size_t score_row_bytes =
        static_cast<size_t>(B) * H * kv_span * (sizeof(float) + elem_sz);
    const size_t budget = gqa_score_budget_bytes();
    if (budget > 0 && score_row_bytes > 0 &&
        static_cast<size_t>(sq) * score_row_bytes > budget) {
      int64_t rows = static_cast<int64_t>(budget / score_row_bytes);
      // A single row can already exceed the budget on a long enough context.
      // Correctness wins: one row per chunk is the floor.
      if (rows < 1)
        rows = 1;
      if (rows >= 2 * kScoreChunkAlign)
        rows -= rows % kScoreChunkAlign;
      if (rows > sq)
        rows = sq;
      sq_chunk = rows;
    }
  }

  // A windowed op benefits from chunking for a reason the byte budget cannot
  // see. The per-chunk key bound below is keyed off q0, so it narrows nothing
  // on a single chunk: an unchunked windowed prefill scores the whole key
  // range and throws the window away. At 2283 tokens the score pair is ~500 MB,
  // far under the 1 GiB budget, so that is exactly what happens today.
  //
  // Chunk on the window instead, independently of size. The gate is the same
  // one the narrowing itself needs (chunk_narrow_ok), plus a check that there
  // is more to drop than the chunk already covers -- below that the extra
  // passes cost more than the keys they save.
  if (sq > 1 && !use_no_expand && local_window_size > 0 && chunk_narrow_ok &&
      total_seq > local_window_size + kWindowChunkRows &&
      sq_chunk > kWindowChunkRows) {
    sq_chunk = kWindowChunkRows;
  }

  const bool chunked = (sq_chunk < sq);

  //===--------------------------------------------------------------------===//
  // Per-chunk key bound recovered from the additive mask
  //
  // For a bidirectional op the diagonal bound above is unavailable, so this is
  // the only thing that can bound a chunk from above -- and for a WINDOWED
  // bidirectional op it is also what keeps the narrowing correct, since the
  // diagonal would cut through the mask's same-image-block leg. Where such an
  // op carries an additive mask, the mask already states which keys are
  // attended, and the entries it rules out are exactly the ones a chunk can
  // drop: an additive bias at or below -65504 contributes exactly zero to the
  // softmax, so dropping it is bit-exact. That makes this a recovery of a bound
  // the graph already contains rather than an assumption about the model, which
  // is what the alternative would have been -- AttentionWindowFold cannot
  // supply it, because the reach of Gemma-4's same-image-block leg is a
  // property of the input, not of the mask's shape.
  //
  // Only worth doing when the op is actually chunked: a single chunk spans
  // every query row, so its bound is the whole key range either way.
  //
  // One kernel over half the mask plus one D2H of a few ints per call, on each
  // of Gemma-4's 30 layers: ~250 MB read apiece, against the ~6 GB of score
  // traffic it removes on the 5 global ones and correctness on the 25 local
  // ones. The mask is shared across layers of a kind, so a cache keyed on the
  // bias pointer and this call's geometry would collapse the 30 scans to 2 and
  // their stream syncs with them; that is left for later because the scan is
  // already small against the score GEMMs it bounds, and because such a cache
  // belongs on RuntimeState rather than in a file-static -- per-session, and so
  // safe against a second session and against teardown. A failure anywhere here
  // leaves the vector empty and the op scores its full range, which is exactly
  // the old behaviour.
  //===--------------------------------------------------------------------===//
  std::vector<int32_t> mask_chunk_hi;
  if (chunked && chunk_narrow_ok && !causal_narrow_ok && attention_bias &&
      !use_no_expand) {
    const int64_t nchunks = (sq + sq_chunk - 1) / sq_chunk;
    // The scan's output lands at the front of the state workspace, which the
    // layout below re-sizes and re-partitions for the score buffers. Both uses
    // are safe together: the result is copied out and the stream synchronized
    // before that happens, so the region is dead by the time it is reused, and
    // ensure_workspace only ever grows. On a warm call the workspace already
    // dwarfs the few hundred bytes wanted here and the request is a no-op; only
    // a cold first inference pays an extra allocation for it.
    const size_t hi_bytes = static_cast<size_t>(nchunks) * sizeof(int32_t);
    int32_t *d_hi = nullptr;
    if (hipdnn_ep_state_ensure_workspace(state, hi_bytes) == 0)
      d_hi = static_cast<int32_t *>(hipdnn_ep_state_get_workspace(state));
    if (d_hi &&
        hip_gqa_bias_key_extent(
            stream, attention_bias, d_hi, static_cast<int>(attn_bias_batch),
            static_cast<int>(attn_bias_num_heads),
            static_cast<int>(attn_bias_sq > 0 ? attn_bias_sq : sq),
            static_cast<int>(attn_bias_total > 0 ? attn_bias_total : total_seq),
            static_cast<int>(sq), static_cast<int>(sq_chunk),
            static_cast<int>(past_len), static_cast<int>(nchunks),
            static_cast<int>(attn_bias_elem > 0 ? attn_bias_elem : elem_sz)) ==
            0) {
      std::vector<int32_t> hi(static_cast<size_t>(nchunks), 0);
      if (hipMemcpyAsync(hi.data(), d_hi, hi_bytes, hipMemcpyDeviceToHost,
                         stream) == hipSuccess &&
          hipStreamSynchronize(stream) == hipSuccess)
        mask_chunk_hi = std::move(hi);
    }
    // Never expected: only a failed scratch allocation or a failed launch gets
    // here, and both mean the prefill silently reverts to scoring every key.
    if (mask_chunk_hi.empty())
      fprintf(stderr,
              "gqa_forward_hipblaslt: mask key-extent recovery failed; "
              "scoring the full key range for sq=%lld total_seq=%lld\n",
              (long long)sq, (long long)total_seq);
  }

  // GEMM descriptor keys. The no-expand flavour uses explicit per-operand
  // strides (non-zero stride fields); the expand flavour leaves them zero,
  // so queryOrCreateGemmState falls back to the dense packed-batch defaults,
  // except where a per-chunk key range makes a dense default wrong (strideA
  // below).
  //
  // When chunking, the expand flavour must state Q's and O's strides
  // explicitly: n is the chunk length but those two operands still advance by
  // the full sq between heads. The score matrices are freshly packed per chunk,
  // so their strides stay at the dense default.
  //
  // The key extent is kv_ext, the chunk's own narrowed range, which is at most
  // kv_span: Kexp / Vexp are materialised over the op-level narrowed range and
  // the score matrices are sized to match, so stating total_seq here would have
  // the GEMMs read and write past the regions allocated for them.
  //
  // strideA has to be stated explicitly the moment kv_ext differs from kv_span.
  // Both keys otherwise leave it 0, which queryOrCreateGemmState resolves to
  // the dense default m*k: kv_ext*d for the score GEMM and d*kv_ext for the
  // value one, while Kexp / Vexp are packed at kv_span*d per head. Those agree
  // only while the chunk reads the whole op-level range; once it reads a
  // sub-range
  // the dense default is short and every head after the first is mis-strided,
  // silently, with no shape for hipBLASLt to reject. Keeping the 0 in the
  // un-narrowed case is deliberate rather than tidy: it leaves the cache key
  // bit-identical to what it was, so a shape that narrows nothing reuses
  // exactly the descriptor it used before.
  auto makeKeys = [&](int64_t n_rows, int64_t kv_ext, GqaGemmKey *score,
                      GqaGemmKey *value) {
    const int64_t strideA = (kv_ext != kv_span) ? kv_span * d : 0;
    *score = {kv_ext,
              n_rows,
              d,
              B * H,
              true,
              /*outputFp32=*/true,
              gemm_fp32,
              strideA,
              /*strideB=*/chunked ? sq * d : 0,
              /*strideC=*/0};
    *value = {d,
              n_rows,
              kv_ext,
              B * H,
              false,
              /*outputFp32=*/gemm_fp32,
              gemm_fp32,
              strideA,
              /*strideB=*/0,
              /*strideC=*/chunked ? sq * d : 0};
  };

  //===--------------------------------------------------------------------===//
  // Per-chunk key ranges
  //
  // One entry per iteration of the Steps 8-10 loop, resolved up front. Two
  // things force that rather than deriving each chunk's shape inside the loop:
  // the GEMM workspace region is sized once below and cannot grow afterwards,
  // so every algorithm the loop will use has to be known before the allocation;
  // and the score buffers need the widest chunk, which is not in general the
  // first or the last one.
  //
  // A chunk is now its own GEMM shape, but far fewer distinct ones than that
  // suggests. With a window the interior chunks all sit at the same extent
  // (window + chunk rows, capped by the sequence), so at a 16K prefill with
  // sq_chunk 640 and a 1024 window the 26 chunks collapse to four descriptors:
  // the two leading partial ones, the interior extent, and the ragged tail.
  // queryOrCreateGemmState is keyed on shape, so the duplicates cost a hash
  // lookup and nothing else -- no extra hipblasLtMatmulAlgoGetHeuristic calls.
  //===--------------------------------------------------------------------===//
  struct GqaChunkPlan {
    int64_t q0;     // first query row of the chunk
    int64_t c;      // query rows in the chunk
    int64_t kv_off; // first key read, RELATIVE to kv_lo
    int64_t kv_ext; // key positions read
    const GqaGemmCacheEntry *score;
    const GqaGemmCacheEntry *value;
  };
  std::vector<GqaChunkPlan> chunks;

  // Key range a chunk of query rows can attend, as [lo, hi) in absolute key
  // positions. Clamped into the op-level [kv_lo, total_seq) so a chunk can only
  // ever read a sub-range of what the expand actually materialised.
  auto chunkKeyRange = [&](int64_t q0, int64_t c, int64_t *lo, int64_t *hi) {
    int64_t k_lo = kv_lo;
    int64_t k_hi = total_seq;
    if (chunk_narrow_ok) {
      if (causal_narrow_ok) {
        // The chunk's last query row is at absolute position
        // past_len + q0 + c - 1, so no key above it is attended.
        const int64_t h = past_len + q0 + c;
        if (h < k_hi)
          k_hi = h;
      } else if (!mask_chunk_hi.empty()) {
        // Bidirectional op, windowed or not: no diagonal bound is available,
        // but the mask stated one. The stored value is the highest key position
        // any row in this chunk attends, so the exclusive end is one past it.
        // It is floored at the diagonal, so this is never looser than the bound
        // a causal op would take.
        const size_t idx = static_cast<size_t>(q0 / sq_chunk);
        if (idx < mask_chunk_hi.size()) {
          const int64_t h = static_cast<int64_t>(mask_chunk_hi[idx]) + 1;
          if (h < k_hi)
            k_hi = h;
        }
      }
      if (local_window_size > 0) {
        // The chunk's first query row has the lowest lower bound in the chunk,
        // so it covers every row in it.
        const int64_t l = past_len + q0 - local_window_size + 1;
        if (l > k_lo)
          k_lo = l;
      }
    }
    // A degenerate range would give the GEMMs a zero extent. It cannot arise
    // from the arithmetic above (the chunk's own diagonal is always in range),
    // but the GEMM descriptors must not be built from one if it ever did.
    if (k_hi <= k_lo)
      k_hi = k_lo + 1;
    *lo = k_lo;
    *hi = k_hi;
  };

  if (use_no_expand) {
    // No-expand is not chunked (see above), so it has exactly one iteration,
    // spanning the whole query range and therefore the whole op-level key
    // range: the per-chunk bound would reduce to kv_lo / kv_span anyway, and
    // its operand layout is different enough that it keeps its own keys.
    //
    // Score: C[kv_span, HPG*sq] = K^T[d,kv_span] * Q[d, HPG*sq] per (b, g)
    // pair. strideA steps over the buffer page (present_seq*d) even though only
    // kv_span tokens are read, keeping the descriptor stable across token
    // steps. Under window narrowing kv_span also stops changing per token once
    // the context passes the window, so the descriptor cache stops missing on
    // every token and the per-token hipblasLtMatmulAlgoGetHeuristic calls
    // collapse to one entry per shape.
    const GqaGemmKey scoreKey = {/*m=*/kv_span,
                                 /*n=*/HPG * sq,
                                 /*k=*/d,
                                 /*batch=*/B * G,
                                 /*transA=*/true,
                                 /*outputFp32=*/true,
                                 /*inputFp32=*/gemm_fp32,
                                 /*strideA=*/present_seq * d,
                                 /*strideB=*/HPG * sq * d,
                                 /*strideC=*/HPG * sq * kv_span};
    // Value: C[d, HPG*sq] = V[d, kv_span] * S[kv_span, HPG*sq] per (b, g)
    // pair, writing into BNSD [B, G, HPG, sq, d] which at sq==1 coincides with
    // BSHD [B, 1, H, d].
    const GqaGemmKey valueKey = {/*m=*/d,
                                 /*n=*/HPG * sq,
                                 /*k=*/kv_span,
                                 /*batch=*/B * G,
                                 /*transA=*/false,
                                 /*outputFp32=*/gemm_fp32,
                                 /*inputFp32=*/gemm_fp32,
                                 /*strideA=*/present_seq * d,
                                 /*strideB=*/HPG * sq * kv_span,
                                 /*strideC=*/HPG * sq * d};
    const GqaGemmCacheEntry *sSt = queryOrCreateGemmState(
        state, ltHandle, scoreKey, op_state_slot, gemm_cache);
    if (!sSt)
      return -1;
    const GqaGemmCacheEntry *vSt = queryOrCreateGemmState(
        state, ltHandle, valueKey, op_state_slot, gemm_cache);
    if (!vSt)
      return -1;
    chunks.push_back({0, sq, 0, kv_span, sSt, vSt});
  } else {
    for (int64_t q0 = 0; q0 < sq; q0 += sq_chunk) {
      const int64_t c = std::min<int64_t>(sq_chunk, sq - q0);
      int64_t lo, hi;
      chunkKeyRange(q0, c, &lo, &hi);
      const int64_t ext = hi - lo;

      GqaGemmKey sKey, vKey;
      makeKeys(c, ext, &sKey, &vKey);
      const GqaGemmCacheEntry *sSt = queryOrCreateGemmState(
          state, ltHandle, sKey, op_state_slot, gemm_cache);
      if (!sSt)
        return -1;
      const GqaGemmCacheEntry *vSt = queryOrCreateGemmState(
          state, ltHandle, vKey, op_state_slot, gemm_cache);
      if (!vSt)
        return -1;
      chunks.push_back({q0, c, lo - kv_lo, ext, sSt, vSt});
    }
  }

  // The widest chunk, which is what the two score buffers have to hold. This is
  // at most sq_chunk * kv_span (the size they had before any per-chunk
  // narrowing) and usually far less, so the allocation only ever shrinks.
  int64_t max_chunk_score_elems = 0;
  for (const GqaChunkPlan &cp : chunks)
    max_chunk_score_elems = std::max(max_chunk_score_elems, cp.c * cp.kv_ext);

  // ---- Workspace layout ----
  // All temp buffers are packed contiguously into the shared workspace,
  // followed by the GEMM workspace region. This eliminates per-call
  // hipMalloc/hipFree -- after the first inference the workspace is already
  // large enough and reuse is zero-cost.
  //
  // Region order: Qtrans?, Kexp?, Vexp?, S_f32, S_fp16, O?, Qroped?, Kroped?,
  // Qsplit?, Ksplit?, Vsplit?, then the GEMM workspace. Optional (?) regions
  // are omitted when their feature is inactive.
  //
  // Qtrans / O are only allocated when need_transpose is true.
  // Kexp / Vexp are only allocated when use_no_expand is false.
  // S_f32 and S_fp16 are always allocated (softmax is on every path), and are
  // sized to one query chunk rather than the whole query range -- sq_chunk ==
  // sq whenever chunking is inactive, so this is the full matrix in that case.
  size_t Qtrans_bytes =
      need_transpose ? static_cast<size_t>(B) * H * sq * d * elem_sz : 0;
  // Kexp / Vexp span kv_span key positions, not total_seq: the expand copies
  // below start at kv_lo, so the out-of-window prefix is neither copied nor
  // allocated for.
  size_t Kexp_bytes =
      use_no_expand ? 0 : static_cast<size_t>(B) * H * kv_span * d * elem_sz;
  size_t Vexp_bytes = Kexp_bytes;
  // Both score buffers are sized to the widest chunk, not to
  // sq_chunk * total_seq: they hold exactly what the Score GEMM writes on the
  // heaviest iteration. These offsets chain into off_S_fp16, off_O, temp_end
  // and the GEMM workspace, so the same extent has to appear in both or the
  // region boundaries disagree with the GEMM extents and it is a silent heap
  // overwrite rather than a crash. It must be the max over chunks and not the
  // current chunk's own extent for the same reason: the offsets are fixed for
  // the whole call while the extent varies per iteration.
  size_t S_f32_bytes =
      static_cast<size_t>(B) * H * max_chunk_score_elems * sizeof(float);
  size_t S_fp16_bytes =
      static_cast<size_t>(B) * H * max_chunk_score_elems * elem_sz;
  size_t O_bytes =
      need_transpose ? static_cast<size_t>(B) * H * sq * d * elem_sz : 0;

  size_t off_Qtrans = 0;
  size_t off_Kexp = off_Qtrans + Qtrans_bytes;
  size_t off_Vexp = off_Kexp + Kexp_bytes;
  size_t off_S_f32 = off_Vexp + Vexp_bytes;
  size_t off_S_fp16 = off_S_f32 + S_f32_bytes;
  size_t off_O = off_S_fp16 + S_fp16_bytes;
  size_t temp_end = off_O + O_bytes;

  // Optional RoPE buffers: allocated only when do_rotary is enabled.
  size_t off_Qroped = 0, off_Kroped = 0;
  if (need_rope) {
    size_t Q_bytes = static_cast<size_t>(B) * sq * H * d * elem_sz;
    size_t K_bytes = static_cast<size_t>(B) * sq * G * d * elem_sz;
    off_Qroped = temp_end;
    off_Kroped = off_Qroped + Q_bytes;
    temp_end = off_Kroped + K_bytes;
  }

  // Optional packed-QKV split buffers: allocated only when key/value are null
  // (GPT-OSS style packed input). Placed AFTER the RoPE buffers so that split
  // outputs remain live while RoPE reads from them and writes to the RoPE
  // region (no overlap).
  size_t off_Qsplit = 0, off_Ksplit = 0, off_Vsplit = 0;
  if (packed_qkv) {
    size_t Q_bytes = static_cast<size_t>(B) * sq * H * d * elem_sz;
    size_t K_bytes = static_cast<size_t>(B) * sq * G * d * elem_sz;
    off_Qsplit = temp_end;
    off_Ksplit = off_Qsplit + Q_bytes;
    off_Vsplit = off_Ksplit + K_bytes;
    temp_end = off_Vsplit + K_bytes;
  }

  int result = 0;

  // Single workspace allocation: temp buffers + GEMM workspace.
  {
    // Over every chunk's pair of algorithms, since the region is allocated once
    // and the loop below cannot grow it.
    size_t gemm_ws = 0;
    for (const GqaChunkPlan &cp : chunks) {
      gemm_ws = std::max(gemm_ws, cp.score->workspace_size);
      gemm_ws = std::max(gemm_ws, cp.value->workspace_size);
    }
    size_t total_needed = temp_end + gemm_ws;
    HIP_CHECK(hipdnn_ep_state_ensure_workspace(state, total_needed));
  }

  {
    char *ws = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
    size_t ws_total = hipdnn_ep_state_get_workspace_size(state);

    void *d_Qtrans = need_transpose ? (ws + off_Qtrans) : nullptr;
    void *d_Kexp = use_no_expand ? nullptr : (ws + off_Kexp);
    void *d_Vexp = use_no_expand ? nullptr : (ws + off_Vexp);
    void *d_S_f32 = ws + off_S_f32;
    void *d_S_fp16 = ws + off_S_fp16;
    void *d_O = need_transpose ? (ws + off_O) : nullptr;

    void *gemm_ws_ptr = ws + temp_end;
    size_t gemm_ws_bytes = ws_total - temp_end;

    // Mutable source pointers: initially the raw inputs, redirected to
    // workspace buffers as pipeline steps (split, RoPE) produce intermediate
    // results. Downstream steps always read through these so they pick up the
    // latest transformed data.
    const void *qSrc = query;
    const void *kSrc = key;
    const void *vSrc = value;

    // ---- Step 0: Split packed QKV (if needed) ----
    // key/value null => query is packed [B, sq, (H+2G)*d]; split into Q/K/V
    // workspace buffers and redirect qSrc/kSrc/vSrc to them.
    if (packed_qkv) {
      void *d_Qsplit = ws + off_Qsplit;
      void *d_Ksplit = ws + off_Ksplit;
      void *d_Vsplit = ws + off_Vsplit;
      OP_ROCTX_MARK("hip_ep.op.gqa.prep.split_qkv");
      HIP_CHECK(hip_gqa_split_qkv(
          stream, query, d_Qsplit, d_Ksplit, d_Vsplit, static_cast<int>(B),
          static_cast<int>(sq), static_cast<int>(H), static_cast<int>(G),
          static_cast<int>(d), static_cast<int>(elem_sz)));
      qSrc = d_Qsplit;
      kSrc = d_Ksplit;
      vSrc = d_Vsplit;
    }

    // ---- Steps 1-2: RoPE (optional) ----
    // Reads qSrc/kSrc so packed-QKV split output feeds RoPE; V is never RoPE'd.
    if (need_rope) {
      int half_rot = static_cast<int>(rotary_dim / 2);
      void *d_Qroped = ws + off_Qroped;
      void *d_Kroped = ws + off_Kroped;

      OP_ROCTX_MARK("hip_ep.op.gqa.prep.rope");
      HIP_CHECK(hip_gqa_rope(stream, qSrc, d_Qroped, cos_cache, sin_cache,
                             static_cast<int>(B), static_cast<int>(sq),
                             static_cast<int>(H), static_cast<int>(d), half_rot,
                             static_cast<int>(past_len), nullptr,
                             static_cast<int>(elem_sz)));
      qSrc = d_Qroped;
      if (!reuse_past_kv) {
        HIP_CHECK(hip_gqa_rope(stream, kSrc, d_Kroped, cos_cache, sin_cache,
                               static_cast<int>(B), static_cast<int>(sq),
                               static_cast<int>(G), static_cast<int>(d),
                               half_rot, static_cast<int>(past_len), nullptr,
                               static_cast<int>(elem_sz)));
        kSrc = d_Kroped;
      }
    }

    // ---- Step 3: Q Transpose BSHD [B,sq,H,d] -> BNSD [B,H,sq,d] ----
    // Skipped at sq == 1: BSHD and BNSD share memory, so the Score GEMM reads
    // qSrc directly.
    if (need_transpose) {
      OP_ROCTX_MARK("hip_ep.op.gqa.prep.transpose");
      HIP_CHECK(hip_gqa_transpose_mid_dims(
          stream, qSrc, d_Qtrans, static_cast<int>(B), static_cast<int>(sq),
          static_cast<int>(H), static_cast<int>(d), static_cast<int>(elem_sz)));
    }

    // ---- Steps 4-5: KV Cache Update (concat/append into BNSD present) ----
    // no-expand hands seqlens_k_ptr to the append kernel (on-device past_len,
    // no D2H); the expand path already read total_seq host-side so passes null.
    if (reuse_past_kv) {
      // Attention reads past directly; this only fills a consumed present.
      if (out_present_key && out_present_value && out_present_seq > 0 &&
          out_present_key != past_key) {
        const size_t row_bytes = static_cast<size_t>(total_seq) * d * elem_sz;
        const size_t src_pitch =
            static_cast<size_t>(past_buf_seq) * d * elem_sz;
        const size_t dst_pitch =
            static_cast<size_t>(out_present_seq) * d * elem_sz;
        const size_t rows = static_cast<size_t>(B) * G;
        HIP_CHECK(hipMemcpy2DAsync(out_present_key, dst_pitch, past_key,
                                   src_pitch, row_bytes, rows,
                                   hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipMemcpy2DAsync(out_present_value, dst_pitch, past_value,
                                   src_pitch, row_bytes, rows,
                                   hipMemcpyDeviceToDevice, stream));
      }
    } else if (present_key && present_value) {
      // bidirectional_no_past (Whisper encoder / cross-attn, KV-sharing decoder
      // layers): never hand seqlens_k to the append kernel (it would apply the
      // +1 convention). An onnx.Attention with a past KV cache keeps the
      // standard decode KV path (bidirectional_no_past=false).
      //
      // copy_lo is kv_lo rounded down by window_copy_lo, and is gated on kv_lo
      // so that it is 0 whenever narrowing is inactive. The Score and Value
      // GEMMs below read from kv_lo, inside what this writes. The rounding is
      // for the fused path: one layer can take this pipeline on one call and
      // the fused kernels on the next, whose windowed prefill reads whole
      // tiles below its bound, and both paths writing from the same rounded
      // bound keeps every later read inside an earlier write.
      //
      // It holds across calls as well as within one. This call writes
      // [copy_lo, total_seq); the next call has past_len' == total_seq >
      // past_len, so its own bound is at least this call's, and its read range
      // is a subset of what this call wrote. That is an induction over calls,
      // not a claim about one step's stride, so it covers a prefill following
      // a decode as well as decode following decode -- which is the reason the
      // bound above is applied at every sq rather than only at sq == 1.
      //
      // Only the separate-buffer concat can skip anything. When the cache is
      // in-place (past_key == present_key) the prefix is already there and
      // update_kv_cache appends, ignoring this.
      HIP_CHECK(update_kv_cache(
          stream, past_key, past_value, kSrc, vSrc, present_key, present_value,
          static_cast<int>(B), static_cast<int>(past_len), static_cast<int>(sq),
          static_cast<int>(G), static_cast<int>(d),
          static_cast<int>(past_buf_seq), static_cast<int>(present_seq),
          (use_no_expand && !bidirectional_no_past) ? seqlens_k_ptr : nullptr,
          static_cast<int>(elem_sz),
          static_cast<int>(
              kv_lo > 0 ? window_copy_lo(past_len, local_window_size) : 0),
          bidirectional_no_past, static_cast<int>(skv), KvCacheFormat::Fp16,
          /*k_scale=*/nullptr, /*v_scale=*/nullptr, kv_bnsd));
    }

    // ---- Steps 6-7: KV Expand [B*G,present_seq,d] -> [B*H,total_seq,d] ----
    // Skipped in no-expand mode: the Score/Value GEMMs read K/V directly from
    // the BNSD cache via per-operand batch strides instead.
    if (!use_no_expand) {
      // The window is selected by advancing the source base pointer rather than
      // by a new kernel argument. expand_kv_kernel reads
      // src[g * src_stride + idx], so one offset shifts every group by the same
      // amount and src_stride keeps describing the untouched cache page -- the
      // same trick scoreA / valueA use below. The destination is packed over
      // kv_span, so its stride and the copy length both shrink with it, which
      // is what makes the skipped positions cost no threads instead of one
      // predicated-off thread each.
      // kv_lo is non-zero only when both present pointers exist (see the
      // narrowing gate above), so this offset never applies to the raw key /
      // value fallback.
      const size_t kvExpandOff = static_cast<size_t>(kv_lo) * d * elem_sz;
      const void *kCache =
          static_cast<const char *>(present_key ? present_key : key) +
          kvExpandOff;
      const void *vCache =
          static_cast<const char *>(present_value ? present_value : value) +
          kvExpandOff;
      int kvSrcStride = static_cast<int>(present_seq * d);
      int kvDstStride = static_cast<int>(kv_span * d);
      int expandCopy = static_cast<int>(kv_span * d);

      HIP_CHECK(
          hip_gqa_expand_kv(stream, kCache, d_Kexp, static_cast<int>(B * H),
                            static_cast<int>(HPG), kvSrcStride, kvDstStride,
                            expandCopy, static_cast<int>(elem_sz)));
      HIP_CHECK(
          hip_gqa_expand_kv(stream, vCache, d_Vexp, static_cast<int>(B * H),
                            static_cast<int>(HPG), kvSrcStride, kvDstStride,
                            expandCopy, static_cast<int>(elem_sz)));
    }

    // ---- Steps 8-10, per query chunk ----
    // One iteration when chunking is inactive, in which case q0 is 0, c is sq
    // and every pointer and stride below reduces to what it was.
    //
    // K and V are advanced to the first key position in range. The cache is
    // BNSD with d fastest, so this selects a contiguous span and leaves the
    // per-(b,g) batch stride at present_seq*d. kv_lo is 0 unless the sliding
    // window narrowed the range.
    //
    // elem_sz is the cache's element size as well as the GEMM's: unlike
    // update_kv_cache, gqa_forward_hipblaslt takes no separate kv_format, so
    // the two cannot differ here. A quantized KV cache would have to pass its
    // own element size for this offset to stay correct.
    const size_t kv_byte_off = static_cast<size_t>(kv_lo) * d * elem_sz;
    const void *scoreA =
        (use_no_expand ? static_cast<const char *>(present_key) + kv_byte_off
                       : static_cast<const char *>(d_Kexp));
    const void *scoreBBase = need_transpose ? d_Qtrans : qSrc;
    const void *valueA =
        (use_no_expand ? static_cast<const char *>(present_value) + kv_byte_off
                       : static_cast<const char *>(d_Vexp));
    void *valueCBase = need_transpose ? d_O : output;
    float scoreAlpha = scale;
    float beta = 0.0f;
    float valAlpha = 1.0f;

    for (const GqaChunkPlan &cp : chunks) {
      const int64_t q0 = cp.q0;
      const int64_t c = cp.c;
      // Key positions this chunk actually scores, and where they start.
      // chunk_kv_lo is absolute (it indexes the bias and drives the mask's
      // shift); cp.kv_off is the same position relative to kv_lo, which is what
      // indexes the K / V operands because the expand packed them from kv_lo.
      const int64_t kv_ext = cp.kv_ext;
      const int64_t chunk_kv_lo = kv_lo + cp.kv_off;
      const GqaGemmCacheEntry *sSt = cp.score;
      const GqaGemmCacheEntry *vSt = cp.value;

      // Q and O keep their full-sq batch strides (stated in the GEMM key), so
      // selecting a chunk is a plain offset into the query axis of each.
      const void *scoreB = static_cast<const char *>(scoreBBase) +
                           static_cast<size_t>(q0) * d * elem_sz;
      void *valueC = static_cast<char *>(valueCBase) +
                     static_cast<size_t>(q0) * d * elem_sz;
      // The chunk's key range is selected the same way the op-level one is: by
      // advancing the K / V base pointers. The cache and the expand destination
      // are both BNSD with d fastest, so a key offset is a contiguous byte
      // offset, and the per-head batch stride stated in the GEMM key keeps
      // describing the whole buffer rather than the slice.
      const size_t chunkKvOff = static_cast<size_t>(cp.kv_off) * d * elem_sz;
      const void *scoreAc = static_cast<const char *>(scoreA) + chunkKvOff;
      const void *valueAc = static_cast<const char *>(valueA) + chunkKvOff;
      // The score buffers are re-packed per chunk, so their per-head stride is
      // the chunk's own row count over the key range actually scored.
      const int scoreBatchStride = static_cast<int>(c * kv_ext);

      // ---- Step 8: Score GEMM (fp16/fp32 in, fp32 out) ----
      // A = K: no-expand reads present_key directly, expand reads d_Kexp.
      // B = Q: need_transpose reads d_Qtrans (BNSD), else qSrc
      // (BSHD==BNSD@sq=1).
      hipblasLtMatmulAlgo_t sAlgo = sSt->algo;
      OP_ROCTX_MARK("hip_ep.op.gqa.attn.qk_gemm");
      HIPBLAS_CHECK(hipblasLtMatmul(
          ltHandle, sSt->desc, &scoreAlpha, scoreAc, sSt->layA, scoreB,
          sSt->layB, &beta, d_S_f32, sSt->layC, d_S_f32, sSt->layD, &sAlgo,
          gemm_ws_ptr, gemm_ws_bytes, stream));

      // ---- Step 8b: external attention bias (onnx.Attention attn_mask) ----
      // Folded into the softmax's own score read below rather than added by a
      // pass of its own. hip_gqa_add_attention_bias_f32 was a full
      // read-modify-write over this buffer -- 2.14 GB per head at a 16K prompt
      // -- to deliver a value the softmax was about to read anyway.

      // ---- Step 9: Causal Mask (fp32) + Softmax (fp32 -> fp16/fp32) ----
      // S is treated as [B*H, c, kv_span] (head stride c*kv_span) by both
      // GEMM flavours. softmax dtype follows gemm_fp32.
      //
      // The built-in causal triangle is applied whenever !no_causal,
      // INDEPENDENTLY of attention_bias. This mirrors the ONNX Attention
      // reference and the ORT GQA op: the additive mask (Step 8b, e.g.
      // onnx.Attention attn_mask or a GQA/ALiBi bias) is ADDED first, then, if
      // the op is causal, the upper triangle is masked out. For a mask that
      // already encodes causal (the common HF export) this is idempotent (-inf
      // stays -inf); for a padding-only mask + is_causal it supplies the
      // missing triangle. The bidirectional paths (no_causal, e.g. Whisper
      // encoder/cross-attn or onnx.Attention is_causal=0) set no_causal=true
      // and thus skip this, letting the mask carry all masking. Note this Step
      // is a no-op at sq==1 (single-query decode has no future tokens), gated
      // by (sq > 1 || local_window_size > 0).
      //
      // The mask kernel derives each row's absolute query position as
      // past_len + row, so advancing past_len by the chunk's start puts the
      // triangle and the sliding window in the right place for the chunk.
      // Under window narrowing the score columns start at kv_lo rather than 0,
      // and since both of the kernel's predicates reference the query position
      // only as (past_len_arg + row), shifting past_len down by kv_lo is
      // exactly equivalent to shifting the column index up by it. No kernel
      // change needed. (At sq == 1 the narrowed range is precisely the window,
      // so the kernel then writes nothing -- correct, just redundant.)
      if ((sq > 1 || local_window_size > 0) && !no_causal) {
        OP_ROCTX_MARK("hip_ep.op.gqa.attn.mask");
        HIP_CHECK(hip_gqa_causal_mask_f32(
            stream, d_S_f32, static_cast<int>(B * H), static_cast<int>(kv_ext),
            static_cast<int>(c), scoreBatchStride,
            static_cast<int>(past_len + q0 - chunk_kv_lo),
            static_cast<int>(local_window_size)));
      }
      // fp16 GQA: softmax writes fp16 probabilities for the fp16 Value GEMM.
      // fp32 GQA (Whisper no_causal): softmax writes fp32 probabilities for the
      // fp32 Value GEMM. d_S_fp16 is the probabilities buffer either way (sized
      // by elem_sz above), so the name is fp16-specific but holds fp32 when
      // gemm_fp32.
      //
      // With a bias, the biased entry folds it in while reading the score. It
      // takes the bias's own extents and the chunk's / window's offsets into
      // them, for the same reason hip_gqa_add_attention_bias_f32 did: the score
      // block is a sub-block of the logical [sq, total_seq] matrix, and with
      // attn_bias_batch or attn_bias_num_heads > 1 a bumped pointer would
      // mis-stride every plane after the first.
      //
      // Folding here applies the bias AFTER the causal triangle above, which
      // inverts the order documented at Step 8b. That is safe only because the
      // triangle writes -INFINITY: adding any finite bias to it leaves
      // -INFINITY, and where the triangle wrote nothing the sum is the same
      // either way.
      OP_ROCTX_MARK("hip_ep.op.gqa.attn.softmax");
      if (attention_bias) {
        HIP_CHECK(hip_gqa_softmax_f32_to_out_biased(
            stream, d_S_f32, d_S_fp16, static_cast<int>(B * H * c),
            static_cast<int>(kv_ext), static_cast<int>(c), scoreBatchStride,
            scoreBatchStride, head_sink, static_cast<int>(H),
            static_cast<int>(use_smooth_softmax), attention_bias,
            static_cast<int>(attn_bias_batch),
            static_cast<int>(attn_bias_num_heads),
            static_cast<int>(attn_bias_elem > 0 ? attn_bias_elem : elem_sz),
            static_cast<int>(gemm_fp32),
            static_cast<int>(attn_bias_sq > 0 ? attn_bias_sq : sq),
            static_cast<int>(q0),
            static_cast<int>(attn_bias_total > 0 ? attn_bias_total : total_seq),
            static_cast<int>(chunk_kv_lo)));
      } else if (gemm_fp32) {
        HIP_CHECK(hip_gqa_softmax_f32_to_f32(
            stream, d_S_f32, d_S_fp16, static_cast<int>(B * H * c),
            static_cast<int>(kv_ext), static_cast<int>(c), scoreBatchStride,
            scoreBatchStride, head_sink, static_cast<int>(H),
            static_cast<int>(use_smooth_softmax)));
      } else {
        HIP_CHECK(hip_gqa_softmax_f32_to_f16(
            stream, d_S_f32, d_S_fp16, static_cast<int>(B * H * c),
            static_cast<int>(kv_ext), static_cast<int>(c), scoreBatchStride,
            scoreBatchStride, head_sink, static_cast<int>(H),
            static_cast<int>(use_smooth_softmax)));
      }

      // ---- Step 10: Value GEMM (fp16/fp32 in, fp16/fp32 out) ----
      // A = V: no-expand reads present_value directly, expand reads d_Vexp.
      // C = O: need_transpose writes d_O (BNSD, transposed below); at sq==1 the
      //        GEMM writes straight to output (BSHD==BNSD).
      hipblasLtMatmulAlgo_t vAlgo = vSt->algo;
      OP_ROCTX_MARK("hip_ep.op.gqa.attn.pv_gemm");
      HIPBLAS_CHECK(hipblasLtMatmul(
          ltHandle, vSt->desc, &valAlpha, valueAc, vSt->layA, d_S_fp16,
          vSt->layB, &beta, valueC, vSt->layC, valueC, vSt->layD, &vAlgo,
          gemm_ws_ptr, gemm_ws_bytes, stream));
    }

    // ---- Step 11: O Transpose BNSD [B,H,sq,d] -> BSHD [B,sq,H,d] ----
    // Skipped at sq == 1: the Value GEMM already wrote into output.
    if (need_transpose) {
      OP_ROCTX_MARK("hip_ep.op.gqa.out.transpose");
      HIP_CHECK(hip_gqa_transpose_mid_dims(
          stream, d_O, output, static_cast<int>(B), static_cast<int>(H),
          static_cast<int>(sq), static_cast<int>(d),
          static_cast<int>(elem_sz)));
    }

    // kv_inplace and the three sequence lengths are here because they decide
    // whether any of this narrowing does anything: the copy can only be skipped
    // on the separate-buffer branch, which is exactly kv_inplace=0, and that in
    // turn is visible only as present_seq differing from past_buf_seq. A model
    // exporting its cache in place takes the append branch and the copy_lo
    // below is inert, which is otherwise indistinguishable from the narrowing
    // failing to engage.
    // The per-chunk key extents are summarised as their range and their sum
    // rather than listed: the sum against sq*kv_span is the whole point of the
    // narrowing (it is the score-matrix area actually computed), and chunks is
    // what says how many descriptors the loop cycled through.
    int64_t kv_ext_min = chunks.empty() ? 0 : chunks.front().kv_ext;
    int64_t kv_ext_max = 0, score_elems = 0;
    for (const GqaChunkPlan &cp : chunks) {
      kv_ext_min = std::min(kv_ext_min, cp.kv_ext);
      kv_ext_max = std::max(kv_ext_max, cp.kv_ext);
      score_elems += cp.c * cp.kv_ext;
    }
    RUNTIME_DEBUG_LOG(
        "[REAL] GQA hipBLASLt: B=%lld sq=%lld sq_chunk=%lld total_seq=%lld "
        "kv_lo=%lld kv_span=%lld chunks=%zu kv_ext=[%lld,%lld] "
        "score_elems=%lld/%lld H=%lld G=%lld d=%lld no_expand=%d "
        "transpose=%d kv_inplace=%d past_len=%lld past_buf_seq=%lld "
        "present_seq=%lld\n",
        (long long)B, (long long)sq, (long long)sq_chunk, (long long)total_seq,
        (long long)kv_lo, (long long)kv_span, chunks.size(),
        (long long)kv_ext_min, (long long)kv_ext_max, (long long)score_elems,
        (long long)(sq * kv_span), (long long)H, (long long)G, (long long)d,
        static_cast<int>(use_no_expand), static_cast<int>(need_transpose),
        static_cast<int>(past_key != nullptr && past_key == present_key),
        (long long)past_len, (long long)past_buf_seq, (long long)present_seq);
  }

cleanup:
  return result;
}

//===----------------------------------------------------------------------===//
// Op-state slot. Owns the per-instance hipBLASLt GEMM descriptor cache that the
// decomposed pipeline (gqa_forward_hipblaslt) needs. The fused fast path holds
// no per-instance state and ignores op_state_slot.
//===----------------------------------------------------------------------===//
GqaGemmCache::~GqaGemmCache() {
  for (auto &[k, e] : entries) {
    if (e.layD)
      hipblasLtMatrixLayoutDestroy(e.layD);
    if (e.layC)
      hipblasLtMatrixLayoutDestroy(e.layC);
    if (e.layB)
      hipblasLtMatrixLayoutDestroy(e.layB);
    if (e.layA)
      hipblasLtMatrixLayoutDestroy(e.layA);
    if (e.desc)
      hipblasLtMatmulDescDestroy(e.desc);
  }
}

extern "C" int8_t hipdnn_ep_op_state_construct_gqa(RuntimeState *state,
                                                   int32_t slot) {
  hipdnn_ep_op_state_set(state, slot, GqaState::create().release());
  return 0;
}

//===----------------------------------------------------------------------===//
// KV-cache quantization scheme handling.
//
// The quant-type integers below MUST match GqaLowering.cpp's quantTypeToEnum():
// the lowering converts the hip.gqa string attribute ("NONE"/"PER_TENSOR"/
// "PER_CHANNEL") into these values before the runtime ABI sees them. Keep the
// two in sync.
//===----------------------------------------------------------------------===//
enum GqaQuantType : int64_t {
  GQA_QUANT_NONE = 0,
  GQA_QUANT_PER_TENSOR = 1,
  GQA_QUANT_PER_CHANNEL = 2,
};

// Map the ONNX GQA quantization attributes onto a supported KvCacheFormat.
// Returns false (and logs) for any combination not (yet) implemented, so the
// caller can reject rather than silently mis-reading the cache bytes.
static bool classify_kv_cache(int64_t k_quant_type, int64_t v_quant_type,
                              int64_t kv_cache_bit_width, const void *k_scale,
                              const void *v_scale, KvCacheFormat *out) {
  const bool any_quant =
      (k_quant_type != GQA_QUANT_NONE || v_quant_type != GQA_QUANT_NONE ||
       k_scale != nullptr || v_scale != nullptr);
  if (!any_quant) {
    *out = KvCacheFormat::Fp16;
    return true;
  }

  // K and V share one typed cache buffer, so they must use the same scheme.
  if (k_quant_type != v_quant_type) {
    fprintf(stderr,
            "error: wrap_group_query_attention: mixed KV quantization not "
            "supported "
            "(k_quant_type=%lld v_quant_type=%lld)\n",
            (long long)k_quant_type, (long long)v_quant_type);
    return false;
  }

  // Symmetric per-channel int8: static fp32 scales [G,d], no zero point.
  if (k_quant_type == GQA_QUANT_PER_CHANNEL && kv_cache_bit_width == 8 &&
      k_scale != nullptr && v_scale != nullptr) {
    *out = KvCacheFormat::Int8PerChannel;
    return true;
  }

  // Future schemes (int4 per-channel, fp8, per-tensor, ...) would add branches
  // above. Anything not matched is rejected.
  fprintf(stderr,
          "error: wrap_group_query_attention: unsupported KV quantization "
          "(k_quant_type=%lld v_quant_type=%lld bit_width=%lld "
          "k_scale=%d v_scale=%d); only symmetric per-channel int8 "
          "(quant_type=PER_CHANNEL=2, bit_width=8) is supported\n",
          (long long)k_quant_type, (long long)v_quant_type,
          (long long)kv_cache_bit_width, k_scale != nullptr,
          v_scale != nullptr);
  return false;
}

//===----------------------------------------------------------------------===//
// fp32-activation adapter onto the fp16 fused path (INT8 KV only).
//
// Fused kernels consume __half QKV / RoPE / output. A quantized KV cache
// cannot fall through to the fp32-capable decomposed pipeline (it would
// mis-read int8 bytes as fp16), so fp32 query is down-cast here every call.
// RoPE tables are converted by the prefix the kernel will index
// ([0, past_len+sq) x (d/2)); no ABI numel and no session cache yet.
// Scratch lives on RuntimeState so ensure_workspace growth cannot free it.
//===----------------------------------------------------------------------===//
static int ensure_gqa_fp32_adapter_scratch(RuntimeState *state, size_t needed) {
  if (!state)
    return -1;
  if (needed == 0)
    return 0;
  if (state->gqa_fp32_adapter_scratch_size >= needed)
    return 0;

  size_t alloc_size = needed;
  if (state->gqa_fp32_adapter_scratch_size > 0) {
    size_t grown = state->gqa_fp32_adapter_scratch_size +
                   state->gqa_fp32_adapter_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->gqa_fp32_adapter_scratch) {
    if (state->stream && hipStreamSynchronize(state->stream) != hipSuccess)
      return -1;
    if (hipdnn_ep_state_device_free(state, state->gqa_fp32_adapter_scratch) !=
        hipSuccess)
      return -1;
    state->gqa_fp32_adapter_scratch = nullptr;
    state->gqa_fp32_adapter_scratch_size = 0;
  }

  if (hipdnn_ep_state_device_alloc(state, &state->gqa_fp32_adapter_scratch,
                                   alloc_size) != hipSuccess) {
    fprintf(stderr,
            "wrap_group_query_attention: fp32 adapter scratch alloc failed "
            "(%zu bytes)\n",
            alloc_size);
    return -1;
  }
  state->gqa_fp32_adapter_scratch_size = alloc_size;
  return 0;
}

static int gqa_cast_f32_to_f16(hipStream_t stream, const void *src, void *dst,
                               int64_t n) {
  if (n <= 0)
    return 0;
  return hip_cast(stream, src, dst, n, HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16);
}

static int gqa_cast_f16_to_f32(hipStream_t stream, const void *src, void *dst,
                               int64_t n) {
  if (n <= 0)
    return 0;
  return hip_cast(stream, src, dst, n, HIP_DTYPE_FLOAT16, HIP_DTYPE_FLOAT32);
}

static int gqa_forward_fused_from_fp32(
    RuntimeState *state, hipStream_t stream, void *query, void *key,
    void *value, void *past_key, void *past_value, void *seqlens_k,
    void *cos_cache, void *sin_cache, void *output, void *present_key,
    void *present_value, int64_t B, int64_t sq, int64_t skv,
    int64_t past_buf_seq, int64_t H, int64_t G, int64_t d, float scale,
    int64_t do_rotary, int64_t rotary_dim, const void *k_scale,
    const void *v_scale, KvCacheFormat kv_format, const void *head_sink,
    bool use_smooth_softmax, int local_window_size,
    std::optional<int32_t> host_length) {
  const bool packed_qkv = (!key && !value);
  const bool need_rope = do_rotary && cos_cache && sin_cache;

  int64_t past_len = 0;
  const int32_t seqlens_k_pre =
      read_seqlens_k_for_dispatch(stream, seqlens_k, B, state, host_length,
                                  /*no_past_length=*/past_key ? 0 : sq);
  if (seqlens_k_pre == -1) {
    past_len = 0;
  } else if (seqlens_k_pre >= 0) {
    past_len = static_cast<int64_t>(seqlens_k_pre) + 1 - sq;
    if (past_len < 0)
      past_len = 0;
  } else if (skv > sq) {
    past_len = skv - sq;
  }

  const int64_t q_elems =
      packed_qkv ? (B * sq * (H + 2 * G) * d) : (B * sq * H * d);
  const int64_t kv_elems = packed_qkv ? 0 : (B * sq * G * d);
  const int64_t out_elems = B * sq * H * d;
  const int64_t half_rot = rotary_dim / 2;
  const int64_t rope_elems = need_rope ? ((past_len + sq) * half_rot) : 0;

  const size_t q_bytes = static_cast<size_t>(q_elems) * 2;
  const size_t k_bytes =
      (key && !packed_qkv) ? static_cast<size_t>(kv_elems) * 2 : 0;
  const size_t v_bytes =
      (value && !packed_qkv) ? static_cast<size_t>(kv_elems) * 2 : 0;
  const size_t out_bytes = static_cast<size_t>(out_elems) * 2;
  const size_t rope_bytes = static_cast<size_t>(rope_elems) * 2;

  const size_t off_q = 0;
  const size_t off_k = off_q + q_bytes;
  const size_t off_v = off_k + k_bytes;
  const size_t off_out = off_v + v_bytes;
  const size_t off_cos = off_out + out_bytes;
  const size_t off_sin = off_cos + rope_bytes;
  const size_t total = off_sin + rope_bytes;

  if (ensure_gqa_fp32_adapter_scratch(state, total) != 0)
    return -1;
  char *scratch = static_cast<char *>(state->gqa_fp32_adapter_scratch);
  void *q16 = scratch + off_q;
  void *k16 = k_bytes ? scratch + off_k : nullptr;
  void *v16 = v_bytes ? scratch + off_v : nullptr;
  void *out16 = scratch + off_out;
  void *cos16 = rope_bytes ? scratch + off_cos : nullptr;
  void *sin16 = rope_bytes ? scratch + off_sin : nullptr;

  if (gqa_cast_f32_to_f16(stream, query, q16, q_elems) != 0)
    return -1;
  if (k16 && gqa_cast_f32_to_f16(stream, key, k16, kv_elems) != 0)
    return -1;
  if (v16 && gqa_cast_f32_to_f16(stream, value, v16, kv_elems) != 0)
    return -1;
  if (cos16 && gqa_cast_f32_to_f16(stream, cos_cache, cos16, rope_elems) != 0)
    return -1;
  if (sin16 && gqa_cast_f32_to_f16(stream, sin_cache, sin16, rope_elems) != 0)
    return -1;

  int rc = gqa_forward_fused(
      state, stream, q16, k16, v16, past_key, past_value, seqlens_k,
      cos16 ? cos16 : cos_cache, sin16 ? sin16 : sin_cache, out16, present_key,
      present_value, B, sq, skv, past_buf_seq, H, G, d, scale, do_rotary,
      rotary_dim, k_scale, v_scale, kv_format, head_sink, use_smooth_softmax,
      local_window_size, host_length);
  if (rc != 0)
    return rc;
  return gqa_cast_f16_to_f32(stream, out16, output, out_elems);
}

//===----------------------------------------------------------------------===//
// A proven host length avoids the readback only for batch one. Otherwise,
// retain the existing readback and per-element validation.
//===----------------------------------------------------------------------===//
static int tq4_error(RuntimeState *state, const char *message);

int wrap_group_query_attention_host_length(
    RuntimeState *state, int op_state_slot,
    // Inputs 1-7 (core GQA)
    void *query, void *key, void *value, void *past_key, void *past_value,
    void *seqlens_k, void *total_seq_len,
    // Inputs 8-10 (RoPE)
    void *cos_cache, void *sin_cache, void *position_ids,
    // Inputs 11-14 (advanced features)
    void *attention_bias, void *head_sink, void *k_scale, void *v_scale,
    // Outputs
    void *output, void *present_key, void *present_value, void *output_qk,
    // Attributes (14)
    int64_t num_heads, int64_t kv_num_heads, float scale, int64_t do_rotary,
    int64_t rotary_interleaved, int64_t rotary_dim, float softcap,
    int64_t local_window_size, int64_t smooth_softmax, int64_t qk_output,
    int64_t k_quant_type, int64_t v_quant_type, int64_t kv_cache_bit_width,
    int32_t no_causal,
    // Shape values (6)
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t past_buf_seq, int64_t head_dim, int64_t element_size_bytes,
    int64_t attn_bias_batch, int64_t attn_bias_num_heads, int64_t kv_bnsd,
    int64_t seq_len_new_kv, int32_t has_host_length, int32_t host_length_value,
    void *key_bias, int64_t key_bias_batch, int64_t key_bias_len) {
  const std::optional<int32_t> host_length =
      has_host_length ? std::optional<int32_t>(host_length_value)
                      : std::nullopt;
  const char *cache_bits = state ? hipdnn_ep_runtime_get_provider_option(
                                       state, "kvCacheQuantizationBits")
                                 : nullptr;
  const char *cache_codec =
      state ? hipdnn_ep_runtime_get_provider_option(state, "kv_cache_codec")
            : nullptr;
  if ((cache_bits && strcmp(cache_bits, "0") != 0) ||
      (cache_codec && *cache_codec))
    return tq4_error(state, "quantized cache requires the physical-width ABI");
  OP_PROFILE(
      "gqa",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "b=%lld,sq=%lld,skv=%lld,h=%lld,d=%lld",
                 (long long)batch_size, (long long)seq_len_q,
                 (long long)seq_len_kv, (long long)num_heads,
                 (long long)head_dim);
        return std::string(b);
      },
      state);

  if (!state) {
    fprintf(stderr, "error: wrap_group_query_attention: null state\n");
    return -1;
  }
  if (!query || !output) {
    fprintf(stderr,
            "error: wrap_group_query_attention: null required argument\n");
    return -1;
  }
  if (kv_num_heads <= 0 || num_heads % kv_num_heads != 0) {
    fprintf(
        stderr,
        "error: wrap_group_query_attention: num_heads (%lld) must be divisible "
        "by kv_num_heads (%lld)\n",
        (long long)num_heads, (long long)kv_num_heads);
    return -1;
  }

  //===------------------------------------------------------------------===//
  // Features NEITHER the optimized fused path NOR the legacy decomposed
  // fallback implement -> reject up front. wrap_gqa_legacy ignores these
  // inputs entirely, so routing to it would silently drop them and produce
  // wrong results. present_key/present_value are required by both paths (the
  // legacy decomposed pipeline reads/writes them as the BNSD KV cache).
  //===------------------------------------------------------------------===//
  if (position_ids != nullptr) {
    fprintf(stderr,
            "error: wrap_group_query_attention: position_ids not supported\n");
    return -1;
  }
  // rotary_dim is twice the cos/sin cache width. Dims [rotary_dim, head_dim)
  // pass through unrotated (partial rotary). The RoPE kernel implements the
  // half-rotated pairing only.
  if (do_rotary &&
      (!cos_cache || !sin_cache || rotary_dim <= 0 || rotary_dim % 2 != 0 ||
       rotary_dim > head_dim || rotary_interleaved != 0)) {
    fprintf(stderr,
            "wrap_group_query_attention: invalid rotary (cos=%d sin=%d "
            "rotary_dim=%lld head_dim=%lld interleaved=%lld); need cos/sin, an "
            "even rotary_dim in (0, head_dim] and rotary_interleaved=0\n",
            static_cast<int>(cos_cache != nullptr),
            static_cast<int>(sin_cache != nullptr), (long long)rotary_dim,
            (long long)head_dim, (long long)rotary_interleaved);
    return -1;
  }
  // attention_bias (onnx.Attention external mask) is intentionally NOT rejected
  // here: the legacy decomposed pipeline applies it (Step 8b in
  // gqa_forward_hipblaslt), and fused_supported below excludes it so masked
  // attention is routed to that path rather than the lean fused kernels.
  // Resolve the KV-cache storage format from the ONNX quant attributes. The
  // classifier is the single place that decides which quantized caches are
  // supported; unsupported combinations are rejected here rather than silently
  // mis-read downstream.
  KvCacheFormat kv_format = KvCacheFormat::Fp16;
  if (!classify_kv_cache(k_quant_type, v_quant_type, kv_cache_bit_width,
                         k_scale, v_scale, &kv_format))
    return -1;
  const bool kv_quantized = (kv_format != KvCacheFormat::Fp16);
  if (output_qk != nullptr || qk_output != 0) {
    fprintf(stderr,
            "error: wrap_group_query_attention: qk_output not supported\n");
    return -1;
  }
  // key_bias rows are read at every key below the present length, so a shorter
  // row would be read past its end.
  if (key_bias != nullptr &&
      (attention_bias != nullptr || no_causal != 0 ||
       (key_bias_batch != 1 && key_bias_batch != batch_size) ||
       key_bias_len < seq_len_kv)) {
    fprintf(stderr,
            "error: wrap_group_query_attention: invalid key_bias [%lld, %lld] "
            "(batch=%lld seq_len_kv=%lld attention_bias=%d no_causal=%d)\n",
            (long long)key_bias_batch, (long long)key_bias_len,
            (long long)batch_size, (long long)seq_len_kv,
            static_cast<int>(attention_bias != nullptr),
            static_cast<int>(no_causal));
    return -1;
  }

  const bool reuse_past_kv = seq_len_new_kv == 0 && seq_len_q > 0 &&
                             past_key != nullptr && past_value != nullptr &&
                             no_causal == 0;
  // With a causal past cache, the new K/V rows are the sq query tokens being
  // appended. Any other length would make RoPE and the append read past the
  // end of key/value.
  if (key != nullptr && past_key != nullptr && no_causal == 0 &&
      seq_len_new_kv != 0 && seq_len_new_kv != seq_len_q) {
    fprintf(
        stderr,
        "error: wrap_group_query_attention: key/value length %lld must be 0 or "
        "match the query length %lld when a causal past cache is given\n",
        (long long)seq_len_new_kv, (long long)seq_len_q);
    return -1;
  }
  if (!reuse_past_kv && (!present_key || !present_value)) {
    fprintf(stderr, "error: wrap_group_query_attention: GQA requires "
                    "present_key/present_value KV cache\n");
    return -1;
  }

  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  if (!stream) {
    fprintf(stderr, "error: wrap_group_query_attention: null stream\n");
    return -1;
  }

  // ORT uses scale == 0.0 as sentinel for "auto-compute 1/sqrt(head_size)"
  // (gqa_attention_base.h: scale_ == 0.0f ? 1/sqrt(head_size) : scale_).
  if (scale == 0.0f && head_dim > 0)
    scale = 1.0f / sqrtf(static_cast<float>(head_dim));

  (void)total_seq_len;      // runtime derives total_seq from seqlens_k
  (void)softcap;            // softcap not applied on either path
  (void)kv_cache_bit_width; // validated above for the int8 KV path

  //===------------------------------------------------------------------===//
  // Path selection. The optimized fused/flash kernels are fp16 causal GQA with
  // head_dim in {64,96,128,256} and a templated decode geometry (HpG in
  // {1,2,3,4,5,6,8,16}, plus 9 at d=128). Decode supports sink/window for every
  // templated geometry; prefill v3 supports sinks at head_dim 64 or 96 and
  // windows at head_dim 64, 96 or 128; the versioned FP16 route adds D256
  // windows without sink/bias. fp32 has its own scalar kernels (see
  // native_fp32). Everything else uses the feature-complete decomposed
  // hipBLASLt fallback.
  //===------------------------------------------------------------------===//

  const bool is_decode = (seq_len_q == 1);
  // An fp32 query over an fp32 cache runs the scalar fp32 kernels, which take
  // the window and the sink at every head dim they are built for.
  const bool native_fp32 =
      element_size_bytes == 4 && !kv_quantized && kv_bnsd == 0 &&
      !gqa_fp32_decomposed_forced() &&
      fp32_flash_geometry_ok(num_heads, kv_num_heads, head_dim, is_decode);
  const bool decode_geometry_ok =
      !is_decode ||
      flash_decode_geometry_ok(num_heads, kv_num_heads, head_dim,
                               reuse_past_kv ? past_key == past_value
                                             : present_key == present_value);
  // head_dim gate: the fused WMMA prefill (v6x/v8x) and the scalar
  // flash-decode kernels both cover d in {64,96,128,256} now (d=96 for
  // Phi-3-mini, d=256 for Qwen3-family 16:4). For decode,
  // flash_decode_geometry_ok already validates d; for prefill we clamp to the
  // templated set here.
  const bool head_dim_ok = is_decode ? true
                                     : (head_dim == 64 || head_dim == 96 ||
                                        head_dim == 128 || head_dim == 256);
  // attention_bias (onnx.Attention external mask) is only applied by the legacy
  // decomposed pipeline (Step 8b); the lean fused path would silently drop it,
  // so exclude it here to route masked attention to gqa_forward_hipblaslt
  // below.
  //
  // Smooth softmax is active when a sink is supplied OR the attribute is
  // explicitly 1, matching ORT (gqa_attention_base.h:
  // use_smooth_softmax_ || head_sink != nullptr).
  const bool has_smooth_softmax = (head_sink != nullptr || smooth_softmax == 1);
  // Sink/window are first-class decode features. Prefill (v6x) implements both
  // at D64 and D96 and the window at D128. D128 sinks and all D256 prefill
  // sink/smooth/bias features must fall back rather than silently drop them.
  const bool sink_ok = !has_smooth_softmax || is_decode || head_dim == 64 ||
                       head_dim == 96 || native_fp32;
  // Decode handles the window itself (kv_lo clamp), so it is allowed for any
  // supported geometry; fp16 prefill implements it at D64, D96 and D128, and
  // the versioned FP16 route at D256 without sink/bias.
  const bool window_ok =
      is_decode || local_window_size <= 0 || head_dim == 64 || head_dim == 96 ||
      head_dim == 128 || native_fp32 ||
      (head_dim == 256 && !kv_quantized && !has_smooth_softmax && !key_bias &&
       element_size_bytes == 2 && std::isfinite(scale) && scale > 0);
  // The per-key bias is applied by every decode kernel except the wide one
  // (D320, D576), and by v6x prefill, which builds it at D128 only. The fp32
  // kernels do not take it.
  const bool key_bias_ok =
      key_bias == nullptr ||
      (!native_fp32 &&
       ((is_decode && head_dim != 320 && head_dim != 576) || head_dim == 128));
  // The whole fused path (gqa_forward_fused, including the sink and windowed
  // prefill kernels above) is built on the RDNA-only WMMA intrinsics, which
  // trap on CDNA (wave64, e.g. MI350). Route wave64 to the decomposed hipBLASLt
  // pipeline below (MFMA GEMMs + wave-portable scalar kernels), which is
  // feature-complete and correct on both wave sizes. RDNA is unaffected.
  // Only the decomposed pipeline implements reuse_past_kv, so it bypasses
  // fused below.
  if (reuse_past_kv && kv_quantized) {
    fprintf(stderr,
            "error: wrap_group_query_attention: a zero-length key/value over "
            "a quantized KV cache is not supported\n");
    return -1;
  }
  const bool fused_geometry = !reuse_past_kv && no_causal == 0 && window_ok &&
                              sink_ok && key_bias_ok && head_dim_ok &&
                              decode_geometry_ok && attention_bias == nullptr &&
                              !hipdnn_device_is_wave64();
  const bool fused_supported =
      fused_geometry && (element_size_bytes == 2 || native_fp32);
  // fp32 query + INT8 KV cannot use the decomposed fallback (it reads the
  // cache as fp16). Cast QKV/RoPE/output to fp16 and reuse fused. head_sink
  // and key_bias are not threaded through that adapter; leave those
  // combinations rejected until they are.
  const bool fp32_int8_fused =
      kv_quantized && fused_geometry && element_size_bytes == 4 &&
      (head_dim == 64 || head_dim == 96 || head_dim == 128) &&
      head_sink == nullptr && key_bias == nullptr;

  // The quantized-cache kernels live exclusively on the fused path, which is
  // disabled above on wave64 because it is built on the RDNA-only WMMA
  // intrinsics. A quantized cache therefore has no implementation at all on
  // CDNA. Reject it here, naming the architecture: the generic check below
  // would only report fused_supported=0, pointing a reader at the feature gates
  // (causal / window / sink / bias) instead of the real reason.
  if (kv_quantized && hipdnn_device_is_wave64()) {
    fprintf(stderr,
            "error: wrap_group_query_attention: quantized KV cache is not "
            "supported on "
            "wave64 devices (CDNA, e.g. MI350) -- its kernels are on the WMMA "
            "fused path, which is RDNA-only. Use an fp16 KV cache.\n");
    return -1;
  }

  // A quantized KV cache is implemented ONLY on the fused path (quant decode +
  // fp16 prefill-over-dequant), for head_dim in {64,96,128}. The legacy
  // decomposed pipeline reads the cache as fp16 and would misinterpret
  // quantized bytes, so we must reject rather than silently fall through to it.
  if (kv_quantized && !fp32_int8_fused &&
      (!fused_supported ||
       (head_dim != 64 && head_dim != 96 && head_dim != 128))) {
    fprintf(stderr,
            "error: wrap_group_query_attention: quantized KV cache requires "
            "the fused "
            "path (fp16 or fp32-cast-to-fp16, causal, no attention bias, any "
            "window/sink only where the fused kernels implement it, head_dim "
            "64, 96 or 128); got fused_supported=%d fp32_adapter=%d elem=%lld "
            "head_dim=%lld\n",
            static_cast<int>(fused_supported),
            static_cast<int>(fp32_int8_fused), (long long)element_size_bytes,
            (long long)head_dim);
    return -1;
  }

  if (fp32_int8_fused) {
    RUNTIME_DEBUG_LOG(
        "[REAL] wrap_group_query_attention: fp32->fp16 adapter onto fused "
        "(elem=%lld d=%lld sq=%lld packed=%d)\n",
        (long long)element_size_bytes, (long long)head_dim,
        (long long)seq_len_q,
        static_cast<int>(key == nullptr && value == nullptr));
    int arc = gqa_forward_fused_from_fp32(
        state, stream, query, key, value, past_key, past_value, seqlens_k,
        cos_cache, sin_cache, output, present_key, present_value, batch_size,
        seq_len_q, seq_len_kv, past_buf_seq, num_heads, kv_num_heads, head_dim,
        scale, do_rotary, rotary_dim, k_scale, v_scale, kv_format, head_sink,
        has_smooth_softmax, static_cast<int>(local_window_size), host_length);
    if (arc != 0)
      fprintf(stderr,
              "wrap_group_query_attention: fp32 adapter / gqa_forward_fused "
              "failed (rc=%d)\n",
              arc);
    return hipdnn_ep_kv_mirror_after_layer(state, arc, present_key,
                                           present_value);
  }

  if (!fused_supported) {
    hipblasLtHandle_t ltHandle = static_cast<hipblasLtHandle_t>(
        hipdnn_ep_state_get_hipblas_handle(state));
    if (!ltHandle) {
      fprintf(stderr,
              "error: wrap_group_query_attention: null hipblas handle\n");
      return -1;
    }
    RUNTIME_DEBUG_LOG(
        "[REAL] wrap_group_query_attention: routing to legacy decomposed "
        "pipeline "
        "(elem=%lld no_causal=%d window=%lld sink=%d smooth=%lld d=%lld "
        "sq=%lld geom_ok=%d attn_bias=%d key_bias=%d)\n",
        (long long)element_size_bytes, static_cast<int>(no_causal),
        (long long)local_window_size, static_cast<int>(head_sink != nullptr),
        (long long)smooth_softmax, (long long)head_dim, (long long)seq_len_q,
        static_cast<int>(decode_geometry_ok),
        static_cast<int>(attention_bias != nullptr),
        static_cast<int>(key_bias != nullptr));
    // The decomposed pipeline takes a per-key bias as a one-row additive mask:
    // its biased softmax broadcasts a bias whose query extent is 1.
    const bool kb = key_bias != nullptr;
    int lrc = gqa_forward_hipblaslt(
        state, stream, ltHandle, query, key, value, past_key, past_value,
        seqlens_k, cos_cache, sin_cache, head_sink, has_smooth_softmax,
        kb ? key_bias : attention_bias, kb ? key_bias_batch : attn_bias_batch,
        kb ? 1 : attn_bias_num_heads, output, present_key, present_value,
        batch_size, seq_len_q, seq_len_kv, past_buf_seq, num_heads,
        kv_num_heads, head_dim, scale, do_rotary, rotary_dim, local_window_size,
        no_causal != 0, element_size_bytes, op_state_slot, kv_bnsd != 0,
        reuse_past_kv, host_length,
        /*attn_bias_sq=*/kb ? 1 : 0, /*attn_bias_total=*/kb ? key_bias_len : 0,
        /*attn_bias_elem=*/kb ? 2 : 0);
    if (lrc != 0)
      fprintf(stderr,
              "wrap_group_query_attention: legacy decomposed pipeline failed "
              "(rc=%d)\n",
              lrc);
    return hipdnn_ep_kv_mirror_after_layer(state, lrc, present_key,
                                           present_value);
  }

  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_group_query_attention (slim/fused): batch=%lld seq_q=%lld "
      "seq_kv=%lld H=%lld G=%lld d=%lld do_rotary=%lld packed_qkv=%d\n",
      (long long)batch_size, (long long)seq_len_q, (long long)seq_len_kv,
      (long long)num_heads, (long long)kv_num_heads, (long long)head_dim,
      (long long)do_rotary,
      static_cast<int>(key == nullptr && value == nullptr));

  int rc = gqa_forward_fused(
      state, stream, query, key, value, past_key, past_value, seqlens_k,
      cos_cache, sin_cache, output, present_key, present_value, batch_size,
      seq_len_q, seq_len_kv, past_buf_seq, num_heads, kv_num_heads, head_dim,
      scale, do_rotary, rotary_dim, k_scale, v_scale, kv_format, head_sink,
      has_smooth_softmax, static_cast<int>(local_window_size), host_length,
      key_bias, key_bias_batch, key_bias_len, /*reuse_past_kv=*/false,
      element_size_bytes);
  if (rc != 0)
    fprintf(stderr,
            "wrap_group_query_attention: gqa_forward_fused failed "
            "(rc=%d)\n",
            rc);
  return hipdnn_ep_kv_mirror_after_layer(state, rc, present_key, present_value);
}

GqaGemmCache *gqa_gemm_cache_create() { return new GqaGemmCache(); }

void gqa_gemm_cache_destroy(GqaGemmCache *cache) { delete cache; }

GqaGemmCache *gqa_gemm_cache_for_slot(RuntimeState *state, int op_state_slot) {
  return get_gemm_cache(state, op_state_slot);
}

// HIPDNN_EP_GQA_CACHED_DECOMPOSED=1 sends gqa_attend_past to the
// decomposed pipeline it otherwise uses only where no fused kernel applies
// (wave64), so that path can be checked on RDNA.
static bool attend_past_decomposed_forced() {
  static const bool forced = [] {
    const char *v = std::getenv("HIPDNN_EP_GQA_CACHED_DECOMPOSED");
    return v && std::strcmp(v, "0") != 0;
  }();
  return forced;
}

// One gqa_attend_past call on the fused kernels or the decomposed pipeline.
// host_length is seqlens_k[0] when the caller has already read it (B == 1).
static int attend_past_once(RuntimeState *state, hipStream_t stream, bool fused,
                            const void *query, const void *past_key,
                            const void *past_value, const void *seqlens_k,
                            void *output, int64_t B, int64_t sq,
                            int64_t past_buf_seq, int64_t H, int64_t G,
                            int64_t d, float scale, GqaGemmCache *gemm_cache,
                            std::optional<int32_t> host_length) {
  if (fused)
    return gqa_forward_fused(
        state, stream, query, nullptr, nullptr, past_key, past_value, seqlens_k,
        nullptr, nullptr, output, nullptr, nullptr, B, sq, /*skv=*/0,
        past_buf_seq, H, G, d, scale, /*do_rotary=*/0, /*rotary_dim=*/0,
        nullptr, nullptr, KvCacheFormat::Fp16, nullptr, false, -1, host_length,
        /*key_bias=*/nullptr, /*key_bias_batch=*/0, /*key_bias_len=*/0,
        /*reuse_past_kv=*/true);

  // The fused kernels use RDNA-only WMMA intrinsics and cover fixed head
  // dims. The decomposed hipBLASLt pipeline reads the same cache in place on
  // either wave size.
  auto ltHandle =
      static_cast<hipblasLtHandle_t>(hipdnn_ep_state_get_hipblas_handle(state));
  if (!ltHandle || !gemm_cache) {
    fprintf(stderr,
            "gqa_attend_past: no fused kernel for sq=%lld H=%lld G=%lld "
            "d=%lld wave64=%d, and no hipBLASLt %s for the decomposed path\n",
            (long long)sq, (long long)H, (long long)G, (long long)d,
            static_cast<int>(hipdnn_device_is_wave64()),
            ltHandle ? "descriptor cache" : "handle");
    return -1;
  }
  return gqa_forward_hipblaslt(
      state, stream, ltHandle, query, /*key=*/nullptr, /*value=*/nullptr,
      past_key, past_value, seqlens_k, /*cos_cache=*/nullptr,
      /*sin_cache=*/nullptr, /*head_sink=*/nullptr,
      /*use_smooth_softmax=*/false, /*attention_bias=*/nullptr, 0, 0, output,
      /*present_key=*/nullptr, /*present_value=*/nullptr, B, sq, /*skv=*/0,
      past_buf_seq, H, G, d, scale, /*do_rotary=*/0, /*rotary_dim=*/0,
      /*local_window_size=*/-1, /*no_causal=*/false,
      /*element_size_bytes=*/2, /*op_state_slot=*/-1, /*kv_bnsd=*/true,
      /*reuse_past_kv=*/true, host_length,
      /*attn_bias_sq=*/0, /*attn_bias_total=*/0, /*attn_bias_elem=*/0,
      gemm_cache);
}

int gqa_attend_past(RuntimeState *state, hipStream_t stream, const void *query,
                    const void *past_key, const void *past_value,
                    const void *seqlens_k, void *output, int64_t B, int64_t sq,
                    int64_t past_buf_seq, int64_t H, int64_t G, int64_t d,
                    float scale, GqaGemmCache *gemm_cache) {
  if (B > INT32_MAX || past_buf_seq > INT32_MAX) {
    fprintf(stderr,
            "gqa_attend_past: batch %lld or %lld cache rows exceed the "
            "kernels' int range\n",
            (long long)B, (long long)past_buf_seq);
    return -1;
  }
  if (sq > past_buf_seq) {
    fprintf(stderr, "gqa_attend_past: %lld queries exceed the %lld-row cache\n",
            (long long)sq, (long long)past_buf_seq);
    return -1;
  }
  const bool geometry_ok =
      sq == 1 ? flash_decode_geometry_ok(H, G, d, past_key == past_value)
              : (d == 64 || d == 96 || d == 128 || d == 256);
  const bool fused = geometry_ok && !hipdnn_device_is_wave64() &&
                     !attend_past_decomposed_forced();

  // Fused decode reads each batch entry's length on the device. Fused prefill
  // and the decomposed pipeline take one length per call, so a batch whose
  // lengths differ attends one entry at a time.
  if (B == 1 || !seqlens_k || (fused && sq == 1))
    return attend_past_once(state, stream, fused, query, past_key, past_value,
                            seqlens_k, output, B, sq, past_buf_seq, H, G, d,
                            scale, gemm_cache, std::nullopt);
  std::vector<int32_t> lens(static_cast<size_t>(B));
  if (hipMemcpyAsync(lens.data(), seqlens_k, lens.size() * sizeof(int32_t),
                     hipMemcpyDeviceToHost, stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    fprintf(stderr, "gqa_attend_past: could not read seqlens_k\n");
    return -1;
  }
  if (std::all_of(lens.begin(), lens.end(),
                  [&](int32_t len) { return len == lens[0]; }))
    return attend_past_once(state, stream, fused, query, past_key, past_value,
                            seqlens_k, output, B, sq, past_buf_seq, H, G, d,
                            scale, gemm_cache, std::nullopt);
  const size_t q_row = static_cast<size_t>(sq * H * d) * 2;
  const size_t kv_row = static_cast<size_t>(G * past_buf_seq * d) * 2;
  for (int64_t b = 0; b < B; ++b) {
    const int rc = attend_past_once(
        state, stream, fused, static_cast<const char *>(query) + b * q_row,
        static_cast<const char *>(past_key) + b * kv_row,
        static_cast<const char *>(past_value) + b * kv_row,
        static_cast<const int32_t *>(seqlens_k) + b,
        static_cast<char *>(output) + b * q_row, /*B=*/1, sq, past_buf_seq, H,
        G, d, scale, gemm_cache, lens[static_cast<size_t>(b)]);
    if (rc != 0)
      return rc;
  }
  return 0;
}

int32_t gqa_read_seqlens_k(RuntimeState *state, hipStream_t stream,
                           const void *seqlens_k, int64_t B) {
  return read_seqlens_k_for_dispatch(stream, seqlens_k, B, state,
                                     /*host_length=*/std::nullopt);
}

const void *gqa_seqlens_from_lengths(RuntimeState *state, hipStream_t stream,
                                     const void *kv_seqlen, int64_t B,
                                     int64_t S, int64_t T) {
  if (B > state->kv_seqlens_cap) {
    if (state->kv_seqlens &&
        hipdnn_ep_state_device_free(state, state->kv_seqlens) != hipSuccess)
      return nullptr;
    state->kv_seqlens = nullptr;
    state->kv_seqlens_cap = 0;
    const int64_t cap = (B + 63) / 64 * 64;
    if (hipdnn_ep_state_device_alloc(state, &state->kv_seqlens,
                                     static_cast<size_t>(cap) *
                                         sizeof(int32_t)) != hipSuccess)
      return nullptr;
    state->kv_seqlens_cap = cap;
  }
  if (state->seqlens_k_cached_ptr == state->kv_seqlens)
    state->seqlens_k_cached_valid = false;
  if (hip_lengths_to_seqlens_k(
          stream, static_cast<const int64_t *>(kv_seqlen),
          static_cast<int32_t *>(state->kv_seqlens), B, S, T,
          static_cast<int *>(
              hipdnn_ep_state_get_error_flag_device_ptr(state))) != 0) {
    fprintf(stderr,
            "gqa_seqlens_from_lengths: no valid length range for %lld query "
            "rows over %lld rows, or the launch failed\n",
            (long long)S, (long long)T);
    return nullptr;
  }
  return state->kv_seqlens;
}

int wrap_gqa_cached(RuntimeState *state, int op_state_slot, void *query,
                    void *key, void *value, void *kv_seqlen, void *output,
                    int64_t num_heads, int64_t kv_num_heads, float scale,
                    int64_t batch, int64_t seq_len_q, int64_t kv_rows,
                    int64_t key_dim, int64_t value_dim,
                    int64_t shape_mismatch) {
  OP_PROFILE(
      "gqa_cached",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "b=%lld,sq=%lld,t=%lld", (long long)batch,
                 (long long)seq_len_q, (long long)kv_rows);
        return std::string(b);
      },
      state);
  // main_graph drops this return value; inference_compute reports the device
  // error flag after the stream sync instead.
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || !query || !key || !value || !output) {
    fprintf(stderr, "wrap_gqa_cached: null state or argument\n");
    return finish(-1);
  }
  if (shape_mismatch) {
    fprintf(stderr,
            "wrap_gqa_cached: key, value, output or kv_seqlen does not match "
            "query [%lld, %lld, %lld heads] over %lld rows of %lld KV heads\n",
            (long long)batch, (long long)seq_len_q, (long long)num_heads,
            (long long)kv_rows, (long long)kv_num_heads);
    return finish(-1);
  }
  if (batch <= 0 || seq_len_q <= 0)
    return 0;
  if (key_dim != value_dim) {
    fprintf(stderr,
            "wrap_gqa_cached: key and value head dims differ (%lld vs "
            "%lld); the attention kernels need one head dim\n",
            (long long)key_dim, (long long)value_dim);
    return finish(-1);
  }
  auto stream = static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  if (!stream)
    return finish(-1);
  const void *seqlens = nullptr;
  if (kv_seqlen) {
    seqlens = gqa_seqlens_from_lengths(state, stream, kv_seqlen, batch,
                                       seq_len_q, kv_rows);
    if (!seqlens)
      return finish(-1);
  }
  return finish(gqa_attend_past(state, stream, query, key, value, seqlens,
                                output, batch, seq_len_q, kv_rows, num_heads,
                                kv_num_heads, key_dim, scale,
                                gqa_gemm_cache_for_slot(state, op_state_slot)));
}

// The pointer ABI does not encode dtype: only compiler-proven FP16 operands
// may enter this wrapper. All ineligible calls keep the original wrapper.
int wrap_group_query_attention_ring_f16(
    RuntimeState *state, int op_state_slot,
    // Inputs 1-7 (core GQA)
    void *query, void *key, void *value, void *past_key, void *past_value,
    void *seqlens_k, void *total_seq_len,
    // Inputs 8-10 (RoPE)
    void *cos_cache, void *sin_cache, void *position_ids,
    // Inputs 11-14 (advanced features)
    void *attention_bias, void *head_sink, void *k_scale, void *v_scale,
    // Outputs
    void *output, void *present_key, void *present_value, void *output_qk,
    // Attributes (14)
    int64_t num_heads, int64_t kv_num_heads, float scale, int64_t do_rotary,
    int64_t rotary_interleaved, int64_t rotary_dim, float softcap,
    int64_t local_window_size, int64_t smooth_softmax, int64_t qk_output,
    int64_t k_quant_type, int64_t v_quant_type, int64_t kv_cache_bit_width,
    int32_t no_causal,
    // Shape values (6)
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t past_buf_seq, int64_t head_dim, int64_t element_size_bytes,
    int64_t attn_bias_batch, int64_t attn_bias_num_heads, int64_t kv_bnsd,
    int64_t seq_len_new_kv, int32_t has_host_length, int32_t host_length_value,
    void *key_bias, int64_t key_bias_batch, int64_t key_bias_len) {
  const char *cache_bits = state ? hipdnn_ep_runtime_get_provider_option(
                                       state, "kvCacheQuantizationBits")
                                 : nullptr;
  const char *cache_codec =
      state ? hipdnn_ep_runtime_get_provider_option(state, "kv_cache_codec")
            : nullptr;
  if ((cache_bits && strcmp(cache_bits, "0") != 0) ||
      (cache_codec && *cache_codec))
    return tq4_error(state, "quantized cache requires the physical-width ABI");
#if HIP_EP_RING_ENABLED != 0
  const std::optional<int32_t> host_length =
      has_host_length ? std::optional<int32_t>(host_length_value)
                      : std::nullopt;
  // Only the compiler's proven-FP16 calls use this entry. Recheck runtime
  // geometry/features/device before reading lengths or modifying the cache.
  // Any noncandidate retains the original entry point and its diagnostics.
  if (gqa_ring_requested() && state && query && output && present_key &&
      present_value && !position_ids && !output_qk && qk_output == 0 &&
      softcap == 0.0f && element_size_bytes == 2 && batch_size == 1 &&
      num_heads == 24 && kv_num_heads == 4 && head_dim == 256 &&
      seq_len_q >= 1 && seq_len_q <= HIP_EP_RING_MAX_QUERY_LENGTH &&
      seq_len_new_kv == seq_len_q && key && value && seqlens_k && !kv_bnsd &&
      k_quant_type == 0 && v_quant_type == 0 && !do_rotary && no_causal == 0 &&
      (scale == 0.0f || scale == 0.0625f) && local_window_size <= 0 &&
      !head_sink && smooth_softmax <= 0 && !attention_bias && !key_bias &&
      hip_gqa_ring_device_supported()) {
    hipStream_t stream =
        static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
    if (stream) {
      OP_PROFILE(
          "gqa", [] { return std::string("ring_f16"); }, state);
      int rc = gqa_forward_ring(state, stream, query, key, value, past_key,
                                past_value, seqlens_k, output, present_key,
                                present_value, seq_len_q, seq_len_kv,
                                past_buf_seq, host_length);
      // The fallback below runs the ordinary GQA mirror hook.
      if (rc != 1)
        return hipdnn_ep_kv_mirror_after_layer(state, rc, present_key,
                                               present_value);
    }
  }
#endif
  return wrap_group_query_attention_host_length(
      state, op_state_slot, query, key, value, past_key, past_value, seqlens_k,
      total_seq_len, cos_cache, sin_cache, position_ids, attention_bias,
      head_sink, k_scale, v_scale, output, present_key, present_value,
      output_qk, num_heads, kv_num_heads, scale, do_rotary, rotary_interleaved,
      rotary_dim, softcap, local_window_size, smooth_softmax, qk_output,
      k_quant_type, v_quant_type, kv_cache_bit_width, no_causal, batch_size,
      seq_len_q, seq_len_kv, past_buf_seq, head_dim, element_size_bytes,
      attn_bias_batch, attn_bias_num_heads, kv_bnsd, seq_len_new_kv,
      has_host_length, host_length_value, key_bias, key_bias_batch,
      key_bias_len);
}

// TurboQuant v1 uses a versioned cache-width ABI. Existing dense callers retain
// the optional-host-length ABI; physical widths are never inferred from Q.
static int tq4_error(RuntimeState *state, const char *message) {
  fprintf(stderr, "TurboQuant KV: %s\n", message);
  if (state && state->device_error_flag)
    (void)hipMemsetAsync(state->device_error_flag, 0xff, sizeof(int),
                         state->stream);
  return -1;
}

static bool tq4_load_constants(RuntimeState *state, GqaState *gs) {
  if (gs->tq4_load_status)
    return gs->tq4_load_status > 0;
  gs->tq4_load_status = -1;
  const char *path =
      hipdnn_ep_runtime_get_provider_option(state, "kv_cache_codec_file");
  if (!path || !*path)
    return false;
  FILE *file = fopen(path, "rb");
  if (!file)
    return false;
  struct Header {
    uint32_t magic, version, dimension, centroids, rotations, row_bytes, flags,
        bytes;
    uint64_t checksum;
  } header{};
  static_assert(sizeof(Header) == 40, "codec header ABI");
  constexpr size_t floats = 256 * 256 + 32;
  bool valid = fread(&header, sizeof(header), 1, file) == 1 &&
               header.magic == 0x34515448 && header.version == 1 &&
               header.dimension == 256 && header.centroids == 16 &&
               header.rotations == 1 && header.row_bytes == 132 &&
               header.flags == 0 && header.bytes == floats * sizeof(float);
  std::vector<float> data(floats);
  if (valid)
    valid = fread(data.data(), sizeof(float), floats, file) == floats &&
            fgetc(file) == EOF;
  fclose(file);
  if (!valid)
    return false;
  uint64_t checksum = 14695981039346656037ULL;
  const auto *bytes = reinterpret_cast<const uint8_t *>(data.data());
  for (size_t i = 0; i < floats * sizeof(float); ++i)
    checksum = (checksum ^ bytes[i]) * 1099511628211ULL;
  if (checksum != header.checksum)
    return false;
  for (float f : data)
    if (!std::isfinite(f))
      return false;
  for (int table = 0; table < 2; ++table)
    for (int i = 1; i < 16; ++i)
      if (data[65536 + table * 16 + i] <= data[65536 + table * 16 + i - 1])
        return false;
  // Check orthogonality once, before this op writes any cache rows.
  for (int i = 0; i < 256; ++i)
    for (int j = 0; j <= i; ++j) {
      double dot = 0;
      for (int k = 0; k < 256; ++k)
        dot += double(data[i * 256 + k]) * data[j * 256 + k];
      if (fabs(dot - (i == j ? 1.0 : 0.0)) > 2e-5)
        return false;
    }
  gs->tq4_owner = state;
  if (hipdnn_ep_state_device_alloc(
          state, reinterpret_cast<void **>(&gs->tq4_constants), header.bytes) !=
      hipSuccess)
    return false;
  // Initialization-only copy; no host transfer or allocation in steady decode.
  if (hipMemcpy(gs->tq4_constants, data.data(), header.bytes,
                hipMemcpyHostToDevice) != hipSuccess)
    return false;
  gs->tq4_load_status = 1;
  return true;
}

static const char kK8V8Codec[] = "k8v8_g32_planar_v1";
// 280 B per token and KV head: 256 INT8 codes + 8 BF16 scales + 8 INT8 zeros.
#if HIP_EP_KV_PARETO_ENABLED != 0
static constexpr int64_t kK8V8Width = HIP_EP_KV_PARETO_K8V8_WIDTH;
static constexpr int64_t kK8V8MaxCapacity = HIP_EP_KV_PARETO_MAX_CAPACITY;
static constexpr int64_t kK8V8MaxPrefill = HIP_EP_KV_PARETO_MAX_NEW_TOKENS;

// Set before starting inference. Only an explicit "1" opts in; the value is
// cached on first use. Building KV-Pareto never changes the default path.
static bool kv_pareto_requested() {
  static const bool enabled = [] {
    const char *value = std::getenv("HIPDNN_EP_USE_KV_PARETO");
    return value && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}
#endif

static int gqa_codec_error(RuntimeState *state, const char *message) {
  fprintf(stderr, "GQA KV cache codec: %s\n", message);
  if (void *flag =
          state ? hipdnn_ep_state_get_error_flag_device_ptr(state) : nullptr)
    (void)hipMemsetAsync(
        flag, 0xff, sizeof(int),
        static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state)));
  return -1;
}

#if HIP_EP_KV_PARETO_ENABLED != 0
//===----------------------------------------------------------------------===//
// KV-Pareto per-token codec k8v8_g32_planar_v1: Qwen3.8-27B H24/G4/D256 and
// Qwen3.5-4B H16/G4/D256. The runtime only validates the contract and hands the
// call to hip_kv_pareto_k8v8_gqa (Kernels/hip/kv_pareto/kv_pareto_k8v8.hip),
// which picks prefill or decode itself. Prefill semantics: [dequantized packed
// history | direct FP16 new K/V]; decode: packed history + direct FP16 current
// token. The new rows are encoded into the shared cache; old packed rows are
// never rewritten.
//===----------------------------------------------------------------------===//
static int k8v8_forward(
    RuntimeState *state, int op_state_slot, void *query, void *key, void *value,
    void *past_key, void *past_value, void *seqlens_k, void *total_seq_len,
    void *cos_cache, void *sin_cache, void *position_ids, void *attention_bias,
    void *head_sink, void *k_scale, void *v_scale, void *output,
    void *present_key, void *present_value, void *output_qk, int64_t num_heads,
    int64_t kv_num_heads, float scale, int64_t do_rotary,
    int64_t rotary_interleaved, float softcap, int64_t local_window_size,
    int64_t smooth_softmax, int64_t qk_output, int64_t k_quant_type,
    int64_t v_quant_type, int64_t kv_cache_bit_width, int32_t no_causal,
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t past_buf_seq, int64_t head_dim, int64_t element_size_bytes,
    int64_t kv_bnsd, int64_t seq_len_new_kv, int32_t has_host_length,
    int32_t host_length_value, const int64_t widths[4]) {
  if (batch_size != 1 ||
      !hip_kv_pareto_k8v8_supported(int(num_heads), int(kv_num_heads),
                                    int(head_dim)) ||
      element_size_bytes != 2 || !key || !value || kv_bnsd || do_rotary ||
      rotary_interleaved || cos_cache || sin_cache || position_ids ||
      attention_bias || head_sink || k_scale || v_scale || output_qk ||
      qk_output || k_quant_type || v_quant_type || softcap != 0.0f ||
      local_window_size > 0 || smooth_softmax > 0 || no_causal ||
      seq_len_q < 1 || seq_len_q > kK8V8MaxPrefill ||
      seq_len_new_kv != seq_len_q) {
    fprintf(stderr,
            "KV-Pareto contract: B=%lld H=%lld G=%lld D=%lld bytes=%lld q=%lld "
            "new_kv=%lld separate_kv=%d bnsd=%lld rotary=%lld "
            "bias/sink/scales/qk=%d quant=%lld/%lld softcap=%g window=%lld "
            "smooth=%lld causal=%d\n",
            (long long)batch_size, (long long)num_heads,
            (long long)kv_num_heads, (long long)head_dim,
            (long long)element_size_bytes, (long long)seq_len_q,
            (long long)seq_len_new_kv, int(key && value), (long long)kv_bnsd,
            (long long)do_rotary,
            int(bool(attention_bias) || bool(head_sink) || bool(k_scale) ||
                bool(v_scale) || bool(output_qk) || qk_output),
            (long long)k_quant_type, (long long)v_quant_type, double(softcap),
            (long long)local_window_size, (long long)smooth_softmax,
            int(!no_causal));
    return gqa_codec_error(
        state, "k8v8_g32_planar_v1 supports B1, H16 or H24 / G4 / D256 FP16, "
               "separate Q/K/V, external RoPE, causal, no bias/sink/window/"
               "softcap, 1..262144 new tokens per call");
  }
  if (!hip_kv_pareto_device_supported())
    return gqa_codec_error(state, "KV-Pareto is validated on gfx1151 (Strix "
                                  "Halo) only; this device or kernel library "
                                  "does not support it");
  if (scale == 0.0f)
    scale = 1.0f / 16.0f; // 1/sqrt(256)
  if (!std::isfinite(scale) || scale <= 0.0f)
    return gqa_codec_error(state, "invalid attention scale");
  if (!present_key || !present_value || past_key != present_key ||
      past_value != present_value)
    return gqa_codec_error(state, "requires shared past/present cache "
                                  "buffers (past_present_share_buffer)");
  for (int i = 0; i < 4; ++i)
    if (widths[i] != kK8V8Width)
      return gqa_codec_error(state,
                             "cache physical width must be 140 FP16 carriers");
  const int64_t capacity = seq_len_kv;
  if (capacity < 1 || capacity > kK8V8MaxCapacity || past_buf_seq != capacity)
    return gqa_codec_error(state, "cache capacity must be 1..262272 and equal "
                                  "for past and present");
  (void)op_state_slot;
  (void)total_seq_len;
  (void)kv_cache_bit_width;
  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  const std::optional<int32_t> host_length =
      has_host_length ? std::optional<int32_t>(host_length_value)
                      : std::nullopt;
  const int32_t last =
      read_seqlens_k_for_dispatch(stream, seqlens_k, 1, state, host_length);
  if (last < -1)
    return gqa_codec_error(state, "failed or invalid sequence-length read");
  const int64_t sq = seq_len_q;
  const int64_t total = last == -1 ? sq : int64_t(last) + 1;
  const int64_t past = total - sq;
  if (past < 0 || total > capacity)
    return gqa_codec_error(state, "invalid lengths or cache capacity overflow");

  struct Range {
    const void *p;
    size_t bytes;
  };
  auto overlaps = [](Range a, Range b) {
    if (!a.p || !b.p || !a.bytes || !b.bytes)
      return false;
    const uintptr_t x = reinterpret_cast<uintptr_t>(a.p);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b.p);
    return a.bytes > UINTPTR_MAX - x || b.bytes > UINTPTR_MAX - y ||
           (x < y + b.bytes && y < x + a.bytes);
  };
  const size_t qbytes = size_t(sq) * num_heads * 256 * 2;
  const size_t kvbytes = size_t(sq) * 4 * 256 * 2;
  const size_t cachebytes = size_t(capacity) * 4 * kK8V8Width * 2;
  const Range q{query, qbytes}, k{key, kvbytes}, v{value, kvbytes},
      o{output, qbytes}, kc{present_key, cachebytes},
      vc{present_value, cachebytes};
  if (overlaps(kc, vc))
    return gqa_codec_error(state, "key and value caches overlap");
  for (Range r : {q, k, v, o})
    if (overlaps(kc, r) || overlaps(vc, r))
      return gqa_codec_error(state, "packed cache overlaps an activation");
  for (Range r : {q, k, v})
    if (overlaps(o, r))
      return gqa_codec_error(state, "output overlaps an input");

  const bool decode = sq == 1 && past > 0;
  const size_t bytes =
      hip_kv_pareto_k8v8_workspace(int(num_heads), int(sq), int(past));
  if (!bytes || hipdnn_ep_state_ensure_workspace(state, bytes) != 0)
    return gqa_codec_error(state, "cannot reserve KV-Pareto workspace");
  void *workspace = hipdnn_ep_state_get_workspace(state);
  for (Range r : {q, k, v, o, kc, vc})
    if (!workspace || overlaps({workspace, bytes}, r))
      return gqa_codec_error(state, "invalid KV-Pareto workspace range");

  // Prefill attention reuses the dense v8x kernel; resolve its launch config
  // with exactly the dense path's policy (offline LUT / heuristic, or online).
  int config[5] = {0, 0, 0, 0, 0};
  const int *prefill_config = nullptr;
  hipdnn_ep::GqaPrefillRequest request{hipdnn_ep::GqaPrefillVariant::V8x,
                                       1,
                                       int(num_heads),
                                       int(kv_num_heads),
                                       int(head_dim),
                                       int(sq),
                                       int(total),
                                       -1};
  if (!decode && hip_gqa_autotune_mode(state->gqa_autotune_policy) !=
                     static_cast<int>(hipdnn_ep::GqaAutotuneMode::Online)) {
    hipdnn_ep::GqaPrefillResult selected;
    hip_gqa_autotune_resolve_prefill(state->gqa_autotune_policy, &request,
                                     &selected);
    config[0] = selected.config.hb;
    config[1] = selected.config.qw;
    config[2] = selected.config.mt;
    config[3] = selected.config.bkv;
    config[4] = selected.config.nd;
    prefill_config = config;
  }
  int rc = hip_kv_pareto_k8v8_gqa(stream, query, key, value, present_key,
                                  present_value, output, int(num_heads),
                                  int(sq), int(past), int(capacity), scale,
                                  workspace, bytes, prefill_config);
  if (rc != 0 && prefill_config) {
    // Same fallback as the dense path: retry with the compiled-in heuristic.
    // The stage is idempotent (old rows untouched, new rows re-encoded).
    hipdnn_ep::GqaPrefillConfig heuristic;
    hip_gqa_autotune_fallback_prefill(&request, &heuristic);
    config[0] = heuristic.hb;
    config[1] = heuristic.qw;
    config[2] = heuristic.mt;
    config[3] = heuristic.bkv;
    config[4] = heuristic.nd;
    rc = hip_kv_pareto_k8v8_gqa(stream, query, key, value, present_key,
                                present_value, output, int(num_heads), int(sq),
                                int(past), int(capacity), scale, workspace,
                                bytes, config);
  }
  if (rc != 0)
    return gqa_codec_error(state, decode ? "KV-Pareto decode failed"
                                         : "KV-Pareto prefill failed");
  RUNTIME_DEBUG_LOG(
      "[REAL] KV-Pareto %s q=%lld past=%lld capacity=%lld H=%lld\n",
      decode ? "decode" : "prefill", (long long)sq, (long long)past,
      (long long)capacity, (long long)num_heads);
  return 0;
}
#endif // HIP_EP_KV_PARETO_ENABLED

extern "C" int wrap_group_query_attention_v5(
    RuntimeState *state, int op_state_slot,
    // Inputs 1-7 (core GQA)
    void *query, void *key, void *value, void *past_key, void *past_value,
    void *seqlens_k, void *total_seq_len,
    // Inputs 8-10 (RoPE)
    void *cos_cache, void *sin_cache, void *position_ids,
    // Inputs 11-14 (advanced features)
    void *attention_bias, void *head_sink, void *k_scale, void *v_scale,
    // Outputs
    void *output, void *present_key, void *present_value, void *output_qk,
    // Attributes (14)
    int64_t num_heads, int64_t kv_num_heads, float scale, int64_t do_rotary,
    int64_t rotary_interleaved, int64_t rotary_dim, float softcap,
    int64_t local_window_size, int64_t smooth_softmax, int64_t qk_output,
    int64_t k_quant_type, int64_t v_quant_type, int64_t kv_cache_bit_width,
    int32_t no_causal,
    // Shape values (6)
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t past_buf_seq, int64_t head_dim, int64_t element_size_bytes,
    int64_t attn_bias_batch, int64_t attn_bias_num_heads, int64_t kv_bnsd,
    int64_t seq_len_new_kv, int32_t has_host_length, int32_t host_length_value,
    void *key_bias, int64_t key_bias_batch, int64_t key_bias_len,
    int64_t past_key_width, int64_t past_value_width, int64_t present_key_width,
    int64_t present_value_width, int32_t fp16_tensors) {
  const char *bits = state ? hipdnn_ep_runtime_get_provider_option(
                                 state, "kvCacheQuantizationBits")
                           : nullptr;
  const char *codec =
      state ? hipdnn_ep_runtime_get_provider_option(state, "kv_cache_codec")
            : nullptr;
  // Both packed codecs share main's physical-width and proven-FP16 ABI.
  // Select KV-Pareto before TurboQuant's four-bit admission checks.
  if (codec && strcmp(codec, kK8V8Codec) == 0) {
#if HIP_EP_KV_PARETO_ENABLED != 0
    if (!kv_pareto_requested())
      return gqa_codec_error(state,
                             "KV-Pareto is disabled; set "
                             "HIPDNN_EP_USE_KV_PARETO=1 before inference");
    if (!bits || strcmp(bits, "8") != 0)
      return gqa_codec_error(state,
                             "KV-Pareto requires kvCacheQuantizationBits=8");
    if (!fp16_tensors || key_bias)
      return gqa_codec_error(state,
                             "KV-Pareto requires FP16 tensors and no key bias");
    const int64_t widths[4] = {past_key_width, past_value_width,
                               present_key_width, present_value_width};
    return k8v8_forward(
        state, op_state_slot, query, key, value, past_key, past_value,
        seqlens_k, total_seq_len, cos_cache, sin_cache, position_ids,
        attention_bias, head_sink, k_scale, v_scale, output, present_key,
        present_value, output_qk, num_heads, kv_num_heads, scale, do_rotary,
        rotary_interleaved, softcap, local_window_size, smooth_softmax,
        qk_output, k_quant_type, v_quant_type, kv_cache_bit_width, no_causal,
        batch_size, seq_len_q, seq_len_kv, past_buf_seq, head_dim,
        element_size_bytes, kv_bnsd, seq_len_new_kv, has_host_length,
        host_length_value, widths);
#else
    return gqa_codec_error(state, "this build excludes KV-Pareto "
                                  "(HIP_EP_ENABLE_KV_PARETO=OFF)");
#endif
  }
  if (!bits || strcmp(bits, "0") == 0) {
    if (codec && *codec)
      return tq4_error(state, "codec requires kvCacheQuantizationBits=4");
    for (int64_t width : {past_key_width, past_value_width, present_key_width,
                          present_value_width})
      if (width && width != head_dim)
        return tq4_error(
            state, "dense cache physical width differs from head dimension");
    auto dense = fp16_tensors ? wrap_group_query_attention_ring_f16
                              : wrap_group_query_attention_host_length;
    return dense(state, op_state_slot, query, key, value, past_key, past_value,
                 seqlens_k, total_seq_len, cos_cache, sin_cache, position_ids,
                 attention_bias, head_sink, k_scale, v_scale, output,
                 present_key, present_value, output_qk, num_heads, kv_num_heads,
                 scale, do_rotary, rotary_interleaved, rotary_dim, softcap,
                 local_window_size, smooth_softmax, qk_output, k_quant_type,
                 v_quant_type, kv_cache_bit_width, no_causal, batch_size,
                 seq_len_q, seq_len_kv, past_buf_seq, head_dim,
                 element_size_bytes, attn_bias_batch, attn_bias_num_heads,
                 kv_bnsd, seq_len_new_kv, has_host_length, host_length_value,
                 key_bias, key_bias_batch, key_bias_len);
  }
#if !HIP_EP_TURBOQUANT_ENABLED || !HIP_EP_RING_ENABLED
  return tq4_error(
      state,
      "v1 requires HIP_EP_ENABLE_TURBOQUANT and HIP_EP_ENABLE_RING_ATTENTION");
#else
  if (strcmp(bits, "4") != 0 || !codec || strcmp(codec, "tq4_mse_qr_v1") != 0)
    return tq4_error(state, "unsupported bit width or missing codec identity");
  if (!state)
    return tq4_error(state, "missing runtime state");
  if (!hip_gqa_ring_device_supported())
    return tq4_error(state, "Ring requires an enabled gfx1151 device");
  if (!fp16_tensors || batch_size != 1 || num_heads != 24 ||
      kv_num_heads != 4 || head_dim != 256 || element_size_bytes != 2 ||
      seq_len_q < 1 || seq_len_q > HIP_EP_RING_MAX_QUERY_LENGTH ||
      seq_len_new_kv != seq_len_q || kv_bnsd != 0 || no_causal || do_rotary ||
      rotary_interleaved || position_ids || cos_cache || sin_cache ||
      attention_bias || key_bias || head_sink || k_scale || v_scale ||
      k_quant_type || v_quant_type || softcap != 0 || local_window_size != -1 ||
      smooth_softmax > 0 || qk_output || output_qk) {
    fprintf(
        stderr,
        "TurboQuant GQA contract: B=%lld H=%lld G=%lld D=%lld bytes=%lld "
        "q=%lld new_kv=%lld bnsd=%lld no_causal=%d rotary=%lld "
        "interleaved=%lld optional_mask=%u k_quant=%lld v_quant=%lld "
        "softcap=%g window=%lld smooth=%lld qk=%lld\n",
        (long long)batch_size, (long long)num_heads, (long long)kv_num_heads,
        (long long)head_dim, (long long)element_size_bytes,
        (long long)seq_len_q, (long long)seq_len_new_kv, (long long)kv_bnsd,
        no_causal, (long long)do_rotary, (long long)rotary_interleaved,
        unsigned(bool(position_ids)) | (unsigned(bool(cos_cache)) << 1) |
            (unsigned(bool(sin_cache)) << 2) |
            (unsigned(bool(attention_bias)) << 3) |
            (unsigned(bool(head_sink)) << 4) | (unsigned(bool(k_scale)) << 5) |
            (unsigned(bool(v_scale)) << 6) | (unsigned(bool(output_qk)) << 7),
        (long long)k_quant_type, (long long)v_quant_type, double(softcap),
        (long long)local_window_size, (long long)smooth_softmax,
        (long long)qk_output);
    return tq4_error(state,
                     "unsupported FP16 GQA geometry or attention features");
  }
  if (scale == 0)
    scale = 0.0625f;
  if (scale != 0.0625f)
    return tq4_error(state, "v1 Ring prefill requires attention scale 1/16");
  if (!query || !key || !value || !output || !present_key || !present_value ||
      past_key != present_key || past_value != present_value ||
      past_buf_seq != seq_len_kv || seq_len_kv < 1 || seq_len_kv > 262144 ||
      past_key_width != 66 || past_value_width != 66 ||
      present_key_width != 66 || present_value_width != 66)
    return tq4_error(
        state,
        "v1 requires shared packed cache buffers with physical width 66");
  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  const std::optional<int32_t> host_length =
      has_host_length ? std::optional<int32_t>(host_length_value)
                      : std::nullopt;
  int32_t last =
      read_seqlens_k_for_dispatch(stream, seqlens_k, 1, state, host_length);
  int64_t total = last == -1 ? seq_len_q : int64_t(last) + 1;
  int64_t past = total - seq_len_q;
  if (last < -1 || past < 0 || total > seq_len_kv)
    return tq4_error(state, "invalid length or cache capacity overflow");

  struct Range {
    const void *pointer;
    size_t bytes;
  };
  auto overlaps = [](Range a, Range b) {
    if (!a.pointer || !b.pointer || !a.bytes || !b.bytes)
      return false;
    uintptr_t x = reinterpret_cast<uintptr_t>(a.pointer);
    uintptr_t y = reinterpret_cast<uintptr_t>(b.pointer);
    return a.bytes > UINTPTR_MAX - x || b.bytes > UINTPTR_MAX - y ||
           (x < y + b.bytes && y < x + a.bytes);
  };
  size_t qbytes = size_t(seq_len_q) * 24 * 256 * 2;
  size_t newbytes = size_t(seq_len_q) * 4 * 256 * 2;
  size_t cachebytes = size_t(seq_len_kv) * 4 * 132;
  Range q{query, qbytes}, k{key, newbytes}, v{value, newbytes},
      o{output, qbytes};
  Range pk{present_key, cachebytes}, pv{present_value, cachebytes};
  if (overlaps(pk, pv))
    return tq4_error(state, "K and V caches overlap");
  for (Range r : {q, k, v, o})
    if (overlaps(pk, r) || overlaps(pv, r))
      return tq4_error(state, "packed cache overlaps an activation");
  for (Range r : {q, k, v})
    if (overlaps(o, r))
      return tq4_error(state, "output overlaps an input");

  GqaState *gs = GqaState::get_op_state(state, op_state_slot);
  if (!gs || !tq4_load_constants(state, gs))
    return tq4_error(state, "invalid or unreadable codec constants file");
  size_t ring_bytes =
      past == 0 ? hip_gqa_ring_workspace(int(seq_len_q), int(total)) : 0;
  size_t bytes = past == 0       ? 2 * newbytes + ring_bytes
                 : seq_len_q > 1 ? hip_tq4_prefill_workspace(int(seq_len_q))
                                 : hip_tq4_decode_workspace(int(total));
  if (!bytes || hipdnn_ep_state_ensure_workspace(state, bytes) != 0)
    return tq4_error(state, "cannot reserve workspace");
  void *workspace = hipdnn_ep_state_get_workspace(state);
  for (Range r : {q, k, v, o, pk, pv})
    if (!workspace || overlaps({workspace, bytes}, r))
      return tq4_error(state, "invalid workspace range");
  float *pi = gs->tq4_constants;
  float *cbk = pi + 65536, *cbv = cbk + 16;
  if (past == 0) {
    auto *dense_k = static_cast<uint8_t *>(workspace);
    auto *dense_v = dense_k + newbytes;
    void *ring_workspace = ring_bytes ? dense_v + newbytes : nullptr;
    if (update_kv_cache(stream, nullptr, nullptr, key, value, dense_k, dense_v,
                        1, 0, int(seq_len_q), 4, 256, 0, int(seq_len_q),
                        nullptr, 2, 0) != 0 ||
        hip_gqa_ring_attention(stream, query, dense_k, dense_v, output,
                               int(seq_len_q), 0, int(seq_len_q),
                               ring_workspace, ring_bytes) != 0)
      return tq4_error(state, "dense Ring prefill failed");
  }
  if (past && seq_len_q > 1 &&
      hip_tq4_prefill(stream, query, key, value, present_key, present_value,
                      output, int(seq_len_q), int(past), int(seq_len_kv), pi,
                      cbk, cbv, workspace, bytes) != 0)
    return tq4_error(state, "compressed-history append prefill failed");
  if (hip_tq4_encode_append(stream, key, value, present_key, present_value,
                            int(seq_len_q), int(past), int(seq_len_kv), pi, cbk,
                            cbv) != 0)
    return tq4_error(state, "encode/append failed");
  if (past && seq_len_q == 1 &&
      hip_tq4_decode(stream, query, present_key, present_value, output,
                     int(total), int(seq_len_kv), scale, pi, cbk, cbv,
                     workspace, bytes) != 0)
    return tq4_error(state, "compressed decode failed");
  RUNTIME_DEBUG_LOG(
      "[REAL] TurboQuant KV q=%lld past=%lld capacity=%lld width=66 shared=1\n",
      (long long)seq_len_q, (long long)past, (long long)seq_len_kv);
  return 0;
#endif
}
