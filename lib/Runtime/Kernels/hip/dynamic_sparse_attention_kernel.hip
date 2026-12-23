/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * com.microsoft DynamicSparseAttention, attention_mode = selected_only over the
 * main KV cache: every query row attends to its own list of selected cache
 * positions. Numerics follow the ORT CUDA kernel: fp32 logits and online
 * softmax, invalid candidates skipped, empty candidate set -> zero output.
 *
 * The same core also serves com.microsoft SparsePagedAttention
 * (selected_only, main cache): packed rows and a paged cache, where a
 * candidate position is resolved through the block table.
 */

#include "autotune/gqa/gqa_autotune.h"
#include "autotune/sparse_paged_attention/sparse_paged_attention_autotune.h"
#include <array>
#include <unordered_map>
#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <utility>

namespace {

constexpr int kTile = 16;
constexpr int kBkv = 32;
constexpr int kMaxSplits = 128;
constexpr int kTargetBlocks = 256;
constexpr int kAppendThreads = 256;
constexpr int kPrologueRows = 8;
constexpr float kLog2e = 1.4426950408889634f;

typedef _Float16 frag_t
    __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS)));
typedef float acc_t __attribute__((ext_vector_type(8)));
typedef unsigned int vec16_t __attribute__((ext_vector_type(4)));

#if HIPDNN_HAS_WMMA
#define DSA_WMMA(a, b, c) HIPDNN_WMMA_F32_16X16X16_F16(a, b, c)
#else
__device__ __forceinline__ acc_t dsa_wmma_unavailable(frag_t, frag_t, acc_t c) {
  __builtin_trap();
  return c;
}
#define DSA_WMMA(a, b, c) dsa_wmma_unavailable((a), (b), (c))
#endif

__device__ __forceinline__ frag_t load_frag(const _Float16 *p, int pair) {
  return *reinterpret_cast<const frag_t *>(p + hipdnn_wmma_k_off(pair));
}

// Writes the new tokens' K/V (BSHD, token stride kv_stride chunks) into the
// BNSH present cache at seqlens_k[b] + 1 - S + s, dropping only the tokens
// that land outside the cache. One thread moves one 16-byte chunk of K and
// the same chunk of V.
__global__ void __launch_bounds__(kAppendThreads)
dsa_kv_append_kernel(const vec16_t *__restrict__ key,
                     const vec16_t *__restrict__ value,
                     vec16_t *__restrict__ present_key,
                     vec16_t *__restrict__ present_value,
                     const int *__restrict__ seqlens_k, int seq_len,
                     int kv_heads, int chunks_per_head, int kv_stride,
                     int cap) {
  const int b = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= seq_len * kv_heads * chunks_per_head) {
    return;
  }
  const int c = i % chunks_per_head;
  const int h = (i / chunks_per_head) % kv_heads;
  const int s = i / (chunks_per_head * kv_heads);
  const int dest = seqlens_k[b] + 1 - seq_len + s;
  if (dest < 0 || dest >= cap) {
    return;
  }
  const size_t src = static_cast<size_t>(b * seq_len + s) * kv_stride +
                     h * chunks_per_head + c;
  const size_t dst =
      ((static_cast<size_t>(b) * kv_heads + h) * cap + dest) * chunks_per_head +
      c;
  present_key[dst] = key[src];
  present_value[dst] = value[src];
}

// Writes the packed tokens' K/V rows into the paged cache. Token t of request
// b goes to logical position past[b] + t - cum[b], resolved through the block
// table; tokens of a request with inconsistent metadata, or whose block is
// unmapped, are dropped. One thread moves one 16-byte chunk of K and V.
__global__ void __launch_bounds__(kAppendThreads)
spa_kv_write_kernel(const vec16_t *__restrict__ key,
                    const vec16_t *__restrict__ value,
                    vec16_t *__restrict__ key_cache,
                    vec16_t *__restrict__ value_cache,
                    const int *__restrict__ cum, const int *__restrict__ past,
                    const int *__restrict__ block_table, int tokens,
                    int batch, int max_blocks, int block_size, int num_blocks,
                    int chunks_per_row) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(tokens) * chunks_per_row) {
    return;
  }
  const int t = static_cast<int>(i / chunks_per_row);
  const int c = static_cast<int>(i % chunks_per_row);
  int lo = 0;
  int hi = batch - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (cum[mid] <= t) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int begin = cum[lo];
  const int end = cum[lo + 1];
  const int p = past[lo];
  if (t < begin || t >= end || p < 0) {
    return;
  }
  const long long pos = static_cast<long long>(p) + (t - begin);
  const long long logical_block = pos / block_size;
  if (logical_block >= max_blocks) {
    return;
  }
  const int blk = block_table[static_cast<size_t>(lo) * max_blocks +
                              logical_block];
  if (blk < 0 || blk >= num_blocks) {
    return;
  }
  const size_t dst =
      (static_cast<size_t>(blk) * block_size + pos % block_size) *
          chunks_per_row +
      c;
  key_cache[dst] = key[i];
  value_cache[dst] = value[i];
}

// Orders one wave's LDS accesses across its lanes without a block barrier.
__device__ __forceinline__ void wave_lds_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// MRoPE section (0 = T, 1 = H, 2 = W) of rotary frequency j, as mrope_stream
// in rope_kernel.hip.
__device__ __forceinline__ int dsa_mrope_section(int j, int layout, int sec_t,
                                                 int sec_h, int sec_w) {
  if (layout == 0) {
    if (j < sec_t) {
      return 0;
    }
    return j < sec_t + sec_h ? 1 : 2;
  }
  if (j % 3 == 1 && j < 3 * sec_h) {
    return 1;
  }
  if (j % 3 == 2 && j < 3 * sec_w) {
    return 2;
  }
  return 0;
}

struct DsaPrologueArgs {
  const __half *q_norm_weight;
  const __half *k_norm_weight;
  const int64_t *position_ids;
  const __half *cos_cache;
  const __half *sin_cache;
  int rotary_rows;
  int rotary_dim;
  int sec_t, sec_h, sec_w;
  int layout;
  float epsilon;
};

// One wave per head row: rows [0, N) of a token are its query heads, written
// normalized and rotated to qbuf ([B*S, N, D]); rows [N, N + kvN) its key
// heads, normalized and rotated, and [N + kvN, N + 2 kvN) its value heads,
// both appended to the present caches like dsa_kv_append_kernel. Lane l holds
// channel pairs l + 32 i, so the sum of squares adds in the order of
// hip_rms_norm_narrow_kernel (and of the 256-thread VEC2 kernel it mirrors),
// and the rotation repeats mrope_half_rotated_kernel's arithmetic on the
// fp16-rounded norm.
template <int D>
__global__ void __launch_bounds__(32 * kPrologueRows)
dsa_prologue_kernel(const __half *__restrict__ query,
                    const __half *__restrict__ key,
                    const __half *__restrict__ value, int q_stride,
                    int kv_stride, DsaPrologueArgs a,
                    __half *__restrict__ qbuf, __half *__restrict__ present_key,
                    __half *__restrict__ present_value,
                    const int *__restrict__ seqlens_k, int seq_len,
                    int num_tokens, int num_heads, int kv_heads, int cap) {
  constexpr int kPairs = D / 64;
  static_assert(kPairs == 2 || kPairs == 4, "D must be 128 or 256");
  __shared__ __half row_lds[kPrologueRows][D];

  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int per_token = num_heads + 2 * kv_heads;
  const int r = blockIdx.x * kPrologueRows + wave;
  if (r >= num_tokens * per_token) {
    return;
  }
  const int token = r / per_token;
  const int slot = r - token * per_token;
  const int b = token / seq_len;
  const int s = token - b * seq_len;
  const bool is_q = slot < num_heads;
  const int h = is_q ? slot : (slot - num_heads) % kv_heads;
  const int dest = seqlens_k[b] + 1 - seq_len + s;
  if (!is_q && (dest < 0 || dest >= cap)) {
    return;
  }
  const size_t cache_row =
      ((static_cast<size_t>(b) * kv_heads + h) * cap + dest) * D;

  if (slot >= num_heads + kv_heads) {
    const __half2 *src = reinterpret_cast<const __half2 *>(
        value + static_cast<size_t>(token) * kv_stride + h * D);
    __half2 *dst = reinterpret_cast<__half2 *>(present_value + cache_row);
#pragma unroll
    for (int i = 0; i < kPairs; ++i) {
      dst[lane + i * 32] = src[lane + i * 32];
    }
    return;
  }

  const __half2 *x = reinterpret_cast<const __half2 *>(
      is_q ? query + static_cast<size_t>(token) * q_stride + h * D
           : key + static_cast<size_t>(token) * kv_stride + h * D);
  const __half2 *w = reinterpret_cast<const __half2 *>(is_q ? a.q_norm_weight
                                                            : a.k_norm_weight);
  float2 values[kPairs];
  float partial[kPairs];
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    values[i] = __half22float2(x[lane + i * 32]);
    float local_sumsq = 0.0f;
    local_sumsq += values[i].x * values[i].x + values[i].y * values[i].y;
    partial[i] = local_sumsq;
  }
  // (p0 + p2) + (p1 + p3) at D = 256, p0 + p1 at D = 128.
  float sumsq = partial[0] + partial[kPairs / 2];
  if (kPairs == 4) {
    sumsq += partial[1] + partial[kPairs - 1];
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sumsq += __shfl_down(sumsq, offset, 32);
  }
  sumsq = __shfl(sumsq, 0, 32);
  const float inv_rms = rsqrtf(sumsq / static_cast<float>(D) + a.epsilon);

  __half2 normed[kPairs];
  __half2 *lds = reinterpret_cast<__half2 *>(row_lds[wave]);
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    const float2 gain = __half22float2(w[lane + i * 32]);
    float2 result;
    result.x = values[i].x * inv_rms * gain.x;
    result.y = values[i].y * inv_rms * gain.y;
    normed[i] = __float22half2_rn(result);
    lds[lane + i * 32] = normed[i];
  }
  wave_lds_sync();

  const int half_rot = a.rotary_dim / 2;
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    const int c0 = 2 * (lane + i * 32);
    if (c0 >= a.rotary_dim) {
      continue;
    }
    __half out[2] = {__low2half(normed[i]), __high2half(normed[i])};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int c = c0 + e;
      const bool first = c < half_rot;
      const int j = first ? c : c - half_rot;
      const int sec = dsa_mrope_section(j, a.layout, a.sec_t, a.sec_h,
                                        a.sec_w);
      const int64_t pos =
          a.position_ids[static_cast<int64_t>(sec) * num_tokens + token];
      if (pos < 0 || pos >= a.rotary_rows) {
        continue;
      }
      const int64_t t = pos * half_rot + j;
      const float cs = __half2float(a.cos_cache[t]);
      const float sn = __half2float(a.sin_cache[t]);
      const float own = __half2float(out[e]);
      const float other =
          __half2float(row_lds[wave][first ? c + half_rot : c - half_rot]);
      out[e] = __float2half(first ? own * cs - other * sn : own * cs + other * sn);
    }
    normed[i] = __halves2half2(out[0], out[1]);
  }

  __half2 *dst = reinterpret_cast<__half2 *>(
      is_q ? qbuf + (static_cast<size_t>(token) * num_heads + h) * D
           : present_key + cache_row);
#pragma unroll
  for (int i = 0; i < kPairs; ++i) {
    dst[lane + i * 32] = normed[i];
  }
}

// An unfused Sigmoid then Mul, rounded as the elementwise kernels round them.
__device__ __forceinline__ _Float16 dsa_apply_gate(_Float16 o, _Float16 g) {
  const float x = static_cast<float>(g);
  const _Float16 sig = static_cast<_Float16>(1.0f / (1.0f + expf(-x)));
  return static_cast<_Float16>(static_cast<float>(o) *
                               static_cast<float>(sig));
}

// dsa_apply_gate on the eight halves of a 16-byte run.
__device__ __forceinline__ vec16_t dsa_gate_run(vec16_t o, vec16_t g) {
  auto gated = [](unsigned int x, unsigned int y, int shift) {
    const auto h = [](unsigned int w, int s) {
      return __builtin_bit_cast(_Float16, static_cast<unsigned short>(w >> s));
    };
    return static_cast<unsigned int>(__builtin_bit_cast(
               unsigned short, dsa_apply_gate(h(x, shift), h(y, shift))))
           << shift;
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o[i] = gated(o[i], g[i], 0) | gated(o[i], g[i], 16);
  }
  return o;
}

// Gates rows s < rows of every batch in place: the rows a routed GQA prefill
// wrote ungated. One thread per 16-byte run of a row.
__global__ void __launch_bounds__(kAppendThreads)
dsa_gate_rows_kernel(const vec16_t *__restrict__ gate,
                     vec16_t *__restrict__ output, int seq_len, int rows,
                     int row_runs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * row_runs) {
    return;
  }
  const size_t at =
      static_cast<size_t>(blockIdx.y) * seq_len * row_runs + i;
  output[at] = dsa_gate_run(output[at], gate[at]);
}

// Exchanges a value with lane ^ 16 on the VALU. The inline-asm copy keeps the
// compiler from dual-issuing the copy of x into the tied "old" operand, which
// can lose its interlock on gfx11 (see v6_swap_halves in gqa_kernel.hip).
__device__ __forceinline__ int swap_halves(int x) {
#if HIPDNN_HAS_WMMA && HIPDNN_WMMA_FRAG_ELEMS != 8
  int old;
  asm("v_mov_b32 %0, %1" : "=v"(old) : "v"(x));
  return __builtin_amdgcn_permlanex16(old, x, 0x76543210u, 0xfedcba98u, false,
                                      false);
#elif HIPDNN_HAS_WMMA
  return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false,
                                      false);
#else
  return __shfl_xor(x, 16);
#endif
}
__device__ __forceinline__ float swap_halves(float x) {
  return __builtin_bit_cast(float, swap_halves(__builtin_bit_cast(int, x)));
}

typedef int dw8_t __attribute__((ext_vector_type(8)));
typedef _Float16 half2v_t __attribute__((ext_vector_type(2)));

// Feeds NF operand fragments to use(f, frag) with at most RING reads issued
// ahead of their WMMA. Left alone, the scheduler issues every LDS read of a
// GEMM step up front and the tile spills (see v6_frag_stream in
// gqa_kernel.hip).
template <int NF, int RING, typename Load, typename Use>
__device__ __forceinline__ void frag_stream(Load &&load, Use &&use) {
  constexpr int R = RING < NF ? RING : NF;
  typedef int dw_t __attribute__((ext_vector_type(sizeof(frag_t) / 4)));
  dw_t ring[R];
#pragma unroll
  for (int f = 0; f < R; ++f) {
    ring[f] = __builtin_bit_cast(dw_t, load(f));
  }
#pragma unroll
  for (int f = 0; f < NF; ++f) {
    dw_t x = ring[f % R];
    if (f + R < NF) {
      ring[f % R] = __builtin_bit_cast(dw_t, load(f + R));
    }
    asm("" : "+v"(x));
    use(f, __builtin_bit_cast(frag_t, x));
#if HIPDNN_HAS_WMMA
    __builtin_amdgcn_sched_barrier(0);
#endif
  }
}

// One block per (query row, KV head, split), transposed-score core: S^T =
// K Q^T with the candidates as WMMA rows and the KV group's heads as columns
// (heads >= hpg are zero columns and are never written), so a lane owns one
// head. The row max and sum reduce in registers plus one half-wave exchange,
// and P^T is the B operand of O^T = V^T P^T straight from registers. The ND
// waves each own D/ND of the head dim: K fragments come straight from the
// cache (prefetched one tile ahead) and each wave stages its own V^T slice,
// so the only block barriers per tile publish the partial scores, summed in
// the same order by every wave. Lane i of a tile holds candidate i's index.
// splits == 1 writes the normalized (and gated) output, otherwise (m, l, O)
// partials in log2 units for dsa_combine_kernel. Query rows are q_stride
// elements apart. Rows s < dense_rows take candidate c = position c instead
// of reading selected_indices; rows s < routed_rows of a batch whose total
// length is routed_total were already written by a routed prefill.
template <int D, int ND, bool PAGED = false>
__global__ void __launch_bounds__(32 * ND)
__attribute__((amdgpu_waves_per_eu(HIPDNN_WAVES_FOR_VGPRS(256))))
dsa_attention_kernel(const _Float16 *__restrict__ query,
                     const _Float16 *__restrict__ present_key,
                     const _Float16 *__restrict__ present_value,
                     const int *__restrict__ selected_indices,
                     const int *__restrict__ selected_counts,
                     const int *__restrict__ seqlens_k,
                     const _Float16 *__restrict__ gate,
                     _Float16 *__restrict__ output,
                     float *__restrict__ partials, int q_stride, int seq_len,
                     int num_heads, int kv_heads, int cap, int max_sel,
                     int splits, float scale_log2, int dense_rows,
                     int routed_rows, int routed_total,
                     const int *__restrict__ cum,
                     const int *__restrict__ block_table, int batch,
                     int max_blocks, int block_size, int num_blocks) {
  constexpr int DT = D / kTile / ND;
  constexpr int DS = DT * kTile;
  constexpr int N_TILES = kBkv / kTile;
  constexpr int VT_STR = kBkv + 8;
  constexpr int V_CHUNKS = DS / kTile;
  // The running max only moves once a tile's max exceeds it by this much
  // (log2 units), so P stays <= 2^8 and most tiles skip the O rescale.
  constexpr float kRescaleSlack = 8.0f;
  static_assert(DT * kTile * ND == D, "ND must divide the 16-wide d tiles");
  static_assert(kBkv == 32, "one candidate per lane");

  __shared__ __align__(16) _Float16 vt_lds[ND][DS * VT_STR];
  __shared__ __align__(16) float sp_lds[ND][N_TILES][32 * 8];

  const int row = blockIdx.x;
  const int g = blockIdx.y;
  const int split = blockIdx.z;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid / 32);
  const int lane = tid % 32;
  const int wl = lane % kTile;
  const int pair = lane / kTile;
  const int hpg = num_heads / kv_heads;
  int b;
  int s;
  int total;
  int qpos;
  bool valid_len;
  if constexpr (PAGED) {
    // Packed rows: the request owning this row is the last one that starts at
    // or before it. seqlens_k holds the past lengths, cap the logical
    // capacity of a block table row, and rows outside every request, or of a
    // request with inconsistent metadata, attend to nothing.
    int lo = 0;
    int hi = batch - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) / 2;
      if (cum[mid] <= row) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    b = __builtin_amdgcn_readfirstlane(lo);
    const int begin = __builtin_amdgcn_readfirstlane(cum[b]);
    const int end = __builtin_amdgcn_readfirstlane(cum[b + 1]);
    const int past = __builtin_amdgcn_readfirstlane(seqlens_k[b]);
    s = row - begin;
    total = past + (end - begin);
    qpos = past + s;
    valid_len = row >= begin && row < end && past >= 0 &&
                static_cast<long long>(past) + (end - begin) <= cap;
  } else {
    b = row / seq_len;
    s = row % seq_len;
    total = __builtin_amdgcn_readfirstlane(seqlens_k[b] + 1);
    if (s < routed_rows && total == routed_total) {
      return;
    }
    valid_len = seq_len <= total && total <= cap;
    qpos = total - seq_len + s;
  }
  const bool dense = !PAGED && s < dense_rows;
  int count = 0;
  if (valid_len) {
    count = __builtin_amdgcn_readfirstlane(selected_counts[row]);
    count = count < 0 ? 0 : (count > max_sel ? max_sel : count);
  }
  int chunk = (count + splits - 1) / splits;
  chunk = (chunk + kBkv - 1) / kBkv * kBkv;
  const int c_lo = split * chunk;
  const int c_hi = c_lo + chunk < count ? c_lo + chunk : count;
  const int num_tiles = c_hi > c_lo ? (c_hi - c_lo + kBkv - 1) / kBkv : 0;

  // The tile max is taken on the raw scores and scaled afterwards, which
  // needs sc > 0 (the converter rejects a negative scale); a zero scale is a
  // zero Q (all logits 0) with sc = 1.
  const float sc = scale_log2 > 0.0f ? scale_log2 : 1.0f;
  frag_t q_reg[DT];
  {
    const bool ok = wl < hpg && scale_log2 > 0.0f;
    const _Float16 *q_row = query + static_cast<size_t>(row) * q_stride +
                            (g * hpg + (ok ? wl : 0)) * D + wave * DS;
#pragma unroll
    for (int tk = 0; tk < DT; ++tk) {
      q_reg[tk] = ok ? load_frag(q_row + tk * kTile, pair) : frag_t{};
    }
  }

  // Dense caches are [B, kv_heads, cap, D], so a head's rows are D apart.
  // Paged caches are [slot, kv_heads, D]: the base is the head's column and
  // the rows are kv_heads * D apart.
  const size_t kv_base =
      PAGED ? static_cast<size_t>(g) * D
            : (static_cast<size_t>(b) * kv_heads + g) * cap * D;
  const unsigned row_bytes =
      static_cast<unsigned>((PAGED ? kv_heads * D : D) * sizeof(_Float16));
  const _Float16 *k_base = present_key + kv_base + wave * DS;
  const _Float16 *v_base = present_value + kv_base + wave * DS;
  const int *sel_row = selected_indices + static_cast<size_t>(row) * max_sel;
  _Float16 *vt = vt_lds[wave];

  auto load_idx = [&](int t) {
    const int c = c_lo + t * kBkv + lane;
    int idx = -1;
    if (t < num_tiles && c < c_hi) {
      idx = dense ? c : sel_row[c];
      // valid_len implies qpos < total <= cap, so this is the whole ORT
      // filter 0 <= idx < total, idx <= qpos, idx < cap.
      if (idx < 0 || idx > qpos) {
        idx = -1;
      }
      if constexpr (PAGED) {
        // Resolve the logical position to its cache slot; an unmapped or
        // out-of-range block skips the candidate.
        if (idx >= 0) {
          const int blk = block_table[static_cast<size_t>(b) * max_blocks +
                                      idx / block_size];
          idx = blk >= 0 && blk < num_blocks
                    ? blk * block_size + idx % block_size
                    : -1;
        }
      }
    }
    return idx;
  };
  // Skipped candidates read cache row 0, which is in bounds whenever a tile
  // exists (count > 0 needs valid_len, so total >= 1): their scores are
  // masked to -inf and their V rows zeroed before staging. Row offsets are
  // 32-bit byte offsets (a [cap, D] head is far below 4 GiB) on the
  // wave-uniform head base, so each address is one VGPR.
  auto row_at = [&](const _Float16 *base, int idx) {
    return reinterpret_cast<const _Float16 *>(
        reinterpret_cast<const char *>(base) +
        static_cast<unsigned>(idx < 0 ? 0 : idx) * row_bytes);
  };
  // Row wl of A-operand tile sj is candidate sj * 16 + wl.
  auto load_k = [&](frag_t(&kf)[N_TILES][DT], int idx) {
    const int other = swap_halves(idx);
#pragma unroll
    for (int sj = 0; sj < N_TILES; ++sj) {
      const _Float16 *k_row = row_at(k_base, sj == pair ? idx : other);
#pragma unroll
      for (int tk = 0; tk < DT; ++tk) {
        kf[sj][tk] = load_frag(k_row + tk * kTile, pair);
      }
    }
  };
  // Lane i loads candidate i's slice of V.
  auto load_v = [&](dw8_t(&vc)[V_CHUNKS], int idx) {
    const _Float16 *v_row = row_at(v_base, idx);
#pragma unroll
    for (int j = 0; j < V_CHUNKS; ++j) {
      vc[j] = *reinterpret_cast<const dw8_t *>(v_row + j * kTile);
    }
  };
  // Candidate (lane) position in a V^T row: the K order of the P^T operand.
  // On gfx11 each 16-candidate block of a row holds the 8 candidates of the
  // row's parity first (see KvStage in gqa_kernel.hip).
#if HIPDNN_WMMA_FRAG_ELEMS != 8
  const int kk = lane & 15;
  const int pos_even = (lane & 16) | ((kk & 1) << 3) | (kk >> 1);
  const int pos_odd = (lane & 16) | (((kk & 1) ^ 1) << 3) | (kk >> 1);
#else
  const int pos_even = lane;
  const int pos_odd = lane;
#endif

  float m_run = -FLT_MAX;
  float l_run = 0.0f;
  acc_t o_acc[DT];
#pragma unroll
  for (int tj = 0; tj < DT; ++tj) {
    o_acc[tj] = acc_t{};
  }

  frag_t kf[N_TILES][DT];
  // Dwords rather than half16, like pb below.
  dw8_t vc[V_CHUNKS];
  int idx_cur = load_idx(0);
  int idx_nxt = load_idx(1);
  load_k(kf, idx_cur);
  load_v(vc, idx_cur);

  for (int t = 0; t < num_tiles; ++t) {
    acc_t s_acc[N_TILES];
#pragma unroll
    for (int sj = 0; sj < N_TILES; ++sj) {
      s_acc[sj] = acc_t{};
    }
#pragma unroll
    for (int f = 0; f < N_TILES * DT; ++f) {
      const int sj = f % N_TILES;
      const int tk = f / N_TILES;
      s_acc[sj] = DSA_WMMA(kf[sj][tk], q_reg[tk], s_acc[sj]);
#if HIPDNN_HAS_WMMA
      __builtin_amdgcn_sched_barrier(0);
#endif
    }

    if (ND > 1) {
#pragma unroll
      for (int sj = 0; sj < N_TILES; ++sj) {
        *reinterpret_cast<acc_t *>(&sp_lds[wave][sj][lane * 8]) = s_acc[sj];
      }
      __syncthreads();
    }
    if (t + 1 < num_tiles) {
      load_k(kf, idx_nxt);
    }
    const int idx_after = load_idx(t + 2);
    if (ND > 1) {
      // Every wave adds the partials in wave order, so all of them see the
      // same scores. Streamed two at a time: hoisted, the ND * N_TILES reads
      // would hold 8 * ND * N_TILES registers.
      acc_t sum[N_TILES];
      constexpr int R = 2;
      acc_t ring[R];
      auto read = [&](int f) {
        return *reinterpret_cast<const acc_t *>(
            &sp_lds[f / N_TILES][f % N_TILES][lane * 8]);
      };
#pragma unroll
      for (int f = 0; f < R; ++f) {
        ring[f] = read(f);
      }
#pragma unroll
      for (int f = 0; f < ND * N_TILES; ++f) {
        const acc_t x = ring[f % R];
        if (f + R < ND * N_TILES) {
          ring[f % R] = read(f + R);
        }
        const int sj = f % N_TILES;
        sum[sj] = f < N_TILES ? x : sum[sj] + x;
#if HIPDNN_HAS_WMMA
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
#pragma unroll
      for (int sj = 0; sj < N_TILES; ++sj) {
        s_acc[sj] = sum[sj];
      }
      __syncthreads();
    }

    const unsigned vmask = __builtin_amdgcn_ballot_w32(idx_cur >= 0);
    float tmax = -INFINITY;
#pragma unroll
    for (int sj = 0; sj < N_TILES; ++sj) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int key = sj * kTile + hipdnn_wmma_acc_row(pair, e);
        const float x = (vmask >> key) & 1u ? s_acc[sj][e] : -INFINITY;
        s_acc[sj][e] = x;
        tmax = fmaxf(tmax, x);
      }
    }
    tmax = fmaxf(tmax, swap_halves(tmax)) * sc;
    // Every lane of all ND waves sees the same scores, so the decision is
    // uniform across the block.
    if (__builtin_amdgcn_ballot_w32(tmax > m_run + kRescaleSlack) != 0) {
      const float m_new = fmaxf(m_run, tmax);
      // Exponent <= 0: the raw v_exp_f32 needs none of exp2f's denormal
      // fixup (see the GQA core).
      const float corr = __builtin_amdgcn_exp2f(m_run - m_new);
      m_run = m_new;
      l_run *= corr;
#pragma unroll
      for (int tj = 0; tj < DT; ++tj) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          o_acc[tj][e] *= corr;
        }
      }
    }
    float tsum = 0.0f;
#if HIPDNN_WMMA_FRAG_ELEMS == 8
    frag_t pb[N_TILES];
#else
    // Kept as dwords up to the WMMA: a half16 P^T carried across the V
    // masking branch below gets every odd element rebuilt at the join (see
    // Pb in the GQA core).
    dw8_t pb[N_TILES];
#endif
#pragma unroll
    for (int sj = 0; sj < N_TILES; ++sj) {
      _Float16 own[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        // Exponent <= kRescaleSlack.
        const float p = __builtin_amdgcn_exp2f(fmaf(s_acc[sj][e], sc, -m_run));
        tsum += p;
        own[e] = static_cast<_Float16>(p);
      }
#if HIPDNN_WMMA_FRAG_ELEMS == 8
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        pb[sj][e] = own[e];
      }
#else
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        pb[sj][j] =
            __builtin_bit_cast(int, half2v_t{own[2 * j], own[2 * j + 1]});
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        pb[sj][4 + j] = swap_halves(pb[sj][j]);
      }
#endif
    }
    tsum += swap_halves(tsum);
    l_run += tsum;

    // A masked p of 0 must not meet a non-finite V value of the row-0
    // stand-in (0 * Inf).
    if (vmask != 0xffffffffu) {
#pragma unroll
      for (int j = 0; j < V_CHUNKS; ++j) {
        vc[j] = idx_cur >= 0 ? vc[j] : dw8_t{};
      }
    }
#pragma unroll
    for (int j = 0; j < V_CHUNKS; ++j) {
#pragma unroll
      for (int e = 0; e < kTile; ++e) {
        // Shift and mask: ROCm 7.16 compiles a __builtin_bit_cast of the
        // vector element vc[j][e / 2] as a read of vc[0][0].
        const unsigned w = static_cast<unsigned>(vc[j][e / 2]);
        vt[(j * kTile + e) * VT_STR + ((e & 1) ? pos_odd : pos_even)] =
            __builtin_bit_cast(_Float16, static_cast<unsigned short>(
                                             (e & 1) ? w >> 16 : w & 0xffffu));
      }
    }
    wave_lds_sync();

    const _Float16 *vf_base = vt + wl * VT_STR;
    frag_stream<N_TILES * DT, 2>(
        [&](int f) {
          return load_frag(
              vf_base + (f % DT) * kTile * VT_STR + (f / DT) * kTile, pair);
        },
        [&](int f, const frag_t &vf) {
          o_acc[f % DT] = DSA_WMMA(vf, __builtin_bit_cast(frag_t, pb[f / DT]),
                                   o_acc[f % DT]);
        });
    wave_lds_sync();
#if HIPDNN_HAS_WMMA
    // Keeps the next tile's V loads out of the value GEMM, where their
    // registers would overlap the P^T and V^T fragments and spill.
    __builtin_amdgcn_sched_barrier(0);
#endif
    if (t + 1 < num_tiles) {
      load_v(vc, idx_nxt);
    }
    idx_cur = idx_nxt;
    idx_nxt = idx_after;
  }

  const int d0 = wave * DS;
  if (splits == 1) {
    // A lane holds every other channel of one head, so the slice is staged
    // in this wave's (now idle) V^T buffer and the gate and output move in
    // 16-byte runs along each head.
    constexpr int O_STR = DS + 8;
    constexpr int kRuns = DS / 8;
    static_assert(kTile * O_STR <= DS * VT_STR, "output slice fits in V^T");
    if (wl < hpg) {
      const float inv = l_run > 0.0f ? 1.0f / l_run : 0.0f;
#pragma unroll
      for (int tj = 0; tj < DT; ++tj) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          vt[wl * O_STR + tj * kTile + hipdnn_wmma_acc_row(pair, e)] =
              static_cast<_Float16>(o_acc[tj][e] * inv);
        }
      }
    }
    wave_lds_sync();
    const size_t o_base =
        (static_cast<size_t>(row) * num_heads + g * hpg) * D + d0;
    for (int r = lane; r < hpg * kRuns; r += 32) {
      const int h = r / kRuns;
      const int c = (r % kRuns) * 8;
      vec16_t o = *reinterpret_cast<const vec16_t *>(vt + h * O_STR + c);
      const size_t at = o_base + static_cast<size_t>(h) * D + c;
      if (gate) {
        o = dsa_gate_run(o, *reinterpret_cast<const vec16_t *>(gate + at));
      }
      *reinterpret_cast<vec16_t *>(output + at) = o;
    }
    return;
  }
  if (wl >= hpg) {
    return;
  }
  float *pd =
      partials +
      ((static_cast<size_t>(row) * num_heads + g * hpg + wl) * splits + split) *
          (D + 2);
#pragma unroll
  for (int tj = 0; tj < DT; ++tj) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      pd[2 + d0 + tj * kTile + hipdnn_wmma_acc_row(pair, e)] = o_acc[tj][e];
    }
  }
  if (wave == 0 && pair == 0) {
    pd[0] = m_run;
    pd[1] = l_run;
  }
}


template <bool IS_MAX>
__device__ __forceinline__ float blockReduce(float x, float *red) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float y = __shfl_xor(x, off);
    x = IS_MAX ? fmaxf(x, y) : x + y;
  }
  const int wave = threadIdx.x / 32;
  const int waves = blockDim.x / 32;
  __syncthreads();
  if (threadIdx.x % 32 == 0) {
    red[wave] = x;
  }
  __syncthreads();
  x = red[0];
  for (int w = 1; w < waves; ++w) {
    x = IS_MAX ? fmaxf(x, red[w]) : x + red[w];
  }
  return x;
}

// One block per (query row, head). Thread k < splits owns split k's (m, l);
// thread d then merges column d of every split.
template <int D>
__global__ void __launch_bounds__(D)
dsa_combine_kernel(const float *__restrict__ partials,
                   const _Float16 *__restrict__ gate,
                   _Float16 *__restrict__ output, int splits) {
  static_assert(D >= kMaxSplits, "one thread per split");
  __shared__ float w_lds[kMaxSplits];
  __shared__ float red[D / 32];
  const float *base =
      partials + static_cast<size_t>(blockIdx.x) * splits * (D + 2);
  const int t = threadIdx.x;
  const bool owner = t < splits;
  const float m_k = owner ? base[static_cast<size_t>(t) * (D + 2)] : -FLT_MAX;
  const float l_k = owner ? base[static_cast<size_t>(t) * (D + 2) + 1] : 0.0f;
  const float gm = blockReduce<true>(m_k, red);
  const float w = owner ? exp2f(m_k - gm) : 0.0f;
  if (owner) {
    w_lds[t] = w;
  }
  const float l = blockReduce<false>(w * l_k, red);
  float o = 0.0f;
#pragma unroll 4
  for (int k = 0; k < splits; ++k) {
    o += w_lds[k] * base[static_cast<size_t>(k) * (D + 2) + 2 + t];
  }
  const size_t at = static_cast<size_t>(blockIdx.x) * D + t;
  _Float16 out = static_cast<_Float16>(l > 0.0f ? o / l : 0.0f);
  if (gate) {
    out = dsa_apply_gate(out, gate[at]);
  }
  output[at] = out;
}

int numSplits(int64_t rows, int64_t kv_heads, int64_t max_selected) {
  const int64_t blocks = rows * kv_heads;
  if (blocks >= kTargetBlocks || max_selected <= kBkv) {
    return 1;
  }
  int64_t splits = (kTargetBlocks + blocks - 1) / blocks;
  const int64_t useful = (max_selected + kBkv - 1) / kBkv;
  if (splits > useful) {
    splits = useful;
  }
  if (splits > kMaxSplits) {
    splits = kMaxSplits;
  }
  return static_cast<int>(splits);
}

bool aligned16(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

template <int D, int ND, bool PAGED = false>
hipError_t launchAttention(hipStream_t stream, const void *query,
                           const void *present_key, const void *present_value,
                           const int32_t *selected_indices,
                           const int32_t *selected_counts,
                           const int32_t *seqlens_k, const void *gate,
                           void *output, float *partials, int q_stride,
                           int rows, int seq_len, int num_heads, int kv_heads,
                           int cap, int max_sel, int splits, float scale,
                           int dense_rows, int routed_rows, int routed_total,
                           const int32_t *cum, const int32_t *block_table,
                           int batch, int max_blocks, int block_size,
                           int num_blocks) {
  const dim3 grid(rows, kv_heads, splits);
  const auto *g = static_cast<const _Float16 *>(gate);
  dsa_attention_kernel<D, ND, PAGED><<<grid, 32 * ND, 0, stream>>>(
      static_cast<const _Float16 *>(query),
      static_cast<const _Float16 *>(present_key),
      static_cast<const _Float16 *>(present_value), selected_indices,
      selected_counts, seqlens_k, g, static_cast<_Float16 *>(output), partials,
      q_stride, seq_len, num_heads, kv_heads, cap, max_sel, splits,
      scale * kLog2e, dense_rows, routed_rows, routed_total, cum, block_table,
      batch, max_blocks, block_size, num_blocks);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess || splits == 1) {
    return err;
  }
  dsa_combine_kernel<D><<<rows * num_heads, D, 0, stream>>>(
      partials, g, static_cast<_Float16 *>(output), splits);
  return hipGetLastError();
}

template <int D>
void launchPrologue(hipStream_t stream, const void *query, const void *key,
                    const void *value, int q_stride, int kv_stride,
                    const DsaPrologueArgs &args, __half *qbuf,
                    void *present_key, void *present_value,
                    const int32_t *seqlens_k, int seq_len, int rows,
                    int num_heads, int kv_heads, int cap) {
  const int head_rows = rows * (num_heads + 2 * kv_heads);
  dsa_prologue_kernel<D>
      <<<(head_rows + kPrologueRows - 1) / kPrologueRows, 32 * kPrologueRows,
         0, stream>>>(static_cast<const __half *>(query),
                      static_cast<const __half *>(key),
                      static_cast<const __half *>(value), q_stride, kv_stride,
                      args, qbuf, static_cast<__half *>(present_key),
                      static_cast<__half *>(present_value), seqlens_k, seq_len,
                      rows, num_heads, kv_heads, cap);
}

// The prologue's normalized queries lead the workspace, the split partials
// follow at this alignment.
constexpr size_t kWorkspaceAlign = 256;

size_t prologueBytes(int64_t batch, int64_t seq_len, int64_t num_heads,
                     int64_t head_size) {
  const size_t bytes =
      static_cast<size_t>(batch * seq_len * num_heads * head_size) *
      sizeof(_Float16);
  return (bytes + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

// Fewest dense rows worth routing to the GQA prefill: fewer query rows leave
// the prefill too few workgroups to beat the attention kernel, which then
// still runs after it for the other rows.
constexpr int64_t kRouteMinRows = 192;

// Causal GQA flash prefill (Q [B, sq, Hq, d], K/V cache [B, G, max_seq, d]
// holding past_len + sq rows), configured by the session's autotune policy the
// way the GQA op configures it.
int gqaPrefill(void *policy, hipStream_t s, const void *q, const void *k,
               const void *v, void *o, int batch, int hq, int g, int sq,
               int d, int max_seq, int past_len, float scale) {
  const int skv = past_len + sq;
  if (hip_gqa_autotune_mode(policy) ==
      static_cast<int>(hipdnn_ep::GqaAutotuneMode::Online)) {
    return hip_gqa_flash_prefill_v2(s, q, k, v, o, batch, hq, g, sq, skv, d,
                                    max_seq, past_len, scale);
  }
  const hipdnn_ep::GqaPrefillRequest request{
      d == 256 ? hipdnn_ep::GqaPrefillVariant::V8x
               : hipdnn_ep::GqaPrefillVariant::V6x,
      batch, hq, g, d, sq, skv, /*local_window=*/0};
  hipdnn_ep::GqaPrefillResult selected;
  hip_gqa_autotune_resolve_prefill(policy, &request, &selected);
  auto launch = [&](const hipdnn_ep::GqaPrefillConfig &c) {
    return hip_gqa_flash_prefill_v3_configured(
        s, q, k, v, o, batch, hq, g, sq, skv, d, max_seq, past_len, scale,
        /*local_window_size=*/0, /*head_sink=*/nullptr, hq,
        /*smooth_softmax=*/0, c.hb, c.qw, c.mt, c.bkv, c.nd,
        /*key_bias=*/nullptr, /*key_bias_stride=*/0);
  };
  int rc = launch(selected.config);
  if (rc != 0 && selected.source != hipdnn_ep::GqaTuneSource::Heuristic) {
    hipdnn_ep::GqaPrefillConfig heuristic;
    hip_gqa_autotune_fallback_prefill(&request, &heuristic);
    rc = launch(heuristic);
  }
  return rc;
}

// Runs the dense rows [0, rows) of every batch as a causal GQA prefill over
// past_len cached positions, then gates them. q rows are num_heads * D wide.
// Returns false, having launched nothing that matters, when the prefill
// rejects the shape; the attention kernel then computes those rows itself.
bool routeDenseRows(void *policy, hipStream_t s, const void *q,
                    const void *present_key, const void *present_value,
                    const void *gate, void *output, int64_t batch,
                    int64_t seq_len, int64_t rows, int64_t num_heads,
                    int64_t kv_heads, int64_t head_size, int64_t cap,
                    int64_t past_len, float scale) {
  const size_t row_elems = static_cast<size_t>(num_heads * head_size);
  const size_t cache_elems = static_cast<size_t>(kv_heads * cap * head_size);
  // The prefill takes Q and O as [B, sq, Hq, d], so a prefix shorter than S
  // runs once per batch.
  const int64_t launches = rows == seq_len ? 1 : batch;
  for (int64_t b = 0; b < launches; ++b) {
    const size_t q_off = b * seq_len * row_elems;
    if (gqaPrefill(policy, s, static_cast<const _Float16 *>(q) + q_off,
                   static_cast<const _Float16 *>(present_key) + b * cache_elems,
                   static_cast<const _Float16 *>(present_value) +
                       b * cache_elems,
                   static_cast<_Float16 *>(output) + q_off,
                   static_cast<int>(rows == seq_len ? batch : 1),
                   static_cast<int>(num_heads), static_cast<int>(kv_heads),
                   static_cast<int>(rows), static_cast<int>(head_size),
                   static_cast<int>(cap), static_cast<int>(past_len),
                   scale) != 0) {
      return false;
    }
  }
  if (gate) {
    const int row_runs = static_cast<int>(row_elems / 8);
    dsa_gate_rows_kernel<<<dim3(static_cast<unsigned>(
                                    (rows * row_runs + kAppendThreads - 1) /
                                    kAppendThreads),
                                static_cast<unsigned>(batch)),
                           kAppendThreads, 0, s>>>(
        static_cast<const vec16_t *>(gate), static_cast<vec16_t *>(output),
        static_cast<int>(seq_len), static_cast<int>(rows), row_runs);
  }
  return true;
}

} // namespace

extern "C" size_t hip_dynamic_sparse_attention_workspace_size(
    int64_t batch, int64_t seq_len, int64_t num_heads, int64_t kv_num_heads,
    int64_t head_size, int64_t max_selected, int has_prologue) {
  const size_t qbuf =
      has_prologue ? prologueBytes(batch, seq_len, num_heads, head_size) : 0;
  const int splits = numSplits(batch * seq_len, kv_num_heads, max_selected);
  if (splits == 1) {
    return qbuf;
  }
  return qbuf + static_cast<size_t>(batch * seq_len * num_heads) * splits *
                    (head_size + 2) * sizeof(float);
}

extern "C" int hip_dynamic_sparse_attention(
    void *stream, const void *query, const void *key, const void *value,
    const void *past_key, const void *past_value,
    const int32_t *selected_indices, const int32_t *selected_counts,
    const int32_t *seqlens_k, const void *gate,
    const HipDsaPrologue *prologue, void *output, void *present_key,
    void *present_value, void *workspace, size_t workspace_bytes,
    int64_t batch, int64_t seq_len, int64_t num_heads, int64_t kv_num_heads,
    int64_t head_size, int64_t capacity, int64_t max_selected, float scale,
    const HipDsaPair *pair) {
  const bool packed = !key && !value;
  if (!query || (!packed && (!key || !value)) || !past_key || !past_value ||
      !selected_counts || !seqlens_k || !output || !present_key ||
      !present_value || (max_selected > 0 && !selected_indices)) {
    fprintf(stderr,
            "[custom_kernels] hip_dynamic_sparse_attention: null pointer\n");
    return -1;
  }
  if (prologue &&
      (!prologue->q_norm_weight || !prologue->k_norm_weight ||
       !prologue->position_ids || !prologue->cos_cache ||
       !prologue->sin_cache || prologue->rotary_rows < 0 ||
       prologue->rotary_rows > INT32_MAX || prologue->rotary_dim <= 0 ||
       prologue->rotary_dim % 2 != 0 || prologue->rotary_dim > head_size ||
       prologue->section[0] < 0 || prologue->section[1] < 0 ||
       prologue->section[2] < 0 ||
       prologue->section[0] + prologue->section[1] + prologue->section[2] !=
           prologue->rotary_dim / 2 ||
       (prologue->layout != 0 && prologue->layout != 1))) {
    fprintf(stderr, "[custom_kernels] hip_dynamic_sparse_attention: invalid "
                    "q/k norm and MRoPE prologue\n");
    return -1;
  }
  if (pair && pair->past_len < 0) {
    fprintf(stderr, "[custom_kernels] hip_dynamic_sparse_attention: negative "
                    "paired past length\n");
    return -1;
  }
  if (packed) {
    key = static_cast<const _Float16 *>(query) + num_heads * head_size;
    value = static_cast<const _Float16 *>(key) + kv_num_heads * head_size;
  }
  const int64_t q_stride =
      (packed ? num_heads + 2 * kv_num_heads : num_heads) * head_size;
  const int64_t kv_stride = packed ? q_stride : kv_num_heads * head_size;
  if (batch <= 0 || seq_len <= 0 || kv_num_heads <= 0 || capacity <= 0 ||
      max_selected < 0 || num_heads % kv_num_heads != 0 ||
      num_heads / kv_num_heads < 1 || num_heads / kv_num_heads > kTile ||
      (head_size != 128 && head_size != 256)) {
    fprintf(stderr,
            "[custom_kernels] hip_dynamic_sparse_attention: unsupported shape "
            "B=%lld S=%lld N=%lld kvN=%lld D=%lld cap=%lld max_selected=%lld\n",
            (long long)batch, (long long)seq_len, (long long)num_heads,
            (long long)kv_num_heads, (long long)head_size, (long long)capacity,
            (long long)max_selected);
    return -1;
  }
  if (!aligned16(query) || !aligned16(key) || !aligned16(value) ||
      !aligned16(past_key) || !aligned16(past_value) ||
      !aligned16(present_key) || !aligned16(present_value) ||
      !aligned16(gate) || !aligned16(output) ||
      (prologue && ((reinterpret_cast<uintptr_t>(prologue->q_norm_weight) |
                     reinterpret_cast<uintptr_t>(prologue->k_norm_weight)) &
                    3u) != 0)) {
    fprintf(stderr, "[custom_kernels] hip_dynamic_sparse_attention: Q/K/V, "
                    "gate, output and caches must be 16-byte aligned, norm "
                    "weights 4-byte\n");
    return -1;
  }
  if (hipdnn_device_wave_size() != 32) {
    fprintf(stderr, "[custom_kernels] hip_dynamic_sparse_attention: requires "
                    "a wave32 device with WMMA\n");
    return -1;
  }
  const int64_t rows = batch * seq_len;
  const int splits = numSplits(rows, kv_num_heads, max_selected);
  const size_t needed = hip_dynamic_sparse_attention_workspace_size(
      batch, seq_len, num_heads, kv_num_heads, head_size, max_selected,
      prologue != nullptr);
  if (needed > workspace_bytes || (needed > 0 && !workspace)) {
    fprintf(stderr,
            "[custom_kernels] hip_dynamic_sparse_attention: workspace %zu "
            "bytes, need %zu\n",
            workspace_bytes, needed);
    return -1;
  }

  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  const size_t cache_bytes = static_cast<size_t>(batch * kv_num_heads) *
                             capacity * head_size * sizeof(_Float16);
  hipError_t err = hipSuccess;
  // Full-cache copy only when past and present are distinct buffers;
  // shared-buffer decode skips it and appends in place.
  if (past_key != present_key) {
    err = hipMemcpyAsync(present_key, past_key, cache_bytes,
                         hipMemcpyDeviceToDevice, s);
  }
  if (err == hipSuccess && past_value != present_value) {
    err = hipMemcpyAsync(present_value, past_value, cache_bytes,
                         hipMemcpyDeviceToDevice, s);
  }
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_dynamic_sparse_attention: past copy failed "
            "(%s)\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }

  const void *attn_query = query;
  int64_t attn_q_stride = q_stride;
  char *ws = static_cast<char *>(workspace);
  if (prologue) {
    DsaPrologueArgs args;
    args.q_norm_weight = static_cast<const __half *>(prologue->q_norm_weight);
    args.k_norm_weight = static_cast<const __half *>(prologue->k_norm_weight);
    args.position_ids = prologue->position_ids;
    args.cos_cache = static_cast<const __half *>(prologue->cos_cache);
    args.sin_cache = static_cast<const __half *>(prologue->sin_cache);
    args.rotary_rows = static_cast<int>(prologue->rotary_rows);
    args.rotary_dim = static_cast<int>(prologue->rotary_dim);
    args.sec_t = static_cast<int>(prologue->section[0]);
    args.sec_h = static_cast<int>(prologue->section[1]);
    args.sec_w = static_cast<int>(prologue->section[2]);
    args.layout = static_cast<int>(prologue->layout);
    args.epsilon = prologue->epsilon;
    auto *qbuf = reinterpret_cast<__half *>(ws);
    ws += prologueBytes(batch, seq_len, num_heads, head_size);
    auto launch = [&](auto launcher) {
      launcher(s, query, key, value, static_cast<int>(q_stride),
               static_cast<int>(kv_stride), args, qbuf, present_key,
               present_value, seqlens_k, static_cast<int>(seq_len),
               static_cast<int>(rows), static_cast<int>(num_heads),
               static_cast<int>(kv_num_heads), static_cast<int>(capacity));
    };
    if (head_size == 256) {
      launch(launchPrologue<256>);
    } else {
      launch(launchPrologue<128>);
    }
    attn_query = qbuf;
    attn_q_stride = num_heads * head_size;
  } else {
    const int chunks_per_head = static_cast<int>(head_size / 8);
    const int64_t per_batch = seq_len * kv_num_heads * chunks_per_head;
    dsa_kv_append_kernel<<<dim3(static_cast<unsigned>(
                                    (per_batch + kAppendThreads - 1) /
                                    kAppendThreads),
                                static_cast<unsigned>(batch)),
                           kAppendThreads, 0, s>>>(
        static_cast<const vec16_t *>(key), static_cast<const vec16_t *>(value),
        static_cast<vec16_t *>(present_key),
        static_cast<vec16_t *>(present_value), seqlens_k,
        static_cast<int>(seq_len), static_cast<int>(kv_num_heads),
        chunks_per_head, static_cast<int>(kv_stride / 8),
        static_cast<int>(capacity));
  }
  err = hipGetLastError();

  // A paired row s < dense_rows sees positions 0 .. past_len + s, all of
  // which its indexer selected.
  const int64_t dense_rows =
      pair ? std::min(std::max<int64_t>(max_selected - pair->past_len, 0),
                      seq_len)
           : 0;
  int64_t routed_rows = 0;
  if (err == hipSuccess && dense_rows >= kRouteMinRows && splits == 1 &&
      attn_q_stride == num_heads * head_size &&
      pair->past_len + dense_rows <= capacity &&
      routeDenseRows(pair->gqa_policy, s, attn_query, present_key,
                     present_value, gate, output, batch, seq_len, dense_rows,
                     num_heads, kv_num_heads, head_size, capacity,
                     pair->past_len, scale)) {
    routed_rows = dense_rows;
    err = hipGetLastError();
  }

  if (err == hipSuccess) {
    float *partials = reinterpret_cast<float *>(ws);
    auto attend = [&](auto launcher) {
      return launcher(s, attn_query, present_key, present_value,
                      selected_indices, selected_counts, seqlens_k, gate,
                      output, partials, static_cast<int>(attn_q_stride),
                      static_cast<int>(rows), static_cast<int>(seq_len),
                      static_cast<int>(num_heads),
                      static_cast<int>(kv_num_heads),
                      static_cast<int>(capacity),
                      static_cast<int>(max_selected), splits, scale,
                      static_cast<int>(dense_rows),
                      static_cast<int>(routed_rows),
                      static_cast<int>(pair ? pair->past_len + seq_len : 0),
                      /*cum=*/nullptr, /*block_table=*/nullptr, /*batch=*/0,
                      /*max_blocks=*/0, /*block_size=*/0, /*num_blocks=*/0);
    };
    err = head_size == 256 ? attend(launchAttention<256, 4>)
                           : attend(launchAttention<128, 2>);
  }
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_dynamic_sparse_attention: launch failed "
            "(%s)\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  return 0;
}


namespace {
using hipdnn_ep::SparsePagedConfig;
using hipdnn_ep::SparsePagedRequest;
thread_local SparsePagedConfig sparse_last_config{};
thread_local const char* sparse_last_source="uninitialized";
thread_local bool sparse_last_valid=false;

enum class SparseMode { Lookup, Online, Heuristic };
SparseMode sparseMode() {
  static const SparseMode mode=[] {
    const char* p=std::getenv("HIPDNN_SPARSE_PAGED_ATTENTION_AUTOTUNE_MODE");
    if(p && !std::strcmp(p,"online")) return SparseMode::Online;
    if(p && !std::strcmp(p,"heuristic")) return SparseMode::Heuristic;
    return SparseMode::Lookup;
  }();
  return mode;
}
struct SparseMemoKey {
  std::array<int,10> fields;
  bool operator==(const SparseMemoKey& x) const {return fields==x.fields;}
};
struct SparseMemoHash {
  size_t operator()(const SparseMemoKey& k) const {
    size_t h=1469598103934665603ull;
    for(int v:k.fields) h=(h^static_cast<unsigned>(v))*1099511628211ull;
    return h;
  }
};
struct SparseSelection {SparsePagedConfig config;const char* source;};
thread_local std::unordered_map<SparseMemoKey,SparseSelection,SparseMemoHash> sparse_memo;

// This is the cold production configuration sampler, not UT/performance
// evidence. The owning native UT timer independently ranks and verifies all
// candidates. No device scalar is read back to choose a cached configuration.
template<class Launch>
int tuneSparsePaged(hipStream_t stream,const SparsePagedRequest& request,
                    Launch&& launch,SparsePagedConfig& selected,const char*& source) {
  source="heuristic:invalid-timing";
  selected=hipdnn_ep::sparsePagedDefault(request);
  const auto configs=hipdnn_ep::sparsePagedCandidates(request);
  if(configs.size()==1) {
    source="heuristic:single-candidate";return 0;
  }
  hipEvent_t start=nullptr,end=nullptr;
  hipError_t error=hipEventCreate(&start);
  if(error!=hipSuccess) return static_cast<int>(error);
  error=hipEventCreate(&end);
  if(error!=hipSuccess) {hipEventDestroy(start);return static_cast<int>(error);}
  const auto cleanup=[&]{hipEventDestroy(end);hipEventDestroy(start);};
  std::vector<std::array<float,3>> samples(configs.size());
  for(size_t i=0;i<configs.size();++i) {
    error=launch(configs[i]);
    if(error!=hipSuccess) {cleanup();return static_cast<int>(error);}
  }
  for(int round=0;round<3;++round) {
    for(size_t j=0;j<configs.size();++j) {
      const size_t i=(j+size_t(round))%configs.size();
      error=hipEventRecord(start,stream);
      if(error==hipSuccess) error=launch(configs[i]);
      if(error==hipSuccess) error=hipEventRecord(end,stream);
      if(error==hipSuccess) error=hipEventSynchronize(end);
      float ms=0;
      if(error==hipSuccess) error=hipEventElapsedTime(&ms,start,end);
      if(error!=hipSuccess) {
        cleanup();return static_cast<int>(error);
      }
      if(!(ms>0) || !std::isfinite(ms)) {
        // A timestamp failure is not an attention failure. Discard the entire
        // incomplete ranking and retain the original legal configuration.
        std::fprintf(stderr,"[sparse-paged-tune] invalid timestamps candidate=%zu "
            "round=%d elapsed_ms=%g; using legacy configuration\n",
            i,round,double(ms));
        cleanup();return 0;
      }
      samples[i][round]=ms;
    }
  }
  cleanup();
  size_t best=0;
  for(auto& sample:samples) std::sort(sample.begin(),sample.end());
  for(size_t i=1;i<samples.size();++i)
    if(samples[i][1]<samples[best][1]) best=i;
  if(samples[best][1]>=samples[0][1]*0.98f) best=0;
  selected=configs[best];source="autotune:capacity";return 0;
}
} // namespace

extern "C" size_t hip_sparse_paged_attention_workspace_size(
    int64_t tokens, int64_t num_heads, int64_t kv_num_heads, int64_t head_size,
    int64_t max_selected) {
  if(tokens<=0 || num_heads<=0 || kv_num_heads<=0 || head_size<=0 ||
     max_selected<0) return 0;
  const int splits = hipdnn_ep::sparsePagedSplitCapacity(tokens, kv_num_heads,
                                                       max_selected);
  if (splits == 1) {
    return 0;
  }
  return static_cast<size_t>(tokens * num_heads) * splits * (head_size + 2) *
         sizeof(float);
}

static int sparsePagedAttentionImpl(
void *stream, const void *query, const void *key, const void *value,
    const void *key_cache, const void *value_cache,
    const int32_t *cumulative_sequence_length, const int32_t *past_seqlens,
    const int32_t *block_table, const int32_t *selected_indices,
    const int32_t *selected_counts, void *output, void *key_cache_out,
    void *value_cache_out, void *workspace, size_t workspace_bytes,
    int64_t tokens, int64_t batch, int64_t num_heads, int64_t kv_num_heads,
    int64_t head_size, int64_t num_blocks, int64_t block_size,
    int64_t max_blocks, int64_t max_selected, float scale,
    const hip_sparse_paged_attention_config* forced) {
  sparse_last_valid=false;
  sparse_last_source="declined";
  // Token tensors are empty, hence possibly null, for a step without tokens.
  if (!key_cache || !value_cache || !key_cache_out || !value_cache_out ||
      !cumulative_sequence_length || !past_seqlens || !block_table ||
      (tokens > 0 && (!query || !key || !value || !selected_counts ||
                      !output || (max_selected > 0 && !selected_indices)))) {
    fprintf(stderr,
            "[custom_kernels] hip_sparse_paged_attention: null pointer\n");
    return -1;
  }
  if (tokens < 0 || tokens > INT32_MAX || batch <= 0 || batch > INT32_MAX ||
      kv_num_heads <= 0 || num_heads % kv_num_heads != 0 ||
      num_heads / kv_num_heads < 1 || num_heads / kv_num_heads > kTile ||
      (head_size != 128 && head_size != 256) ||
      num_heads > INT32_MAX / head_size || kv_num_heads > INT32_MAX ||
      num_blocks <= 0 ||
      block_size <= 0 || max_blocks <= 0 || max_selected < 0 ||
      max_selected > INT32_MAX || !(scale >= 0.0f) || !std::isfinite(scale) ||
      block_size > INT32_MAX / num_blocks ||
      max_blocks > INT32_MAX / block_size) {
    fprintf(stderr,
            "[custom_kernels] hip_sparse_paged_attention: unsupported shape "
            "T=%lld B=%lld N=%lld kvN=%lld D=%lld blocks=%lld block_size=%lld "
            "max_blocks=%lld max_selected=%lld\n",
            (long long)tokens, (long long)batch, (long long)num_heads,
            (long long)kv_num_heads, (long long)head_size,
            (long long)num_blocks, (long long)block_size,
            (long long)max_blocks, (long long)max_selected);
    return -1;
  }
  // Candidate rows are addressed with 32-bit byte offsets from the head's
  // column, as in the dense kernel.
  const size_t slot_bytes =
      static_cast<size_t>(kv_num_heads * head_size) * sizeof(_Float16);
  const size_t cache_bytes = static_cast<size_t>(num_blocks) * block_size *
                             slot_bytes;
  if (cache_bytes > UINT32_MAX) {
    fprintf(stderr, "[custom_kernels] hip_sparse_paged_attention: a cache of "
                    "%zu bytes exceeds the 4 GiB addressable by the kernel\n",
            cache_bytes);
    return -1;
  }
  if (!aligned16(query) || !aligned16(key) || !aligned16(value) ||
      !aligned16(key_cache) || !aligned16(value_cache) ||
      !aligned16(key_cache_out) || !aligned16(value_cache_out) ||
      !aligned16(output)) {
    fprintf(stderr, "[custom_kernels] hip_sparse_paged_attention: Q/K/V, "
                    "output and caches must be 16-byte aligned\n");
    return -1;
  }
  if (hipdnn_device_wave_size() != 32) {
    fprintf(stderr, "[custom_kernels] hip_sparse_paged_attention: requires a "
                    "wave32 device with WMMA\n");
    return -1;
  }
  const SparsePagedRequest request{
      int(batch),int(tokens),int(num_heads),int(kv_num_heads),int(head_size),
      int(block_size),int(max_selected),scale==0.0f,int(max_blocks*block_size)};
  if(forced && !hipdnn_ep::sparsePagedConfigValid(request,*forced)) {
    fprintf(stderr,"[custom_kernels] hip_sparse_paged_attention: invalid config\n");
    return -1;
  }
  const size_t needed = hip_sparse_paged_attention_workspace_size(
      tokens, num_heads, kv_num_heads, head_size, max_selected);
  if (needed > workspace_bytes || (needed > 0 && !workspace)) {
    fprintf(stderr,
            "[custom_kernels] hip_sparse_paged_attention: workspace %zu "
            "bytes, need %zu\n",
            workspace_bytes, needed);
    return -1;
  }

  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  hipError_t err = hipSuccess;
  // An output that is not the input buffer first receives the whole input
  // cache, since the blocks this call does not write belong to the result.
  for (const auto &[src, dst] :
       {std::pair<const void *, void *>{key_cache, key_cache_out},
        std::pair<const void *, void *>{value_cache, value_cache_out}}) {
    if (src == dst || err != hipSuccess) {
      continue;
    }
    const auto a = reinterpret_cast<uintptr_t>(src);
    const auto d = reinterpret_cast<uintptr_t>(dst);
    if (a < d + cache_bytes && d < a + cache_bytes) {
      fprintf(stderr, "[custom_kernels] hip_sparse_paged_attention: cache "
                      "input and output partially overlap\n");
      return -1;
    }
    err = hipMemcpyAsync(dst, src, cache_bytes, hipMemcpyDeviceToDevice, s);
  }
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_sparse_paged_attention: cache copy failed "
            "(%s)\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  if (tokens == 0) {
    sparse_last_config={head_size==256?4:2,1};
    sparse_last_source="empty";
    sparse_last_valid=true;
    return 0;
  }

  const int chunks_per_row = static_cast<int>(kv_num_heads * head_size / 8);
  const size_t chunks = static_cast<size_t>(tokens) * chunks_per_row;
  spa_kv_write_kernel<<<dim3(static_cast<unsigned>(
                             (chunks + kAppendThreads - 1) / kAppendThreads)),
                        kAppendThreads, 0, s>>>(
      static_cast<const vec16_t *>(key), static_cast<const vec16_t *>(value),
      static_cast<vec16_t *>(key_cache_out),
      static_cast<vec16_t *>(value_cache_out), cumulative_sequence_length,
      past_seqlens, block_table, static_cast<int>(tokens),
      static_cast<int>(batch), static_cast<int>(max_blocks),
      static_cast<int>(block_size), static_cast<int>(num_blocks),
      chunks_per_row);
  err = hipGetLastError();

  if (err == hipSuccess) {
    float *partials=static_cast<float*>(workspace);
    auto launch=[&](const SparsePagedConfig& config)->hipError_t {
      const int splits=hipdnn_ep::sparsePagedSplits(request,config);
      auto attend=[&](auto launcher) {
        return launcher(
            s,query,key_cache_out,value_cache_out,selected_indices,
            selected_counts,past_seqlens,nullptr,output,partials,
            static_cast<int>(num_heads*head_size),static_cast<int>(tokens),
            /*seq_len=*/0,static_cast<int>(num_heads),
            static_cast<int>(kv_num_heads),
            static_cast<int>(max_blocks*block_size),
            static_cast<int>(max_selected),splits,scale,/*dense_rows=*/0,
            /*routed_rows=*/0,/*routed_total=*/0,cumulative_sequence_length,
            block_table,static_cast<int>(batch),static_cast<int>(max_blocks),
            static_cast<int>(block_size),static_cast<int>(num_blocks));
      };
      return head_size==256?attend(launchAttention<256,4,true>):
                            attend(launchAttention<128,2,true>);
    };
    SparsePagedConfig selected=hipdnn_ep::sparsePagedDefault(request);
    const char* source="heuristic:mode";
    if(forced) {selected=*forced;source="fixed:configured";}
    else if(sparseMode()!=SparseMode::Heuristic) {
      int device=0;
      err=hipGetDevice(&device);
      if(err!=hipSuccess) return static_cast<int>(err);
      const SparseMemoKey key{{device,request.batch,request.tokens,
          request.heads,request.kv_heads,request.dim,request.page_size,
          request.selected_capacity,request.zero_scale,request.kv_capacity}};
      const auto found=sparse_memo.find(key);
      if(found!=sparse_memo.end()) {
        selected=found->second.config;source=found->second.source;
      } else {
        bool tune=true;
        if(sparseMode()==SparseMode::Lookup) {
          const auto resolved=hipdnn_ep::resolveSparsePagedAttention(request,device);
          if(resolved.source!=hipdnn_ep::SparsePagedSource::Missing) {
            selected=resolved.config;
            source=resolved.source==hipdnn_ep::SparsePagedSource::Exact?
                "lookup:exact":"lookup:nearest";
            tune=false;
          }
        }
        hipStreamCaptureStatus capture=hipStreamCaptureStatusNone;
        if(tune) {
          err=hipStreamIsCapturing(s,&capture);
          if(err!=hipSuccess) return static_cast<int>(err);
          if(capture==hipStreamCaptureStatusNone) {
            const int rc=tuneSparsePaged(s,request,launch,selected,source);
            if(rc) return rc;
          } else source="heuristic:stream-capture";
        }
        if(capture==hipStreamCaptureStatusNone) {
          if(sparse_memo.size()>=256) sparse_memo.erase(sparse_memo.begin());
          sparse_memo.emplace(key,SparseSelection{selected,source});
        }
      }
    }
    err=launch(selected);
    if(err==hipSuccess) {
      sparse_last_config={selected.waves,
                          hipdnn_ep::sparsePagedSplits(request,selected)};
      sparse_last_source=source;sparse_last_valid=true;
    }
  }
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_sparse_paged_attention: launch failed "
            "(%s)\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  return 0;
}


extern "C" int hip_sparse_paged_attention(
    void *stream, const void *query, const void *key, const void *value,
    const void *key_cache, const void *value_cache,
    const int32_t *cumulative_sequence_length, const int32_t *past_seqlens,
    const int32_t *block_table, const int32_t *selected_indices,
    const int32_t *selected_counts, void *output, void *key_cache_out,
    void *value_cache_out, void *workspace, size_t workspace_bytes,
    int64_t tokens, int64_t batch, int64_t num_heads, int64_t kv_num_heads,
    int64_t head_size, int64_t num_blocks, int64_t block_size,
    int64_t max_blocks, int64_t max_selected, float scale) {
  return sparsePagedAttentionImpl(stream, query, key, value, key_cache, value_cache, cumulative_sequence_length, past_seqlens, block_table, selected_indices, selected_counts, output, key_cache_out, value_cache_out, workspace, workspace_bytes, tokens, batch, num_heads, kv_num_heads, head_size, num_blocks, block_size, max_blocks, max_selected, scale,nullptr);
}

extern "C" int hip_sparse_paged_attention_configured(
void *stream, const void *query, const void *key, const void *value,
    const void *key_cache, const void *value_cache,
    const int32_t *cumulative_sequence_length, const int32_t *past_seqlens,
    const int32_t *block_table, const int32_t *selected_indices,
    const int32_t *selected_counts, void *output, void *key_cache_out,
    void *value_cache_out, void *workspace, size_t workspace_bytes,
    int64_t tokens, int64_t batch, int64_t num_heads, int64_t kv_num_heads,
    int64_t head_size, int64_t num_blocks, int64_t block_size,
    int64_t max_blocks, int64_t max_selected, float scale,
    const hip_sparse_paged_attention_config* config) {
  if(!config) return -1;
  return sparsePagedAttentionImpl(stream, query, key, value, key_cache, value_cache, cumulative_sequence_length, past_seqlens, block_table, selected_indices, selected_counts, output, key_cache_out, value_cache_out, workspace, workspace_bytes, tokens, batch, num_heads, kv_num_heads, head_size, num_blocks, block_size, max_blocks, max_selected, scale,config);
}

extern "C" int hip_sparse_paged_attention_last_config(
    hip_sparse_paged_attention_config* config) {
  if(!config || !sparse_last_valid) return -1;
  *config=sparse_last_config;return 0;
}
extern "C" const char* hip_sparse_paged_attention_last_source() {
  return sparse_last_source;
}
