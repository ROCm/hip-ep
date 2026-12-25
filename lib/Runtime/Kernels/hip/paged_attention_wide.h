/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"

// Wide-head (D=512) Page attention on WMMA architectures. Upstream retains
// these heads in the scalar per-(token, head) fallback, which re-reads the
// whole causal history for every query row with no reuse. Here one block
// owns 16 WMMA rows of a single request and KV head: grouped query heads of
// one token, or several tokens of one head group. The four waves split D into
// 128-wide slices: each computes its partial Q.K^T, partials are summed
// through LDS, and every wave applies the same online softmax to its slice of
// O. Few-row launches split the key range; a reduce merges FP32 partials.
// Semantics follow the fallback: causal full attention over the paged pool
// after the guarded append, no window/rotary/softcap, optional explicit scale.
namespace paged_attention_wide {
constexpr int kD = 512;
constexpr int kWaves = 4;
constexpr int kThreads = kWaves * 32;
constexpr int kSlice = kD / kWaves;   // D owned by one wave
constexpr int kSteps = kSlice / 16;   // WMMA K steps of Q.K^T per wave
constexpr int kTiles = kSlice / 16;   // output 16-column tiles per wave
constexpr int kKeys = 32;             // keys per iteration
constexpr int kPStride = kKeys + 8;   // halfs per P row in LDS
constexpr int kVStride = 16;          // halfs per transposed V row (16 keys)
constexpr int kMaxSplits = 64;
constexpr int kTargetBlocks = 512;
constexpr int kMinSplitKeys = 256;
constexpr size_t kPartialBudget = size_t(64) << 20;

struct Geometry {
  int hpg = 0, hpr = 0, tpt = 0, groups = 0, tiles = 0, splits = 1;
};

// Pure function of host-known descriptor fields, so workspace sizing and the
// launch agree without reading device metadata. Lengths come from the device.
inline Geometry geometry(const hip_paged_attention_f16_desc &d) {
  Geometry g;
  if (d.kv_num_heads <= 0 || d.num_heads <= 0 || d.num_heads % d.kv_num_heads ||
      d.tokens <= 0 || d.batch <= 0)
    return g;
  g.hpg = d.num_heads / d.kv_num_heads;
  g.hpr = g.hpg < 16 ? g.hpg : 16;
  g.tpt = 16 / g.hpr;
  g.groups = (g.hpg + 15) / 16;
  const int64_t tiles = (int64_t(d.tokens) + g.tpt - 1) / g.tpt + d.batch;
  g.tiles = tiles > INT32_MAX ? 0 : int(tiles);
  const int64_t blocks = tiles * d.kv_num_heads * g.groups;
  const int64_t capacity = int64_t(d.table_columns) * d.page_size;
  int splits = 1;
  while (splits < kMaxSplits && blocks * splits < kTargetBlocks &&
         capacity >= int64_t(splits) * 2 * kMinSplitKeys)
    splits *= 2;
  const size_t row_bytes = size_t(kD + 2) * sizeof(float);
  while (splits > 1 &&
         size_t(d.tokens) * size_t(d.num_heads) * size_t(splits) * row_bytes > kPartialBudget)
    splits /= 2;
  g.splits = splits;
  return g;
}

// Shape class served by this path (callers already enforce the fallback's
// no-window/no-rotary/power-of-two page contract).
inline bool shape_eligible(const hip_paged_attention_f16_desc &d) {
  return d.head_dim == kD && d.tokens > 0 && geometry(d).tiles > 0;
}

inline size_t partial_bytes(const hip_paged_attention_f16_desc &d) {
  if (!shape_eligible(d)) return 0;
  const Geometry g = geometry(d);
  if (g.splits <= 1) return 0;
  return size_t(d.tokens) * size_t(d.num_heads) * size_t(g.splits) * size_t(kD + 2) * sizeof(float);
}

// WMMA availability of the current device (gfx11/gfx12 families), cached.
inline bool device_supported() {
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess || device < 0) return false;
  static std::atomic<int> cache[64];
  if (device < 64) {
    const int known = cache[device].load(std::memory_order_relaxed);
    if (known) return known == 1;
  }
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
  const bool ok = !std::strncmp(prop.gcnArchName, "gfx11", 5) ||
                  !std::strncmp(prop.gcnArchName, "gfx12", 5);
  if (device < 64) cache[device].store(ok ? 1 : 2, std::memory_order_relaxed);
  return ok;
}

struct Args {
  const __half *q, *k, *v;
  __half *o;
  float *partials;
  const int32_t *cum, *past, *table, *status;
  int batch, tokens, heads, kv_heads, page_shift, page_size, columns;
  int hpg, hpr, tpt, groups, splits;
  float scale_log2;
};

typedef _Float16 frag_t __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS)));
typedef float acc_t __attribute__((ext_vector_type(8)));
typedef _Float16 half8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void wave_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// Maps WMMA row r of this tile to its packed (token, head); false if unused.
__device__ __forceinline__ bool tile_row(const Args &a, int r, int group, int kv,
                                         int q_begin, int q_len, int past, int tok0,
                                         int &token, int &head, int &position) {
  const int local = r / a.hpr;
  const int in_group = group * 16 + r % a.hpr;
  if (local >= a.tpt || unsigned(tok0) + unsigned(local) >= unsigned(q_len) || in_group >= a.hpg) return false;
  token = q_begin + tok0 + local;
  head = kv * a.hpg + in_group;
  position = past + tok0 + local;
  return true;
}

// kLean (single-split launches, i.e. many rows): one S-reduction buffer with
// a second barrier and V^T staged in 64-dim halves, cutting LDS from 54 to
// 38 KiB for a third resident block. Split-K launches (few rows) keep the
// double buffer and full-slice staging, which measured faster there.
template <bool kLean>
__global__ void __launch_bounds__(kThreads)
    wide_attention(Args a) {
#if HIPDNN_HAS_WMMA
  if (*a.status) return;
  __shared__ float reduce[kLean ? 1 : 2][kWaves][16][32];
  __shared__ _Float16 probs[kWaves][16 * kPStride];
  __shared__ _Float16 values[kWaves][(kLean ? kSlice / 2 : kSlice) * kVStride];
  // gfx11 fragments repeat across lane halves; gfx12-style ones split K.
  __shared__ _Float16 queries[kWaves][kSteps][16 * 16];
  const int lane = int(threadIdx.x) & 31, wave = int(threadIdx.x) >> 5;
  const int col = lane & 15, pair = lane >> 4;
  const int qslot = (HIPDNN_WMMA_GFX12 ? lane : col) * HIPDNN_WMMA_FRAG_ELEMS;

  // Block x enumerates the tiles of each request in order; spare blocks exit.
  int t = int(blockIdx.x), b = 0, tile = -1;
  for (; b < a.batch; ++b) {
    // Unsigned: accepted lengths reach INT32_MAX, so q + tpt - 1 can exceed
    // the signed range but stays below 2^32.
    const int n = int((unsigned(a.cum[b + 1] - a.cum[b]) + unsigned(a.tpt) - 1u) / unsigned(a.tpt));
    if (t < n) { tile = t; break; }
    t -= n;
  }
  if (tile < 0) return;
  const int kv = int(blockIdx.y) / a.groups, group = int(blockIdx.y) % a.groups;
  const int q_begin = a.cum[b], q_len = a.cum[b + 1] - q_begin, past = a.past[b];
  const int tok0 = tile * a.tpt;
  // Key positions are bounded by the validated post length (<= INT32_MAX);
  // range arithmetic that can step past it is done in 64 bits.
  // Positions are bounded by the validated post length (<= INT32_MAX). Range
  // arithmetic that can step past it uses unsigned 32 bits: every value below
  // stays under 2^31 + 64 * kKeys, so it cannot wrap.
  const int kmax = past + int(min(unsigned(q_len), unsigned(tok0) + unsigned(a.tpt))) - 1;  // last causal key
  const unsigned key_last = unsigned(kmax);
  unsigned key_begin = 0, key_end = key_last + 1u;
  if (a.splits > 1) {
    unsigned chunk = (key_end + unsigned(a.splits) - 1u) / unsigned(a.splits);
    chunk = (chunk + kKeys - 1u) / kKeys * kKeys;
    key_begin = blockIdx.z * chunk;
    key_end = min(key_end, key_begin + chunk);
  }

  // Q slices stay in LDS as ready A fragments (row = lane%16): registers are
  // reserved for the O accumulators and in-flight K/V loads.
  {
    int token = 0, head = 0, position = 0;
    const bool ok = tile_row(a, col, group, kv, q_begin, q_len, past, tok0, token, head, position);
    const __half *row = a.q + (size_t(token) * a.heads + head) * kD + wave * kSlice +
                        hipdnn_wmma_k_off(pair);
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      frag_t value = {};
      if (ok) value = *reinterpret_cast<const frag_t *>(row + s * 16);
      *reinterpret_cast<frag_t *>(&queries[wave][s][qslot]) = value;
    }
  }
  // Causal limit of each tile row (-1 = unused); read after the first barrier.
  __shared__ int limits[16];
  if (threadIdx.x < 16) {
    int token = 0, head = 0, position = 0;
    limits[threadIdx.x] = tile_row(a, int(threadIdx.x), group, kv, q_begin, q_len, past, tok0,
                                   token, head, position) ? position : -1;
  }

  float m[8], l[8];
  acc_t o[kTiles];
#pragma unroll
  for (int e = 0; e < 8; ++e) { m[e] = -INFINITY; l[e] = 0.f; }
#pragma unroll
  for (int i = 0; i < kTiles; ++i) o[i] = acc_t{};

  const int32_t *table = a.table + size_t(b) * a.columns;
  const int mask = a.page_size - 1;
  auto key_row = [&](int key) -> size_t {
    const int page = table[unsigned(key) >> a.page_shift];
    return ((size_t(page) * a.page_size + (key & mask)) * a.kv_heads + kv) * kD;
  };
  const int kp = lane & 7, dq = lane >> 3;  // V staging: key pair, D quarter
  _Float16 *my_probs = probs[wave];
  _Float16 *my_values = values[wave];

  int it = 0;
  for (unsigned kb = key_begin; kb < key_end; kb += kKeys, ++it) {
    acc_t s[2];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int key = int(min(kb + unsigned(n * 16 + col), key_last));
      const __half *kr = a.k + key_row(key) + wave * kSlice + hipdnn_wmma_k_off(pair);
      acc_t acc = {};
#pragma unroll
      for (int st = 0; st < kSteps; ++st)
        acc = HIPDNN_WMMA_F32_16X16X16_F16(
            *reinterpret_cast<const frag_t *>(&queries[wave][st][qslot]),
            *reinterpret_cast<const frag_t *>(kr + st * 16), acc);
      s[n] = acc;
    }
    const int buffer = kLean ? 0 : (it & 1);
    float *mine = &reduce[buffer][wave][0][0];
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int e = 0; e < 8; ++e) mine[(n * 8 + e) * 32 + lane] = s[n][e];
    HIPDNN_LDS_BARRIER();
    float sc[2][8];
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) sum += reduce[buffer][w][n * 8 + e][lane];
        const unsigned key = kb + unsigned(n * 16 + col);
        // key < key_end <= 2^31 makes the signed view exact.
        sc[n][e] = key < key_end && int(key) <= limits[hipdnn_wmma_acc_row(pair, e)] ? sum * a.scale_log2 : -INFINITY;
      }
    if constexpr (kLean) HIPDNN_LDS_BARRIER();  // sums read before the next overwrite
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float tile_max = fmaxf(sc[0][e], sc[1][e]);
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) tile_max = fmaxf(tile_max, __shfl_xor(tile_max, off));
      const float next = fmaxf(m[e], tile_max);
      const float scale = next == -INFINITY ? 1.f : exp2f(m[e] - next);
      const float p0 = sc[0][e] == -INFINITY ? 0.f : exp2f(sc[0][e] - next);
      const float p1 = sc[1][e] == -INFINITY ? 0.f : exp2f(sc[1][e] - next);
      float sum = p0 + p1;
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) sum += __shfl_xor(sum, off);
      l[e] = l[e] * scale + sum;
      m[e] = next;
#pragma unroll
      for (int i = 0; i < kTiles; ++i) o[i][e] *= scale;
      const int r = hipdnn_wmma_acc_row(pair, e);
      my_probs[r * kPStride + col] = _Float16(p0);
      my_probs[r * kPStride + 16 + col] = _Float16(p1);
    }
    if constexpr (kLean) {
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const frag_t pa = *reinterpret_cast<const frag_t *>(
          &my_probs[col * kPStride + step * 16 + hipdnn_wmma_k_off(pair)]);
      // Stage V^T for 16 keys x 64 dims at a time: lane (kp, dq) moves two
      // keys x 16 dims; positions past the causal end are clamped (P = 0).
      const int k0 = int(min(kb + unsigned(step * 16 + 2 * kp), key_last));
      const int k1 = int(min(kb + unsigned(step * 16 + 2 * kp + 1), key_last));
      const __half *v0 = a.v + key_row(k0) + wave * kSlice + dq * 16;
      const __half *v1 = a.v + key_row(k1) + wave * kSlice + dq * 16;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        half8_t r0[2], r1[2];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          r0[c] = *reinterpret_cast<const half8_t *>(v0 + half * 64 + c * 8);
          r1[c] = *reinterpret_cast<const half8_t *>(v1 + half * 64 + c * 8);
        }
        wave_sync();  // previous fragment reads precede the overwrite
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
            half2_t pairv = {r0[c][j], r1[c][j]};
            *reinterpret_cast<half2_t *>(&my_values[(dq * 16 + c * 8 + j) * kVStride + 2 * kp]) = pairv;
          }
        wave_sync();
#pragma unroll
        for (int i = 0; i < kTiles / 2; ++i) {
          const frag_t vb = *reinterpret_cast<const frag_t *>(
              &my_values[(i * 16 + col) * kVStride + hipdnn_wmma_k_off(pair)]);
          o[half * (kTiles / 2) + i] = HIPDNN_WMMA_F32_16X16X16_F16(pa, vb, o[half * (kTiles / 2) + i]);
        }
      }
    }
    } else {
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      // Stage V^T for 16 keys of this wave's D slice: lane (kp, dq) moves two
      // keys x 32 dims; positions past the causal end are clamped (P = 0).
      const int k0 = int(min(kb + unsigned(step * 16 + 2 * kp), key_last));
      const int k1 = int(min(kb + unsigned(step * 16 + 2 * kp + 1), key_last));
      const __half *v0 = a.v + key_row(k0) + wave * kSlice + dq * 32;
      const __half *v1 = a.v + key_row(k1) + wave * kSlice + dq * 32;
      half8_t r0[4], r1[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        r0[c] = *reinterpret_cast<const half8_t *>(v0 + c * 8);
        r1[c] = *reinterpret_cast<const half8_t *>(v1 + c * 8);
      }
      wave_sync();  // previous step's fragment reads precede the overwrite
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
          half2_t pairv = {r0[c][j], r1[c][j]};
          *reinterpret_cast<half2_t *>(&my_values[(dq * 32 + c * 8 + j) * kVStride + 2 * kp]) = pairv;
        }
      wave_sync();
      const frag_t pa = *reinterpret_cast<const frag_t *>(
          &my_probs[col * kPStride + step * 16 + hipdnn_wmma_k_off(pair)]);
#pragma unroll
      for (int i = 0; i < kTiles; ++i) {
        const frag_t vb = *reinterpret_cast<const frag_t *>(
            &my_values[(i * 16 + col) * kVStride + hipdnn_wmma_k_off(pair)]);
        o[i] = HIPDNN_WMMA_F32_16X16X16_F16(pa, vb, o[i]);
      }
    }
    }
    wave_sync();  // P fragments read before the next iteration rewrites them
  }

#pragma unroll
  for (int e = 0; e < 8; ++e) {
    int token = 0, head = 0, position = 0;
    if (!tile_row(a, hipdnn_wmma_acc_row(pair, e), group, kv, q_begin, q_len, past, tok0,
                  token, head, position))
      continue;
    const size_t row = size_t(token) * a.heads + head;
    if (a.splits == 1) {
      const float inv = 1.f / l[e];
      __half *out = a.o + row * kD + wave * kSlice + col;
#pragma unroll
      for (int i = 0; i < kTiles; ++i) out[i * 16] = __float2half(o[i][e] * inv);
    } else {
      float *partial = a.partials + (row * a.splits + blockIdx.z) * (kD + 2);
      if (wave == 0 && col == 0) { partial[0] = m[e]; partial[1] = l[e]; }
      if (m[e] != -INFINITY) {
#pragma unroll
        for (int i = 0; i < kTiles; ++i) partial[2 + wave * kSlice + i * 16 + col] = o[i][e];
      }
    }
  }
#else
  __builtin_trap();
#endif
}

// Merges the key-range partials of one (token, head) row. Every split wrote
// its header; empty ranges carry m = -inf and no accumulators.
__global__ void __launch_bounds__(kThreads)
    wide_reduce(Args a) {
  if (*a.status) return;
  const size_t row = blockIdx.x;
  if (row >= size_t(a.tokens) * a.heads) return;
  const float *base = a.partials + row * a.splits * (kD + 2);
  float top = -INFINITY;
  for (int s = 0; s < a.splits; ++s) top = fmaxf(top, base[size_t(s) * (kD + 2)]);
  float denom = 0.f;
  for (int s = 0; s < a.splits; ++s) {
    const float ms = base[size_t(s) * (kD + 2)];
    if (ms != -INFINITY) denom += exp2f(ms - top) * base[size_t(s) * (kD + 2) + 1];
  }
  for (int d = threadIdx.x; d < kD; d += blockDim.x) {
    float sum = 0.f;
    for (int s = 0; s < a.splits; ++s) {
      const float ms = base[size_t(s) * (kD + 2)];
      if (ms != -INFINITY) sum += exp2f(ms - top) * base[size_t(s) * (kD + 2) + 2 + d];
    }
    a.o[row * kD + d] = __float2half(sum / denom);
  }
}

// Launches attention after the caller's guarded append. Returns false when
// the shape/device is outside this path so the scalar fallback runs instead.
inline bool launch(hipStream_t stream, const hip_paged_attention_f16_desc &d,
                   const int32_t *status, float *partials, int *rc) {
  if (!shape_eligible(d) || !device_supported()) return false;
  const Geometry g = geometry(d);
  if (g.splits > 1 && !partials) return false;
  int shift = 0;
  while ((1 << shift) < d.page_size) ++shift;
  Args a{};
  a.q = static_cast<const __half *>(d.q);
  a.k = static_cast<const __half *>(d.k_pool);
  a.v = static_cast<const __half *>(d.v_pool);
  a.o = static_cast<__half *>(d.o);
  a.partials = partials;
  a.cum = d.cum; a.past = d.past_seqlens; a.table = d.block_table; a.status = status;
  a.batch = d.batch; a.tokens = d.tokens; a.heads = d.num_heads; a.kv_heads = d.kv_num_heads;
  a.page_shift = shift; a.page_size = d.page_size; a.columns = d.table_columns;
  a.hpg = g.hpg; a.hpr = g.hpr; a.tpt = g.tpt; a.groups = g.groups; a.splits = g.splits;
  const float scale = d.scale == 0 ? 1.0f / std::sqrt(float(kD)) : d.scale;
  a.scale_log2 = scale * 1.4426950408889634f;
  auto kernel = g.splits == 1 ? wide_attention<true> : wide_attention<false>;
  hipLaunchKernelGGL(kernel,
                     dim3(unsigned(g.tiles), unsigned(d.kv_num_heads * g.groups), unsigned(g.splits)),
                     dim3(kThreads), 0, stream, a);
  if (hipGetLastError() != hipSuccess) { *rc = HIP_PAGED_ATTENTION_HIP_ERROR; return true; }
  if (g.splits > 1) {
    hipLaunchKernelGGL(wide_reduce, dim3(unsigned(size_t(d.tokens) * d.num_heads)),
                       dim3(kThreads), 0, stream, a);
    if (hipGetLastError() != hipSuccess) { *rc = HIP_PAGED_ATTENTION_HIP_ERROR; return true; }
  }
  *rc = HIP_PAGED_ATTENTION_SUCCESS;
  return true;
}
}  // namespace paged_attention_wide
