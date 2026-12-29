/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Device helpers shared by the SparseAttentionIndexer and
 * PackedSparseAttentionIndexer kernels: wave reductions, split-half RoPE
 * angle fetch and the RMSNorm + RoPE of one 128-wide vector held by a wave.
 */

#pragma once

#include "hip_arch_compat.h"

#include <cstdint>
#include <hip/hip_runtime.h>

namespace {

constexpr int kD = 128;
constexpr int kMaxHeads = 8;
constexpr int kUniformSections = 4;

// Lane exchanges on the VALU: rowXor<M> reads lane ^ M within a 16-lane row
// (DPP row_xmask) and swapHalves reads lane ^ 16 (v_permlanex16). __shfl_xor
// lowers to ds_bpermute, an LDS round trip. Archs without these (the kernels
// only run on wave32 but must compile everywhere) keep __shfl_xor.
template <int M> __device__ __forceinline__ float rowXor(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
  static_assert(M > 0 && M < 16, "row_xmask stays within a 16-lane row");
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v),
                                         0x160 | M, 0xF, 0xF, false));
#else
  return __shfl_xor(v, M);
#endif
}

__device__ __forceinline__ float swapHalves(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
  // The inline-asm copy into the tied "old" operand keeps it out of a VOPD
  // pair (see v6_swap_halves in gqa_kernel.hip).
  const int x = __builtin_bit_cast(int, v);
  int old;
  asm("v_mov_b32 %0, %1" : "=v"(old) : "v"(x));
  return __builtin_bit_cast(
      float, __builtin_amdgcn_permlanex16(old, x, 0x76543210u, 0xfedcba98u,
                                          false, false));
#else
  return __shfl_xor(v, 16);
#endif
}

__device__ __forceinline__ float waveSum(float x) {
  x += swapHalves(x);
  x += rowXor<8>(x);
  x += rowXor<4>(x);
  x += rowXor<2>(x);
  x += rowXor<1>(x);
  return x;
}

// Orders one wave's LDS accesses across its lanes without a block barrier.
__device__ __forceinline__ void waveLdsSync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// Inclusive scan over the block; every thread must call it.
__device__ __forceinline__ int blockInclusiveScan(int v, int *wave_sums) {
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int y = __shfl_up(v, off);
    if (lane >= off) {
      v += y;
    }
  }
  if (lane == 31) {
    wave_sums[wave] = v;
  }
  __syncthreads();
  int add = 0;
  for (int w = 0; w < wave; ++w) {
    add += wave_sums[w];
  }
  __syncthreads();
  return v + add;
}

__device__ __forceinline__ int clampPos(int pos, int rows) {
  return pos < 0 ? 0 : (pos < rows ? pos : rows - 1);
}

typedef _Float16 half4_t __attribute__((ext_vector_type(4)));
typedef float float4_t __attribute__((ext_vector_type(4)));

// Channels 4 * lane .. 4 * lane + 3 of a 128-wide row; rows are 8-byte
// (fp16) or 16-byte (fp32) aligned.
__device__ __forceinline__ void load4(const _Float16 *p, float (&x)[4]) {
  const half4_t v = *reinterpret_cast<const half4_t *>(p);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = static_cast<float>(v[i]);
  }
}

__device__ __forceinline__ void load4(const float *p, float (&x)[4]) {
  const float4_t v = *reinterpret_cast<const float4_t *>(p);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = v[i];
  }
}

__device__ __forceinline__ void store4(float *p, const float (&x)[4]) {
  *reinterpret_cast<float4_t *>(p) = float4_t{x[0], x[1], x[2], x[3]};
}

// Split-half RoPE angles.
// - Without ids, cos / sin are [rows, width] tables, batch_stride apart per
//   batch (0 when shared).
// - With ids, they are [table_rows, width / 2] base tables. Frequency f of row
//   t in batch b is in MRoPE section section[f] and reads base row
//   ids[section[f] * section_stride + b * batch_stride + t].
// - With at most kUniformSections sections, section_bits also holds
//   section[f], in bits 2 * (f % 16) and 2 * (f % 16) + 1 of word f / 16. The
//   kernels read it from scalar registers.
template <typename T> struct Rope {
  const T *cos;
  const T *sin;
  const int64_t *ids;
  int64_t batch_stride;
  int64_t section_stride;
  int rows;
  int width;
  int table_rows;
  int sections;
  uint32_t section_bits[kD / 32];
  uint8_t section[kD / 2];
};

template <int M>
__device__ __forceinline__ void rowXor4(const float (&x)[4], float (&y)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    y[i] = rowXor<M>(x[i]);
  }
}

// Sets y[i] to the RoPE partner d ^ half of channel d = 4l + i < 2 * half that
// lane l holds. half is a power of two from 4 to 64, so the partner sits in
// lane l ^ (half / 4).
__device__ __forceinline__ void ropePartners(const float (&x)[4], int half,
                                             float (&y)[4]) {
  switch (half) {
  case 4:
    rowXor4<1>(x, y);
    break;
  case 8:
    rowXor4<2>(x, y);
    break;
  case 16:
    rowXor4<4>(x, y);
    break;
  case 32:
    rowXor4<8>(x, y);
    break;
  default:
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[i] = swapHalves(x[i]);
    }
  }
}

// Base-table row of gathered position p: a negative position wraps once, as
// ONNX Gather indices do.
__device__ __forceinline__ size_t ropeRow(int64_t p, int table_rows) {
  p = p < 0 ? p + table_rows : p;
  return static_cast<size_t>(p < 0 ? 0
                                   : (p < table_rows ? p : table_rows - 1));
}

// Angles of the channels 4l .. 4l + 3 that lane l holds, at row
// clamp(pos, 0, rows - 1); every lane of the wave passes the same pos.
// Channels past width read channel 0's angle and are left unrotated. With up
// to kUniformSections sections, the row's position in each section is a
// scalar load and lanes pick theirs, so the table loads wait on one round
// trip instead of a section-map / id / table chain per channel.
template <typename T>
__device__ __forceinline__ void ropeFetch(const Rope<T> &rope, int b, int pos,
                                          float (&c)[4], float (&s)[4]) {
  const int lane = threadIdx.x % 32;
  const int t = __builtin_amdgcn_readfirstlane(clampPos(pos, rope.rows));
  const int half = rope.width / 2;
  int d[4], f[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    d[i] = 4 * lane + i < rope.width ? 4 * lane + i : 0;
    f[i] = d[i] < half ? d[i] : d[i] - half;
  }
  size_t at[4];
  if (rope.ids == nullptr) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      at[i] = b * rope.batch_stride + static_cast<size_t>(t) * rope.width + d[i];
    }
  } else {
    const int64_t *ids = rope.ids + b * rope.batch_stride + t;
    if (rope.sections <= kUniformSections) {
      int64_t p[kUniformSections];
#pragma unroll
      for (int m = 0; m < kUniformSections; ++m) {
        p[m] = ids[(m < rope.sections ? m : 0) * rope.section_stride];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int w = f[i] / 16;
        uint32_t bits = rope.section_bits[0];
#pragma unroll
        for (int k = 1; k < kD / 32; ++k) {
          bits = w == k ? rope.section_bits[k] : bits;
        }
        const int m = (bits >> (2 * (f[i] % 16))) & 3;
        int64_t q = p[0];
#pragma unroll
        for (int k = 1; k < kUniformSections; ++k) {
          q = m == k ? p[k] : q;
        }
        at[i] = ropeRow(q, rope.table_rows) * half + f[i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        at[i] = ropeRow(ids[rope.section[f[i]] * rope.section_stride],
                        rope.table_rows) *
                    half +
                f[i];
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    c[i] = static_cast<float>(rope.cos[at[i]]);
    s[i] = static_cast<float>(rope.sin[at[i]]);
  }
}

// The norm weights of the channels lane l holds. Loaded ahead of the vector
// they scale, since loads complete in order.
template <typename T>
__device__ __forceinline__ void normWeight(const T *weight, float (&w)[4]) {
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    w[i] = static_cast<float>(weight[4 * lane + i]);
  }
}

// RMSNorm with weights w, then split-half RoPE with ropeFetch's angles on the
// first width channels of one 128-wide vector held by a wave, lane l owning
// channels 4l .. 4l + 3. Every lane of the wave must call it; lds is the
// wave's own kD floats.
__device__ __forceinline__ void normRope(float (&x)[4], const float (&w)[4],
                                         const float (&c)[4],
                                         const float (&s)[4], int width,
                                         float eps, float *lds) {
  const int lane = threadIdx.x % 32;
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    ss += x[i] * x[i];
  }
  ss = waveSum(ss);
  const float inv = rsqrtf(ss / static_cast<float>(kD) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = x[i] * inv * w[i];
  }
  const int half = width / 2;
  float paired[4];
  if (half >= 4 && (half & (half - 1)) == 0) {
    ropePartners(x, half, paired);
  } else {
    store4(lds + 4 * lane, x);
    waveLdsSync();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = 4 * lane + i;
      paired[i] = d < half ? lds[d + half] : lds[d - half];
    }
    waveLdsSync();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = 4 * lane + i;
    const float r = x[i] * c[i] + (d < half ? -paired[i] : paired[i]) * s[i];
    x[i] = d < width ? r : x[i];
  }
}

} // namespace
