/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/* The per-call affine term of a prepared GGML Q4_K weight; the contract is in
 * hip_custom_kernels.h (hip_matmul_nbits_affine_prologue / _epilogue).
 *
 * A prepared Q4_K weight is B (codes) and S16 (FP16 scales) for the unchanged
 * hip_matmul_nbits bits=4 product with the default zero point 8, plus one
 * 16-byte record per superblock (the source header). With
 * C_g = -(dmin * mn_g) + 8 * S16_g,
 *
 *   Y[m, n] = sum_k A16 * S16 (q - 8)        (hip_matmul_nbits -> y16)
 *           + sum_g C[n, g] * asum[m, g]     (this file)
 *
 * The F32 adapter already casts A to FP16 before the product and Y back to
 * FP32 after it; the prologue and epilogue take those two launches over, so
 * the affine term adds work to them but no launch.
 *
 * Prologue. A flat map over M * K (K is a multiple of 32, so a 32-value group
 * never straddles rows and asum is flat [M * K / 32]). Each 32-lane slice of a
 * wave takes 64 consecutive float4: lane l reads float4 l and 32 + l, so every
 * load instruction reads 512 contiguous bytes and every A16 store writes 256.
 * A group is the float4 of 8 adjacent lanes; its sum is ((x + y) + (z + w))
 * per lane, then an xor-shuffle tree over the 8 lanes: a fixed order, so the
 * result does not depend on scheduling. A16 uses round to nearest, as
 * hip_cast. No LDS, no barrier.
 *
 * Epilogue. A team of 8 lanes owns output column n of a TM-row tile; lane j
 * reads the column's records j, j + 8, ..., so a team reads 128 contiguous
 * bytes per load instruction and a wave four such spans. Per record it decodes
 * the 8 (sc, mn) codes, forms C_g with the converter's S16 rule
 * (q4k_group_affine), and accumulates C . asum for each row of the tile; the
 * 8 lanes' sums are combined by an xor-shuffle tree (fixed order). Lane t of a
 * team then writes row t (TM = 8) or lane 0 the only row (TM = 1, decode). A
 * column whose S16 is not finite (|d * sc| beyond FP16, or non-finite d) is
 * recomputed from the source equation and the fp32 A instead (groups
 * distributed over the team, same fixed reduction); that path is for
 * pathological metadata only. Rows beyond 65535 tiles are covered by a
 * grid-stride loop. No LDS, no barrier. */

#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include "matmul_nbits_ggml_formats.h"

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kSlice = 32;           // lanes per xor-shuffle slice
constexpr int kGroupLanes = 8;       // float4 lanes of one 32-value group
constexpr int kTeam = 8;             // lanes per output column (epilogue)
constexpr int kColumnsPerBlock = kThreads / kTeam;
constexpr int kGroupsPerRecord = ggml_prep::kQ4_KGroups;
constexpr unsigned kMaxGridY = 65535;

typedef float F32x4 __attribute__((ext_vector_type(4)));
typedef F32x4 F32x4Dword __attribute__((aligned(4)));
typedef uint32_t U32x4 __attribute__((ext_vector_type(4)));
typedef U32x4 U32x4Dword __attribute__((aligned(4)));
typedef uint32_t U32x2 __attribute__((ext_vector_type(2)));
typedef U32x2 U32x2Dword __attribute__((aligned(4)));

// Sum over the 8 lanes of an aligned group of 8 (xor tree; every lane gets
// the same, fixed-order result).
__device__ __forceinline__ float sum8(float v) {
  v += __shfl_xor(v, 1, kSlice);
  v += __shfl_xor(v, 2, kSlice);
  v += __shfl_xor(v, 4, kSlice);
  return v;
}

__device__ __forceinline__ int any8(int v) {
  v |= __shfl_xor(v, 1, kSlice);
  v |= __shfl_xor(v, 2, kSlice);
  v |= __shfl_xor(v, 4, kSlice);
  return v;
}

/* num_float4 = M * K / 4, a multiple of 8. Every lane runs the shuffles. */
__global__ __launch_bounds__(kThreads) void affine_prologue_kernel(
    const float* __restrict__ a, unsigned char* __restrict__ a16,
    float* __restrict__ asum, uint64_t num_float4) {
  const uint32_t lane = threadIdx.x & (kSlice - 1);
  const uint64_t slice =
      static_cast<uint64_t>(blockIdx.x) * (kThreads / kSlice) +
      threadIdx.x / kSlice;
  const uint64_t base = slice * (2 * kSlice);
  F32x4 v[2];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint64_t idx = base + c * kSlice + lane;
    v[c] = idx < num_float4
               ? *reinterpret_cast<const F32x4Dword*>(a + 4 * idx)
               : F32x4{0.f, 0.f, 0.f, 0.f};
  }
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint64_t idx = base + c * kSlice + lane;
    const bool valid = idx < num_float4;
    if (valid) {
      U32x2 h;
      h.x = ggml_prep::float_to_half_bits_rn(v[c].x) |
            (uint32_t(ggml_prep::float_to_half_bits_rn(v[c].y)) << 16);
      h.y = ggml_prep::float_to_half_bits_rn(v[c].z) |
            (uint32_t(ggml_prep::float_to_half_bits_rn(v[c].w)) << 16);
      *reinterpret_cast<U32x2Dword*>(a16 + 8 * idx) = h;
    }
    const float s = sum8((v[c].x + v[c].y) + (v[c].z + v[c].w));
    if (valid && (lane & (kGroupLanes - 1)) == 0)
      asum[idx / kGroupLanes] = s;
  }
}

__device__ __forceinline__ ggml_prep::Q4KHeader load_record(
    const unsigned char* __restrict__ affine, uint64_t record) {
  const U32x4 r =
      *reinterpret_cast<const U32x4Dword*>(affine + record * 16);
  return ggml_prep::q4k_header(r.x, r.y, r.z, r.w);
}

/* Exact column: sum_k A[m, k] * w(n, k) for the tile's rows, w from the
 * source equation; lane j of the team takes groups j, j + 8, ... . */
template <int TM>
__device__ __forceinline__ void exact_column(
    const unsigned char* __restrict__ b, const unsigned char* __restrict__ affine,
    const float* __restrict__ a, uint64_t n, uint64_t m0, uint64_t M,
    uint64_t K, uint32_t j, float* exact) {
  const uint64_t groups = K / 32;
  const uint64_t records = K / ggml_prep::kQ4_KBlockElems;
#pragma unroll
  for (int t = 0; t < TM; ++t)
    exact[t] = 0.f;
  for (uint64_t g = j; g < groups; g += kTeam) {
    const U32x4 r = *reinterpret_cast<const U32x4Dword*>(
        affine + (n * records + g / kGroupsPerRecord) * 16);
    uint32_t sc, mn;
    ggml_prep::q4k_scale_min_words(static_cast<uint32_t>(g % kGroupsPerRecord),
                                   r.y, r.z, r.w, &sc, &mn);
    // dequantize_row_q4_K: d1 = d * sc, m1 = dmin * mn, w = d1 * q - m1.
    const float d1 =
        ggml_prep::half_bits_to_float(static_cast<uint16_t>(r.x & 0xFFFFu)) *
        static_cast<float>(sc);
    const float m1 =
        ggml_prep::half_bits_to_float(static_cast<uint16_t>(r.x >> 16)) *
        static_cast<float>(mn);
    const unsigned char* codes = b + (n * groups + g) * 16;
    for (int i = 0; i < 16; ++i) {
      const uint32_t byte = codes[i];
      const float w0 = d1 * static_cast<float>(byte & 0xFu) - m1;
      const float w1 = d1 * static_cast<float>(byte >> 4) - m1;
#pragma unroll
      for (int t = 0; t < TM; ++t) {
        if (m0 + t < M) {
          const float* row = a + (m0 + t) * K + g * 32 + 2 * i;
          exact[t] += row[0] * w0;
          exact[t] += row[1] * w1;
        }
      }
    }
  }
}

template <int TM>
__global__ __launch_bounds__(kThreads) void affine_epilogue_kernel(
    const uint16_t* __restrict__ y16, const unsigned char* __restrict__ b,
    const unsigned char* __restrict__ affine, const float* __restrict__ a,
    const float* __restrict__ asum, float* __restrict__ out, uint64_t M,
    uint64_t N, uint64_t K) {
  const uint32_t j = threadIdx.x & (kTeam - 1);
  const uint64_t n =
      static_cast<uint64_t>(blockIdx.x) * kColumnsPerBlock + threadIdx.x / kTeam;
  const bool column = n < N;
  const uint64_t records = K / ggml_prep::kQ4_KBlockElems;
  const uint64_t groups = K / 32;
  for (uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * TM; m0 < M;
       m0 += static_cast<uint64_t>(gridDim.y) * TM) {
    float acc[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t)
      acc[t] = 0.f;
    int bad = 0;
    if (column) {
      for (uint64_t r = j; r < records; r += kTeam) {
        const ggml_prep::Q4KHeader h = load_record(affine, n * records + r);
        float c[kGroupsPerRecord];
#pragma unroll
        for (int g = 0; g < kGroupsPerRecord; ++g) {
          const ggml_prep::Q4KGroupAffine ga = ggml_prep::q4k_group_affine(h, g);
          bad |= !ggml_prep::is_finite_float(ga.s16);
          c[g] = ga.c;
        }
#pragma unroll
        for (int t = 0; t < TM; ++t) {
          if (m0 + t < M) {
            const float* s = asum + (m0 + t) * groups + r * kGroupsPerRecord;
            const F32x4 s0 = *reinterpret_cast<const F32x4Dword*>(s);
            const F32x4 s1 = *reinterpret_cast<const F32x4Dword*>(s + 4);
            float p = acc[t];
            p = __builtin_fmaf(c[0], s0.x, p);
            p = __builtin_fmaf(c[1], s0.y, p);
            p = __builtin_fmaf(c[2], s0.z, p);
            p = __builtin_fmaf(c[3], s0.w, p);
            p = __builtin_fmaf(c[4], s1.x, p);
            p = __builtin_fmaf(c[5], s1.y, p);
            p = __builtin_fmaf(c[6], s1.z, p);
            p = __builtin_fmaf(c[7], s1.w, p);
            acc[t] = p;
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < TM; ++t)
      acc[t] = sum8(acc[t]);
    bad = any8(bad);
    if (bad && column) {  // team-uniform: the shuffles' partners are active
      float exact[TM];
      exact_column<TM>(b, affine, a, n, m0, M, K, j, exact);
#pragma unroll
      for (int t = 0; t < TM; ++t)
        acc[t] = sum8(exact[t]);
    }
    if (column) {
      float v = acc[0];
#pragma unroll
      for (int t = 1; t < TM; ++t)
        if (static_cast<uint32_t>(t) == j)
          v = acc[t];
      const uint64_t m = m0 + j;
      if (j < static_cast<uint32_t>(TM) && m < M) {
        const uint64_t o = m * N + n;
        out[o] = bad ? v : ggml_prep::half_bits_to_float(y16[o]) + v;
      }
    }
  }
}

}  // namespace

extern "C" int hip_matmul_nbits_affine_prologue(void* stream, const float* A,
                                                void* A16, float* asum,
                                                int64_t M, int64_t K) {
  if (M < 0 || K < 0 || K % 32 != 0)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  if (M == 0 || K == 0)
    return HIP_MATMUL_NBITS_PREPACK_SUCCESS;
  if (!A || !A16 || !asum || (reinterpret_cast<uintptr_t>(A) & 3) ||
      (reinterpret_cast<uintptr_t>(A16) & 3) ||
      (reinterpret_cast<uintptr_t>(asum) & 3))
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  const uint64_t elems = static_cast<uint64_t>(M) * static_cast<uint64_t>(K);
  if (static_cast<uint64_t>(M) > UINT64_MAX / static_cast<uint64_t>(K))
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  const uint64_t num_float4 = elems / 4;
  constexpr uint64_t kPerBlock = (kThreads / kSlice) * 2 * kSlice;
  const uint64_t grid = (num_float4 + kPerBlock - 1) / kPerBlock;
  if (grid > 0x7FFFFFFFu)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  (void)hipGetLastError();
  hipLaunchKernelGGL(affine_prologue_kernel, dim3(static_cast<unsigned>(grid)),
                     dim3(kThreads), 0, static_cast<hipStream_t>(stream), A,
                     static_cast<unsigned char*>(A16), asum, num_float4);
  return hipGetLastError() == hipSuccess ? HIP_MATMUL_NBITS_PREPACK_SUCCESS
                                         : HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
}

extern "C" int hip_matmul_nbits_affine_epilogue(
    void* stream, int format, const void* y16, const void* B,
    const void* affine, const float* A, const float* asum, float* out,
    int64_t M, int64_t N, int64_t K) {
  if (format != HIP_MATMUL_NBITS_SRC_GGML_Q4_K || M < 0 || N < 0 || K < 0 ||
      K % ggml_prep::kQ4_KBlockElems != 0)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  if (M == 0 || N == 0 || K == 0)
    return HIP_MATMUL_NBITS_PREPACK_SUCCESS;
  if (!y16 || !B || !affine || !A || !asum || !out ||
      (reinterpret_cast<uintptr_t>(y16) & 1) ||
      (reinterpret_cast<uintptr_t>(affine) & 3) ||
      (reinterpret_cast<uintptr_t>(A) & 3) ||
      (reinterpret_cast<uintptr_t>(asum) & 3) ||
      (reinterpret_cast<uintptr_t>(out) & 3))
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  const uint64_t gx = (static_cast<uint64_t>(N) + kColumnsPerBlock - 1) /
                      kColumnsPerBlock;
  if (gx > 0x7FFFFFFFu)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  const int tm = M == 1 ? 1 : 8;
  uint64_t gy = (static_cast<uint64_t>(M) + tm - 1) / tm;
  if (gy > kMaxGridY)
    gy = kMaxGridY;
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  const auto* y = static_cast<const uint16_t*>(y16);
  const auto* bb = static_cast<const unsigned char*>(B);
  const auto* rec = static_cast<const unsigned char*>(affine);
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  if (tm == 1)
    hipLaunchKernelGGL(affine_epilogue_kernel<1>, grid, dim3(kThreads), 0, s,
                       y, bb, rec, A, asum, out, static_cast<uint64_t>(M),
                       static_cast<uint64_t>(N), static_cast<uint64_t>(K));
  else
    hipLaunchKernelGGL(affine_epilogue_kernel<8>, grid, dim3(kThreads), 0, s,
                       y, bb, rec, A, asum, out, static_cast<uint64_t>(M),
                       static_cast<uint64_t>(N), static_cast<uint64_t>(K));
  return hipGetLastError() == hipSuccess ? HIP_MATMUL_NBITS_PREPACK_SUCCESS
                                         : HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
}
