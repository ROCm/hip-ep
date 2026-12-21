/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

#include "hip_custom_kernels.h"

// fp32 GEMV out[n] = a[K] . B[n, :] with B row-major [N, K] (K contiguous),
// the transposed-B MatMul of one decode row (an MoE router's f32 gate).
//
// One workgroup per output: its threads stride over the row, each wave sums
// its lanes by shuffles and the waves meet in LDS. With K a multiple of four
// and both operands 16-byte aligned, every row is read as float4.
static constexpr int kThreads = 256;

template <bool kVec4>
__global__ void __launch_bounds__(kThreads)
    gemv_f32_nk_kernel(const float *__restrict__ a,
                       const float *__restrict__ B, float *__restrict__ out,
                       int K) {
  const int n = blockIdx.x;
  const float *row = B + static_cast<size_t>(n) * K;
  float sum = 0.0f;
  if constexpr (kVec4) {
    const float4 *row4 = reinterpret_cast<const float4 *>(row);
    const float4 *a4 = reinterpret_cast<const float4 *>(a);
    for (int k = threadIdx.x; k < K / 4; k += kThreads) {
      const float4 w = row4[k];
      const float4 x = a4[k];
      sum += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
    }
  } else {
    for (int k = threadIdx.x; k < K; k += kThreads)
      sum += row[k] * a[k];
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    sum += __shfl_xor(sum, offset);

  __shared__ float waveSums[kThreads / 32];
  if (threadIdx.x % warpSize == 0)
    waveSums[threadIdx.x / warpSize] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < kThreads / warpSize; ++w)
      total += waveSums[w];
    out[n] = total;
  }
}

extern "C" int hip_gemv_f32_nk(void *stream, const void *a, const void *B,
                               void *out, int64_t K, int64_t N) {
  if (K <= 0 || N <= 0 || K > INT32_MAX || N > INT32_MAX) {
    fprintf(stderr,
            "[custom_kernels] hip_gemv_f32_nk: unsupported K=%lld N=%lld\n",
            (long long)K, (long long)N);
    return -1;
  }
  hipStream_t s = static_cast<hipStream_t>(stream);
  const auto *pa = static_cast<const float *>(a);
  const auto *pB = static_cast<const float *>(B);
  auto *po = static_cast<float *>(out);
  const bool vec4 =
      K % 4 == 0 &&
      ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(B)) %
       16) == 0;
  const dim3 grid(static_cast<unsigned>(N));
  (void)hipGetLastError();
  if (vec4)
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_f32_nk_kernel<true>), grid,
                       dim3(kThreads), 0, s, pa, pB, po, static_cast<int>(K));
  else
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_f32_nk_kernel<false>), grid,
                       dim3(kThreads), 0, s, pa, pB, po, static_cast<int>(K));
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_gemv_f32_nk failed: %s\n",
            hipGetErrorString(e));
    return static_cast<int>(e);
  }
  return 0;
}

// fp32 GEMV out[N] = a[K] . B[K, N] with B row-major (N contiguous): the
// untransposed one-row MatMul (GLM-4.7-Flash's router gate, K=2048, N=64).
//
// The layout of hip_gemv_f16_kn with 4-float vectors: each workgroup owns
// LANES_N * 4 columns over all of K, LANES_N lanes each load one float4 of a
// row and kThreads / LANES_N row groups stride over K. The row groups of a
// wave meet by shuffles, then the waves in LDS. A router's output is narrow,
// so the tiles are too: at N=64 sixteen workgroups of four columns each keep
// more loads in flight than four of sixteen, and the 256-byte rows they
// share are fetched from DRAM once.
static constexpr int kVecKn = 4;

template <int LANES_N>
__global__ void __launch_bounds__(kThreads)
    gemv_f32_kn_kernel(const float *__restrict__ a,
                       const float *__restrict__ B, float *__restrict__ out,
                       int K, int N) {
  static_assert(LANES_N <= 32, "a wave holds whole rows");
  constexpr int kRows = kThreads / LANES_N;
  constexpr int kCols = kVecKn * LANES_N;
  __shared__ float red[kThreads / 32 * kCols];
  const int ln = threadIdx.x % LANES_N;
  const int rg = threadIdx.x / LANES_N;
  const int col = (blockIdx.x * LANES_N + ln) * kVecKn;

  float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
  if (col < N) {
#pragma unroll 4
    for (int k = rg; k < K; k += kRows) {
      const float av = a[k];
      const float4 w = *reinterpret_cast<const float4 *>(
          B + static_cast<size_t>(k) * N + col);
      acc.x += av * w.x;
      acc.y += av * w.y;
      acc.z += av * w.z;
      acc.w += av * w.w;
    }
  }
  for (int offset = warpSize / 2; offset >= LANES_N; offset >>= 1) {
    acc.x += __shfl_xor(acc.x, offset);
    acc.y += __shfl_xor(acc.y, offset);
    acc.z += __shfl_xor(acc.z, offset);
    acc.w += __shfl_xor(acc.w, offset);
  }
  const int wave = threadIdx.x / warpSize;
  if (threadIdx.x % warpSize < LANES_N) {
    float *r = red + wave * kCols + ln * kVecKn;
    r[0] = acc.x;
    r[1] = acc.y;
    r[2] = acc.z;
    r[3] = acc.w;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kCols; i += kThreads) {
    float s = 0.0f;
    for (int w = 0; w < kThreads / warpSize; w++)
      s += red[w * kCols + i];
    const int c = blockIdx.x * kCols + i;
    if (c < N)
      out[c] = s;
  }
}

template <int LANES_N>
static void launch_gemv_f32_kn(hipStream_t s, const float *a, const float *B,
                               float *out, int64_t K, int64_t N) {
  constexpr int kCols = kVecKn * LANES_N;
  const unsigned grid = static_cast<unsigned>((N + kCols - 1) / kCols);
  hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_f32_kn_kernel<LANES_N>), dim3(grid),
                     dim3(kThreads), 0, s, a, B, out, static_cast<int>(K),
                     static_cast<int>(N));
}

extern "C" int hip_gemv_f32_kn(void *stream, const void *a, const void *B,
                               void *out, int64_t K, int64_t N) {
  if (K <= 0 || N <= 0 || K > INT32_MAX || N > INT32_MAX || N % kVecKn != 0 ||
      reinterpret_cast<uintptr_t>(B) % 16 != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_gemv_f32_kn: unsupported K=%lld N=%lld (N "
            "must be a multiple of %d, B 16-byte aligned)\n",
            (long long)K, (long long)N, kVecKn);
    return -1;
  }
  hipStream_t s = static_cast<hipStream_t>(stream);
  const auto *pa = static_cast<const float *>(a);
  const auto *pB = static_cast<const float *>(B);
  auto *po = static_cast<float *>(out);
  (void)hipGetLastError();
  if (N <= 64)
    launch_gemv_f32_kn<1>(s, pa, pB, po, K, N);
  else if (N <= 256)
    launch_gemv_f32_kn<2>(s, pa, pB, po, K, N);
  else if (N <= 1024)
    launch_gemv_f32_kn<8>(s, pa, pB, po, K, N);
  else
    launch_gemv_f32_kn<32>(s, pa, pB, po, K, N);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_gemv_f32_kn failed: %s\n",
            hipGetErrorString(e));
    return static_cast<int>(e);
  }
  return 0;
}
