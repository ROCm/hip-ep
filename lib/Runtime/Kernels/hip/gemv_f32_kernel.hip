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
