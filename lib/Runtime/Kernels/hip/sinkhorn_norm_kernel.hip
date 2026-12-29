/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Fused FP16 4x4 alternating normalization. Each block owns one matrix and
 * performs the complete recurrence without writing intermediate tensors.
 */

#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

constexpr int kMatrixElements = 16;
constexpr int kMatrixSide = 4;

__device__ __forceinline__ float sinkhorn_reduce4(__half x0, __half x1,
                                                  __half x2, __half x3) {
  // Match hip_reduce_sum's small-row and short strided paths, which add
  // consecutive elements into a float accumulator before narrowing to FP16.
  float sum = __half2float(x0);
  sum += __half2float(x1);
  sum += __half2float(x2);
  sum += __half2float(x3);
  return sum;
}

__device__ __forceinline__ __half sinkhorn_add_f16(__half lhs, __half rhs) {
  return __float2half(__half2float(lhs) + __half2float(rhs));
}

__device__ __forceinline__ __half sinkhorn_div_f16(__half lhs, __half rhs) {
  return __float2half(__half2float(lhs) / __half2float(rhs));
}

__global__ void sinkhorn_norm_4x4_kernel(const __half *__restrict__ input,
                                         __half *__restrict__ output,
                                         int64_t matrix_count,
                                         int64_t iterations,
                                         uint16_t epsilon_bits) {
  const int64_t matrix = static_cast<int64_t>(blockIdx.x);
  if (matrix >= matrix_count || threadIdx.x != 0)
    return;

  const int64_t base = matrix * kMatrixElements;
  __half values[kMatrixElements];
  __half denominators[kMatrixSide];
  const __half epsilon = __ushort_as_half(epsilon_bits);

#pragma unroll
  for (int i = 0; i < kMatrixElements; ++i)
    values[i] = input[base + i];

  // The graph's first Add(epsilon) follows Softmax and precedes the first
  // normalization round.
#pragma unroll
  for (int i = 0; i < kMatrixElements; ++i)
    values[i] = sinkhorn_add_f16(values[i], epsilon);

  for (int64_t iteration = 0; iteration < iterations; ++iteration) {
    const bool reduce_rows = (iteration & 1) == 0;

#pragma unroll
    for (int group = 0; group < kMatrixSide; ++group) {
      float sum;
      if (reduce_rows) {
        sum = sinkhorn_reduce4(values[group], values[kMatrixSide + group],
                               values[2 * kMatrixSide + group],
                               values[3 * kMatrixSide + group]);
      } else {
        const int row = group * kMatrixSide;
        sum = sinkhorn_reduce4(values[row], values[row + 1], values[row + 2],
                               values[row + 3]);
      }
      const __half reduced = __float2half(sum);
      denominators[group] = sinkhorn_add_f16(reduced, epsilon);
    }

#pragma unroll
    for (int row = 0; row < kMatrixSide; ++row) {
#pragma unroll
      for (int column = 0; column < kMatrixSide; ++column) {
        const int index = row * kMatrixSide + column;
        const int denominatorIndex = reduce_rows ? column : row;
        values[index] =
            sinkhorn_div_f16(values[index], denominators[denominatorIndex]);
      }
    }
  }

#pragma unroll
  for (int i = 0; i < kMatrixElements; ++i)
    output[base + i] = values[i];
}

} // namespace

extern "C" int hip_sinkhorn_norm(void *stream, const void *input,
                                 void *output, int64_t matrix_count,
                                 int64_t iterations, uint16_t epsilon_bits) {
  if (matrix_count <= 0)
    return 0;
  if (!input || !output || iterations <= 0 || epsilon_bits == 0 ||
      (epsilon_bits & 0x8000u) != 0 ||
      (epsilon_bits & 0x7c00u) == 0x7c00u ||
      matrix_count > std::numeric_limits<int>::max()) {
    fprintf(stderr, "[custom_kernels] hip_sinkhorn_norm: invalid argument\n");
    return -1;
  }

  (void)hipGetLastError();
  hipLaunchKernelGGL(
      sinkhorn_norm_4x4_kernel, dim3(static_cast<unsigned>(matrix_count)),
      dim3(1), 0, static_cast<hipStream_t>(stream),
      static_cast<const __half *>(input), static_cast<__half *>(output),
      matrix_count, iterations, epsilon_bits);
  hipError_t error = hipGetLastError();
  if (error != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_sinkhorn_norm launch failed: %s\n",
            hipGetErrorString(error));
    return static_cast<int>(error);
  }
  return 0;
}
