/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
namespace {
constexpr int width = 1024, threads = 256;
constexpr float epsilon = 1.e-6f;
__device__ __forceinline__ float multiply_f32(float a, float b) {
    float product;
    asm volatile("v_mul_f32 %0, %1, %2" : "=v"(product) : "v"(a), "v"(b));
    return product;
}

__global__ void residual_rms(const __half *lhs, const __half *rhs, const float *scale,
                             __half *residual, __half *normalized, int64_t active_rows) {
    const int64_t row = blockIdx.x;
    if (row >= active_rows) return;
    const int64_t offset = row * width;
    __shared__ float sum[threads];
    __shared__ float inverse;
    float values[width / threads];
    float partial = 0.0f;
#pragma unroll
    for (int tile = 0; tile < width / threads; ++tile) {
        const auto i = offset + threadIdx.x + tile * threads;
        const float a = __half2float(lhs[i]), b = __half2float(rhs[i]);
        float added;
        asm volatile("v_add_f32 %0, %1, %2" : "=v"(added) : "v"(a), "v"(b));
        const __half rounded = __float2half(added);
        residual[i] = rounded;
        values[tile] = __half2float(rounded);
        // A half value's square is exactly representable in FP32. Keep the
        // same per-thread iteration order as the original scalar RMS.
        partial += values[tile] * values[tile];
    }
    sum[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sum[threadIdx.x] += sum[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) inverse = rsqrtf(sum[0] / static_cast<float>(width) + epsilon);
    __syncthreads();
#pragma unroll
    for (int tile = 0; tile < width / threads; ++tile) {
        const auto i = threadIdx.x + tile * threads;
        const float scaled = multiply_f32(multiply_f32(values[tile], inverse), scale[i]);
        normalized[offset + i] = __float2half(scaled);
    }
}


bool overlap(const void *a, size_t an, const void *b, size_t bn) {
  const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
  return x <= y ? y - x < an : x - y < bn;
}
}
extern "C" int hipdnn_ep_residual_rms_dual_f16(void *stream, const void *lhs, const void *rhs,
    const void *scale, void *residual, void *normalized, int64_t tokenRows) {
  if ((tokenRows <= 0 || tokenRows > 65536) || !stream || !lhs || !rhs || !scale ||
      !residual || !normalized)
    return 1;
  for (const void *p : {lhs, rhs, static_cast<const void *>(residual), static_cast<const void *>(normalized)})
    if (reinterpret_cast<uintptr_t>(p) % alignof(__half))
      return 1;
  if (reinterpret_cast<uintptr_t>(scale) % alignof(float))
    return 1;
  const size_t rows = tokenRows, bytes = rows * width * sizeof(__half);
  const size_t scaleBytes = width * sizeof(float);
  if (overlap(residual, bytes, normalized, bytes) ||
      overlap(residual, bytes, lhs, bytes) || overlap(residual, bytes, rhs, bytes) ||
      overlap(residual, bytes, scale, scaleBytes) || overlap(normalized, bytes, scale, scaleBytes) ||
      (lhs != normalized && overlap(lhs, bytes, normalized, bytes)) ||
      (rhs != normalized && overlap(rhs, bytes, normalized, bytes)))
    return 1;
  hipLaunchKernelGGL(residual_rms, static_cast<unsigned>(rows), threads, 0,
      static_cast<hipStream_t>(stream), static_cast<const __half *>(lhs), static_cast<const __half *>(rhs),
      static_cast<const float *>(scale), static_cast<__half *>(residual),
      static_cast<__half *>(normalized), rows);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}
