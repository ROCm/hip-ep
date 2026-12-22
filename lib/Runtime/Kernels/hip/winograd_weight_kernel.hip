/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- winograd_weight_kernel.hip - Winograd F(2,3) filter layout ---------===//
//
// Rewrites a [K, C, 3, 3] fp16 conv filter into the store that the Winograd
// F(2x2, 3x3) conv kernel reads (hip/winograd/winograd_f23_wmma.h):
//   full_transform = 0: T = G g, 4 rows x 3 columns; the kernel applies G^T.
//   full_transform = 1: the raw g, 3 x 3; the kernel applies both.
// G has rows [1, 0, 0], [1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [0, 0, 1].
// The store is blocked by 16 K x 16 C, [Kp/16, Cp/16, rows * 3, 16 k, 16 c]
// with Kp, Cp the K, C rounded up to 16 and the padding zero, so the kernel's
// step over one C block of one K block reads rows * 3 * 512 contiguous bytes.
//
// The filter is a model constant, so the runtime runs this once per op state.
//===----------------------------------------------------------------------===//

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "hip_custom_kernels.h"

namespace {

// One thread per (k, c) of the padded Kp x Cp.
__global__ void winograd_f23_weight_kernel(const __half* __restrict__ g,
                                           __half* __restrict__ u, int64_t k_n,
                                           int64_t c_n, int full_transform) {
  const int64_t kp = (k_n + 15) / 16 * 16;
  const int64_t cp = (c_n + 15) / 16 * 16;
  const int64_t rows3 = full_transform ? 9 : 12;
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  // The slack after the store (HIP_WINOGRAD_FILTER_SLACK_BYTES) is zeroed so
  // that every byte the descriptor covers is finite.
  if (idx < HIP_WINOGRAD_FILTER_SLACK_BYTES / 2)
    u[rows3 * kp * cp + idx] = __float2half(0.0f);
  if (idx >= kp * cp)
    return;
  const int64_t k = idx / cp, c = idx % cp;
  float w[3][3] = {};
  if (k < k_n && c < c_n) {
    const __half* src = g + (k * c_n + c) * 9;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        w[i][j] = __half2float(src[i * 3 + j]);
  }
  const int64_t base =
      ((k / 16) * (cp / 16) + c / 16) * rows3 * 256 + (k % 16) * 16 + c % 16;
  auto store = [&](int i, int j, float v) {
    u[base + (i * 3 + j) * 256] = __float2half(v);
  };
  // Computed in fp32 and rounded to half once. The scale keeps every stored
  // value, and every partial sum of the conv kernel's column transform, at
  // most the largest weight in magnitude; the T store's middle column is
  // halved for the same reason (the kernel adds it to 0.5 * (T0 + T2)).
  for (int j = 0; j < 3; ++j) {
    if (full_transform) {
      for (int i = 0; i < 3; ++i)
        store(i, j, HIP_WINOGRAD_FILTER_SCALE * w[i][j]);
    } else {
      const float s = HIP_WINOGRAD_FILTER_SCALE * (j == 1 ? 0.5f : 1.0f);
      store(0, j, s * w[0][j]);
      store(1, j, s * (0.5f * (w[0][j] + w[1][j] + w[2][j])));
      store(2, j, s * (0.5f * (w[0][j] - w[1][j] + w[2][j])));
      store(3, j, s * w[2][j]);
    }
  }
}

} // namespace

extern "C" int hip_winograd_f23_weight_transform_f16(void* stream,
                                                     const void* weights,
                                                     void* store, int64_t K,
                                                     int64_t C,
                                                     int full_transform) {
  if (!weights || !store || K <= 0 || C <= 0)
    return -1;
  const int64_t kc = (K + 15) / 16 * 16 * ((C + 15) / 16 * 16);
  constexpr int kThreads = 256;
  const int64_t blocks = (kc + kThreads - 1) / kThreads;
  (void)hipGetLastError();
  hipLaunchKernelGGL(winograd_f23_weight_kernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(kThreads), 0, static_cast<hipStream_t>(stream),
                     static_cast<const __half*>(weights),
                     static_cast<__half*>(store), K, C, full_transform);
  return hipGetLastError();
}
