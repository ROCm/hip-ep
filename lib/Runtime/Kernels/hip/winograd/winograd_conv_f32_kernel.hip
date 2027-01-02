/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- winograd_conv_f32_kernel.hip - fp32 Winograd F(2x2, 3x3) entry -----===//
//
// The filter transform, and the entry point of the conv:
// hip_winograd_f23_conv_f32 checks the shape, picks the block shape and
// launches the instance (winograd_conv_f32.hip). A slice without the instances
// (HIP_WINOGRAD_F32_NO_INSTANCES) returns -2.
//
//===----------------------------------------------------------------------===//

#include <hip/hip_runtime.h>

#include <cstdint>

#include "winograd_conv_f32.h"

namespace {

bool validKRows(int kRows) {
  return kRows == 0 || kRows == 32 || kRows == 64 || kRows == 80;
}

// Far past any filter that fits in memory; keeps the kernel's int arithmetic
// in range.
constexpr int64_t kMaxChannels = 1 << 20;

} // namespace

extern "C" int64_t hip_winograd_f23_store_bytes_f32(int64_t K, int64_t C,
                                                    int k_rows) {
  if (K <= 0 || C <= 0 || K > kMaxChannels || C > kMaxChannels ||
      !validKRows(k_rows))
    return -1;
  const int rows = k_rows ? k_rows : hip_winograd_f32_k_rows(K);
  return 16 * static_cast<int64_t>(sizeof(float)) *
         hip_winograd_f32_round_up(K, rows) * C;
}

namespace {

// The fp32 store of G g G^T, in the order in which the lanes of a work group
// copy it to LDS (a group computes kRows K rows, 16 per lane block):
//   [K / kRows][C][4][16 positions][kRows / 16][4]
// where the K row is block * kRows + lane block * 16 + (third index) * 4 +
// (last index). Rows past K are 0. One thread writes the 16 values of a
// (K row, c); the filter value is computed in fp64 and rounded once.
__global__ void winograd_f23_weight_f32_kernel(const float* __restrict__ g,
                                               float* __restrict__ u,
                                               int64_t K, int64_t C, int kRows,
                                               int64_t count) {
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (idx >= count)
    return;
  const int64_t k = idx / C, c = idx % C;
  const int laneBlocks = kRows / HIP_WINOGRAD_F32_LANE_ROWS;
  const int row = static_cast<int>(k % kRows);
  const int laneBlock = row / HIP_WINOGRAD_F32_LANE_ROWS;
  const int local = row % HIP_WINOGRAD_F32_LANE_ROWS;
  const int64_t base =
      ((k / kRows * C + c) * 4 + local / 4) * 16 * laneBlocks * 4;
  double t[4][3] = {};
  if (k < K) {
    const float* w = g + (k * C + c) * 9;
    for (int j = 0; j < 3; ++j) {
      const double a = w[j], b = w[3 + j], d = w[6 + j];
      t[0][j] = a;
      t[1][j] = 0.5 * (a + b + d);
      t[2][j] = 0.5 * (a - b + d);
      t[3][j] = d;
    }
  }
  for (int i = 0; i < 4; ++i) {
    const double a = t[i][0], b = t[i][1], d = t[i][2];
    const double v[4] = {a, 0.5 * (a + b + d), 0.5 * (a - b + d), d};
    for (int j = 0; j < 4; ++j)
      u[base + ((i * 4 + j) * laneBlocks + laneBlock) * 4 + local % 4] =
          static_cast<float>(v[j]);
  }
}

} // namespace

extern "C" int hip_winograd_f23_weight_transform_f32(void* stream,
                                                     const void* weights,
                                                     void* store, int64_t K,
                                                     int64_t C, int k_rows) {
  if (!weights || !store || hip_winograd_f23_store_bytes_f32(K, C, k_rows) < 0)
    return -1;
  const int rows = k_rows ? k_rows : hip_winograd_f32_k_rows(K);
  const int64_t count = hip_winograd_f32_round_up(K, rows) * C;
  constexpr int kThreads = 256;
  const int64_t blocks = (count + kThreads - 1) / kThreads;
  if (blocks * kThreads > INT64_C(0xffffffff))
    return -3;
  (void)hipGetLastError();
  hipLaunchKernelGGL(winograd_f23_weight_f32_kernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(kThreads), 0, static_cast<hipStream_t>(stream),
                     static_cast<const float*>(weights),
                     static_cast<float*>(store), K, C, rows, count);
  return hipGetLastError();
}

extern "C" int
hip_winograd_f23_conv_f32(void *stream, const void *x, const void *store,
                          const void *bias, const void *residual, void *y,
                          int64_t N, int64_t C, int64_t H, int64_t W, int64_t K,
                          int act, float alpha, float scale, float alpha2,
                          int k_rows, int block_width) {
  if (!x || !store || !y || N <= 0 || C <= 0 || H <= 0 || W <= 0 || K <= 0 ||
      !validKRows(k_rows) || block_width != 0 ||
      // The kernel loads the store as aligned 128-bit values.
      reinterpret_cast<uintptr_t>(store) % 16 != 0)
    return -1;
  // The kernel takes one image, whole 8-channel chunks and whole 2x2 tiles,
  // and loads rows of 4 values. It addresses 8 planes of the input with 32-bit
  // byte offsets.
  if (N != 1 || C % 8 != 0 || H % 2 != 0 || W % 2 != 0 || W < 4 ||
      C > kMaxChannels || K > kMaxChannels || H >= (INT64_C(1) << 27) ||
      W >= (INT64_C(1) << 27) || H * W >= (INT64_C(1) << 27))
    return -3;
#if HIP_WINOGRAD_F32_NO_INSTANCES
  (void)stream, (void)bias, (void)residual, (void)act, (void)alpha;
  (void)scale, (void)alpha2;
  return -2;
#else
  HipWinogradF32Args a;
  a.stream = stream;
  a.x = static_cast<const float *>(x);
  a.store = static_cast<const float *>(store);
  a.bias = static_cast<const float *>(bias);
  a.residual = static_cast<const float *>(residual);
  a.y = static_cast<float *>(y);
  a.c = static_cast<int>(C);
  a.h = static_cast<int>(H);
  a.w = static_cast<int>(W);
  a.k = static_cast<int>(K);
  a.kRows = k_rows ? k_rows : hip_winograd_f32_k_rows(K);
  a.alpha = act ? alpha : 1.0f;
  a.scale = scale;
  a.alpha2 = alpha2;
  return hip_winograd_f32_launch(a);
#endif
}
