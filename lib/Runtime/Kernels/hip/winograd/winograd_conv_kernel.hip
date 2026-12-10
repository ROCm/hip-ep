/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- winograd_conv_kernel.hip - AOT Winograd F(2x2, 3x3) conv entry -----===//
//
// hip_winograd_f23_conv_f16 picks the compiled instance for a configuration
// and launches it. The instances live in winograd_conv_nw<waves>.hip; which
// configurations exist is the instance list there, and the compiler only
// assigns configurations from that list (chooseWinogradConfig in
// lib/Compiler/WinogradKernel.cpp).
//
//===----------------------------------------------------------------------===//

#include <hip/hip_runtime.h>

#include <cstdint>

#include "hip_custom_kernels.h"
#include "winograd_conv.h"

extern "C" int hip_winograd_f23_conv_f16(void *stream, const void *x,
                                         const void *store, const void *bias,
                                         void *y, int64_t N, int64_t C,
                                         int64_t H, int64_t W, int64_t K,
                                         int waves, int out_blocks,
                                         int channel_split, int fold_at_end,
                                         int full_transform, int act,
                                         float alpha) {
  if (!x || !store || !y || N <= 0 || C <= 0 || H <= 0 || W <= 0 || K <= 0)
    return -1;
  // The kernel indexes with 32-bit unsigned offsets.
  constexpr int64_t kMax = INT64_C(0x7fffffff);
  if (N * C * H * W > kMax || N * K * H * W > kMax || 12 * K * C > kMax)
    return -3;
  HipWinogradArgs a;
  a.stream = stream;
  a.x = x;
  a.store = store;
  a.bias = bias;
  a.y = y;
  a.n = static_cast<uint32_t>(N);
  a.c = static_cast<uint32_t>(C);
  a.h = static_cast<uint32_t>(H);
  a.w = static_cast<uint32_t>(W);
  a.k = static_cast<uint32_t>(K);
  a.alpha = alpha;
  a.act = act ? 1 : 0;
  const bool fe = fold_at_end != 0, ft = full_transform != 0;
  switch (waves) {
  case 2:
    return hip_winograd_launch_nw2(a, out_blocks, channel_split, fe, ft);
  case 4:
    return hip_winograd_launch_nw4(a, out_blocks, channel_split, fe, ft);
  case 8:
    return hip_winograd_launch_nw8(a, out_blocks, channel_split, fe, ft);
  default:
    return -2;
  }
}
