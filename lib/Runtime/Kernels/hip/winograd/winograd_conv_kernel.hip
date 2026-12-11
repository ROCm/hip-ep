/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- winograd_conv_kernel.hip - AOT Winograd F(2x2, 3x3) conv entry -----===//
//
// hip_winograd_f23_conv_f16 picks the compiled instance for a configuration
// and launches it. The runtime-shape instances live in
// winograd_conv_nw<waves>.hip; the shape rule (pickWinogradInstance in
// lib/Compiler/WinogradKernel.cpp) only assigns configurations from that
// list.
//
//===----------------------------------------------------------------------===//

#include <hip/hip_runtime.h>

#include <cstdint>

#include "hip_custom_kernels.h"
#include "winograd_conv.h"

namespace {

int launchRuntimeShape(const HipWinogradArgs &a, int waves, int outBlocks,
                       int channelSplit, bool fe, bool ft, bool cls) {
  switch (waves) {
  case 4:
    return hip_winograd_launch_nw4(a, outBlocks, channelSplit, fe, ft, cls);
  case 8:
    return hip_winograd_launch_nw8(a, outBlocks, channelSplit, fe, ft, cls);
  default:
    return -2;
  }
}

// The shape-class instance of the configuration when the shape is in its
// class and the library has one, else the general instance.
int launchConfig(const HipWinogradArgs &a, int waves, int outBlocks,
                 int channelSplit, bool fe, bool ft, bool allowClass) {
  if (allowClass && hip_winograd_shape_class(a, outBlocks)) {
    int status =
        launchRuntimeShape(a, waves, outBlocks, channelSplit, fe, ft, true);
    if (status != -2)
      return status;
  }
  return launchRuntimeShape(a, waves, outBlocks, channelSplit, fe, ft, false);
}

int launchResidual(const HipWinogradArgs &a, int waves, int outBlocks,
                   int channelSplit, bool fe, bool ft) {
  switch (waves) {
  case 4:
    return hip_winograd_launch_res_nw4(a, outBlocks, channelSplit, fe, ft);
  case 8:
    return hip_winograd_launch_res_nw8(a, outBlocks, channelSplit, fe, ft);
  default:
    return -2;
  }
}

// Validates the problem and fills the common fields of `a`; 0 or the error.
int makeArgs(HipWinogradArgs &a, void *stream, const void *x, const void *store,
             const void *bias, void *y, int64_t N, int64_t C, int64_t H,
             int64_t W, int64_t K, int act, float alpha) {
  if (!x || !store || !y || N <= 0 || C <= 0 || H <= 0 || W <= 0 || K <= 0)
    return -1;
  // The kernel indexes with 32-bit unsigned offsets.
  constexpr int64_t kMax = INT64_C(0x7fffffff);
  if (N * C * H * W > kMax || N * K * H * W > kMax || 12 * K * C > kMax)
    return -3;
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
  return 0;
}

} // namespace

extern "C" int hip_winograd_f23_conv_f16(
    void *stream, const void *x, const void *store, const void *bias, void *y,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t K, int waves,
    int out_blocks, int channel_split, int fold_at_end, int full_transform,
    int act, float alpha, int variants) {
  HipWinogradArgs a;
  if (int status =
          makeArgs(a, stream, x, store, bias, y, N, C, H, W, K, act, alpha))
    return status;
  const bool fe = fold_at_end != 0, ft = full_transform != 0;
  const bool allowClass = (variants & 2) != 0;
  return launchConfig(a, waves, out_blocks, channel_split, fe, ft, allowClass);
}

extern "C" int hip_winograd_f23_conv_f16_fused(
    void *stream, const void *x, const void *store, const void *bias,
    const void *residual, void *y, int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t K, int waves, int out_blocks, int channel_split, int fold_at_end,
    int full_transform, int act, float alpha, float scale, float alpha2,
    float pre_alpha, int variants) {
  (void)pre_alpha;
  // No input transform (bit 3) is compiled yet.
  if (variants & 8)
    return -2;
  if (!(variants & 4))
    return hip_winograd_f23_conv_f16(
        stream, x, store, bias, y, N, C, H, W, K, waves, out_blocks,
        channel_split, fold_at_end, full_transform, act, alpha, variants & 3);
  HipWinogradArgs a;
  if (int status =
          makeArgs(a, stream, x, store, bias, y, N, C, H, W, K, act, alpha))
    return status;
  a.res = residual;
  a.scale = scale;
  a.alpha2 = alpha2;
  // The residual instances are shape-class kernels (C16 or 4,1,1,1,0 for any
  // other C); the residual pairs load as 32-bit words.
  if (!hip_winograd_fused_class(a) ||
      reinterpret_cast<uintptr_t>(residual) % 4 != 0)
    return -1;
  const bool fe = fold_at_end != 0, ft = full_transform != 0;
  int status = launchResidual(a, waves, out_blocks, channel_split, fe, ft);
  // Never an unfused instance (it would drop the residual): the residual
  // instance that reads the same filter store.
  if (status == -2)
    status = ft ? launchResidual(a, 8, 1, 1, false, true)
                : launchResidual(a, 4, 1, 1, true, false);
  return status;
}
