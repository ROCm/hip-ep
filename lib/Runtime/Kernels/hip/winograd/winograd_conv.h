/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- winograd_conv.h - AOT Winograd conv: shared host declarations ------===//

#pragma once

#include <cstdint>

#ifndef HIP_WINOGRAD_DEVICE_ENABLED
#define HIP_WINOGRAD_DEVICE_ENABLED 0
#endif
#ifndef HIP_WINOGRAD_DEVICE_GFX11
#define HIP_WINOGRAD_DEVICE_GFX11 0
#endif

struct HipWinogradArgs {
  void *stream;
  const void *x;     // input [N, C, H, W], 16 readable bytes on each side
  const void *store; // filter store [3 or 4, 3, K, C]
  const void *bias;  // [K] or null
  void *y;           // output [N, K, H, W]
  uint32_t n, c, h, w, k;
  float alpha; // the activation slope (0 for ReLU)
  int act;     // 1: apply max(s, s * alpha)
  // Residual instances only (hip_winograd_launch_res_nw*): the residual
  // [N, K, H, W], then t * scale + r and max(t, t * alpha2) (alpha2 1 for no
  // activation after the add).
  const void *res = nullptr;
  float scale = 1.0f;
  float alpha2 = 1.0f;
};

// The shape-class and residual instances store with 32-bit byte offsets: the
// output must be smaller than 4 GiB.
inline bool hip_winograd_output_under_4g(const HipWinogradArgs &a) {
  return static_cast<uint64_t>(a.n) * a.k * a.h * a.w * 2 < (uint64_t{1} << 32);
}

// K of the shape class: a multiple of 16 * outBlocks, or with one output
// block a multiple of 8 (the last K block may be half; the kernel tests that
// per work group).
inline bool hip_winograd_class_k(uint32_t k, int outBlocks) {
  return outBlocks == 1 ? k % 8 == 0
                        : k % (16u * static_cast<uint32_t>(outBlocks)) == 0;
}

// Whether `a` is in the shape class of the CLS instances of a configuration
// with `outBlocks` output blocks: a bias, an even H and W, K as
// hip_winograd_class_k and an output under 4 GiB. Any C: the instances for C
// a multiple of 16 (C16) also drop the channel test of the input load.
inline bool hip_winograd_shape_class(const HipWinogradArgs &a, int outBlocks) {
  return a.bias && a.h % 2 == 0 && a.w % 2 == 0 &&
         hip_winograd_class_k(a.k, outBlocks) &&
         hip_winograd_output_under_4g(a);
}

// One per winograd_conv_nw<waves>.hip: launches the instance with this
// (out_blocks, channel_split, fold_at_end, full_transform), its shape-class
// instance for the shape's C (C16 or not) when `cls` (the caller checked
// hip_winograd_shape_class), or returns -2 when that TU has no such instance.
int hip_winograd_launch_nw4(const HipWinogradArgs &a, int outBlocks,
                            int channelSplit, bool foldAtEnd,
                            bool fullTransform, bool cls);
int hip_winograd_launch_nw8(const HipWinogradArgs &a, int outBlocks,
                            int channelSplit, bool foldAtEnd,
                            bool fullTransform, bool cls);

// The residual instances' class: a residual, a bias, an even H and W, K a
// multiple of 8 (one output block, the only residual instances) and an
// output under 4 GiB. C % 16 != 0 has only the 4,1,1,1,0 instance.
inline bool hip_winograd_fused_class(const HipWinogradArgs &a) {
  return a.res && a.bias && a.h % 2 == 0 && a.w % 2 == 0 && a.k % 8 == 0 &&
         hip_winograd_output_under_4g(a);
}

// The residual instances (41110, 81101, 81110 with C % 16 == 0; 41110 for
// any other C); -2 for another configuration.
int hip_winograd_launch_res_nw4(const HipWinogradArgs &a, int outBlocks,
                                int channelSplit, bool foldAtEnd,
                                bool fullTransform);
int hip_winograd_launch_res_nw8(const HipWinogradArgs &a, int outBlocks,
                                int channelSplit, bool foldAtEnd,
                                bool fullTransform);
