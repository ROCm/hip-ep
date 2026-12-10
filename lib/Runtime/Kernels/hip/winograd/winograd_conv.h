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
};

// One per winograd_conv_nw<waves>.hip: launches the instance with this
// (out_blocks, channel_split, fold_at_end, full_transform), or returns -2 when
// that TU has none.
int hip_winograd_launch_nw2(const HipWinogradArgs &a, int outBlocks,
                            int channelSplit, bool foldAtEnd,
                            bool fullTransform);
int hip_winograd_launch_nw4(const HipWinogradArgs &a, int outBlocks,
                            int channelSplit, bool foldAtEnd,
                            bool fullTransform);
int hip_winograd_launch_nw8(const HipWinogradArgs &a, int outBlocks,
                            int channelSplit, bool foldAtEnd,
                            bool fullTransform);

// A shape-specialized instance compiled into this library (generated from the
// arch's Winograd table, see cmake/winograd_spec.cmake): its shape, its
// configuration and its launcher.
struct HipWinogradSpec {
  uint32_t n, c, h, w, k;
  int waves, outBlocks, channelSplit;
  bool foldAtEnd, fullTransform;
  int (*launch)(const HipWinogradArgs &a);
};

// The shape-specialized instances of this library (generated
// winograd_spec_table.hip); sets `count`, null when there are none.
const HipWinogradSpec *hip_winograd_specs(int *count);
