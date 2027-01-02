/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- winograd_conv_f32.h - fp32 Winograd F(2x2, 3x3) instances ----------===//
//
// Shared by the entry point and the filter transform
// (winograd_conv_f32_kernel.hip) and the instances (winograd_conv_f32.hip):
// the block shapes, the group count and the instance launcher.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_WINOGRAD_CONV_F32_H
#define HIP_WINOGRAD_CONV_F32_H

#include <cstdint>

#include "hip_custom_kernels.h"

// Set for the slices without the fp32 instances (separate from
// HIP_WINOGRAD_NO_INSTANCES: the fp16 instances exist for more archs). The
// entry point then returns -2.
#ifndef HIP_WINOGRAD_F32_NO_INSTANCES
#define HIP_WINOGRAD_F32_NO_INSTANCES 0
#endif

// A work group computes kRows output channels (K rows) of `tiles` 2x2 output
// tiles, as 16 K rows x 8 tiles per lane: 64 x 32, 32 x 64 or 80 x 24.
constexpr int HIP_WINOGRAD_F32_LANE_ROWS = 16;
constexpr int HIP_WINOGRAD_F32_LANE_TILES = 8;
constexpr int hip_winograd_f32_tiles(int kRows) {
  return kRows == 80 ? 24 : 2048 / kRows;
}

inline int64_t hip_winograd_f32_round_up(int64_t v, int64_t m) {
  return (v + m - 1) / m * m;
}

// The K rows per group for K output channels: the least time for the padded
// rows. The costs are the time per padded K row and tile, measured on gfx1201
// on images that fill the GPU (64 rows: 100). They decide the layout of the
// filter store.
inline int hip_winograd_f32_k_rows(int64_t K) {
  constexpr struct {
    int rows, cost;
  } kinds[] = {{64, 100}, {80, 118}, {32, 123}};
  int best = 0;
  int64_t least = INT64_MAX;
  for (const auto &kind : kinds) {
    const int64_t time = hip_winograd_f32_round_up(K, kind.rows) * kind.cost;
    if (time < least) {
      least = time;
      best = kind.rows;
    }
  }
  return best;
}

// The tile groups of an image. The tiles are one flat list along the image
// rows, and a group takes the next `tiles` of it, so only the last group is
// padded.
inline int64_t hip_winograd_f32_tile_groups(int kRows, int64_t H, int64_t W) {
  const int tiles = hip_winograd_f32_tiles(kRows);
  return hip_winograd_f32_round_up((H / 2) * (W / 2), tiles) / tiles;
}

struct HipWinogradF32Args {
  void *stream;
  const float *x;        // input [C, H, W]
  const float *store;    // filter store, see winograd_conv_f32_kernel.hip
  const float *bias;     // [K] or null
  const float *residual; // [K, H, W] or null
  float *y;              // output [K, H, W]
  int c, h, w, k;
  int kRows; // 64, 32 or 80, as the store was built
  // t = s + bias; t = max(t, t * alpha); with a residual also
  // t = t * scale + r; t = max(t, t * alpha2).
  float alpha, scale, alpha2;
};

// Launches the instance of (kRows, residual). Returns the launch status.
int hip_winograd_f32_launch(const HipWinogradF32Args &args);

#endif // HIP_WINOGRAD_CONV_F32_H
