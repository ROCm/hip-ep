/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- winograd_conv.h - AOT Winograd conv: shared host declarations ------===//

#pragma once

#include <cstddef>
#include <cstdint>

#include "hip_custom_kernels.h"

#ifndef HIP_WINOGRAD_DEVICE_ENABLED
#define HIP_WINOGRAD_DEVICE_ENABLED 0
#endif
#ifndef HIP_WINOGRAD_DEVICE_GFX11
#define HIP_WINOGRAD_DEVICE_GFX11 0
#endif
// Set for the slices without Winograd code: they do not compile the
// instance units, and hip_winograd_f23_conv_f16 returns -2.
#ifndef HIP_WINOGRAD_NO_INSTANCES
#define HIP_WINOGRAD_NO_INSTANCES 0
#endif

// The name the kernel header uses for HIP_WINOGRAD_INPUT_GUARD_BYTES
// (hip_custom_kernels.h).
#define HIP_WINOGRAD_X_GUARD_BYTES HIP_WINOGRAD_INPUT_GUARD_BYTES

struct HipWinogradArgs {
  void *stream;
  const void *x;     // input [N, C, H, W], guard bytes readable on each side
  const void *store; // filter store [3 or 4, 3, K, C]
  const void *bias;  // [K] or null
  void *y;           // output [N, K, H, W]
  uint32_t n, c, h, w, k;
  float alpha; // the activation slope (0 for ReLU)
  int act;     // 1: apply max(s, s * alpha)
  // Residual instances only: the residual [N, K, H, W] (stored as the
  // output: [N, H, W, K] with outNhwc), then t * scale + r and
  // max(t, t * alpha2) (alpha2 1 for no activation after the add).
  const void *res = nullptr;
  float scale = 1.0f;
  float alpha2 = 1.0f;
  // The output is stored [N, H, W, K] (shape-class, residual and odd-class
  // instances only).
  bool outNhwc = false;
  // The input is stored [N, H, W, C] (the same instances, C % 8 == 0).
  bool inNhwc = false;
  // x is the packed source of a 2x view of the input (shape-class instances
  // only): 0 none, 1 DepthToSpace (blocksize 2, DCR) of [N, 4 C, H / 2, W / 2]
  // (with inNhwc: of [N, H / 2, W / 2, 4 C]), 2 nearest 2x upsample of
  // [N, C, H / 2, W / 2].
  int inView = 0;
};

// The shape-class and residual instances store with 32-bit byte offsets: the
// output must be smaller than 4 GiB.
inline bool hip_winograd_output_under_4g(const HipWinogradArgs &a) {
  return static_cast<uint64_t>(a.n) * a.k * a.h * a.w * 2 < (uint64_t{1} << 32);
}

// The shape class of the CLS and RES instances (one output block): a bias,
// an even H and W, K a multiple of 8 (the last K block may be half; the
// kernel tests that per work group) and an output under 4 GiB. Any C: the
// C16 instances (C a multiple of 16) also drop the channel test of the input
// load. The compiler's copy of the residual part is
// WinogradConvOp::isResidualClass.
inline bool hip_winograd_shape_class(const HipWinogradArgs &a) {
  return a.bias && a.h % 2 == 0 && a.w % 2 == 0 && a.k % 8 == 0 &&
         hip_winograd_output_under_4g(a);
}

// The odd class (the Odd instances): the shape class without the even H and
// W. The tiles of the last row or column of an odd H or W are partial; the
// kernel drops their stores outside the output. An even H and W run the
// shape-class instances.
inline bool hip_winograd_odd_class(const HipWinogradArgs &a) {
  return a.bias && a.k % 8 == 0 && hip_winograd_output_under_4g(a);
}

// The instances of one winograd_conv_nw<waves>.hip, as a table. The values of
// the kinds are those hip_winograd_f23_conv_f16_last_config returns
// (hip_custom_kernels.h).
enum class HipWinogradKind {
  General,      // runtime shape, any bias and activation
  Class,        // shape class (hip_winograd_shape_class)
  ClassC16,     // shape class, C a multiple of 16
  Res,          // shape class with the residual epilogue
  ResC16,       // the same, C a multiple of 16
  ClassNhwc,    // shape class, output stored [N, H, W, K]
  ClassC16Nhwc, // the same, C a multiple of 16
  // Input stored [N, H, W, C] (C a multiple of 8), output [N, K, H, W]:
  ClassIn,    // shape class
  ClassC16In, // the same, C a multiple of 16
  // Input [N, H, W, C] and output [N, H, W, K]:
  ClassInNhwc,
  ClassC16InNhwc,
  // The input is read in place from the source of a 2x view (packed
  // [N, 4 C or C, H / 2, W / 2]), output [N, K, H, W]:
  ClassD2s,    // DepthToSpace, blocksize 2, DCR
  ClassC16D2s, // the same, C a multiple of 16
  ClassUp2,    // nearest 2x upsample
  ClassC16Up2, // the same, C a multiple of 16
  // The DepthToSpace source stored [N, H / 2, W / 2, 4 C] (C a multiple of
  // 8):
  ClassD2sIn,
  ClassC16D2sIn,
  // The residual instances with a channels-last output and residual
  // ([N, H, W, K]), input ([N, H, W, C], C a multiple of 8) or both:
  ResNhwc,
  ResC16Nhwc,
  ResIn,
  ResC16In,
  ResInNhwc,
  ResC16InNhwc,
  // The odd class (hip_winograd_odd_class, an odd H or W), in the layouts of
  // the shape class:
  Odd,
  OddC16,
  OddNhwc,
  OddC16Nhwc,
  OddIn,
  OddC16In,
  OddInNhwc,
  OddC16InNhwc,
};

// The kind of a layout: `plain` is the family's first kind (Class, Res or
// Odd: input and output channels-first, any C), `nhwc` its first kind with a
// channels-last output (ClassNhwc, ResNhwc, OddNhwc); the kinds after `nhwc`
// are in the order output-only, input-only, both, each any C then C16.
inline HipWinogradKind hip_winograd_layout_kind(HipWinogradKind plain,
                                                HipWinogradKind nhwc, bool c16,
                                                bool outNhwc, bool inNhwc) {
  if (!outNhwc && !inNhwc)
    return static_cast<HipWinogradKind>(static_cast<int>(plain) +
                                        (c16 ? 1 : 0));
  const int layout = inNhwc ? (outNhwc ? 2 : 1) : 0;
  return static_cast<HipWinogradKind>(static_cast<int>(nhwc) + 2 * layout +
                                      (c16 ? 1 : 0));
}
using HipWinogradLaunch = int (*)(const HipWinogradArgs &);
struct HipWinogradInstance {
  bool foldAtEnd;
  bool fullTransform;
  HipWinogradKind kind;
  HipWinogradLaunch launch;
};
struct HipWinogradTable {
  const HipWinogradInstance *instances;
  size_t size;
};
HipWinogradTable hip_winograd_table_nw4();
HipWinogradTable hip_winograd_table_nw8();
