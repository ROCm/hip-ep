/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- WinogradGate.h - Winograd or rocMLIR conv, and the load layout -----===//
//
// The shape rules of the Winograd F(2x2, 3x3) kernel: whether an eligible
// fp16 3x3 stride-1 pad-1 conv runs as a Winograd kernel or as a rocMLIR
// conv (the gate of hip-winograd-conv), and whether a Winograd conv loads a
// channels-last input (hip-rocmlir-channels-last). Pure functions of the
// shape, so they can be refit from timings and tested without a module.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_HIP_TRANSFORMS_WINOGRADGATE_H
#define HIP_DIALECT_HIP_TRANSFORMS_WINOGRADGATE_H

#include <algorithm>
#include <cstdint>

namespace mlir::hip {

/// The gate without the channels-last layout: whether the Winograd kernel
/// beats the channels-first rocMLIR conv for this [N, inC, height, width]
/// input and outC filters. A channel/spatial-size heuristic, minus the band
/// where hip-ep's tuned rocMLIR convs are faster: large channel counts at
/// small spatial sizes (both channel counts >= 511, side <= 32).
inline bool winogradGateChannelsFirst(int64_t inC, int64_t outC, int64_t height,
                                      int64_t width) {
  const int64_t spatial = std::min(height, width);
  const int64_t minC = std::min(inC, outC), maxC = std::max(inC, outC);
  if (minC >= 511 && spatial <= 32)
    return false;
  if (inC < 16 && (maxC > 16 || inC < 8))
    return false;
  if (inC * outC >= 700000)
    return false;
  if (minC >= 224) {
    if (spatial <= 32)
      return true;
    return spatial >= 48 && outC >= 288 && outC <= 384;
  }
  if (minC >= 128 && spatial >= 128)
    return false;
  return true;
}

/// The gate with the channels-last layout on: the rocMLIR conv it compares
/// with reads channels-last with a KYXC filter, and the Winograd kernel has
/// its channels-last store and load. Fitted on gfx1151 on a
/// model-independent grid of 46 shapes x 5 forms (direct channels-first "dn"
/// and channels-last "dl"; Winograd channels-first "wn", channels-last store
/// "ws", channels-last load and store "wl"; kernel-trace medians, every
/// direct kernel fully tuned). A point is written C x K @ H x W with the time
/// ratio of the two forms named.
inline bool winogradGateChannelsLast(int64_t inC, int64_t outC, int64_t height,
                                     int64_t width) {
  const int64_t minC = std::min(inC, outC), maxC = std::max(inC, outC);
  // Not measured for this layout: as without it.
  if (inC < 16 && (maxC > 16 || inC < 8))
    return false;
  // At 512 channels and above the Winograd kernel loses at every size
  // measured, not only at sides <= 32: wn/dl 1.9 at 512x512@32x32 and 2.1 at
  // 512x512@36x42, 2.0-2.5 at 512x1024@13x13 and @14x14, 1.9-2.2 at
  // 512x512@7x7 and @8x8; 504x504@32x32 is 0.78 (ws/dl).
  if (minC >= 511)
    return false;
  // Kept as without the layout: the one point at this edge
  // (504x1392@16x16, ws/dl 0.73) says nothing about larger filters.
  if (inC * outC >= 700000)
    return false;
  // A conv without a channels-last form of either kernel (the loads are 8
  // channels wide): as without the layout.
  if (inC % 8 != 0 || outC % 8 != 0)
    return winogradGateChannelsFirst(inC, outC, height, width);
  // An odd H or W has only the general channels-first Winograd instance,
  // which ends the chain and rounds its tiles up: slower than the direct
  // channels-last conv at the sides measured (wn/dl 1.27 at 96x96@35x35,
  // 1.52 at 480x480@9x9, 1.06 at 456x456@12x21; the even twins 96x96@36x36
  // and 456x456@12x20 are 0.76 and 0.72 as wl/dl). Larger odd sides were not
  // measured: as without the layout.
  if (height % 2 != 0 || width % 2 != 0)
    return std::min(height, width) > 36 &&
           winogradGateChannelsFirst(inC, outC, height, width);
  // A work group runs 64 output tiles: with half a group or less the direct
  // conv wins (wl/dl 1.05 at 480x480@10x10, 25 tiles; 512x512@8x8, 16 tiles,
  // is direct by the channel rule), above it Winograd (0.97 at
  // 256x256@14x14, 49 tiles; 0.72 at 456x456@12x20, 60 tiles).
  if ((height / 2) * (width / 2) <= 32)
    return false;
  // Everything else is faster as Winograd. The bands the rule without the
  // layout refuses were measured as wins (best Winograd form / dl):
  // 224x224@40x40 0.65, 224x224@48x48 0.76, 400x400@48x48 0.62,
  // 256x256@64x64 0.89, 256x256@72x84 0.82, 128x128@136x136 0.83,
  // 128x128@144x168 0.83, 192x192@144x168 0.81; and the ones it admits stay
  // wins (0.62-0.92 from 112x112@32x32 to 80x80@1152x1344).
  return true;
}

/// The gate of hip-winograd-conv for one layout.
inline bool winogradGate(int64_t inC, int64_t outC, int64_t height,
                         int64_t width, bool channelsLast) {
  return channelsLast ? winogradGateChannelsLast(inC, outC, height, width)
                      : winogradGateChannelsFirst(inC, outC, height, width);
}

/// When a Winograd conv loads a channels-last input [N, H, W, C] (one 16-byte
/// load per tile position and 8 channels) instead of a channels-first one
/// (row loads): up to maxChannels at every size, and above that when the
/// image has at most maxPixels (H * W) and the filter fewer than maxFilter
/// (C * K) elements. All zero: never.
struct WinogradNhwcLoadRule {
  int64_t maxChannels = 0;
  int64_t maxPixels = 0;
  int64_t maxFilter = 0;
};

/// The rule fitted on gfx1151 (same grid as the gate; "wl/ws" is the conv
/// with the channels-last load over the same conv with the channels-first
/// load, behind a rocMLIR conv; the ratio behind a Winograd conv is the same
/// within 0.03 on 37 of 41 shapes, so the producer is not part of the rule).
/// - Up to 48 channels the vector load wins at every size: 0.88 at
///   32x32@576x672, 0.93 and 0.97 at 32 and 48 channels @144x168.
/// - Above 48 channels it wins on small images, 0.84-0.97 on all 16 shapes
///   with H * W <= 52 * 52 (96 to 504 channels, 14x14 to 52x52), and loses on
///   large ones, 1.01-1.20 from 56x56 up (64x64@56x56 1.02, 112x112@64x64
///   1.09, 256x256@64x64 1.17, 72x72@144x144 1.20): the loads of
///   neighbouring tiles fall on different cache lines there (4.5x the L1
///   requests at 64 channels @144x168 with the same bytes read).
/// - With C * K >= 2^18 it loses on small images too: 1.04 at 512x512@32x32,
///   1.04-1.06 at 504x1384@16x16 and 504x1392@16x16, 1.09 at 512x1024@14x14;
///   504x504@32x32 (C * K = 254016) is 0.96.
constexpr WinogradNhwcLoadRule kWinogradNhwcLoadGfx1151{48, 52 * 52, 1 << 18};

inline bool winogradNhwcLoadAdmits(const WinogradNhwcLoadRule &rule,
                                   int64_t inC, int64_t outC, int64_t height,
                                   int64_t width) {
  if (inC <= rule.maxChannels)
    return true;
  return height * width <= rule.maxPixels && inC * outC < rule.maxFilter;
}

} // namespace mlir::hip

#endif // HIP_DIALECT_HIP_TRANSFORMS_WINOGRADGATE_H
