/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ConvLayoutParams.cpp - Per-arch data of the conv rules -------------===//
//
// The table of parameter sets and its lookup. The values of a set come from
// timings on that arch: a model-independent grid of shapes, each run as a
// direct conv with a channels-first input ("dn") and a channels-last input
// and KYXC filter ("dl"), and as a Winograd conv channels-first ("wn"), with
// the channels-last store ("ws") and with the channels-last load and store
// ("wl"); kernel-trace medians, every direct kernel fully tuned. A point is
// written C x K @ H x W with the time ratio of the two forms named.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/Transforms/ConvLayoutParams.h"

#include <llvm/ADT/SmallVector.h>

using namespace mlir::hip;

namespace {

using F = ConvFeature;
using V = ClauseVerdict;

// The gate against a channels-first rocMLIR conv: a channel / spatial-size
// heuristic, minus the band where the tuned rocMLIR convs are faster (both
// channel counts >= 511 at a side <= 32).
ClauseList gateChannelsFirst() {
  return {{
              {{atLeast(F::MinC, 511), atMost(F::MinSide, 32)}, V::Direct},
              {{below(F::InC, 8)}, V::Direct},
              {{below(F::InC, 16), above(F::MaxC, 16)}, V::Direct},
              {{atLeast(F::Filter, 700000)}, V::Direct},
              {{atLeast(F::MinC, 224), atMost(F::MinSide, 32)}, V::Winograd},
              {{atLeast(F::MinC, 224), atLeast(F::MinSide, 48),
                within(F::OutC, 288, 384)},
               V::Winograd},
              {{atLeast(F::MinC, 224)}, V::Direct},
              {{atLeast(F::MinC, 128), atLeast(F::MinSide, 128)}, V::Direct},
          },
          V::Winograd};
}

// gfx1151, 46 shapes x 5 forms.
ClauseList gateChannelsLastGfx1151() {
  return {{
              // Not measured for this layout: as without it.
              {{below(F::InC, 8)}, V::Direct},
              {{below(F::InC, 16), above(F::MaxC, 16)}, V::Direct},
              // At 512 channels and above the Winograd kernel loses at every
              // size measured: wn/dl 1.9 at 512x512@32x32 and 2.1 at
              // 512x512@36x42, 2.0-2.5 at 512x1024@13x13 and @14x14, 1.9-2.2
              // at 512x512@7x7 and @8x8; 504x504@32x32 is 0.78 (ws/dl).
              {{atLeast(F::MinC, 511)}, V::Direct},
              // Kept as without the layout: the one point at this edge
              // (504x1392@16x16, ws/dl 0.73) says nothing about larger
              // filters.
              {{atLeast(F::Filter, 700000)}, V::Direct},
              // An odd H or W has only the general channels-first Winograd
              // instance, which ends the chain and rounds its tiles up:
              // slower than the direct channels-last conv at the sides
              // measured (wn/dl 1.27 at 96x96@35x35, 1.52 at 480x480@9x9,
              // 1.06 at 456x456@12x21; the even twins 96x96@36x36 and
              // 456x456@12x20 are 0.76 and 0.72 as wl/dl). Larger odd sides
              // were not measured: as without the layout.
              {{within(F::Odd, 1, 1), atMost(F::MinSide, 36)}, V::Direct},
              {{within(F::Odd, 1, 1)}, V::AsChannelsFirst},
              // A work group runs 64 output tiles: with half a group or less
              // the direct conv wins (wl/dl 1.05 at 480x480@10x10, 25 tiles),
              // above it Winograd (0.97 at 256x256@14x14, 49 tiles; 0.72 at
              // 456x456@12x20, 60 tiles).
              {{atMost(F::Tiles, 32)}, V::Direct},
          },
          // Everything else is faster as Winograd. The bands the
          // channels-first list refuses were measured as wins (best Winograd
          // form / dl): 224x224@40x40 0.65, 224x224@48x48 0.76,
          // 400x400@48x48 0.62, 256x256@64x64 0.89, 256x256@72x84 0.82,
          // 128x128@136x136 0.83, 128x128@144x168 0.83, 192x192@144x168
          // 0.81; and the ones it admits stay wins (0.62-0.92 from
          // 112x112@32x32 to 80x80@1152x1344).
          V::Winograd};
}

// gfx1151, same grid; "wl/ws" is the conv with the channels-last load over
// the same conv with the channels-first load, behind a rocMLIR conv. Behind
// a Winograd conv the ratio is the same within 0.03 on 37 of 41 shapes, so
// the producer is not part of the rule (loadBehindWinograd).
ClauseList winogradLoadGfx1151() {
  return {{
              // Up to 48 channels the vector load wins at every size: 0.88
              // at 32x32@576x672, 0.93 and 0.97 at 32 and 48 channels
              // @144x168.
              {{atMost(F::InC, 48)}, V::ChannelsLast},
              // Above 48 channels it wins on small images, 0.84-0.97 on all
              // 16 shapes with H * W <= 52 * 52 (96 to 504 channels, 14x14
              // to 52x52), and loses on large ones, 1.01-1.20 from 56x56 up:
              // the loads of neighbouring tiles fall on different cache
              // lines there. With C * K >= 2^18 it loses on small images
              // too: 1.04 at 512x512@32x32, 1.04-1.06 at 504x1384@16x16 and
              // 504x1392@16x16, 1.09 at 512x1024@14x14; 504x504@32x32 is
              // 0.96.
              {{atMost(F::Pixels, 52 * 52), below(F::Filter, 1 << 18)},
               V::ChannelsLast},
          },
          V::ChannelsFirst};
}

// From per-shape timings of the compiled Winograd instances on gfx1151: four
// waves win on nearly every shape, eight when N * C * K is about 1.5M and up.
constexpr int64_t kEightWaveWorkGfx1151 = 1500000;

// The conv rewrites around a concat and an add, gfx1151: kernel-trace
// medians of a projection block of a residual network at four sizes and of
// two branch modules, each in both forms, random weights.
//  - One kernel less saves 0.9 to 6.3 us (two 1x1 convs against the one
//    that replaces them; mean 3.6).
//  - Copy of a contiguous span: 1.0 us at 0.05 MiB, 1.3 at 0.21 MiB.
//  - Copy sampled at step 2: 2.3 us at 0.10 MiB, 2.8 at 0.19, 4.5 at 0.38.
//  - A conv that reads a slice channels-first instead of channels-last:
//    +0.4 to +3.9 us (mean 1.5 over 8 convs).
ConvFusionParams fusionGfx1151() {
  ConvFusionParams fusion;
  fusion.kernelUs = 3.5;
  fusion.copyUs = 1.0;
  fusion.copyUsPerMiB = 1.5;
  fusion.sampledCopyUs = 1.5;
  fusion.sampledCopyUsPerMiB = 8.0;
  fusion.channelsFirstReadUs = 1.5;
  fusion.marginUs = 1.0;
  return fusion;
}

std::vector<ConvLayoutParams> buildTable() {
  std::vector<ConvLayoutParams> table;
  ConvLayoutParams gfx1151;
  gfx1151.key = "gfx1151";
  gfx1151.fit = "20261219b";
  gfx1151.winogradDefaultOn = true;
  gfx1151.gateCF = gateChannelsFirst();
  gfx1151.gateCL = gateChannelsLastGfx1151();
  gfx1151.wLoad = winogradLoadGfx1151();
  gfx1151.loadBehindWinograd = true;
  gfx1151.eightWaveWork = kEightWaveWorkGfx1151;
  gfx1151.fusion = fusionGfx1151();
  table.push_back(std::move(gfx1151));
  return table;
}

// Not fitted: Winograd is opt-in, the gate is the channels-first one with
// and without the layout, and the load is a channel limit behind a producer
// that is not a Winograd conv.
ConvLayoutParams buildNone() {
  ConvLayoutParams none;
  none.key = "none";
  none.fit = "0";
  none.winogradDefaultOn = false;
  none.gateCF = gateChannelsFirst();
  none.wLoad =
      ClauseList{{{{atMost(F::InC, 48)}, V::ChannelsLast}}, V::ChannelsFirst};
  none.loadBehindWinograd = false;
  none.eightWaveWork = kEightWaveWorkGfx1151;
  return none;
}

} // namespace

llvm::ArrayRef<ConvLayoutParams> mlir::hip::convLayoutParamsTable() {
  static const std::vector<ConvLayoutParams> table = buildTable();
  return table;
}

const ConvLayoutParams &mlir::hip::convLayoutParamsNone() {
  static const ConvLayoutParams none = buildNone();
  return none;
}

const ConvLayoutParams *
mlir::hip::findConvLayoutParams(llvm::StringRef arch,
                                llvm::ArrayRef<ConvLayoutParams> table) {
  // The processor only: an arch string may carry target features
  // (gfx1151:xnack-).
  const llvm::StringRef name = arch.split(':').first.trim();
  // gfx1151 -> gfx1151, gfx115x, gfx11.
  llvm::SmallVector<std::string, 3> keys;
  keys.push_back(name.str());
  if (name.size() > 2) {
    keys.push_back(name.drop_back(1).str() + "x");
    keys.push_back(name.drop_back(2).str());
  }
  for (const std::string &key : keys)
    for (const ConvLayoutParams &params : table)
      if (params.key == key)
        return &params;
  return nullptr;
}

const ConvLayoutParams &mlir::hip::findConvLayoutParams(llvm::StringRef arch) {
  if (const ConvLayoutParams *params =
          findConvLayoutParams(arch, convLayoutParamsTable()))
    return *params;
  return convLayoutParamsNone();
}

bool mlir::hip::winogradGate(const ConvLayoutParams &params,
                             const ConvShape &shape, bool channelsLast,
                             bool layoutOn) {
  const ClauseList &channelsFirstList =
      layoutOn && params.gateCFFit ? *params.gateCFFit : params.gateCF;
  ClauseVerdict verdict = ClauseVerdict::AsChannelsFirst;
  if (channelsLast && params.gateCL)
    verdict = evalClauseList(*params.gateCL, shape);
  if (verdict == ClauseVerdict::AsChannelsFirst)
    verdict = evalClauseList(channelsFirstList, shape);
  for (const GateTableEntry &entry : params.gateTable)
    if (entry.channelsLast == channelsLast && entry.shape.inC == shape.inC &&
        entry.shape.outC == shape.outC && entry.shape.height == shape.height &&
        entry.shape.width == shape.width)
      return entry.winograd;
  return verdict == ClauseVerdict::Winograd;
}

WinogradLoadRule mlir::hip::winogradLoadRule(const ConvLayoutParams &params,
                                             llvm::StringRef text) {
  WinogradLoadRule rule;
  text = text.trim();
  if (text.equals_insensitive("params")) {
    rule.list = params.wLoad;
    rule.behindWinograd = params.loadBehindWinograd;
    return rule;
  }
  auto [limit, producers] = text.split(':');
  int64_t channels = 0;
  if (limit.trim().getAsInteger(10, channels) || channels <= 0)
    return rule;
  rule.list = ClauseList{
      {{{atMost(ConvFeature::InC, channels)}, ClauseVerdict::ChannelsLast}},
      ClauseVerdict::ChannelsFirst};
  rule.behindWinograd = producers.trim().equals_insensitive("all");
  return rule;
}
