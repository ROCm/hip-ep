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

#include "hip/RocMlir/Transforms/ConvLayoutParams.h"

#include <llvm/ADT/SmallVector.h>
#include <llvm/Support/MathExtras.h>

#include <algorithm>
#include <array>
#include <utility>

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
              // A work group runs 64 output tiles: with half a group or less
              // the direct conv wins (wl/dl 1.05 at 480x480@10x10, 25 tiles),
              // above it Winograd (0.97 at 256x256@14x14, 49 tiles; 0.72 at
              // 456x456@12x20, 60 tiles). An odd H or W rounds its tiles up
              // and follows the same bound with the odd shape class: 1.14 at
              // 480x480@9x9 (25 tiles), 0.92 at 456x456@12x21 (66 tiles),
              // 0.89 at 96x96@35x35 (324 tiles).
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

// gfx1151, same grid: the gate of a conv that stays channels-first when the
// layout is on. The Winograd kernel wins against the channels-first rocMLIR
// conv on all 40 points below 511 channels (wn/dn 0.57-0.96), also in the
// bands gateChannelsFirst() refuses (0.58 at 224x224@40x40, 0.60 at
// 400x400@48x48, 0.68 at 128x128@144x168, 0.80 at 256x256@64x64), and loses
// from 512 channels up at every size (1.31-1.78 from 512x512@7x7 to
// 512x512@36x42).
ClauseList gateChannelsFirstGfx1151() {
  return {{
              // Not measured: as gateChannelsFirst().
              {{below(F::InC, 8)}, V::Direct},
              {{below(F::InC, 16), above(F::MaxC, 16)}, V::Direct},
              {{atLeast(F::MinC, 511)}, V::Direct},
              // Kept: the one point at this edge (504x1392@16x16, 0.62)
              // says nothing about larger filters.
              {{atLeast(F::Filter, 700000)}, V::Direct},
          },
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

// fp32: the part of the list that gfx1151, gfx1200 and gfx1201 share, small
// images and few channels. 132 grid shapes on gfx1201 and gfx1151 and 70 on
// gfx1200, single convs with a bias and a LeakyRelu; a ratio is the
// kernel-trace time of the Winograd kernel over that of the fully tuned
// channels-first rocMLIR conv, on gfx1201 where no GPU is named. An image of
// few tiles or filters gives only a few WGPs a group. gfx1201 has the most
// WGPs, so it needs the largest images; the two others win a few shapes more.
std::vector<Clause> smallF32() {
  return {
      // 16 channels win little or lose: 1.09 at 16x16@380x390, 1.02 at
      // 64x8@128x130, 0.90 at 32x16@128x128 and 16x64@250x260; 24x24 wins (0.68
      // at 250x260, 0.80 at 64x64).
      {{below(F::MinC, 24)}, V::Direct},
      // 1.25 at 256x256@8x8 and 1.00 at 512x256@8x8 (16 tiles). Larger filters
      // win there (0.88 at 256x512@8x8, 0.54 at 1024x1024@8x8): few points.
      {{below(F::Tiles, 20)}, V::Direct},
      // 1.22 at 64x64@10x12, 0.99 at 192x192@10x12, 0.93 at 256x256@10x10; 0.74
      // at 384x384@10x10.
      {{atMost(F::Tiles, 32), atMost(F::Filter, 1 << 17)}, V::Direct},
      // 1.55 at 96x96@16x16, 1.19 at 128x128@12x12, 1.18 at 128x128@14x16; 0.85
      // at 256x256@12x12.
      {{atMost(F::Tiles, 64), below(F::Filter, 1 << 16)}, V::Direct},
      // 1.36 at 48x48@20x20, 1.04 at 96x96@24x24, 1.02 at 64x64@24x24; 0.82 at
      // 128x128@18x18.
      {{atMost(F::Tiles, 144), below(F::Filter, 1 << 14)}, V::Direct},
      // 1.67 at 32x32@28x28, 1.20 at 32x32@34x34, 1.07 at 64x32@40x40; 0.63 at
      // 64x64@34x34, 0.92 at 32x32@46x50.
      {{atMost(F::Tiles, 400), below(F::Filter, 1 << 12)}, V::Direct},
      // Not measured: larger filters.
      {{above(F::Filter, 1536 * 1536)}, V::Direct},
  };
}

// gfx1151, fp32. Every shape it admits won: 0.38 to 0.89 on 90 grid shapes.
ClauseList gateF32Gfx1151() {
  std::vector<Clause> clauses = smallF32();
  // Each group of tiles reads the whole filter store (64 bytes per filter). A
  // store far above the last cache (32 MB) is read from memory each time: 1.45
  // at 960x1536@34x34 and 1.34 at 1536x1536@34x34, 0.75 at 1536x1536@16x18.
  clauses.push_back(
      {{above(F::Filter, 1 << 20), above(F::Tiles, 72)}, V::Direct});
  // 1.29 at 1024x1024@96x100, 0.67 at 1024x1024@48x48; 0.86 at 768x768@250x260
  // and 0.60 at 768x768@150x160.
  clauses.push_back(
      {{above(F::Filter, 768 * 768), above(F::Tiles, 576)}, V::Direct});
  return {clauses, V::Winograd};
}

// gfx1201, fp32. Every shape it admits won: 0.32 to 0.93 on 95 grid shapes.
ClauseList gateF32Gfx1201() {
  std::vector<Clause> clauses = smallF32();
  // The bounds of smallF32 lie on shapes that lose here (1.07 at 64x32@40x40;
  // 1.02 at 64x64@24x24, 1.04 at 96x96@24x24). Nothing was measured up to the
  // next points, which win: 0.92 at 32x32@46x50 (575 tiles) and 0.63 at
  // 64x64@34x34 (289 tiles).
  clauses.push_back(
      {{below(F::Tiles, 575), below(F::Filter, 1 << 12)}, V::Direct});
  clauses.push_back(
      {{below(F::Tiles, 289), below(F::Filter, 1 << 14)}, V::Direct});
  // Not measured: a filter above 1024x1024 on a larger image than 70x90 (0.80
  // at 960x1536@70x90, 0.60 at 1024x1024@150x160).
  clauses.push_back(
      {{above(F::Filter, 1 << 20), above(F::Tiles, 1575)}, V::Direct});
  return {clauses, V::Winograd};
}

// gfx1200, fp32. Every shape it admits won: 0.35 to 0.85 on 40 grid shapes.
ClauseList gateF32Gfx1200() {
  std::vector<Clause> clauses = smallF32();
  // Each group of tiles reads the whole filter store (64 bytes per filter), and
  // the last cache of this GPU is half as large as that of gfx1201: 1.22 and
  // 1.24 at 1024x1024@96x100 and @150x160, 1.21 at 960x1536@70x90 (0.58, 0.60
  // and 0.80 on gfx1201). 0.72 and 0.73 at 768x768@150x160 and @250x260; up to
  // 34x34 the large filters win (0.74 at 960x1536, 0.85 at 1536x1536).
  clauses.push_back(
      {{above(F::Filter, 768 * 768), above(F::Tiles, 289)}, V::Direct});
  return {clauses, V::Winograd};
}

// The fp32 clauses that gfx1152 and gfx1170 share (small GPUs on system
// memory). The ratios are session times with the copies of the input and
// output, which are the same with both kernels, so a kernel ratio is further
// from 1. Few WGPs are full with few groups of tiles, so Winograd wins on
// smaller images than on the larger GPUs (0.51 at 96x96@24x24, 0.75 at
// 256x256@8x8 on gfx1152).
std::vector<Clause> smallGpuF32() {
  return {
      // 1.08 and 1.19 at 32x16@128x128 (gfx1152, gfx1170); 0.91 and 0.94 at
      // 16x64@250x260.
      {{below(F::MinC, 24)}, V::Direct},
      // Not measured.
      {{below(F::Tiles, 12)}, V::Direct},
      // Not measured: 0.75 at 256x256@8x8 and at 96x96@12x12 (36 tiles).
      {{below(F::Tiles, 36), below(F::Filter, 1 << 16)}, V::Direct},
      // 1.06 and 1.10 at 32x32@16x16; 0.89 at 32x64@24x24.
      {{atMost(F::Tiles, 144), below(F::Filter, 1 << 12)}, V::Direct},
      // gfx1152: 1.05 at 192x192@380x390, 0.93 at 192x192@150x160; 0.69 at
      // 96x96@500x520. Held-out: 1.06 at 160x160@296x324, 1.30 at
      // 32x512@220x158. Not measured on the grid of gfx1170.
      {{above(F::Tiles, 6000), above(F::MaxC, 96)}, V::Direct},
      // Not measured: larger filters.
      {{above(F::Filter, 1536 * 1536)}, V::Direct},
  };
}

// gfx1152, fp32. Every shape it admits won: 0.51 to 0.93 on 36 grid shapes.
ClauseList gateF32Gfx1152() {
  std::vector<Clause> clauses = smallGpuF32();
  // Not measured: a filter above 1024x1024 on a larger image than 34x34 (0.71
  // at 1536x1536@34x34, 0.87 at 1024x1024@96x100).
  clauses.push_back(
      {{above(F::Filter, 1 << 20), above(F::Tiles, 289)}, V::Direct});
  return {clauses, V::Winograd};
}

// gfx1170, fp32. 0.59 to 0.97 on the 33 grid shapes it admits. Equal runs
// differ by more than 10% there (a prototype), so a ratio near 1 says little.
ClauseList gateF32Gfx1170() {
  std::vector<Clause> clauses = smallGpuF32();
  // Not measured: large filters on larger images than 1536x1536@16x18 (0.65)
  // and 512x512@70x90 (0.85).
  clauses.push_back(
      {{above(F::Filter, 1 << 20), above(F::Tiles, 72)}, V::Direct});
  clauses.push_back(
      {{above(F::Filter, 1 << 18), above(F::Tiles, 1575)}, V::Direct});
  return {clauses, V::Winograd};
}

// gfx1201, 66 shapes x 5 forms (two sweeps of the same grid family; the
// second one added the points that place the bounds below). The gate of a
// conv that stays channels-first when the layout is on, and, through the
// default of gateChannelsLastGfx1201(), of a channels-last conv as well.
ClauseList gateChannelsFirstGfx1201() {
  return {{
              // Not measured: as gateChannelsFirst().
              {{below(F::InC, 8)}, V::Direct},
              {{below(F::InC, 16), above(F::MaxC, 16)}, V::Direct},
              // Up to one work group of output tiles (64) the direct conv
              // wins while the filter is small: wn/dn 1.47 at 256x256@16x16,
              // 1.19 at 384x384@16x16, 1.17 and 1.86 at 512x512@7x7 and
              // @8x8, 1.36 at 512x512@16x16; above the tile bound Winograd
              // wins (0.91 at 456x456@12x21, 66 tiles; 0.87 at
              // 360x360@18x18, 81 tiles). With C * K above 2^18 Winograd
              // wins at these sizes too: 0.84 and 0.82 at 512x1024@13x13
              // and @14x14, 0.79 at 504x1392@16x16.
              {{atMost(F::Tiles, 64), atMost(F::Filter, 1 << 18)}, V::Direct},
          },
          // No band at 511 channels and above on this arch (Winograd wins
          // at 512x1024 and 504x1392, and at 512x512 from 32x32 up: 0.77),
          // and no filter-size bound: the point at that edge
          // (504x1392@16x16) is a Winograd win.
          V::Winograd};
}

// gfx1201, same sweeps: the gate with the channels-last layout on.
ClauseList gateChannelsLastGfx1201() {
  return {
      {
          // Not measured for this layout: as without it.
          {{below(F::InC, 8)}, V::Direct},
          {{below(F::InC, 16), above(F::MaxC, 16)}, V::Direct},
          // A large image with 64 channels and above: the direct
          // channels-last conv wins from 576x672 up (best Winograd form
          // / dl 1.18 at 64x64@576x672, 1.09 at 80x80@576x672, 1.37 at
          // 64x64@1152x1344; 1.05-1.40 on all six shapes with 64 to 128
          // channels). Below the pixel bound Winograd wins (0.91-0.96
          // at 64x64@288x336, 0.85-0.91 at 80x80@288x336), and below
          // the channel bound it wins at every size (0.91 at
          // 48x48@1152x1344, 0.87 at 32x32@576x672). No point lies
          // between 288x336 and 576x672.
          {{atLeast(F::Pixels, 576 * 672), atLeast(F::MinC, 64)}, V::Direct},
      },
      // Everything else as the channels-first list of the arch: the
      // tile and filter clause is written once and holds for both
      // layouts (best Winograd form / dl 1.48-1.61 at 256x256@16x16,
      // 1.11-1.25 at 384x384@16x16; 0.92-0.99 at 360x360@18x18).
      V::AsChannelsFirst};
}

// gfx1201, 82 shapes with both loads; "wl/ws" as for gfx1151. Behind a
// Winograd conv the ratio differs from the one behind a rocMLIR conv on 14
// of 65 shapes, so the load is taken behind a rocMLIR conv only
// (loadBehindWinograd false).
ClauseList winogradLoadGfx1201() {
  return {{
              // Up to 48 channels the vector load wins or is neutral at
              // every size: 0.87 and 0.89 at 32 channels, 0.97-1.04 at 48
              // (0.72 at 48x48@1152x1344); at 64 channels it loses
              // (1.09-1.30) except on small images.
              {{atMost(F::InC, 48)}, V::ChannelsLast},
              // Above 48 channels it wins up to 28x28 (0.91 at
              // 128x128@28x28, 0.93 at 256x256@28x28), is mixed from 32x32
              // to 40x40 (0.91-1.32) and loses from 48x48 up.
              {{atMost(F::Pixels, 28 * 28)}, V::ChannelsLast},
          },
          V::ChannelsFirst};
}

// Not fitted: the layout and Winograd are opt-in, the gate is the
// channels-first one with and without the layout, and a Winograd conv keeps
// the general channels-first form (no form was validated on the arch).
ConvLayoutParams buildNone() {
  ConvLayoutParams none;
  none.key = "none";
  none.fit = "0";
  none.winogradDefaultOn = false;
  none.layoutDefaultOn = false;
  none.winogradForms = 0;
  none.gateCF = gateChannelsFirst();
  none.loadBehindWinograd = false;
  none.eightWaveWork = kEightWaveWorkGfx1151;
  return none;
}

std::vector<ConvLayoutParams> buildTable() {
  std::vector<ConvLayoutParams> table;
  ConvLayoutParams gfx1151;
  gfx1151.key = "gfx1151";
  gfx1151.fit = "20261219b";
  gfx1151.winogradDefaultOn = true;
  gfx1151.layoutDefaultOn = true;
  // The numeric suites pass with every form on gfx1151. The odd class
  // against the general instance, both channels-first: 0.83 at 96x96@35x35,
  // 0.90 at 480x480@9x9, 0.96 at 456x456@12x21.
  gfx1151.winogradForms = kWinogradFormStore | kWinogradFormLoad |
                          kWinogradFormViewD2s | kWinogradFormViewUp2 |
                          kWinogradFormOddClass;
  gfx1151.gateCF = gateChannelsFirst();
  gfx1151.gateCFFit = gateChannelsFirstGfx1151();
  gfx1151.gateCL = gateChannelsLastGfx1151();
  gfx1151.wLoad = winogradLoadGfx1151();
  gfx1151.loadBehindWinograd = true;
  gfx1151.eightWaveWork = kEightWaveWorkGfx1151;
  // On by default: of 223 whole models with such convs, one was slower by more
  // than 3%, for direct convs without a tuned row.
  gfx1151.gateF32 = gateF32Gfx1151();
  // 48 and 24 filters pad by a third and win (0.55 to 0.85 above the bound of
  // the small images).
  gfx1151.f32MaxRowPadding = {4, 3};
  gfx1151.fitF32 = "20270102";
  gfx1151.winogradF32DefaultOn = true;
  table.push_back(std::move(gfx1151));

  // The gfx120x family (gfx1201, and gfx1200 but for the fp32 gate). Fitted on
  // gfx1201; gfx1200 took the same values and validated them (numeric suites
  // and whole models, none slower by more than 2%). Other gfx12 parts (gfx125x)
  // are not in the family and take the set "none" until they are measured.
  ConvLayoutParams gfx120x;
  gfx120x.key = "gfx120x";
  gfx120x.fit = "20261220";
  gfx120x.winogradDefaultOn = true;
  gfx120x.layoutDefaultOn = true;
  // The numeric suites pass with every form on gfx1200 and gfx1201. On
  // gfx1201, the channels-last store costs 4 to 11% of a large conv against the
  // channels-first store (ws/wn), and is still listed: it keeps a chain of
  // convs channels-last, and whole models are faster with it than with the odd
  // class alone (geomean 0.95 over 22 models, none slower by more than 2%). The
  // two view forms were not measured on the family. The odd class against the
  // general instance, both channels-first: 0.91 on 5 shapes.
  gfx120x.winogradForms =
      kWinogradFormStore | kWinogradFormLoad | kWinogradFormOddClass;
  gfx120x.gateCF = gateChannelsFirst();
  gfx120x.gateCFFit = gateChannelsFirstGfx1201();
  gfx120x.gateCL = gateChannelsLastGfx1201();
  gfx120x.wLoad = winogradLoadGfx1201();
  gfx120x.loadBehindWinograd = false;
  // Not fitted on the family: the gfx1151 value.
  gfx120x.eightWaveWork = kEightWaveWorkGfx1151;
  // On by default: of 223 whole models with such convs on gfx1201 and 222 on
  // gfx1200, none was slower by more than 3%. 48 and 24 filters pad by a third
  // and win (0.52 to 0.78 above the bound of the small images).
  gfx120x.gateF32 = gateF32Gfx1201();
  gfx120x.f32MaxRowPadding = {4, 3};
  gfx120x.fitF32 = "20270102n";
  gfx120x.winogradF32DefaultOn = true;
  // gfx1200: the values of the family but for the fp32 gate.
  ConvLayoutParams gfx1200 = gfx120x;
  gfx1200.key = "gfx1200";
  gfx1200.family = gfx120x.key;
  gfx1200.gateF32 = gateF32Gfx1200();
  gfx1200.fitF32 = "20270102s";
  table.push_back(std::move(gfx1200));
  table.push_back(std::move(gfx120x));

  // The layout without Winograd, for gfx1150, gfx1152, gfx1153 and gfx117x
  // (gfx1170-gfx1172; by alias, kSetAliases): the set "none" with the layout
  // on by default. Validated layout only, 22 models with the layout forced
  // on against off: geomean 0.81 on gfx1152 and 0.815 on gfx1170. The rules
  // of the direct convs (KYXC filters, carriers) are the
  // same on every arch, so the layout needs no other value here. Winograd
  // stays off by default. On gfx1150, gfx1152 and gfx1153 the Winograd
  // instances spill on the smaller register file, so the kernels are not
  // built for them (winogradKernelSupportsArch) and the fp16 Winograd values
  // are never read. On gfx117x the instances exist, but the gfx12 Winograd
  // rules measured slower than the layout alone; HIPDNN_EP_WINOGRAD=1 still
  // turns Winograd on, with the channels-first gate and the general form of the
  // set "none". A gfx117x fit is pending.
  ConvLayoutParams layoutOnly = buildNone();
  layoutOnly.key = "layout-only";
  layoutOnly.fit = "20261221";
  layoutOnly.layoutDefaultOn = true;
  // PROVISIONAL and opt-in: the fp32 values of gfx1151. The fp32 kernel needs
  // no WMMA and runs on all of these archs. Only gfx1152 and gfx1170 were
  // measured; they have the two sets below. This list admits four shapes that
  // lose on gfx1152: 1.05 to 1.30 on large images with many channels.
  layoutOnly.gateF32 = gateF32Gfx1151();
  layoutOnly.f32MaxRowPadding = {4, 3};
  layoutOnly.fitF32 = "20270102p";
  // gfx1152 and gfx1170: the values of layout-only but for the fp32 gate, and
  // fp32 Winograd on by default: of 223 models with such convs, the 54 and 56
  // whose direct convs were tuned there were measured, and none was slower by
  // more than 3%. fp16 Winograd stays off. 48 filters pad by a third: 0.79 and
  // 0.79 at 48x48@96x96 (gfx1152, gfx1170), 0.81 and 0.97 at 64x48@150x160.
  ConvLayoutParams gfx1152 = layoutOnly;
  gfx1152.key = "gfx1152";
  gfx1152.family = layoutOnly.key;
  gfx1152.gateF32 = gateF32Gfx1152();
  gfx1152.fitF32 = "20270102k";
  gfx1152.winogradF32DefaultOn = true;
  ConvLayoutParams gfx1170 = layoutOnly;
  gfx1170.key = "gfx1170";
  gfx1170.family = layoutOnly.key;
  gfx1170.gateF32 = gateF32Gfx1170();
  gfx1170.fitF32 = "20270102q";
  gfx1170.winogradF32DefaultOn = true;
  table.push_back(std::move(gfx1152));
  table.push_back(std::move(gfx1170));
  table.push_back(std::move(layoutOnly));
  return table;
}

// Archs that take the set of another key, tried after their full name:
// gfx1150, gfx1153 (not gfx1151), gfx1171 and gfx1172 (not the other gfx11
// parts) take the layout-only set. gfx1152 and gfx1170 have sets of their own,
// with the same values but for the fp32 gate.
struct SetAlias {
  llvm::StringLiteral arch;
  llvm::StringLiteral key;
};
constexpr SetAlias kSetAliases[] = {{"gfx1150", "layout-only"},
                                    {"gfx1153", "layout-only"},
                                    {"gfx1171", "layout-only"},
                                    {"gfx1172", "layout-only"}};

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
  // gfx1151 -> gfx1151, gfx115x, gfx11; gfx1170 -> gfx1170, layout-only
  // (alias), gfx117x, gfx11.
  llvm::SmallVector<std::string, 4> keys;
  keys.push_back(name.str());
  for (const SetAlias &alias : kSetAliases)
    if (name == alias.arch)
      keys.push_back(alias.key.str());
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

// The K rows of a work group (hip_winograd_f32_k_rows in the kernel library):
// the block of 64, 80 or 32 rows with the least time for the padded rows, by
// the time per padded row and tile (64 rows: 100).
static int64_t f32GroupRows(int64_t k) {
  constexpr std::array<std::pair<int64_t, int64_t>, 3> kRowsAndCost = {
      {{64, 100}, {80, 118}, {32, 123}}};
  return std::min_element(kRowsAndCost.begin(), kRowsAndCost.end(),
                          [&](const auto &a, const auto &b) {
                            return llvm::alignTo(k, a.first) * a.second <
                                   llvm::alignTo(k, b.first) * b.second;
                          })
      ->first;
}

int64_t mlir::hip::winogradF32StoreRows(int64_t k) {
  return llvm::alignTo(k, f32GroupRows(k));
}

int64_t mlir::hip::winogradF32StoreBytes(int64_t c, int64_t k) {
  // 16 fp32 values per (K row, C).
  return 64 * winogradF32StoreRows(k) * c;
}

int64_t mlir::hip::winogradF32PaddedTiles(const ConvShape &shape) {
  // hip_winograd_f32_tiles and _tile_groups in the kernel library: the tiles of
  // the image are one list, and a group takes the next 24 (80 K rows) or
  // 2048 / rows of it.
  const int64_t rows = f32GroupRows(shape.outC);
  return static_cast<int64_t>(llvm::alignTo(
      convFeature(shape, ConvFeature::Tiles), rows == 80 ? 24 : 2048 / rows));
}

bool mlir::hip::winogradF32RowPaddingFits(const ConvLayoutParams &params,
                                          int64_t k) {
  return params.f32MaxRowPadding.den * winogradF32StoreRows(k) <=
         params.f32MaxRowPadding.num * k;
}

bool mlir::hip::winogradGateF32(const ConvLayoutParams &params,
                                const ConvShape &shape) {
  return params.gateF32 && winogradF32RowPaddingFits(params, shape.outC) &&
         evalClauseList(*params.gateF32, shape) == ClauseVerdict::Winograd;
}

int64_t mlir::hip::winogradWaves(const ConvLayoutParams &params, int64_t n,
                                 int64_t c, int64_t k) {
  return n * c * k >= params.eightWaveWork ? 8 : 4;
}

bool mlir::hip::hasResidualClassInstance(int64_t waves, bool foldAtEnd,
                                         bool fullTransform, int64_t channels) {
  if (!foldAtEnd || fullTransform)
    return false;
  return waves == 4 || (waves == 8 && channels % 16 == 0);
}

bool mlir::hip::winogradFormKeepsInstance(const ConvLayoutParams &params,
                                          int64_t n, int64_t c, int64_t k) {
  return hasResidualClassInstance(winogradWaves(params, n, c, k),
                                  /*foldAtEnd=*/true, /*fullTransform=*/false,
                                  c);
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
