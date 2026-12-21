/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free check of the conv rules as data: the clause evaluator
// (WinogradGate.h), the parameter sets and their lookup
// (ConvLayoutParams.h). The lists of the table are compared on a dense grid
// of shapes with the rules written out as code below.

#include "hip/Dialect/Hip/Transforms/ConvLayoutParams.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace mlir::hip;

namespace {

int g_failures = 0;

void expect(bool ok, const std::string &what) {
  if (!ok)
    std::printf("[FAIL] %s\n", what.c_str());
  g_failures += !ok;
}

std::string text(const ConvShape &s) {
  return std::to_string(s.inC) + "x" + std::to_string(s.outC) + "@" +
         std::to_string(s.height) + "x" + std::to_string(s.width);
}

// The gate against a channels-first rocMLIR conv, as code.
bool referenceChannelsFirst(int64_t inC, int64_t outC, int64_t height,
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

// The gfx1151 gate of a conv that stays channels-first with the layout on,
// as code.
bool referenceChannelsFirstFit(int64_t inC, int64_t outC) {
  const int64_t minC = std::min(inC, outC), maxC = std::max(inC, outC);
  if (inC < 16 && (maxC > 16 || inC < 8))
    return false;
  return minC < 511 && inC * outC < 700000;
}

// The gfx1151 gate with the channels-last layout on, as code: a conv that
// can read channels-last also needs more than half a work group of tiles,
// with an odd side rounded up.
bool referenceChannelsLast(int64_t inC, int64_t outC, int64_t height,
                           int64_t width) {
  if (!referenceChannelsFirstFit(inC, outC))
    return false;
  if (inC % 8 != 0 || outC % 8 != 0)
    return true;
  return ((height + 1) / 2) * ((width + 1) / 2) > 32;
}

// The gfx1201 gate of a conv that stays channels-first with the layout on,
// as code: direct up to one work group of tiles while C * K <= 2^18.
bool referenceChannelsFirstFitGfx1201(int64_t inC, int64_t outC, int64_t height,
                                      int64_t width) {
  const int64_t maxC = std::max(inC, outC);
  if (inC < 16 && (maxC > 16 || inC < 8))
    return false;
  const int64_t tiles = ((height + 1) / 2) * ((width + 1) / 2);
  return !(tiles <= 64 && inC * outC <= (1 << 18));
}

// The gfx1201 gate with the channels-last layout on, as code: a conv that
// can read channels-last is also direct on a large image from 64 channels.
bool referenceChannelsLastGfx1201(int64_t inC, int64_t outC, int64_t height,
                                  int64_t width) {
  if (!referenceChannelsFirstFitGfx1201(inC, outC, height, width))
    return false;
  if (inC % 8 != 0 || outC % 8 != 0)
    return true;
  return !(height * width >= 576 * 672 && std::min(inC, outC) >= 64);
}

// A channel limit, plus a small image with a small filter.
bool referenceLoad(int64_t maxChannels, int64_t maxPixels, int64_t maxFilter,
                   int64_t inC, int64_t outC, int64_t height, int64_t width) {
  if (inC <= maxChannels)
    return true;
  return height * width <= maxPixels && inC * outC < maxFilter;
}

// The gate as hip-winograd-conv asks it: with the layout on, a conv whose
// channel counts fill the 8-channel loads is judged channels-last.
bool gateOf(const ConvLayoutParams &params, const ConvShape &s, bool layoutOn) {
  const bool channelsLast = layoutOn && s.inC % 8 == 0 && s.outC % 8 == 0;
  return winogradGate(params, s, channelsLast, layoutOn);
}

void expectGate(const ConvLayoutParams &params, ConvShape s, bool layoutOn,
                bool want) {
  expect(gateOf(params, s, layoutOn) == want,
         "gate " + params.key + (layoutOn ? " layout on " : " layout off ") +
             text(s) + " want " + std::to_string(want));
}

void expectLoad(const WinogradLoadRule &rule, ConvShape s, bool want) {
  expect(rule.admits(s) == want,
         "load " + text(s) + " want " + std::to_string(want));
}

// Every bound of every list, each with both neighbours, and sizes between.
const std::vector<int64_t> kChannels = {
    1,   3,   7,   8,   9,   12,  15,   16,   17,   24,  32,  40,  48,
    51,  56,  64,  72,  96,  120, 127,  128,  132,  136, 192, 216, 223,
    224, 232, 256, 287, 288, 320, 384,  385,  400,  456, 480, 504, 510,
    511, 512, 520, 640, 832, 840, 1024, 1384, 1392, 2048};
const std::vector<int64_t> kSides = {
    1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,   13,
    14,  16,  20,  21,  22,  26,  28,  31,  32,  33,  35,  36,   37,
    38,  40,  42,  47,  48,  49,  52,  53,  56,  64,  71,  72,   84,
    104, 106, 127, 128, 129, 136, 144, 168, 288, 576, 672, 1152, 1344};

void checkGrid() {
  const ConvLayoutParams &gfx1151 = findConvLayoutParams("gfx1151");
  const ConvLayoutParams &none = convLayoutParamsNone();
  const WinogradLoadRule fitted = winogradLoadRule(gfx1151, "params");
  const WinogradLoadRule unfitted = winogradLoadRule(none, "params");
  const WinogradLoadRule limit = winogradLoadRule(gfx1151, "64");
  const ConvLayoutParams &gfx1201 = findConvLayoutParams("gfx1201");
  const WinogradLoadRule fitted1201 = winogradLoadRule(gfx1201, "params");
  long points = 0, differ = 0;
  for (int64_t c : kChannels)
    for (int64_t k : kChannels)
      for (int64_t h : kSides)
        for (int64_t w : kSides) {
          const ConvShape s{c, k, h, w};
          const bool first = referenceChannelsFirst(c, k, h, w);
          const bool last = referenceChannelsLast(c, k, h, w);
          bool ok = gateOf(gfx1151, s, false) == first &&
                    gateOf(gfx1151, s, true) == last &&
                    // No fit: the channels-first gate with and without the
                    // layout.
                    gateOf(none, s, false) == first &&
                    gateOf(none, s, true) == first &&
                    // A conv that stays channels-first with the layout on.
                    winogradGate(gfx1151, s, false, true) ==
                        referenceChannelsFirstFit(c, k) &&
                    winogradGate(none, s, false, true) == first &&
                    fitted.admits(s) ==
                        referenceLoad(48, 52 * 52, 1 << 18, c, k, h, w) &&
                    !unfitted.admits(s) &&
                    limit.admits(s) == referenceLoad(64, 0, 0, c, k, h, w) &&
                    // gfx1201: the layout-off list is the shared one.
                    gateOf(gfx1201, s, false) == first &&
                    gateOf(gfx1201, s, true) ==
                        referenceChannelsLastGfx1201(c, k, h, w) &&
                    winogradGate(gfx1201, s, false, true) ==
                        referenceChannelsFirstFitGfx1201(c, k, h, w) &&
                    fitted1201.admits(s) == (c <= 48 || h * w <= 28 * 28);
          ++points;
          if (!ok && ++differ <= 10)
            expect(false, "grid " + text(s));
        }
  g_failures += differ > 10 ? static_cast<int>(differ - 10) : 0;
  std::printf("grid: %ld shapes, %ld differ\n", points, differ);
}

void checkPoints() {
  const ConvLayoutParams &p = findConvLayoutParams("gfx1151");
  // Without the layout: one point per clause.
  expectGate(p, {64, 64, 72, 84}, false, true);
  expectGate(p, {512, 512, 16, 16}, false, false);  // minC >= 511, side <= 32
  expectGate(p, {8, 32, 64, 64}, false, false);     // few input channels
  expectGate(p, {504, 1392, 16, 16}, false, false); // C * K >= 700000
  expectGate(p, {504, 1384, 16, 16}, false, true);
  expectGate(p, {224, 224, 32, 32}, false, true);
  expectGate(p, {224, 224, 40, 40}, false, false); // minC >= 224, side 33..47
  expectGate(p, {256, 320, 64, 64}, false, true);  // K in 288..384, side >= 48
  expectGate(p, {256, 256, 64, 64}, false, false);
  expectGate(p, {128, 128, 136, 136}, false, false); // minC >= 128, side >= 128
  expectGate(p, {120, 120, 136, 136}, false, true);
  // With the layout: the mid bands are Winograd.
  expectGate(p, {224, 224, 40, 40}, true, true);
  expectGate(p, {256, 256, 64, 64}, true, true);
  expectGate(p, {128, 128, 144, 168}, true, true);
  expectGate(p, {80, 80, 1152, 1344}, true, true);
  // 511 channels and above: direct at every size; minC decides.
  expectGate(p, {504, 504, 32, 32}, true, true);
  expectGate(p, {512, 512, 36, 42}, true, false);
  expectGate(p, {512, 256, 26, 26}, true, true);
  // Half a work group of tiles or less: direct.
  expectGate(p, {256, 256, 8, 16}, true, false); // 32 tiles
  expectGate(p, {256, 256, 6, 22}, true, true);  // 33 tiles
  // An odd side follows the tile bound, its tiles rounded up.
  expectGate(p, {96, 96, 35, 35}, true, true);   // 324 tiles
  expectGate(p, {456, 456, 12, 21}, true, true); // 66 tiles
  expectGate(p, {480, 480, 9, 9}, true, false);  // 25 tiles
  expectGate(p, {480, 240, 8, 11}, true, false); // 24 tiles
  expectGate(p, {64, 64, 71, 84}, true, true);
  expectGate(p, {192, 192, 143, 168}, true, true);
  // Channels that do not fill the 8-wide loads, and a conv whose input stays
  // channels-first: the channels-first fit of the arch, without a tile
  // bound and without the bands of the layout-off list.
  expectGate(p, {51, 80, 576, 672}, true, true);
  expectGate(p, {132, 132, 144, 168}, true, true);
  expectGate(p, {136, 136, 144, 168}, true, true);
  expect(winogradGate(p, {480, 240, 9, 9}, false, true),
         "stays channels-first: 25 tiles is Winograd");
  expect(winogradGate(p, {256, 256, 64, 64}, false, true),
         "stays channels-first: no mid band");
  expect(!winogradGate(p, {512, 512, 36, 42}, false, true),
         "stays channels-first: 511 channels and above direct");
  expect(!winogradGate(p, {256, 256, 64, 64}, false, false),
         "layout off: the layout-off list");

  const WinogradLoadRule load = winogradLoadRule(p, "params");
  expect(load.behindWinograd, "gfx1151 loads behind a Winograd conv");
  expectLoad(load, {32, 32, 576, 672}, true);
  expectLoad(load, {56, 56, 144, 168}, false);
  expectLoad(load, {64, 64, 26, 104}, true); // 2704 pixels
  expectLoad(load, {64, 64, 26, 106}, false);
  expectLoad(load, {504, 504, 32, 32}, true); // C * K below 2^18
  expectLoad(load, {512, 512, 32, 32}, false);
}

void checkPointsGfx1201() {
  const ConvLayoutParams &p = findConvLayoutParams("gfx1201");
  // Without the layout: the shared list.
  expectGate(p, {64, 64, 72, 84}, false, true);
  expectGate(p, {512, 512, 16, 16}, false, false);
  expectGate(p, {256, 256, 64, 64}, false, false);
  // With the layout. One work group of tiles or less with C * K <= 2^18:
  // direct, in both layouts.
  expectGate(p, {256, 256, 16, 16}, true, false); // 64 tiles
  expectGate(p, {256, 256, 16, 18}, true, true);  // 72 tiles
  expectGate(p, {456, 456, 12, 21}, true, true);  // 66 tiles, odd side
  expectGate(p, {512, 512, 16, 16}, true, false); // C * K = 2^18
  expectGate(p, {512, 520, 16, 16}, true, true);  // C * K above 2^18
  expectGate(p, {512, 1024, 13, 13}, true, true); // 49 tiles, large filter
  expectGate(p, {504, 1392, 16, 16}, true, true); // no filter-size bound
  expectGate(p, {512, 512, 36, 42}, true, true);  // no 511-channel band
  expectGate(p, {224, 224, 40, 40}, true, true);  // no mid band
  expectGate(p, {8, 32, 64, 64}, true, false);    // few input channels
  expect(!winogradGate(p, {132, 132, 16, 16}, false, true),
         "stays channels-first: 64 tiles is direct");
  expect(winogradGate(p, {132, 132, 144, 168}, false, true),
         "stays channels-first: Winograd above the tile bound");
  // A large image from 64 channels: direct when the conv reads
  // channels-last; pixels and the smaller channel count decide.
  expectGate(p, {64, 64, 576, 672}, true, false);
  expectGate(p, {80, 80, 1152, 1344}, true, false);
  expectGate(p, {64, 64, 576, 671}, true, true);
  expectGate(p, {64, 64, 288, 336}, true, true);
  expectGate(p, {48, 48, 1152, 1344}, true, true);
  expectGate(p, {56, 128, 576, 672}, true, true);
  expectGate(p, {51, 80, 576, 672}, true, true); // not channels-last
  expect(winogradGate(p, {64, 64, 576, 672}, false, true),
         "stays channels-first: no large-image clause");

  const WinogradLoadRule load = winogradLoadRule(p, "params");
  expect(load.list && !load.behindWinograd,
         "gfx1201 does not load behind a Winograd conv");
  expectLoad(load, {48, 48, 1152, 1344}, true);
  expectLoad(load, {56, 56, 144, 168}, false);
  expectLoad(load, {256, 256, 28, 28}, true); // 784 pixels
  expectLoad(load, {256, 256, 28, 30}, false);
  expectLoad(load, {512, 512, 24, 24}, true); // no filter bound
}

void checkEvaluator() {
  using F = ConvFeature;
  using V = ClauseVerdict;
  const ConvShape s{24, 40, 7, 10};
  expect(convFeature(s, F::InC) == 24 && convFeature(s, F::OutC) == 40 &&
             convFeature(s, F::MinC) == 24 && convFeature(s, F::MaxC) == 40 &&
             convFeature(s, F::Filter) == 960 &&
             convFeature(s, F::MinSide) == 7 &&
             convFeature(s, F::Pixels) == 70 &&
             convFeature(s, F::Tiles) == 20 && convFeature(s, F::Odd) == 1,
         "features of " + text(s));
  expect(convFeature({8, 8, 6, 10}, F::Odd) == 0 &&
             convFeature({8, 8, 6, 10}, F::Tiles) == 15,
         "features of an even shape");
  // The first matching clause wins; ranges are closed; a clause without a
  // range matches every shape; a list without a match gives its verdict.
  const ClauseList list{
      {{{within(F::InC, 16, 32)}, V::Direct},
       {{atLeast(F::InC, 32), atMost(F::Pixels, 100)}, V::AsChannelsFirst},
       {{above(F::InC, 64)}, V::Winograd}},
      V::ChannelsFirst};
  expect(evalClauseList(list, {16, 8, 4, 4}) == V::Direct, "lower bound");
  expect(evalClauseList(list, {32, 8, 4, 4}) == V::Direct, "first match wins");
  expect(evalClauseList(list, {33, 8, 10, 10}) == V::AsChannelsFirst,
         "conjunction");
  expect(evalClauseList(list, {33, 8, 10, 11}) == V::ChannelsFirst,
         "no clause matches");
  expect(evalClauseList(list, {64, 8, 20, 20}) == V::ChannelsFirst, "above");
  expect(evalClauseList(list, {65, 8, 20, 20}) == V::Winograd, "above + 1");
  expect(evalClauseList({{{{}, V::Direct}}, V::Winograd}, s) == V::Direct,
         "a clause without ranges");
  expect(evalClauseList({{}, V::Winograd}, s) == V::Winograd, "an empty list");
  expect(below(F::InC, 8).max == 7 && above(F::InC, 8).min == 9, "bounds");
}

// The gate's composition on a made-up set: the channels-last list defers to
// the channels-first list in force, the fitted channels-first list is read
// only with the layout on, and a table entry wins over the lists.
void checkGateComposition() {
  using F = ConvFeature;
  using V = ClauseVerdict;
  ConvLayoutParams p;
  p.gateCF = {{{{atLeast(F::InC, 100)}, V::Direct}}, V::Winograd};
  const ConvShape small{64, 64, 40, 40}, large{128, 128, 40, 40};
  expect(winogradGate(p, small, false, false), "CF: small");
  expect(!winogradGate(p, large, false, false), "CF: large");
  // No channels-last list: the channels-first list.
  expect(!winogradGate(p, large, true, true), "no CL list");
  p.gateCL =
      ClauseList{{{{atMost(F::InC, 64)}, V::Direct}}, V::AsChannelsFirst};
  expect(!winogradGate(p, small, true, true), "CL: small");
  expect(winogradGate(p, small, false, true), "CL list not read for CF");
  expect(!winogradGate(p, large, true, true), "CL defers to CF");
  p.gateCFFit = ClauseList{{}, V::Winograd};
  expect(winogradGate(p, large, true, true), "CL defers to the CF fit");
  expect(winogradGate(p, large, false, true), "the CF fit, layout on");
  expect(!winogradGate(p, large, false, false), "layout off: gateCF only");
  p.gateTable.push_back({large, /*channelsLast=*/true, /*winograd=*/false});
  expect(!winogradGate(p, large, true, true), "table entry wins");
  expect(winogradGate(p, large, false, true),
         "table entry of the other layout");
  expect(winogradGate(p, {128, 128, 40, 42}, true, true), "another shape");
}

void checkLookup() {
  // The product table: gfx1151 under its full name, the gfx120x family
  // (gfx1200 and gfx1201, fitted on gfx1201 and validated on both) and the
  // layout-only set (gfx1150, gfx1152, gfx1153 by alias).
  expect(convLayoutParamsTable().size() == 3 &&
             convLayoutParamsTable()[0].key == "gfx1151" &&
             convLayoutParamsTable()[1].key == "gfx120x" &&
             convLayoutParamsTable()[2].key == "gfx115x-layout",
         "the table has exactly gfx1151, gfx120x and gfx115x-layout");
  expect(findConvLayoutParams("gfx1151").key == "gfx1151", "gfx1151");
  expect(findConvLayoutParams("gfx1151:xnack-").key == "gfx1151",
         "target features are ignored");
  for (const char *arch : {"gfx1201", "gfx1200", "gfx1201:xnack-"})
    expect(findConvLayoutParams(arch).key == "gfx120x",
           std::string("'") + arch + "' takes the gfx120x set");
  expect(&findConvLayoutParams("gfx1200") == &findConvLayoutParams("gfx1201"),
         "gfx1200 and gfx1201 share one set");
  // gfx117x (gfx12 WMMA format) takes the gfx120x set by alias.
  for (const char *arch : {"gfx1170", "gfx1171", "gfx1172", "gfx1170:xnack-"})
    expect(&findConvLayoutParams(arch) == &findConvLayoutParams("gfx1201"),
           std::string("'") + arch + "' takes the gfx120x set");
  // Other gfx12 parts are not in the family, nor the other gfx11 parts.
  for (const char *arch :
       {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1154", "gfx1173",
        "gfx117x", "gfx1250", "gfx1251", "gfx125x", "gfx12", "gfx11", "gfx115x",
        "none", "", "x"})
    expect(&findConvLayoutParams(arch) == &convLayoutParamsNone(),
           std::string("no set for '") + arch + "'");
  const ConvLayoutParams &none = convLayoutParamsNone();
  expect(none.key == "none" && !none.winogradDefaultOn &&
             !none.layoutDefaultOn && none.winogradForms == 0 && !none.wLoad &&
             !none.gateCL && !none.gateCFFit && none.gateTable.empty() &&
             !none.loadBehindWinograd && none.eightWaveWork == 1500000,
         "the set without a fit");
  const ConvLayoutParams &gfx1151 = findConvLayoutParams("gfx1151");
  expect(gfx1151.winogradDefaultOn && gfx1151.layoutDefaultOn &&
             gfx1151.winogradForms ==
                 (kWinogradFormStore | kWinogradFormLoad |
                  kWinogradFormViewD2s | kWinogradFormViewUp2 |
                  kWinogradFormOddClass) &&
             gfx1151.gateCL && gfx1151.gateCFFit && gfx1151.gateTable.empty() &&
             gfx1151.wLoad && gfx1151.loadBehindWinograd &&
             gfx1151.eightWaveWork == 1500000 && !gfx1151.fit.empty(),
         "the gfx1151 set");
  // gfx1150, gfx1152 and gfx1153 take the layout-only set by alias: "none"
  // with the layout on by default.
  for (const char *arch : {"gfx1150", "gfx1152", "gfx1153", "gfx1152:xnack-"}) {
    const ConvLayoutParams &params = findConvLayoutParams(arch);
    expect(params.key == "gfx115x-layout" && params.layoutDefaultOn &&
               !params.winogradDefaultOn && params.winogradForms == 0 &&
               !params.wLoad && !params.gateCL && !params.gateCFFit &&
               params.gateTable.empty() && !params.loadBehindWinograd &&
               params.eightWaveWork == none.eightWaveWork &&
               !params.fit.empty(),
           std::string("'") + arch + "' takes the layout-only set");
  }
  const ConvLayoutParams &gfx1201 = findConvLayoutParams("gfx1201");
  expect(gfx1201.key == "gfx120x" && gfx1201.winogradDefaultOn &&
             gfx1201.layoutDefaultOn &&
             gfx1201.winogradForms == (kWinogradFormStore | kWinogradFormLoad |
                                       kWinogradFormOddClass) &&
             gfx1201.gateCL && gfx1201.gateCFFit && gfx1201.gateTable.empty() &&
             gfx1201.wLoad && !gfx1201.loadBehindWinograd &&
             gfx1201.eightWaveWork == 1500000 && !gfx1201.fit.empty(),
         "the gfx120x set");

  // The chain on a made-up table: full name, then the families from the
  // longest prefix, then nothing.
  std::vector<ConvLayoutParams> table(5);
  table[0].key = "gfx12";
  table[1].key = "gfx120x";
  table[2].key = "gfx1201";
  table[3].key = "gfx11";
  table[4].key = "gfx1151";
  auto keyOf = [&](const char *arch) -> std::string {
    const ConvLayoutParams *params = findConvLayoutParams(arch, table);
    return params ? params->key : "<null>";
  };
  expect(keyOf("gfx1201") == "gfx1201", "exact name first");
  expect(keyOf("gfx1200") == "gfx120x", "then the longest family");
  expect(keyOf("gfx1250") == "gfx12", "then the shorter family");
  expect(keyOf("gfx1151") == "gfx1151", "exact gfx1151");
  expect(keyOf("gfx1150:xnack-") == "gfx11", "gfx1150 -> gfx11");
  expect(keyOf("gfx1170") == "gfx120x", "gfx1170: the alias before families");
  expect(keyOf("gfx1173") == "gfx11", "gfx1173 has no alias");
  expect(keyOf("gfx1036") == "<null>", "no key");
  expect(keyOf("gfx120x") == "gfx120x", "a key names itself");
  expect(keyOf("") == "<null>" && keyOf("g") == "<null>", "short names");
}

void checkLists() {
  using V = ClauseVerdict;
  auto gateList = [](const ClauseList &list, bool channelsLast) {
    bool ok = list.clauses.size() <= kMaxClausesPerList &&
              (list.otherwise == V::Winograd || list.otherwise == V::Direct ||
               (channelsLast && list.otherwise == V::AsChannelsFirst));
    for (const Clause &clause : list.clauses)
      ok =
          ok && (clause.verdict == V::Winograd || clause.verdict == V::Direct ||
                 (channelsLast && clause.verdict == V::AsChannelsFirst));
    return ok;
  };
  auto loadList = [](const ClauseList &list) {
    bool ok = list.clauses.size() <= kMaxClausesPerList &&
              (list.otherwise == V::ChannelsLast ||
               list.otherwise == V::ChannelsFirst);
    for (const Clause &clause : list.clauses)
      ok = ok && (clause.verdict == V::ChannelsLast ||
                  clause.verdict == V::ChannelsFirst);
    return ok;
  };
  std::vector<const ConvLayoutParams *> sets = {&convLayoutParamsNone()};
  for (const ConvLayoutParams &params : convLayoutParamsTable())
    sets.push_back(&params);
  for (const ConvLayoutParams *p : sets) {
    expect(gateList(p->gateCF, false), p->key + ": gateCF verdicts");
    expect(!p->gateCFFit || gateList(*p->gateCFFit, false),
           p->key + ": gateCFFit verdicts");
    expect(!p->gateCL || gateList(*p->gateCL, true),
           p->key + ": gateCL verdicts");
    expect(!p->wLoad || loadList(*p->wLoad), p->key + ": wLoad verdicts");
    expect(!p->key.empty() && !p->fit.empty() && p->eightWaveWork > 0,
           p->key + ": key, fit, eightWaveWork");
  }
}

void checkLoadText() {
  const ConvLayoutParams &p = findConvLayoutParams("gfx1151");
  for (const char *off : {"off", "", "0", "-3", "x", "0:all"})
    expect(!winogradLoadRule(p, off).list &&
               !winogradLoadRule(p, off).admits({8, 8, 4, 4}),
           std::string("load '") + off + "' is off");
  const WinogradLoadRule limit = winogradLoadRule(p, "64");
  expect(limit.list && !limit.behindWinograd, "a channel limit");
  expectLoad(limit, {64, 64, 400, 400}, true);
  expectLoad(limit, {72, 72, 4, 4}, false);
  expect(winogradLoadRule(p, " 48:all ").behindWinograd, "48:all");
  expect(!winogradLoadRule(p, "48:x").behindWinograd, "48:x");
  // The set without a fit: no channels-last load.
  const WinogradLoadRule none =
      winogradLoadRule(convLayoutParamsNone(), "params");
  expect(!none.list && !none.behindWinograd, "params of none");
  expectLoad(none, {48, 48, 576, 672}, false);
  // A set without a load list.
  ConvLayoutParams bare;
  expect(!winogradLoadRule(bare, "params").list, "no load list");
}

} // namespace

int main() {
  checkEvaluator();
  checkGateComposition();
  checkLookup();
  checkLists();
  checkLoadText();
  checkPoints();
  checkPointsGfx1201();
  checkGrid();
  if (g_failures) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("all checks passed\n");
  return 0;
}
