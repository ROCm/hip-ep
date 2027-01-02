/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free check of the conv rules as data: the clause evaluator
// (WinogradGate.h), the parameter sets and their lookup
// (ConvLayoutParams.h). The lists of the table are compared on a dense grid
// of shapes with the rules written out as code below.

#include "hip/RocMlir/Transforms/ConvLayoutParams.h"
#include "winograd_conv_f32.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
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

// A clause list as text: "<feature>:<min>..<max> -> <verdict>; ...".
std::string clauseText(const ClauseList &list) {
  std::string text;
  auto bound = [](int64_t v) {
    return v == std::numeric_limits<int64_t>::min() ||
                   v == std::numeric_limits<int64_t>::max()
               ? std::string()
               : std::to_string(v);
  };
  for (const Clause &clause : list.clauses) {
    for (const FeatureRange &range : clause.ranges)
      text += std::to_string(static_cast<int>(range.feature)) + ":" +
              bound(range.min) + ".." + bound(range.max) + " ";
    text += "-> " + std::to_string(static_cast<int>(clause.verdict)) + "; ";
  }
  return text + "-> " + std::to_string(static_cast<int>(list.otherwise));
}

void checkLookup() {
  // The product table: gfx1151 under its full name, the gfx120x family
  // (gfx1200 and gfx1201, fitted on gfx1201 and validated on both; gfx1200 is a
  // set of its own for the fp32 gate) and the
  // layout-only set (gfx1150, gfx1153, gfx1171 and gfx1172 by alias; gfx1152
  // and gfx1170 are sets of their own for the fp32 gate).
  expect(
      convLayoutParamsTable().size() == 6 &&
          convLayoutParamsTable()[0].key == "gfx1151" &&
          convLayoutParamsTable()[1].key == "gfx1200" &&
          convLayoutParamsTable()[2].key == "gfx120x" &&
          convLayoutParamsTable()[3].key == "gfx1152" &&
          convLayoutParamsTable()[4].key == "gfx1170" &&
          convLayoutParamsTable()[5].key == "layout-only",
      "the table has exactly gfx1151, gfx1200, gfx120x, gfx1152, gfx1170 and "
      "layout-only");
  expect(findConvLayoutParams("gfx1151").key == "gfx1151", "gfx1151");
  expect(findConvLayoutParams("gfx1151:xnack-").key == "gfx1151",
         "target features are ignored");
  for (const char *arch : {"gfx1201", "gfx1200", "gfx1201:xnack-"})
    expect(findConvLayoutParams(arch).artifactKey() == "gfx120x",
           std::string("'") + arch + "' takes the gfx120x set");
  // gfx1200 has its own fp32 gate and fit; every fp16 value and the artifact
  // key are the family's.
  const ConvLayoutParams &gfx1200 = findConvLayoutParams("gfx1200");
  const ConvLayoutParams &gfx1201 = findConvLayoutParams("gfx1201");
  auto listText = [](const std::optional<ClauseList> &list) {
    return list ? clauseText(*list) : "-";
  };
  expect(gfx1200.key == "gfx1200" && gfx1201.key == "gfx120x" &&
             gfx1200.fit == gfx1201.fit && gfx1200.fitF32 != gfx1201.fitF32 &&
             gfx1200.winogradDefaultOn == gfx1201.winogradDefaultOn &&
             gfx1200.layoutDefaultOn == gfx1201.layoutDefaultOn &&
             gfx1200.winogradForms == gfx1201.winogradForms &&
             clauseText(gfx1200.gateCF) == clauseText(gfx1201.gateCF) &&
             listText(gfx1200.gateCFFit) == listText(gfx1201.gateCFFit) &&
             listText(gfx1200.gateCL) == listText(gfx1201.gateCL) &&
             listText(gfx1200.wLoad) == listText(gfx1201.wLoad) &&
             gfx1200.loadBehindWinograd == gfx1201.loadBehindWinograd &&
             gfx1200.eightWaveWork == gfx1201.eightWaveWork,
         "gfx1200 has the fp16 values of gfx1201");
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
  // gfx1150, gfx1152, gfx1153 and gfx117x take the layout-only set, by alias or
  // (gfx1152, gfx1170) as a set that differs in the fp32 gate alone: "none"
  // with the layout on by default.
  for (const char *arch : {"gfx1150", "gfx1152", "gfx1153", "gfx1152:xnack-",
                           "gfx1170", "gfx1171", "gfx1172", "gfx1170:xnack-"}) {
    const ConvLayoutParams &params = findConvLayoutParams(arch);
    const ConvLayoutParams &family = findConvLayoutParams("gfx1150");
    const std::string name = llvm::StringRef(arch).split(':').first.str();
    const bool own = name == "gfx1152" || name == "gfx1170";
    expect(
        params.key == (own ? name : "layout-only") &&
            params.artifactKey() == "layout-only" && params.fit == family.fit &&
            (params.fitF32 != family.fitF32) == own &&
            clauseText(params.gateCF) == clauseText(family.gateCF) &&
            params.layoutDefaultOn && !params.winogradDefaultOn &&
            params.winogradForms == 0 && !params.wLoad && !params.gateCL &&
            !params.gateCFFit && params.gateTable.empty() &&
            !params.loadBehindWinograd &&
            params.eightWaveWork == none.eightWaveWork && !params.fit.empty(),
        std::string("'") + arch + "' takes the layout-only set");
  }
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
  std::vector<ConvLayoutParams> table(6);
  table[0].key = "gfx12";
  table[1].key = "gfx120x";
  table[2].key = "gfx1201";
  table[3].key = "gfx11";
  table[4].key = "gfx1151";
  table[5].key = "layout-only";
  auto keyOf = [&](const char *arch) -> std::string {
    const ConvLayoutParams *params = findConvLayoutParams(arch, table);
    return params ? params->key : "<null>";
  };
  expect(keyOf("gfx1201") == "gfx1201", "exact name first");
  expect(keyOf("gfx1200") == "gfx120x", "then the longest family");
  expect(keyOf("gfx1250") == "gfx12", "then the shorter family");
  expect(keyOf("gfx1151") == "gfx1151", "exact gfx1151");
  expect(keyOf("gfx1150:xnack-") == "layout-only",
         "gfx1150: the alias before families");
  expect(keyOf("gfx1171") == "layout-only",
         "gfx1171: the alias before families");
  expect(keyOf("gfx1100") == "gfx11", "gfx1100 -> gfx11");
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

// The fp32 gate of gfx1151 on 43 shapes of models that its fit did not use: the
// time of the Winograd kernel over that of the tuned direct conv. It admits no
// shape that lost and refuses two (16x16@256x256 and 128x128@14x14).
void checkF32Points() {
  const ConvLayoutParams &p = findConvLayoutParams("gfx1151");
  struct Point {
    ConvShape shape;
    double ratio;
  } points[] = {
      {{512, 512, 16, 16}, 0.40},   {{128, 64, 192, 240}, 0.45},
      {{256, 256, 32, 32}, 0.46},   {{512, 512, 24, 30}, 0.46},
      {{128, 128, 28, 28}, 0.48},   {{384, 384, 36, 24}, 0.50},
      {{424, 424, 72, 84}, 0.55},   {{64, 32, 576, 672}, 0.56},
      {{160, 32, 250, 250}, 0.56},  {{64, 64, 200, 200}, 0.58},
      {{768, 128, 72, 84}, 0.58},   {{64, 64, 1000, 1000}, 0.58},
      {{256, 512, 12, 12}, 0.58},   {{128, 64, 544, 512}, 0.59},
      {{384, 384, 72, 84}, 0.59},   {{256, 256, 256, 256}, 0.59},
      {{64, 64, 512, 512}, 0.61},   {{336, 336, 72, 48}, 0.61},
      {{128, 128, 112, 112}, 0.62}, {{64, 64, 128, 128}, 0.62},
      {{112, 112, 192, 336}, 0.62}, {{64, 64, 1024, 1024}, 0.62},
      {{192, 64, 250, 250}, 0.62},  {{128, 128, 144, 168}, 0.63},
      {{64, 64, 384, 480}, 0.63},   {{192, 192, 64, 64}, 0.64},
      {{80, 320, 256, 352}, 0.64},  {{192, 192, 96, 120}, 0.65},
      {{80, 80, 1152, 1344}, 0.66}, {{512, 512, 128, 128}, 0.66},
      {{80, 80, 512, 704}, 0.67},   {{256, 256, 72, 84}, 0.68},
      {{96, 96, 256, 256}, 0.69},   {{32, 32, 288, 288}, 0.71},
      {{72, 72, 192, 240}, 0.71},   {{128, 256, 48, 60}, 0.73},
      {{32, 32, 576, 672}, 0.74},   {{48, 96, 128, 128}, 0.75},
      {{48, 48, 384, 384}, 0.80},   {{48, 48, 576, 672}, 0.82},
      {{48, 48, 448, 576}, 0.85},   {{128, 128, 14, 14}, 0.94},
      {{16, 16, 256, 256}, 1.15},
  };
  unsigned admitted = 0;
  for (const Point &point : points) {
    if (!winogradGateF32(p, point.shape))
      continue;
    ++admitted;
    expect(point.ratio < 0.97,
           "fp32 gate admits " + text(point.shape) + ", which did not win");
  }
  expect(admitted == 41, "fp32 points admitted: " + std::to_string(admitted));
  // Direct: few tiles, a filter store far above the last cache, and more than a
  // third of padded K rows (33 and 40 -> 64).
  for (const ConvShape &shape :
       {ConvShape{512, 512, 8, 8}, ConvShape{1024, 1024, 96, 100},
        ConvShape{64, 33, 128, 128}, ConvShape{64, 40, 128, 128}})
    expect(!winogradGateF32(p, shape), "fp32 gate refuses " + text(shape));
  // gfx1201 keeps the unmeasured sizes next to a losing point direct.
  const ConvLayoutParams &big = findConvLayoutParams("gfx1201");
  for (const ConvShape &shape :
       {ConvShape{32, 32, 42, 42}, ConvShape{64, 32, 42, 42},
        ConvShape{64, 64, 28, 28}, ConvShape{96, 96, 30, 30}})
    expect(!winogradGateF32(big, shape) && winogradGateF32(p, shape),
           "gfx1201 alone refuses " + text(shape));
  for (const ConvShape &shape :
       {ConvShape{32, 32, 46, 50}, ConvShape{64, 64, 34, 34}})
    expect(winogradGateF32(big, shape), "gfx1201 admits " + text(shape));
  // The set none has no fp32 list. fp32 is on by default in the sets whose
  // whole models were measured, and opt-in in the others.
  expect(!winogradGateF32(convLayoutParamsNone(), {64, 64, 128, 128}),
         "no fp32 gate in the set none");
  for (const ConvLayoutParams &set : convLayoutParamsTable()) {
    expect(set.gateF32.has_value(), set.key + ": fp32 list");
    const bool on = llvm::is_contained(
        {"gfx1151", "gfx1152", "gfx1170", "gfx1200", "gfx120x"}, set.key);
    expect(set.winogradF32DefaultOn == on, set.key + ": fp32 default");
    expect(!set.gateF32 || !set.fitF32.empty(),
           set.key + ": an fp32 list has a fit");
  }
}

// The fp32 gates of gfx1201, gfx1200 and gfx1151 on measured shapes: the time
// of the Winograd kernel over that of the tuned direct conv, 0 where it was not
// measured. No admitted shape lost. The shapes near the bounds, those with
// filters above 768x768, and the 34 held-out ones that the fit did not see.
void checkF32GridPoints() {
  struct {
    ConvShape shape;
    double gfx1201, gfx1200, gfx1151;
  } points[] = {
      {{16, 16, 120, 130}, 1.00, 0.00, 0.99},
      {{16, 16, 380, 390}, 1.09, 1.13, 1.03},
      {{16, 32, 128, 128}, 0.84, 0.86, 0.80},
      {{32, 16, 128, 128}, 0.90, 0.88, 0.89},
      {{8, 64, 128, 130}, 1.00, 1.06, 0.91},
      {{64, 8, 128, 130}, 1.02, 1.22, 1.32},
      {{32, 32, 16, 16}, 2.03, 0.00, 2.07},
      {{32, 32, 28, 28}, 1.67, 1.21, 1.31},
      {{32, 32, 34, 34}, 1.20, 0.91, 1.06},
      {{32, 32, 46, 50}, 0.92, 0.64, 0.70},
      {{16, 64, 250, 260}, 0.90, 0.00, 0.77},
      {{32, 64, 24, 24}, 1.16, 0.87, 1.11},
      {{64, 32, 28, 28}, 1.56, 1.08, 1.18},
      {{32, 64, 42, 34}, 0.74, 0.57, 0.61},
      {{64, 32, 40, 40}, 1.07, 0.81, 0.98},
      {{48, 48, 14, 14}, 1.33, 1.16, 1.39},
      {{48, 48, 20, 20}, 1.36, 0.95, 1.34},
      {{72, 32, 30, 26}, 1.35, 0.96, 1.07},
      {{48, 48, 28, 28}, 0.98, 0.72, 0.86},
      {{64, 64, 10, 12}, 1.22, 1.18, 1.53},
      {{64, 64, 14, 14}, 1.15, 0.00, 1.30},
      {{64, 64, 18, 18}, 1.14, 0.00, 0.93},
      {{64, 64, 24, 24}, 1.02, 0.71, 1.00},
      {{32, 128, 106, 164}, 0.71, 0.68, 0.65},
      {{160, 48, 146, 20}, 0.42, 0.43, 0.55},
      {{96, 96, 12, 12}, 1.84, 1.43, 1.62},
      {{96, 96, 16, 16}, 1.55, 0.00, 1.17},
      {{96, 96, 24, 24}, 1.04, 0.00, 0.79},
      {{48, 192, 84, 68}, 0.55, 0.56, 0.56},
      {{72, 160, 90, 78}, 0.65, 0.72, 0.72},
      {{512, 24, 34, 34}, 0.90, 0.65, 0.88},
      {{128, 128, 12, 12}, 1.19, 0.00, 1.34},
      {{128, 128, 14, 16}, 1.18, 0.82, 1.02},
      {{128, 128, 18, 18}, 0.82, 0.56, 0.68},
      {{128, 128, 20, 20}, 0.83, 0.00, 0.83},
      {{128, 128, 512, 4}, 0.91, 0.47, 0.48},
      {{128, 128, 4, 512}, 0.93, 0.00, 0.48},
      {{32, 512, 220, 158}, 0.77, 0.77, 0.76},
      {{192, 96, 12, 12}, 1.61, 1.32, 1.56},
      {{192, 96, 436, 54}, 0.57, 0.65, 0.70},
      {{448, 48, 368, 314}, 0.60, 0.61, 0.70},
      {{160, 160, 296, 324}, 0.64, 0.73, 0.69},
      {{160, 192, 140, 126}, 0.55, 0.67, 0.54},
      {{160, 192, 104, 202}, 0.56, 0.64, 0.52},
      {{256, 128, 46, 54}, 0.44, 0.43, 0.42},
      {{192, 192, 10, 12}, 0.99, 0.72, 0.93},
      {{128, 320, 50, 46}, 0.45, 0.46, 0.62},
      {{512, 96, 38, 38}, 0.42, 0.54, 0.40},
      {{640, 80, 18, 14}, 0.96, 0.85, 1.08},
      {{160, 384, 40, 28}, 0.41, 0.49, 0.49},
      {{768, 80, 82, 64}, 0.31, 0.43, 0.42},
      {{256, 256, 8, 8}, 1.25, 1.07, 1.38},
      {{256, 256, 10, 10}, 0.93, 0.68, 0.89},
      {{256, 256, 12, 12}, 0.85, 0.00, 0.84},
      {{256, 256, 16, 18}, 0.58, 0.00, 0.62},
      {{256, 256, 20, 20}, 0.55, 0.00, 0.55},
      {{64, 1024, 182, 332}, 0.68, 0.68, 0.74},
      {{512, 144, 10, 78}, 0.35, 0.49, 0.40},
      {{256, 320, 24, 40}, 0.94, 0.41, 0.41},
      {{256, 512, 8, 8}, 0.88, 0.76, 0.94},
      {{512, 256, 8, 8}, 1.00, 1.04, 1.33},
      {{512, 256, 24, 28}, 0.36, 0.44, 0.55},
      {{1024, 128, 24, 42}, 0.38, 0.32, 0.37},
      {{384, 384, 8, 12}, 0.82, 0.58, 0.82},
      {{384, 384, 10, 10}, 0.74, 0.50, 0.73},
      {{384, 384, 14, 14}, 0.52, 0.00, 0.55},
      {{256, 768, 14, 16}, 0.41, 0.47, 0.48},
      {{512, 512, 8, 10}, 0.71, 0.61, 0.89},
      {{512, 512, 10, 10}, 0.60, 0.45, 0.53},
      {{512, 512, 18, 18}, 0.32, 0.00, 0.47},
      {{640, 448, 16, 658}, 0.52, 0.53, 0.57},
      {{1024, 320, 278, 218}, 0.56, 0.54, 0.55},
      {{512, 768, 60, 186}, 0.58, 0.59, 0.56},
      {{512, 768, 230, 284}, 0.59, 0.58, 0.57},
      {{640, 768, 28, 50}, 0.42, 0.46, 0.61},
      {{512, 1024, 14, 14}, 0.68, 0.35, 0.41},
      {{1024, 512, 90, 80}, 0.56, 0.53, 0.67},
      {{1024, 512, 154, 226}, 0.56, 0.56, 0.59},
      {{768, 768, 6, 8}, 0.75, 0.80, 0.95},
      {{768, 768, 8, 8}, 0.74, 0.69, 0.72},
      {{768, 768, 10, 10}, 0.46, 0.00, 0.48},
      {{768, 768, 16, 16}, 0.35, 0.00, 0.50},
      {{1024, 768, 154, 140}, 0.57, 1.09, 0.95},
      {{1024, 1024, 6, 6}, 0.62, 0.82, 0.74},
      {{1024, 1024, 8, 8}, 0.54, 0.00, 0.76},
      {{1024, 1024, 12, 16}, 0.52, 0.52, 0.46},
      {{1024, 1024, 14, 14}, 0.51, 0.35, 0.38},
      {{1024, 1024, 24, 24}, 0.45, 0.00, 0.52},
      {{1024, 1024, 48, 48}, 0.53, 0.00, 0.67},
      {{1024, 1024, 96, 100}, 0.58, 1.22, 1.29},
      {{1024, 1024, 150, 160}, 0.60, 1.24, 1.36},
      {{960, 1536, 16, 16}, 0.44, 0.00, 0.64},
      {{960, 1536, 34, 34}, 0.69, 0.74, 1.45},
      {{960, 1536, 70, 90}, 0.80, 1.21, 1.83},
      {{1536, 1536, 16, 18}, 0.54, 0.68, 0.75},
      {{1536, 1536, 34, 34}, 0.68, 0.84, 1.33},
  };
  const char *kArchs[] = {"gfx1201", "gfx1200", "gfx1151"};
  unsigned admitted[3] = {0, 0, 0};
  for (const auto &point : points) {
    const double ratio[3] = {point.gfx1201, point.gfx1200, point.gfx1151};
    for (int i = 0; i < 3; ++i) {
      const char *arch = kArchs[i];
      if (ratio[i] == 0.0 ||
          !winogradGateF32(findConvLayoutParams(arch), point.shape))
        continue;
      ++admitted[i];
      expect(ratio[i] < 0.97, std::string(arch) + " admits " +
                                  text(point.shape) + ", which did not win");
    }
  }
  expect(admitted[0] == 58 && admitted[1] == 42 && admitted[2] == 52,
         "admitted points: " + std::to_string(admitted[0]) + ", " +
             std::to_string(admitted[1]) + ", " + std::to_string(admitted[2]));
}

// The fp32 gates of gfx1152 and gfx1170 on all measured shapes, 0 where it was
// not measured: the session time with Winograd over that with the tuned direct
// conv. No admitted shape is slower. Equal runs on gfx1170 differ by more than
// 10%.
void checkF32SmallGpuPoints() {
  struct {
    ConvShape shape;
    double gfx1152, gfx1170;
  } points[] = {
      {{16, 64, 250, 260}, 0.91, 0.94},    {{32, 16, 128, 128}, 1.08, 1.19},
      {{32, 32, 16, 16}, 1.06, 1.10},      {{32, 32, 28, 28}, 0.84, 0.96},
      {{32, 32, 46, 50}, 0.90, 0.89},      {{32, 64, 24, 24}, 0.89, 0.89},
      {{32, 64, 42, 34}, 0.92, 0.91},      {{32, 128, 106, 164}, 0.74, 0.97},
      {{32, 512, 220, 158}, 1.30, 0.89},   {{48, 48, 40, 40}, 0.78, 0.87},
      {{48, 48, 96, 96}, 0.79, 0.78},      {{48, 192, 84, 68}, 0.69, 0.85},
      {{64, 32, 40, 40}, 0.78, 0.72},      {{64, 48, 150, 160}, 0.81, 0.97},
      {{64, 64, 64, 68}, 0.73, 0.68},      {{64, 64, 380, 390}, 0.69, 0.83},
      {{64, 1024, 182, 332}, 1.15, 0.00},  {{72, 32, 30, 26}, 0.80, 0.76},
      {{72, 160, 90, 78}, 0.73, 0.87},     {{80, 80, 250, 260}, 0.71, 0.79},
      {{96, 96, 12, 12}, 0.75, 0.86},      {{96, 96, 24, 24}, 0.51, 0.90},
      {{96, 96, 500, 520}, 0.69, 0.73},    {{128, 100, 56, 56}, 0.69, 0.80},
      {{128, 128, 12, 12}, 0.81, 0.83},    {{128, 128, 20, 20}, 0.71, 0.62},
      {{128, 128, 70, 90}, 0.62, 0.85},    {{128, 320, 50, 46}, 0.74, 0.84},
      {{160, 48, 146, 20}, 0.70, 0.78},    {{160, 160, 70, 90}, 0.70, 0.80},
      {{160, 160, 296, 324}, 1.06, 0.97},  {{160, 192, 104, 202}, 0.94, 0.78},
      {{160, 192, 140, 126}, 0.89, 0.78},  {{160, 384, 40, 28}, 0.76, 0.83},
      {{192, 96, 12, 12}, 0.78, 0.74},     {{192, 96, 436, 54}, 0.60, 0.84},
      {{192, 192, 62, 64}, 0.57, 0.81},    {{192, 192, 150, 160}, 0.93, 0.78},
      {{192, 192, 380, 390}, 1.05, 0.00},  {{256, 32, 64, 64}, 0.64, 0.65},
      {{256, 128, 46, 54}, 0.63, 0.76},    {{256, 256, 8, 8}, 0.75, 0.76},
      {{256, 256, 12, 12}, 0.72, 0.66},    {{256, 320, 24, 40}, 0.62, 0.80},
      {{256, 768, 14, 16}, 0.70, 0.70},    {{384, 384, 10, 10}, 0.59, 0.61},
      {{384, 384, 14, 14}, 0.58, 0.78},    {{448, 48, 368, 314}, 0.89, 0.00},
      {{512, 16, 64, 64}, 0.86, 1.05},     {{512, 64, 28, 28}, 0.53, 0.59},
      {{512, 64, 120, 130}, 0.58, 0.73},   {{512, 96, 38, 38}, 0.68, 0.76},
      {{512, 144, 10, 78}, 0.68, 0.81},    {{512, 256, 8, 8}, 0.67, 0.62},
      {{512, 256, 24, 28}, 0.59, 0.80},    {{512, 512, 18, 18}, 0.69, 0.85},
      {{512, 512, 36, 36}, 0.72, 0.73},    {{512, 512, 70, 90}, 0.83, 0.85},
      {{512, 768, 60, 186}, 0.72, 0.00},   {{640, 80, 18, 14}, 0.60, 0.56},
      {{640, 448, 16, 658}, 0.89, 0.00},   {{640, 640, 120, 130}, 0.89, 0.00},
      {{640, 768, 28, 50}, 0.81, 0.73},    {{768, 80, 82, 64}, 0.50, 0.69},
      {{768, 768, 6, 8}, 0.77, 0.89},      {{768, 768, 8, 8}, 0.70, 0.76},
      {{1024, 128, 24, 42}, 0.48, 0.78},   {{1024, 512, 90, 80}, 0.62, 0.00},
      {{1024, 1024, 96, 100}, 0.87, 0.00}, {{1536, 1536, 16, 18}, 0.71, 0.65},
      {{1536, 1536, 34, 34}, 0.71, 0.00},
  };
  unsigned admitted[2] = {0, 0};
  for (const auto &point : points)
    for (int i = 0; i < 2; ++i) {
      const char *arch = i ? "gfx1170" : "gfx1152";
      const double ratio = i ? point.gfx1170 : point.gfx1152;
      if (ratio == 0.0 ||
          !winogradGateF32(findConvLayoutParams(arch), point.shape))
        continue;
      ++admitted[i];
      expect(ratio < (i ? 0.98 : 0.97), std::string(arch) + " admits " +
                                            text(point.shape) +
                                            ", which did not win");
    }
  expect(admitted[0] == 61 && admitted[1] == 55,
         "admitted points: " + std::to_string(admitted[0]) + ", " +
             std::to_string(admitted[1]));
}

// The compiler's padded tiles are the kernel library's, and a clause can bound
// them. No set does yet.
void checkF32TilePadding() {
  for (int64_t k : {32, 64, 80}) // one of each block
    for (int64_t h = 2; h <= 160; h += 2)
      for (int64_t w = 4; w <= 160; w += 2) {
        const int rows = hip_winograd_f32_k_rows(k);
        expect(rows == k && winogradF32PaddedTiles({64, k, h, w}) ==
                                hip_winograd_f32_tile_groups(rows, h, w) *
                                    hip_winograd_f32_tiles(rows),
               "padded fp32 tiles at " + text({64, k, h, w}));
      }
  // 81 tiles in 3 groups of 32, 4 of 24 and 2 of 64; no padding.
  auto percent = [](const ConvShape &shape) {
    return convFeature(shape, ConvFeature::F32TilePercent);
  };
  expect(percent({64, 64, 18, 18}) == 119, "tile padding at 18x18");
  expect(percent({64, 80, 18, 18}) == 119, "tile padding of 80 rows");
  expect(percent({64, 32, 18, 18}) == 159, "tile padding of 32 rows");
  expect(percent({64, 64, 128, 128}) == 100, "no tile padding at 128x128");
  ConvLayoutParams set = findConvLayoutParams("gfx1151");
  set.gateF32->clauses.push_back(
      {{above(ConvFeature::F32TilePercent, 135)}, ClauseVerdict::Direct});
  expect(!winogradGateF32(set, {256, 256, 12, 12}) &&
             winogradGateF32(set, {256, 256, 18, 18}),
         "a clause on the tile padding");
}

// The limit on the padded K rows is the set's.
void checkF32RowPadding() {
  ConvLayoutParams set = findConvLayoutParams("gfx1151");
  for (int64_t k = 1; k <= 256; ++k)
    expect(winogradF32RowPaddingFits(set, k) ==
               (3 * winogradF32StoreRows(k) <= 4 * k),
           "K padding of " + std::to_string(k) + " filters");
  set.f32MaxRowPadding = {5, 4};
  expect(!winogradGateF32(set, {48, 48, 128, 128}) &&
             winogradGateF32(set, {80, 80, 128, 128}),
         "a tighter limit on the K padding");
}

// The artifact key names the fp32 values by fitF32 alone. A change of a value
// fails here: change fitF32 with it, then both strings. A change of a rule of
// hip-winograd-conv does not fail here and needs a new fitF32 too.
void checkF32Fit() {
  const ConvLayoutParams &p = findConvLayoutParams("gfx1151");
  const std::string small =
      "2:..23 -> 1; 7:..19 -> 1; 7:..32 4:..131072 -> 1; 7:..64 4:..65535 -> "
      "1; 7:..144 4:..16383 -> 1; 7:..400 4:..4095 -> 1; 4:2359297.. -> 1; ";
  const std::string smallGpu =
      "2:..23 -> 1; 7:..11 -> 1; 7:..35 4:..65535 -> 1; 7:..144 4:..4095 -> 1; "
      "7:6001.. 3:97.. -> 1; 4:2359297.. -> 1; ";
  struct {
    const char *arch, *fit, *last;
    bool smallGpuList = false;
  } fits[] = {{"gfx1201", "20270102n",
               "7:..574 4:..4095 -> 1; 7:..288 4:..16383 -> 1; "
               "4:1048577.. 7:1576.. -> 1; -> 0"},
              {"gfx1200", "20270102s", "4:589825.. 7:290.. -> 1; -> 0"},
              {"gfx1151", "20270102",
               "4:1048577.. 7:73.. -> 1; 4:589825.. 7:577.. -> 1; -> 0"},
              {"gfx1150", "20270102p",
               "4:1048577.. 7:73.. -> 1; 4:589825.. 7:577.. -> 1; -> 0"},
              {"gfx1152", "20270102k", "4:1048577.. 7:290.. -> 1; -> 0", true},
              {"gfx1170", "20270102q",
               "4:1048577.. 7:73.. -> 1; 4:262145.. 7:1576.. -> 1; -> 0",
               true}};
  for (const auto &f : fits) {
    const ConvLayoutParams &set = findConvLayoutParams(f.arch);
    expect(set.fitF32 == f.fit &&
               clauseText(*set.gateF32) ==
                   (f.smallGpuList ? smallGpu : small) + f.last &&
               set.f32MaxRowPadding.num == 4 && set.f32MaxRowPadding.den == 3,
           std::string("the fp32 fit of ") + f.arch + ": " + set.fitF32 + " " +
               clauseText(*set.gateF32));
  }
  // The fp16 fits, which name every artifact with Winograd.
  expect(p.fit == "20261219b" &&
             findConvLayoutParams("gfx1201").fit == "20261220" &&
             findConvLayoutParams("gfx1152").fit == "20261221",
         "the fp16 fits");
}

// The compiler's size of the fp32 filter store is the kernel library's.
void checkF32Store() {
  for (int64_t k = 1; k <= 2048; ++k) {
    const int64_t rows =
        hip_winograd_f32_round_up(k, hip_winograd_f32_k_rows(k));
    expect(winogradF32StoreRows(k) == rows &&
               winogradF32StoreBytes(24, k) == 64 * rows * 24,
           "fp32 store of " + std::to_string(k) + " filters");
  }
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
  checkF32Points();
  checkF32GridPoints();
  checkF32SmallGpuPoints();
  checkF32Store();
  checkF32TilePadding();
  checkF32RowPadding();
  checkF32Fit();
  if (g_failures) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("all checks passed\n");
  return 0;
}
