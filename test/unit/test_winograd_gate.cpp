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

void expectGate(const ConvLayoutParams &params, ConvShape s, bool want) {
  expect(winogradGate(params, s) == want, "gate " + params.key + " " + text(s) +
                                              " want " + std::to_string(want));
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
  long points = 0, differ = 0;
  for (int64_t c : kChannels)
    for (int64_t k : kChannels)
      for (int64_t h : kSides)
        for (int64_t w : kSides) {
          const ConvShape s{c, k, h, w};
          const bool first = referenceChannelsFirst(c, k, h, w);
          const bool ok = winogradGate(gfx1151, s) == first &&
                          winogradGate(none, s) == first;
          ++points;
          if (!ok && ++differ <= 10)
            expect(false, "grid " + text(s));
        }
  g_failures += differ > 10 ? static_cast<int>(differ - 10) : 0;
  std::printf("grid: %ld shapes, %ld differ\n", points, differ);
}

void checkPoints() {
  const ConvLayoutParams &p = findConvLayoutParams("gfx1151");
  // One point per clause.
  expectGate(p, {64, 64, 72, 84}, true);
  expectGate(p, {512, 512, 16, 16}, false);  // minC >= 511, side <= 32
  expectGate(p, {8, 32, 64, 64}, false);     // few input channels
  expectGate(p, {504, 1392, 16, 16}, false); // C * K >= 700000
  expectGate(p, {504, 1384, 16, 16}, true);
  expectGate(p, {224, 224, 32, 32}, true);
  expectGate(p, {224, 224, 40, 40}, false); // minC >= 224, side 33..47
  expectGate(p, {256, 320, 64, 64}, true);  // K in 288..384, side >= 48
  expectGate(p, {256, 256, 64, 64}, false);
  expectGate(p, {128, 128, 136, 136}, false); // minC >= 128, side >= 128
  expectGate(p, {120, 120, 136, 136}, true);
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

void checkLookup() {
  expect(convLayoutParamsTable().size() == 1 &&
             convLayoutParamsTable()[0].key == "gfx1151",
         "the table has exactly gfx1151");
  expect(findConvLayoutParams("gfx1151").key == "gfx1151", "gfx1151");
  expect(findConvLayoutParams("gfx1151:xnack-").key == "gfx1151",
         "target features are ignored");
  for (const char *arch :
       {"gfx1100", "gfx1150", "gfx1152", "gfx1170", "gfx1200", "gfx1201",
        "gfx1250", "gfx12", "gfx11", "gfx115x", "none", "", "x"})
    expect(&findConvLayoutParams(arch) == &convLayoutParamsNone(),
           std::string("no set for '") + arch + "'");
  const ConvLayoutParams &none = convLayoutParamsNone();
  expect(none.key == "none" && !none.winogradDefaultOn &&
             none.eightWaveWork == 1500000,
         "the set without a fit");
  const ConvLayoutParams &gfx1151 = findConvLayoutParams("gfx1151");
  expect(gfx1151.winogradDefaultOn && gfx1151.eightWaveWork == 1500000,
         "the gfx1151 set");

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
  expect(keyOf("gfx1150:xnack-") == "gfx11", "features dropped");
  expect(keyOf("gfx1100") == "gfx11", "gfx1100 -> gfx11");
  expect(keyOf("gfx1173") == "gfx11", "gfx1173 -> gfx11");
  expect(keyOf("gfx1036") == "<null>", "no key");
  expect(keyOf("gfx120x") == "gfx120x", "a key names itself");
  expect(keyOf("") == "<null>" && keyOf("g") == "<null>", "short names");
}

void checkLists() {
  using V = ClauseVerdict;
  auto gateList = [](const ClauseList &list) {
    auto verdictOk = [](V v) { return v == V::Winograd || v == V::Direct; };
    return list.clauses.size() <= kMaxClausesPerList &&
           verdictOk(list.otherwise) &&
           std::all_of(list.clauses.begin(), list.clauses.end(),
                       [&](const Clause &c) { return verdictOk(c.verdict); });
  };
  std::vector<const ConvLayoutParams *> sets = {&convLayoutParamsNone()};
  for (const ConvLayoutParams &params : convLayoutParamsTable())
    sets.push_back(&params);
  for (const ConvLayoutParams *p : sets) {
    expect(gateList(p->gateCF), p->key + ": gateCF verdicts");
    expect(!p->key.empty() && p->eightWaveWork > 0,
           p->key + ": key, eightWaveWork");
  }
}

} // namespace

int main() {
  checkEvaluator();
  checkLookup();
  checkLists();
  checkPoints();
  checkGrid();
  if (g_failures) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("all checks passed\n");
  return 0;
}
