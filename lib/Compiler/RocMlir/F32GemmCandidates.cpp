/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// See F32GemmCandidates.h. Kept free of HIP and MLIR includes so the GPU-free
// unit test compiles this file directly.

#include "hip/Compiler/RocMlir/F32GemmCandidates.h"

#include <algorithm>
#include <cstdlib>
#include <set>
#include <tuple>
#include <utility>

namespace mlir {
namespace hip {

namespace {

struct Field {
  const char *name;
  int64_t GemmTile::*member;
};

constexpr Field kFields[] = {
    {"mPerBlock", &GemmTile::mPerBlock},
    {"nPerBlock", &GemmTile::nPerBlock},
    {"kPerBlock", &GemmTile::kPerBlock},
    {"numWaves", &GemmTile::numWaves},
    {"splitKFactor", &GemmTile::splitKFactor},
    {"numStages", &GemmTile::numStages},
};

constexpr const char kPrefix[] = "gemm:";

std::vector<std::string> splitFields(const std::string &perfConfig) {
  std::vector<std::string> out;
  size_t begin = sizeof(kPrefix) - 1;
  while (begin <= perfConfig.size()) {
    size_t end = perfConfig.find(',', begin);
    if (end == std::string::npos)
      end = perfConfig.size();
    out.push_back(perfConfig.substr(begin, end - begin));
    begin = end + 1;
  }
  return out;
}

bool parseInt(const std::string &text, int64_t &out) {
  if (text.empty())
    return false;
  char *end = nullptr;
  long long value = std::strtoll(text.c_str(), &end, 10);
  if (end != text.c_str() + text.size())
    return false;
  out = value;
  return true;
}

int64_t ceilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

using Key = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;

Key keyOf(const GemmTile &t) {
  return {t.mPerBlock, t.nPerBlock,    t.kPerBlock,
          t.numWaves,  t.splitKFactor, t.numStages};
}

} // namespace

bool parseGemmTile(const std::string &perfConfig, GemmTile &tile) {
  if (perfConfig.compare(0, sizeof(kPrefix) - 1, kPrefix) != 0)
    return false;
  tile = GemmTile();
  for (const std::string &field : splitFields(perfConfig)) {
    size_t eq = field.find('=');
    if (eq == std::string::npos)
      return false;
    for (const Field &known : kFields)
      if (field.compare(0, eq, known.name) == 0 &&
          std::char_traits<char>::length(known.name) == eq &&
          !parseInt(field.substr(eq + 1), tile.*known.member))
        return false;
  }
  return tile.mPerBlock > 0 && tile.nPerBlock > 0 && tile.kPerBlock > 0 &&
         tile.numWaves > 0 && tile.numStages > 0;
}

std::string withGemmTile(const std::string &perfConfig, const GemmTile &tile) {
  std::vector<std::string> fields = splitFields(perfConfig);
  for (const Field &known : kFields) {
    std::string replacement =
        std::string(known.name) + "=" + std::to_string(tile.*known.member);
    bool found = false;
    for (std::string &field : fields) {
      size_t eq = field.find('=');
      if (eq != std::string::npos && field.compare(0, eq, known.name) == 0 &&
          std::char_traits<char>::length(known.name) == eq) {
        field = replacement;
        found = true;
      }
    }
    if (!found)
      fields.push_back(replacement);
  }
  std::string out = kPrefix;
  for (size_t i = 0; i < fields.size(); ++i)
    out += (i ? "," : "") + fields[i];
  return out;
}

int64_t gemmAccumulatorsPerThread(const GemmTile &tile) {
  return tile.mPerBlock * tile.nPerBlock / (tile.numWaves * 32);
}

namespace {

// Tiles per thread outside this range are slow whatever the problem: fewer than
// 8 accumulators leave the FMA units idle (3 to 300 times the best tile on the
// P0 gemms), more than 128 spill.
constexpr int64_t kMinAccumulators = 8;
constexpr int64_t kMaxAccumulators = 128;
// A kPerBlock of 1 pays a barrier per FMA once K is long; 4 still wins some
// small split-K gemms, so only the 1s go.
constexpr int64_t kMinKPerBlock = 4;
constexpr int64_t kWideKPerBlock = 16;
constexpr int64_t kWideNumStages = 2;
// Tiles fitted to the gemm size that join the pool.
constexpr size_t kFittedTiles = 8;
// The most candidates one gemm compiles and benchmarks. Every candidate that
// is not hopeless costs a compile and about 25 ms of benchmark, so an f32 model
// with dozens of gemms pays for each one. rocMLIR's lists have 16 and 26; at 20
// the search is shorter than the longer one and still keeps 89% of the
// winners that quick tuning found for the 340 f32 gemms of the P0 models (69%
// at 16).
constexpr size_t kMaxCandidates = 20;
// Workgroups one CU keeps resident that the tail estimate assumes.
constexpr int64_t kResidentWorkgroups = 2;
// A tile rocMLIR's own list carries has already been picked for some gemm, so
// the ranking takes its estimate down by this factor.
constexpr double kQuickBonus = 0.8;
// Split-K adds a reduction pass that the estimate does not otherwise see.
constexpr double kSplitKCost = 1.1;

// Relative cost of running `tile` on `size`, from what the exhaustive search
// showed on the P0 gemms: the gemm rounded up to whole tiles, the last
// partial round of workgroups over the CUs, and the measured preference for
// more accumulators per thread (up to 128), kPerBlock 16 over 8 over less, and
// two stages over three over one.
double estimateTileCost(const F32GemmSize &size, const GemmTile &tile) {
  int64_t tilesM = ceilDiv(size.m, tile.mPerBlock);
  int64_t tilesN = ceilDiv(size.n, tile.nPerBlock);
  double padded = static_cast<double>(tilesM * tile.mPerBlock) *
                  static_cast<double>(tilesN * tile.nPerBlock) /
                  (static_cast<double>(size.m) * static_cast<double>(size.n));
  int64_t workgroups = size.g * tilesM * tilesN * tile.splitKFactor;
  int64_t slots = std::max<int64_t>(size.numCU, 1) * kResidentWorkgroups;
  double rounds = static_cast<double>(ceilDiv(workgroups, slots) * slots) /
                  static_cast<double>(workgroups);
  int64_t acc = gemmAccumulatorsPerThread(tile);
  double accumulators = acc >= 128  ? 1.0
                        : acc >= 64 ? 1.02
                        : acc >= 32 ? 1.19
                                    : 1.3;
  double depth = tile.kPerBlock >= 16 ? 1.0 : tile.kPerBlock >= 8 ? 1.1 : 1.4;
  double stages = tile.numStages == 2 ? 1.0 : tile.numStages == 3 ? 1.07 : 1.4;
  double splitK = tile.splitKFactor > 1 ? kSplitKCost : 1.0;
  return padded * rounds * accumulators * depth * stages * splitK;
}

// The kFittedTiles best-fitting kPerBlock=16, two-stage tiles for `size`.
std::vector<GemmTile> generateTiles(const F32GemmSize &size) {
  std::vector<std::pair<double, GemmTile>> scored;
  for (int64_t mPerBlock : {16, 32, 64, 128, 256})
    for (int64_t nPerBlock : {16, 32, 64, 128, 256})
      for (int64_t numWaves : {2, 4, 8}) {
        GemmTile tile;
        tile.mPerBlock = mPerBlock;
        tile.nPerBlock = nPerBlock;
        tile.kPerBlock = kWideKPerBlock;
        tile.numWaves = numWaves;
        tile.numStages = kWideNumStages;
        int64_t acc = gemmAccumulatorsPerThread(tile);
        if (acc != 16 && acc != 32 && acc != 64 && acc != 128)
          continue;
        // A tile more than twice the gemm is mostly padding.
        if (mPerBlock > 2 * size.m || nPerBlock > 2 * size.n)
          continue;
        scored.emplace_back(estimateTileCost(size, tile), tile);
      }
  std::stable_sort(
      scored.begin(), scored.end(),
      [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
  std::vector<GemmTile> out;
  for (const auto &entry : scored) {
    if (out.size() == kFittedTiles)
      break;
    out.push_back(entry.second);
  }
  return out;
}

} // namespace

std::vector<std::string>
refineF32GemmCandidates(const F32GemmSize &size,
                        const std::vector<std::string> &quick) {
  // A gemm with a row or column under 16 is what the tiny tiles are for: its
  // useful tiles hold few accumulators, so nothing is pruned or generated.
  if (size.m < 16 || size.n < 16)
    return quick;

  // The pool: every quick tile in the accumulator range, a kPerBlock=16
  // two-stage version of each, and the tiles fitted to the size.
  std::vector<std::string> pool;
  std::vector<std::pair<GemmTile, const std::string *>> inRange;
  std::set<Key> seen;
  for (const std::string &config : quick) {
    GemmTile tile;
    if (!parseGemmTile(config, tile)) {
      pool.push_back(config);
      continue;
    }
    int64_t acc = gemmAccumulatorsPerThread(tile);
    if (acc < kMinAccumulators || acc > kMaxAccumulators)
      continue;
    if (!seen.insert(keyOf(tile)).second)
      continue;
    inRange.emplace_back(tile, &config);
    if (size.k < kWideKPerBlock || tile.kPerBlock >= kMinKPerBlock)
      pool.push_back(config);
  }
  if (inRange.empty())
    return quick;
  // Below one kPerBlock=16 step of K there is nothing to widen or rank.
  if (size.k < kWideKPerBlock)
    return pool;
  for (const auto &[tile, config] : inRange) {
    GemmTile wide = tile;
    wide.kPerBlock = kWideKPerBlock;
    wide.numStages = kWideNumStages;
    if (seen.insert(keyOf(wide)).second)
      pool.push_back(withGemmTile(*config, wide));
  }
  const std::string &base = *inRange.front().second;
  for (const GemmTile &tile : generateTiles(size))
    if (seen.insert(keyOf(tile)).second)
      pool.push_back(withGemmTile(base, tile));

  // Best predicted first, cut to the budget. A string that does not parse
  // ranks first, as it is not ours to judge.
  std::vector<std::pair<double, size_t>> ranked;
  for (size_t i = 0; i < pool.size(); ++i) {
    GemmTile tile;
    double cost = 0.0;
    if (parseGemmTile(pool[i], tile)) {
      cost = estimateTileCost(size, tile);
      if (std::find(quick.begin(), quick.end(), pool[i]) != quick.end())
        cost *= kQuickBonus;
    }
    ranked.emplace_back(cost, i);
  }
  std::stable_sort(ranked.begin(), ranked.end());
  std::vector<std::string> out;
  for (const auto &entry : ranked) {
    if (out.size() == kMaxCandidates)
      break;
    out.push_back(pool[entry.second]);
  }
  return out;
}

} // namespace hip
} // namespace mlir
