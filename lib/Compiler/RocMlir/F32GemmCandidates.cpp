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

int64_t gemmAccumulatorsPerThread(const GemmTile &tile, int64_t waveSize) {
  return tile.mPerBlock * tile.nPerBlock / (tile.numWaves * waveSize);
}

namespace {

struct ArchParamsEntry {
  std::string_view arch;
  F32GemmCandidateParams params;
};

// Per-arch hardware facts and fitted parameters. Only archs with measured data
// are listed here; archs without an entry keep rocMLIR's quick list unchanged.
//
// gfx1151 notes:
//   - waveSize=32; tiles below 8 accumulators/thread leave FMA units idle (3 to
//     300x slower on P0 gemms), tiles above 128 spill.
//   - kPerBlock=1 pays a barrier per FMA once K is long; 4 still wins some
//     small split-K gemms, so minKPerBlock=4.
//   - maxCandidates=20 keeps search shorter than rocMLIR's 26-entry quick list
//     while retaining 89% of quick winners across the 340 P0 f32 gemms (69% at
//     16).
//   - quickBonus=0.8 favors tiles rocMLIR's set cover already selected;
//     splitKCost=1.1 accounts for the split-K reduction pass.
constexpr ArchParamsEntry kArchParams[] = {
    {"gfx1151",
     {
         /*waveSize=*/32,
         /*minAccumulators=*/8,
         /*minGeneratedAccumulators=*/16,
         /*maxAccumulators=*/128,
         /*minKPerBlock=*/4,
         /*wideKPerBlock=*/16,
         /*wideNumStages=*/2,
         /*fittedTiles=*/8,
         /*maxCandidates=*/20,
         /*residentWorkgroups=*/2,
         /*quickBonus=*/0.8,
         /*splitKCost=*/1.1,
         /*accCost128=*/1.0,
         /*accCost64=*/1.02,
         /*accCost32=*/1.19,
         /*accCostLow=*/1.3,
         /*kCost16=*/1.0,
         /*kCost8=*/1.1,
         /*kCostLow=*/1.4,
         /*stageCost2=*/1.0,
         /*stageCost3=*/1.07,
         /*stageCostOther=*/1.4,
     }},
};

std::string_view bareArch(std::string_view arch) {
  if (size_t gfx = arch.find("gfx"); gfx != std::string_view::npos)
    arch.remove_prefix(gfx);
  if (size_t colon = arch.find(':'); colon != std::string_view::npos)
    arch = arch.substr(0, colon);
  return arch;
}

// Relative cost of running `tile` on `size`: the gemm rounded up to whole
// tiles, the last partial round of workgroups over the CUs, and the arch's
// weights for accumulators per thread, kPerBlock, numStages, and split-K.
double estimateTileCost(const F32GemmSize &size, const GemmTile &tile,
                        const F32GemmCandidateParams &params) {
  int64_t tilesM = ceilDiv(size.m, tile.mPerBlock);
  int64_t tilesN = ceilDiv(size.n, tile.nPerBlock);
  double padded = static_cast<double>(tilesM * tile.mPerBlock) *
                  static_cast<double>(tilesN * tile.nPerBlock) /
                  (static_cast<double>(size.m) * static_cast<double>(size.n));
  int64_t workgroups = size.g * tilesM * tilesN * tile.splitKFactor;
  int64_t slots = std::max<int64_t>(size.numCU, 1) * params.residentWorkgroups;
  double rounds = static_cast<double>(ceilDiv(workgroups, slots) * slots) /
                  static_cast<double>(workgroups);
  int64_t acc = gemmAccumulatorsPerThread(tile, params.waveSize);
  double accumulators = acc >= 128  ? params.accCost128
                        : acc >= 64 ? params.accCost64
                        : acc >= 32 ? params.accCost32
                                    : params.accCostLow;
  double depth = tile.kPerBlock >= 16  ? params.kCost16
                 : tile.kPerBlock >= 8 ? params.kCost8
                                       : params.kCostLow;
  double stages = tile.numStages == 2   ? params.stageCost2
                  : tile.numStages == 3 ? params.stageCost3
                                        : params.stageCostOther;
  double splitK = tile.splitKFactor > 1 ? params.splitKCost : 1.0;
  return padded * rounds * accumulators * depth * stages * splitK;
}

// The `params.fittedTiles` best-fitting wide-K tiles for `size`.
std::vector<GemmTile> generateTiles(const F32GemmSize &size,
                                    const F32GemmCandidateParams &params) {
  std::vector<std::pair<double, GemmTile>> scored;
  for (int64_t mPerBlock : {16, 32, 64, 128, 256})
    for (int64_t nPerBlock : {16, 32, 64, 128, 256})
      for (int64_t numWaves : {2, 4, 8}) {
        GemmTile tile;
        tile.mPerBlock = mPerBlock;
        tile.nPerBlock = nPerBlock;
        tile.kPerBlock = params.wideKPerBlock;
        tile.numWaves = numWaves;
        tile.numStages = params.wideNumStages;
        int64_t acc = gemmAccumulatorsPerThread(tile, params.waveSize);
        if (acc < params.minGeneratedAccumulators ||
            acc > params.maxAccumulators)
          continue;
        // A tile more than twice the gemm is mostly padding.
        if (mPerBlock > 2 * size.m || nPerBlock > 2 * size.n)
          continue;
        scored.emplace_back(estimateTileCost(size, tile, params), tile);
      }
  std::stable_sort(
      scored.begin(), scored.end(),
      [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
  std::vector<GemmTile> out;
  for (const auto &entry : scored) {
    if (out.size() == params.fittedTiles)
      break;
    out.push_back(entry.second);
  }
  return out;
}

} // namespace

const F32GemmCandidateParams *
findF32GemmCandidateParams(std::string_view arch) {
  std::string_view chip = bareArch(arch);
  for (const ArchParamsEntry &entry : kArchParams)
    if (entry.arch == chip)
      return &entry.params;
  return nullptr;
}

std::vector<std::string>
refineF32GemmCandidates(const F32GemmSize &size,
                        const std::vector<std::string> &quick,
                        const F32GemmCandidateParams &params) {
  // A gemm with a row or column under 16 is what the tiny tiles are for: its
  // useful tiles hold few accumulators, so nothing is pruned or generated.
  if (size.m < 16 || size.n < 16)
    return quick;

  // The pool: every quick tile in the accumulator range, a wide-K version of
  // each, and the tiles fitted to the size.
  std::vector<std::string> pool;
  std::vector<std::pair<GemmTile, const std::string *>> inRange;
  std::set<Key> seen;
  for (const std::string &config : quick) {
    GemmTile tile;
    if (!parseGemmTile(config, tile)) {
      pool.push_back(config);
      continue;
    }
    int64_t acc = gemmAccumulatorsPerThread(tile, params.waveSize);
    if (acc < params.minAccumulators || acc > params.maxAccumulators)
      continue;
    if (!seen.insert(keyOf(tile)).second)
      continue;
    inRange.emplace_back(tile, &config);
    if (size.k < params.wideKPerBlock || tile.kPerBlock >= params.minKPerBlock)
      pool.push_back(config);
  }
  if (inRange.empty())
    return quick;
  // Below one wideKPerBlock step of K there is nothing to widen or rank.
  if (size.k < params.wideKPerBlock)
    return pool;
  for (const auto &[tile, config] : inRange) {
    GemmTile wide = tile;
    wide.kPerBlock = params.wideKPerBlock;
    wide.numStages = params.wideNumStages;
    if (seen.insert(keyOf(wide)).second)
      pool.push_back(withGemmTile(*config, wide));
  }
  const std::string &base = *inRange.front().second;
  for (const GemmTile &tile : generateTiles(size, params))
    if (seen.insert(keyOf(tile)).second)
      pool.push_back(withGemmTile(base, tile));

  // Best predicted first, cut to the budget. A string that does not parse
  // ranks first, as it is not ours to judge.
  std::vector<std::pair<double, size_t>> ranked;
  for (size_t i = 0; i < pool.size(); ++i) {
    GemmTile tile;
    double cost = 0.0;
    if (parseGemmTile(pool[i], tile)) {
      cost = estimateTileCost(size, tile, params);
      if (std::find(quick.begin(), quick.end(), pool[i]) != quick.end())
        cost *= params.quickBonus;
    }
    ranked.emplace_back(cost, i);
  }
  std::stable_sort(ranked.begin(), ranked.end());
  std::vector<std::string> out;
  for (const auto &entry : ranked) {
    if (out.size() == params.maxCandidates)
      break;
    out.push_back(pool[entry.second]);
  }
  return out;
}

std::vector<std::string>
refineF32GemmCandidates(std::string_view arch, const F32GemmSize &size,
                        const std::vector<std::string> &quick) {
  const F32GemmCandidateParams *params = findF32GemmCandidateParams(arch);
  if (!params)
    return quick;
  return refineF32GemmCandidates(size, quick, *params);
}

} // namespace hip
} // namespace mlir
