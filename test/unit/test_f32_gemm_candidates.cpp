/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free tests for the f32 gemm tile candidates
// (lib/Compiler/RocMlir/F32GemmCandidates.cpp). The quick lists below are
// rocMLIR's gfx1151 f32 gemm lists (QuickTuningPerfconfigs.inc, trimmed).

#include "hip/Compiler/RocMlir/F32GemmCandidates.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

using namespace mlir::hip;

namespace {

int g_failures = 0;

void check(bool cond, const char *what) {
  std::printf("%s %s\n", cond ? "[ OK ]" : "[FAIL]", what);
  if (!cond)
    ++g_failures;
}

// A perfConfig as rocMLIR spells it, with the default knobs after the tile.
std::string full(int64_t m, int64_t n, int64_t k, int64_t waves, int64_t splitK,
                 int64_t stages) {
  return "gemm:mPerBlock=" + std::to_string(m) +
         ",nPerBlock=" + std::to_string(n) + ",kPerBlock=" + std::to_string(k) +
         ",kpack=1,numCTAs=1,numWaves=" + std::to_string(waves) +
         ",matrixInstrNonkdim=0,splitKFactor=" + std::to_string(splitK) +
         ",numStages=" + std::to_string(stages) +
         ",wavesPerEU=0,gridGroupSize=0,useAsyncCopy=-1,useBlockPingpong=-1";
}

bool has(const std::vector<std::string> &list, const std::string &config) {
  return std::find(list.begin(), list.end(), config) != list.end();
}

} // namespace

int main() {
  // Parsing and rewriting.
  GemmTile tile;
  check(parseGemmTile(full(64, 256, 8, 4, 1, 2), tile) &&
            tile.mPerBlock == 64 && tile.nPerBlock == 256 &&
            tile.kPerBlock == 8 && tile.numWaves == 4 &&
            tile.splitKFactor == 1 && tile.numStages == 2,
        "parses a rocMLIR perfConfig");
  check(gemmAccumulatorsPerThread(tile, 32) == 128,
        "64x256 over 4 wave32 waves holds 128");
  check(gemmAccumulatorsPerThread(tile, 64) == 64,
        "64x256 over 4 wave64 waves holds 64");
  const F32GemmCandidateParams *gfx1151 = findF32GemmCandidateParams("gfx1151");
  check(gfx1151 != nullptr && gfx1151->waveSize == 32,
        "gfx1151 has a parameter table entry");
  check(findF32GemmCandidateParams("gfx1151:xnack-") == gfx1151 &&
            findF32GemmCandidateParams("amdgcn-amd-amdhsa:gfx1151:sramecc-") ==
                gfx1151,
        "arch lookup strips target-triple prefixes and feature suffixes");
  check(findF32GemmCandidateParams("gfx11510") == nullptr &&
            findF32GemmCandidateParams("gfx1100") == nullptr &&
            findF32GemmCandidateParams("gfx1201") == nullptr &&
            findF32GemmCandidateParams("") == nullptr,
        "archs without fitted parameters return nullptr");
  check(parseGemmTile(
            "gemm:mPerBlock=1,nPerBlock=8,kPerBlock=256,numWaves=2,numStages=2",
            tile) &&
            tile.splitKFactor == 1,
        "parses the short GEMV spelling; split-K defaults to 1");
  check(!parseGemmTile("conv:mPerBlock=1", tile), "rejects a non-gemm string");
  check(!parseGemmTile("gemm:mPerBlock=x,nPerBlock=8,kPerBlock=2,numWaves=2,"
                       "numStages=2",
                       tile),
        "rejects a non-integer field");
  GemmTile wide;
  parseGemmTile(full(64, 256, 8, 4, 1, 2), wide);
  wide.kPerBlock = 16;
  check(withGemmTile(full(64, 256, 8, 4, 1, 2), wide) ==
            full(64, 256, 16, 4, 1, 2),
        "rewriting kPerBlock keeps every other field");
  wide.splitKFactor = 4;
  check(
      withGemmTile("gemm:mPerBlock=1,nPerBlock=8,kPerBlock=2,numWaves=2", wide)
              .find("splitKFactor=4") != std::string::npos,
      "a field missing from the string is appended");

  // rocMLIR's list in miniature: tiles for one-row gemms, a spilling tile, a
  // kPerBlock=4 tile, and the tiles of a real set cover.
  std::vector<std::string> quick = {
      full(1, 32, 16, 2, 1, 3),    // 1 accumulator: for one-row gemms
      full(16, 16, 16, 8, 1, 3),   // 1
      full(64, 256, 8, 4, 1, 3),   // 128
      full(128, 128, 16, 4, 1, 2), // 128
      full(64, 256, 8, 2, 1, 2),   // 256: spills
      full(32, 32, 16, 4, 4, 2),   // 8: kept, a long-K gemm can want it
      full(16, 16, 16, 8, 1, 2),   // 1
      full(32, 128, 1, 2, 1, 2),   // 64, but kPerBlock=1
      full(32, 64, 8, 2, 4, 2),    // 32, split-K
      full(16, 256, 8, 2, 1, 3),   // 32
      full(64, 64, 8, 2, 1, 2),    // 64
      full(128, 128, 8, 8, 4, 3),  // 64, split-K
  };
  auto parsed = [](const std::vector<std::string> &list) {
    std::vector<GemmTile> tiles;
    for (const std::string &config : list) {
      GemmTile t;
      if (parseGemmTile(config, t))
        tiles.push_back(t);
    }
    return tiles;
  };

  // A big gemm: capped at 20, the tiles that cannot win are gone, and the best
  // fit is a kPerBlock=16, two-stage tile.
  F32GemmSize big;
  big.m = 17821;
  big.n = 256;
  big.k = 1024;
  std::vector<std::string> out = refineF32GemmCandidates("gfx1151", big, quick);
  check(out.size() <= 20, "a big gemm gets at most 20 candidates");
  std::vector<std::string> longList = quick;
  for (int64_t m : {16, 32, 64, 128})
    for (int64_t n : {32, 64, 128, 256})
      longList.push_back(full(m, n, 8, 2, 1, 2));
  check(refineF32GemmCandidates("gfx1151", big, longList).size() == 20,
        "a longer list is cut to 20 candidates");
  check(!has(out, quick[0]) && !has(out, quick[1]) && !has(out, quick[4]) &&
            !has(out, quick[6]),
        "tiles under 8 or over 128 accumulators are dropped");
  bool inRange = true;
  for (const GemmTile &t : parsed(out))
    inRange = inRange && gemmAccumulatorsPerThread(t, 32) >= 8 &&
              gemmAccumulatorsPerThread(t, 32) <= 128;
  check(inRange, "every candidate holds 8..128 accumulators");
  check(!has(out, quick[7]), "kPerBlock=1 is dropped when K >= 16");
  check(has(out, full(64, 256, 16, 4, 1, 2)),
        "the kPerBlock=16, two-stage twin of a quick tile is offered");
  std::set<std::string> unique(out.begin(), out.end());
  check(unique.size() == out.size(), "no candidate appears twice");
  check(has(out, quick[3]), "a quick tile that ranks well is kept");

  // Archs without fitted parameters keep rocMLIR's quick list unchanged.
  check(refineF32GemmCandidates("gfx1100", big, quick) == quick &&
            refineF32GemmCandidates("gfx1201", big, quick) == quick,
        "archs without parameters return the quick list unchanged");

  // Custom parameters are honored instead of hardcoded constants.
  F32GemmCandidateParams custom = *gfx1151;
  custom.waveSize = 64;
  custom.maxCandidates = 5;
  std::vector<std::string> customOut =
      refineF32GemmCandidates(big, longList, custom);
  check(customOut.size() == 5, "custom maxCandidates caps the list");
  check(has(refineF32GemmCandidates(big, {quick[4]}, custom), quick[4]),
        "custom waveSize shifts the accumulator calculation");

  // The fit follows the shape: N=96 is whole in 32-wide tiles, which the
  // quick list does not have.
  F32GemmSize thin;
  thin.m = 65536;
  thin.n = 96;
  thin.k = 384;
  out = refineF32GemmCandidates("gfx1151", thin, quick);
  GemmTile first;
  parseGemmTile(out.front(), first);
  check(first.nPerBlock == 32 && first.kPerBlock == 16,
        "N=96 ranks a 32-wide, kPerBlock=16 tile first");

  // Few workgroups and a long K: split-K stays in the list.
  F32GemmSize longK;
  longK.m = 49;
  longK.n = 1024;
  longK.k = 4096;
  out = refineF32GemmCandidates("gfx1151", longK, quick);
  bool splitK = false;
  for (const GemmTile &t : parsed(out))
    splitK = splitK || t.splitKFactor > 1;
  check(splitK, "a split-K candidate survives for a 49x1024x4096 gemm");

  // A gemm under 16 rows or columns keeps the list as it is.
  F32GemmSize row;
  row.m = 1;
  row.n = 4096;
  row.k = 4096;
  check(refineF32GemmCandidates("gfx1151", row, quick) == quick,
        "a gemm under 16 rows is left alone");
  F32GemmSize col = row;
  col.m = 4096;
  col.n = 8;
  check(refineF32GemmCandidates("gfx1151", col, quick) == quick,
        "a gemm under 16 columns is left alone");

  // K under 16: nothing is added, short-K tiles stay.
  F32GemmSize shortK;
  shortK.m = 4096;
  shortK.n = 4096;
  shortK.k = 8;
  out = refineF32GemmCandidates("gfx1151", shortK, quick);
  check(!has(out, full(64, 256, 16, 4, 1, 2)) && has(out, quick[7]),
        "no kPerBlock=16 twin and no kPerBlock pruning when K < 16");

  // A string that does not parse goes through; a list with nothing usable is
  // returned as it is.
  out = refineF32GemmCandidates("gfx1151", big, {"not a perfConfig", quick[2]});
  check(has(out, "not a perfConfig"), "unparseable candidates are kept");
  out = refineF32GemmCandidates("gfx1151", big, {quick[0], quick[1]});
  check(out.size() == 2 && out[0] == quick[0],
        "a list that prunes to nothing is returned unchanged");

  std::printf("%s\n", g_failures ? "FAILED" : "all passed");
  return g_failures ? 1 : 0;
}
