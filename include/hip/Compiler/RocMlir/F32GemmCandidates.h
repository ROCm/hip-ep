/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Tile candidates for f32 gemms on the FMA path (no matrix instructions, e.g.
// gfx1151), applied on top of rocMLIR's quick tuning list.
//
// The quick list is one set cover shared by every gemm of an arch and data
// type, so for an f32 gemm it both wastes candidates and leaves out winners.
// Measured on gfx1151 against the exhaustive space (about 900 candidates per
// gemm) for 60 f32 gemm sizes taken from the P0 models (deformable DETR, SAM2,
// Swin, RF-DETR, ...):
//   * accumulators per thread, mPerBlock * nPerBlock / (numWaves * 32): under 8
//     the tile runs 3 to 300 times slower than the best one, and above 128 it
//     spills. The quick list has several of the first kind, made for one-row
//     gemms. A tile of 8 to 15 is kept: a long-K batched gemm (SAM2 attention
//     scores, K=4096) wins with it.
//   * kPerBlock=16 with numStages=2 is the winning combination (median 1.22x
//     of the best tile against 1.37x for kPerBlock=8 and 1.7x for 4, and 1 is
//     slower still), but most quick entries stop at 8 or 4.
//   * the winning tile follows the gemm size: a tile that divides M and N
//     leaves no padding and enough workgroups to fill the CUs, so N=96 wants a
//     32-wide tile and N=1536 a 256-wide one. The quick list has no such tile
//     for many sizes.
// So for a gemm of at least 16 rows and columns this pools the quick tiles in
// the accumulator range, a kPerBlock=16, two-stage version of each, and the
// eight tiles that best fit the size; ranks the pool by a cost estimate
// (padding, how evenly the workgroups fill the CUs, accumulators, kPerBlock,
// stages); and keeps the best 16. The quick list has 16 or 26 entries. Offline
// on the 35 sizes the best of the 16 is within 1.3% of the exhaustive winner on
// average (6% at worst), where the best quick candidate is 12% off on average
// (42% at worst). Split-K is only ever kept or twinned from a quick entry, so
// it is offered only where the quick list already offered it.
//
// This file has no HIP or MLIR dependency; the GPU-free unit test compiles it
// directly (test/unit/test_f32_gemm_candidates.cpp).

#ifndef HIP_COMPILER_F32GEMMCANDIDATES_H
#define HIP_COMPILER_F32GEMMCANDIDATES_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mlir {
namespace hip {

// The perfConfig fields of a rocMLIR gemm that the refinement reads and
// rewrites. Every other field keeps the value it has in the config it was
// derived from.
struct GemmTile {
  int64_t mPerBlock = 0;
  int64_t nPerBlock = 0;
  int64_t kPerBlock = 0;
  int64_t numWaves = 0;
  int64_t splitKFactor = 1;
  int64_t numStages = 0;
};

// Reads the six tile fields out of "gemm:mPerBlock=..,nPerBlock=..,...". A
// field that is absent keeps the default above. Returns false when the string
// is not a gemm perfConfig or a field is not an integer.
bool parseGemmTile(const std::string &perfConfig, GemmTile &tile);

// `perfConfig` with the six tile fields set to `tile`. A field missing from
// `perfConfig` is appended.
std::string withGemmTile(const std::string &perfConfig, const GemmTile &tile);

// Accumulators one thread of the FMA kernel holds: the output tile spread over
// numWaves waves of `waveSize` lanes.
int64_t gemmAccumulatorsPerThread(const GemmTile &tile, int64_t waveSize);

struct F32GemmSize {
  int64_t g = 1; // batch
  int64_t m = 0;
  int64_t n = 0;
  int64_t k = 0;
  // Compute units of the target, for the estimate of how well a tile's
  // workgroups fill them.
  int64_t numCU = 20;
};

// Per-arch hardware facts and fitted ranking parameters for f32 gemm quick
// tuning without matrix instructions.
struct F32GemmCandidateParams {
  int64_t waveSize = 32;
  int64_t minAccumulators = 8;
  int64_t minGeneratedAccumulators = 16;
  int64_t maxAccumulators = 128;
  int64_t minKPerBlock = 4;
  int64_t wideKPerBlock = 16;
  int64_t wideNumStages = 2;
  size_t fittedTiles = 8;
  size_t maxCandidates = 20;
  int64_t residentWorkgroups = 2;
  double quickBonus = 0.8;
  double splitKCost = 1.1;
  // Cost weights by accumulators per thread (>=128, >=64, >=32, <32),
  // kPerBlock (>=16, >=8, <8), and numStages (2, 3, other).
  double accCost128 = 1.0;
  double accCost64 = 1.02;
  double accCost32 = 1.19;
  double accCostLow = 1.3;
  double kCost16 = 1.0;
  double kCost8 = 1.1;
  double kCostLow = 1.4;
  double stageCost2 = 1.0;
  double stageCost3 = 1.07;
  double stageCostOther = 1.4;
};

// Fitted parameters for `arch` (bare chip such as "gfx1151" or a target/feature
// string such as "gfx1151:xnack-"), or nullptr when `arch` has no entry.
const F32GemmCandidateParams *findF32GemmCandidateParams(std::string_view arch);

// rocMLIR's quick list for an f32 gemm in, the list to compile and benchmark
// out: at most `params.maxCandidates`, the best predicted first, none
// duplicated. A string that does not parse ranks first. A gemm under 16 rows
// or columns, or a list with no tile in range, comes back as it is.
std::vector<std::string>
refineF32GemmCandidates(const F32GemmSize &size,
                        const std::vector<std::string> &quick,
                        const F32GemmCandidateParams &params);

// Same as above using the table entry for `arch`; returns `quick` unchanged
// when `arch` has no entry.
std::vector<std::string>
refineF32GemmCandidates(std::string_view arch, const F32GemmSize &size,
                        const std::vector<std::string> &quick);

} // namespace hip
} // namespace mlir

#endif // HIP_COMPILER_F32GEMMCANDIDATES_H
