/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Nearest rocMLIR tile from a problem-cache table.
//
// Same shape as the MatMulNBits LUT: a hard group, then one weighted log2
// distance. The weights live in the .fb (`weight_m/n/k`), defaulting to 1.
// A miss only searches rows of the same kernel kind.
//
// Conv. Arch, conv kind, -F, layouts, stride, dilation, and the fusion
// suffix must match. The distance is the implicit GEMM:
//   M = K_out / groups, N = batch * out_h * out_w,
//   K = (C / groups) * filter_h * filter_w.
//
// Gemm. Arch, datatype, output datatype, transposes, scaled-gemm flags,
// -g, and the fusion suffix must match. The distance is -m, -n, -k.
//
// Attention. Arch, datatype, transposes, causal, LSE, split-KV, sliding
// window, head counts, head dims, scale/bias, and the fusion suffix must
// match. The distance is -seq_len_q and -seq_len_k.
//
// GemmElementwiseGemm. Arch, datatype, the four transposes, -g, and the
// fusion suffix must match. The distance is -m, -n, -k, and -gemmO. The
// fourth axis uses weight_n.
//
// The neighbor supplies only its gemm:/attn: perfConfig. An identical
// problem string is returned as stored. The block-size check applies only
// when borrowing a neighbor. `rejectedSolutions` are tiles that already
// failed to compile; the next nearest legal row is returned.

#ifndef HIP_PROBLEM_CACHE_NEAREST_CONV_TUNE_H
#define HIP_PROBLEM_CACHE_NEAREST_CONV_TUNE_H

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mlir {
namespace hip {

struct ProblemCacheConvEntry {
  std::string problem;
  std::string solution;
};

// One loaded .fb. `entries` are the gemm:/attn: points; other perfConfigs are
// dropped. Weights are the table's log-space metric. `gpuArch` is the table's
// gpu_arch; empty means the table is not restricted to one device.
struct ProblemCacheLut {
  std::string gpuArch;
  float weightM = 1.0f;
  float weightN = 1.0f;
  float weightK = 1.0f;
  std::vector<ProblemCacheConvEntry> entries;
};

struct NearestConvTuneHit {
  std::string solution;
  std::string matchedProblem;
  // Weighted log2 distance. Zero when every distance axis matches.
  float distance = 0;
  bool exact = false;
};

// Primary M, N, and K of a conv, gemm, attention, or gemm-elementwise-gemm
// problem string. False, and m/n/k left at 0, for any other string. The dump
// writes these into each LUT point. The lookup re-parses the problem string
// and does not read the stored values.
bool implicitGemmDims(std::string_view problem, int64_t &m, int64_t &n,
                      int64_t &k);

// M, N, and K of a plain gemm problem string: not a conv, attention, or
// gemm-elementwise-gemm problem. False, and m/n/k left at 0, for any other
// string.
bool plainGemmDims(std::string_view problem, int64_t &m, int64_t &n,
                   int64_t &k);

// Extra perfConfigs to benchmark for a plain gemm with one output row, such
// as a fully connected layer at batch 1. Such a gemm only streams its
// weights. Without matrix instructions, the rocMLIR tuning spaces stop at K
// tiles too short to keep enough loads in flight to fill the memory
// bandwidth, and a fused epilogue such as a ReLU rules out split-K. Each
// result is `base`
// (a named `gemm:` perfConfig of the same problem) with a one-row,
// narrow-N, long-K tile, its own numStages and numWaves, and no split-K;
// tiles longer than the problem's K are left out. Empty for any other
// problem, or when `base` is not a named `gemm:` perfConfig that has every
// field these tiles set.
std::vector<std::string> gemvPerfConfigs(std::string_view problem,
                                         std::string_view base);

// Rows whose perfConfig is gemm:/attn:. Anything else is skipped.
bool loadProblemCacheLut(const uint8_t *data, size_t size, ProblemCacheLut &lut,
                         std::string &error);

bool loadProblemCacheLut(const std::string &path, ProblemCacheLut &lut,
                         std::string &error);

std::optional<NearestConvTuneHit>
findNearestConvTune(std::string_view problemKey,
                    const std::vector<ProblemCacheConvEntry> &entries,
                    const std::vector<std::string> &rejectedSolutions = {},
                    float weightM = 1.0f, float weightN = 1.0f,
                    float weightK = 1.0f);

} // namespace hip
} // namespace mlir

#endif
