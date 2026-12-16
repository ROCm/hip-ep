/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

// Batch-size buckets for the max_dynamic_batch / compile_batches provider
// options. The options and these helpers follow the MIGraphX backend of the
// AMD GPU EP (onnxruntime-ep-amdgpu, src/migraphx/mgx_dynamic_batch.cc,
// MIT), so one configuration means the same thing for both backends:
//   * max_dynamic_batch = N alone: buckets 1, 2, 4, ... up to the first power
//     of two >= N;
//   * compile_batches = "a,b,c" alone: those buckets, the largest is the max;
//   * both: list entries above N are dropped and N is added.

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace mlir_compiler_utils {

// Positive integers of a comma-separated list, sorted and unique. Zero and
// unparseable entries are skipped.
inline std::vector<size_t> parseCompileBatches(const std::string &spec) {
  std::vector<size_t> sizes;
  std::istringstream in(spec);
  std::string token;
  while (std::getline(in, token, ',')) {
    size_t value = 0;
    const char *end = token.data() + token.size();
    auto [ptr, ec] = std::from_chars(token.data(), end, value);
    if (ec != std::errc() || ptr != end || value == 0)
      continue;
    sizes.push_back(value);
  }
  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  return sizes;
}

inline std::vector<size_t> powerOfTwoBatchSizes(size_t maxBatch) {
  std::vector<size_t> sizes;
  if (maxBatch == 0)
    return sizes;
  size_t target = 1;
  while (target < maxBatch)
    target *= 2;
  for (size_t b = 1; b <= target; b *= 2)
    sizes.push_back(b);
  return sizes;
}

// The buckets to compile. maxBatch 0 with an empty or unusable list means
// dynamic batch is off (empty result).
inline std::vector<size_t> compiledBatchSizes(size_t maxBatch,
                                              const std::string &list) {
  std::vector<size_t> sizes = parseCompileBatches(list);
  if (sizes.empty())
    return powerOfTwoBatchSizes(maxBatch);
  if (maxBatch > 0) {
    sizes.erase(std::remove_if(sizes.begin(), sizes.end(),
                               [&](size_t b) { return b > maxBatch; }),
                sizes.end());
    if (sizes.empty() || sizes.back() != maxBatch)
      sizes.push_back(maxBatch);
  }
  return sizes;
}

// The smallest bucket >= requested, or 0 when every bucket is smaller.
inline size_t nearestCompiledBatchSize(size_t requested,
                                       const std::vector<size_t> &sorted) {
  for (size_t b : sorted)
    if (b >= requested)
      return b;
  return 0;
}

// "<name>:<d0>x<d1>x...", the CompilationOptions.input_shapes entry for one
// input of shape `dims` with the batch (dim 0) set to `batch`.
inline std::string inputShapeSpec(const std::string &name,
                                  const std::vector<int64_t> &dims,
                                  int64_t batch) {
  std::string spec = name + ":" + std::to_string(batch);
  for (size_t i = 1; i < dims.size(); ++i)
    spec += "x" + std::to_string(dims[i]);
  return spec;
}

} // namespace mlir_compiler_utils
