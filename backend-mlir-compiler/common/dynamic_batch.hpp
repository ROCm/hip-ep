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

// Largest batch (and bucket) accepted from an option. A bigger value is a typo
// or a unit mix-up, and compiling it would only fail late (out of memory). It
// also keeps the doubling in compiledBatchSizes far from wrapping.
inline constexpr size_t kMaxDynamicBatch = 65536;

// One non-negative decimal integer, nothing else. False for anything else
// (empty, signed, trailing text) and for values above kMaxDynamicBatch.
inline bool parseBatchSize(const std::string &text, size_t &value) {
  const char *end = text.data() + text.size();
  size_t parsed = 0;
  auto [ptr, ec] = std::from_chars(text.data(), end, parsed);
  if (ec != std::errc() || ptr != end || parsed > kMaxDynamicBatch)
    return false;
  value = parsed;
  return true;
}

// Positive integers of a comma-separated list, sorted and unique. Zero,
// unparseable and oversized entries are skipped.
inline std::vector<size_t> parseCompileBatches(const std::string &spec) {
  std::vector<size_t> sizes;
  std::istringstream in(spec);
  std::string token;
  while (std::getline(in, token, ',')) {
    size_t value = 0;
    if (parseBatchSize(token, value) && value != 0)
      sizes.push_back(value);
  }
  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  return sizes;
}

// The buckets to compile for max_dynamic_batch `maxBatch` (0 = unset) and
// compile_batches `list`. Empty means dynamic batch is off.
inline std::vector<size_t> compiledBatchSizes(size_t maxBatch,
                                              const std::string &list) {
  std::vector<size_t> sizes = parseCompileBatches(list);
  if (sizes.empty()) {
    // Powers of two up to the first one at or above maxBatch.
    for (size_t b = 1; maxBatch > 0; b *= 2) {
      sizes.push_back(b);
      if (b >= maxBatch)
        break;
    }
    return sizes;
  }
  if (maxBatch > 0) {
    sizes.erase(std::remove_if(sizes.begin(), sizes.end(),
                               [&](size_t b) { return b > maxBatch; }),
                sizes.end());
    if (sizes.empty() || sizes.back() != maxBatch)
      sizes.push_back(maxBatch);
  }
  return sizes;
}

// The dynamic-batch options as one session sees them. This is the one reader
// of max_dynamic_batch / compile_batches: the EP (GetCapability, deciding
// whether to copy the weights) and the level-1 pass (compiling) both use it,
// so they cannot disagree. `value(option, env)` returns the provider option
// when the session set it (even empty), else the env var, read live. Parse
// rule: max_dynamic_batch is a non-negative integer up to kMaxDynamicBatch
// ("0" = unset); a malformed one, like a malformed compile_batches entry, is
// ignored with a warning.
struct DynamicBatchRequest {
  std::vector<size_t> buckets; // empty: dynamic batch is off
  std::vector<std::string> warnings;
};

template <class Value>
DynamicBatchRequest readDynamicBatchRequest(Value value) {
  DynamicBatchRequest request;
  const std::string maxText =
      value("max_dynamic_batch", "HIPDNN_EP_MAX_DYNAMIC_BATCH");
  const std::string list =
      value("compile_batches", "HIPDNN_EP_COMPILE_BATCHES");
  size_t maxBatch = 0;
  if (!maxText.empty() && !parseBatchSize(maxText, maxBatch)) {
    request.warnings.push_back("max_dynamic_batch='" + maxText +
                               "' is not an integer between 0 and " +
                               std::to_string(kMaxDynamicBatch) + "; ignored");
    maxBatch = 0;
  }
  std::istringstream in(list);
  std::string token;
  while (std::getline(in, token, ',')) {
    size_t b = 0;
    if (!token.empty() && (!parseBatchSize(token, b) || b == 0))
      request.warnings.push_back("compile_batches entry '" + token +
                                 "' is not an integer between 1 and " +
                                 std::to_string(kMaxDynamicBatch) +
                                 "; ignored");
  }
  request.buckets = compiledBatchSizes(maxBatch, list);
  return request;
}

// One graph input as the qualification below sees it: dims with -1 for a
// dynamic one.
struct InputShape {
  std::string name;
  bool known = true; // false: unranked or not a tensor
  std::vector<int64_t> dims;
};

// Why dynamic batch cannot apply to a model with these inputs, or "" when it
// can: rocMLIR must be on (the point of a static compile is the rocMLIR
// kernels, which need static shapes), some input needs a dynamic dim 0, and no
// input may have another dynamic dim (an LLM's sequence length). One rule for
// the weight copy in GetCapability and the compile in the level-1 pass, so a
// refused model behaves exactly as without the options.
inline std::string dynamicBatchRefusal(bool rocmlirEnabled,
                                       const std::vector<InputShape> &inputs) {
  if (!rocmlirEnabled)
    return "they need the rocMLIR path (provider option rocmlir or "
           "HIPDNN_EP_ROCMLIR)";
  bool anyBatch = false;
  for (const InputShape &input : inputs) {
    if (!input.known)
      return "input '" + input.name + "' has an unknown shape";
    for (size_t i = 1; i < input.dims.size(); ++i)
      if (input.dims[i] < 0)
        return "input '" + input.name + "' has dynamic dim " +
               std::to_string(i) + " besides the batch";
    anyBatch |= !input.dims.empty() && input.dims[0] < 0;
  }
  return anyBatch ? "" : "no input has a dynamic dim 0";
}

// True when the ONNX-dialect bytecode holds an initializer by the address of
// ORT-owned memory, the "_ORT_MEM_ADDR_" location the IR converter gives every
// INT4 initializer and every initializer above the copy threshold. Compiling
// such bytecode later reads freed memory (or another process's address).
inline bool referencesOrtMemory(const std::string &bytecode) {
  return bytecode.find("_ORT_MEM_ADDR_") != std::string::npos;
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
