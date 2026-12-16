/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free check of the dynamic-batch bucket rules
// (backend-mlir-compiler/common/dynamic_batch.hpp). They must match the
// MIGraphX backend's meaning of max_dynamic_batch / compile_batches, since one
// configuration is meant to work for both backends.

#include "dynamic_batch.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

std::string text(const std::vector<size_t> &v) {
  std::string s;
  for (size_t x : v)
    s += (s.empty() ? "" : ",") + std::to_string(x);
  return s;
}

void expect(const std::string &what, const std::string &got,
            const std::string &want) {
  if (got == want) {
    std::printf("[ OK ] %s\n", what.c_str());
    return;
  }
  std::printf("[FAIL] %s: got '%s', want '%s'\n", what.c_str(), got.c_str(),
              want.c_str());
  ++g_failures;
}

} // namespace

int main() {
  using namespace mlir_compiler_utils;
  // max alone: powers of two up to the first one at or above the max.
  expect("max 100", text(compiledBatchSizes(100, "")), "1,2,4,8,16,32,64,128");
  expect("max 8", text(compiledBatchSizes(8, "")), "1,2,4,8");
  expect("max 1", text(compiledBatchSizes(1, "")), "1");
  expect("off", text(compiledBatchSizes(0, "")), "");
  // A list alone is used as given (its largest entry is the max).
  expect("list 1,4", text(compiledBatchSizes(0, "1,4")), "1,4");
  // With a max, entries above it go and the max is kept.
  expect("list 1,4,16 max 8", text(compiledBatchSizes(8, "1,4,16")), "1,4,8");
  expect("list 1,4 max 4", text(compiledBatchSizes(4, "1,4")), "1,4");
  // Zero, negative and unparseable entries are skipped; sorted, unique.
  expect("parse", text(parseCompileBatches("4,0,abc,2,4,-1,,3x")), "2,4");
  // An unusable list falls back to the max.
  expect("bad list max 2", text(compiledBatchSizes(2, "0,x")), "1,2");
  // Nearest bucket at or above; 0 above the largest.
  expect("nearest 3", std::to_string(nearestCompiledBatchSize(3, {1, 2, 4, 8})),
         "4");
  expect("nearest 4", std::to_string(nearestCompiledBatchSize(4, {1, 2, 4, 8})),
         "4");
  expect("nearest 9", std::to_string(nearestCompiledBatchSize(9, {1, 2, 4, 8})),
         "0");
  expect("spec", inputShapeSpec("images", {-1, 3, 640, 640}, 4),
         "images:4x3x640x640");
  expect("spec rank 1", inputShapeSpec("x", {-1}, 2), "x:2");
  if (g_failures)
    std::printf("%d check(s) failed\n", g_failures);
  return g_failures ? 1 : 0;
}
