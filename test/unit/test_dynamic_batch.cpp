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
#include <map>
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

// The options of one session: provider options first, then env vars, as the
// EP and the level-1 pass both look them up.
std::vector<size_t> bucketsFor(const std::map<std::string, std::string> &opts,
                               const std::map<std::string, std::string> &env,
                               std::vector<std::string> *warnings = nullptr) {
  auto request = mlir_compiler_utils::readDynamicBatchRequest(
      [&](const char *option, const char *envName) -> std::string {
        if (auto it = opts.find(option); it != opts.end())
          return it->second;
        auto it = env.find(envName);
        return it == env.end() ? std::string() : it->second;
      });
  if (warnings)
    *warnings = request.warnings;
  return request.buckets;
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
  // Option values that used to wrap the doubling loop or compile absurd
  // shapes are refused, with a warning, and leave dynamic batch off.
  std::vector<std::string> warn;
  expect("max 2^62",
         text(bucketsFor({{"max_dynamic_batch", "4611686018427387904"}}, {},
                         &warn)),
         "");
  expect("max 2^62 warns", std::to_string(warn.size()), "1");
  expect("max 2^64",
         text(bucketsFor({{"max_dynamic_batch", "18446744073709551616"}}, {})),
         "");
  expect("max just above the cap",
         text(bucketsFor({{"max_dynamic_batch", "65537"}}, {})), "");
  expect(
      "max at the cap",
      std::to_string(bucketsFor({{"max_dynamic_batch", "65536"}}, {}).size()),
      "17");
  expect("list entry above the cap",
         text(bucketsFor({{"compile_batches", "1,2,4611686018427387904"}}, {})),
         "1,2");
  expect("max negative", text(bucketsFor({{"max_dynamic_batch", "-4"}}, {})),
         "");
  // One parse rule for both readers: "0" is unset, "abc" and "4x" are
  // malformed (ignored with a warning), never "copy weights but compile
  // nothing".
  expect("max 0", text(bucketsFor({{"max_dynamic_batch", "0"}}, {}, &warn)),
         "");
  expect("max 0 no warning", std::to_string(warn.size()), "0");
  expect("max abc", text(bucketsFor({{"max_dynamic_batch", "abc"}}, {}, &warn)),
         "");
  expect("max abc warns", std::to_string(warn.size()), "1");
  expect("max 4x", text(bucketsFor({{"max_dynamic_batch", "4x"}}, {})), "");
  expect("env max 4",
         text(bucketsFor({}, {{"HIPDNN_EP_MAX_DYNAMIC_BATCH", "4"}})), "1,2,4");
  // The provider option wins over the env var, even when it is empty.
  expect("option over env",
         text(bucketsFor({{"max_dynamic_batch", "2"}},
                         {{"HIPDNN_EP_MAX_DYNAMIC_BATCH", "8"}})),
         "1,2");
  expect("empty option over env",
         text(bucketsFor({{"max_dynamic_batch", ""}},
                         {{"HIPDNN_EP_MAX_DYNAMIC_BATCH", "8"}})),
         "");
  expect("env list",
         text(bucketsFor({}, {{"HIPDNN_EP_COMPILE_BATCHES", "1,4"}})), "1,4");
  expect("list entry abc warns",
         (bucketsFor({{"compile_batches", "1,abc,4"}}, {}, &warn),
          std::to_string(warn.size())),
         "1");

  // Which models qualify. Refused models must not get the weight copy.
  auto refusal = [](bool rocmlir, std::vector<InputShape> inputs) {
    return dynamicBatchRefusal(rocmlir, inputs);
  };
  expect("conv input", refusal(true, {{"x", true, {-1, 3, 8, 8}}}), "");
  expect("two batch inputs",
         refusal(true, {{"x", true, {-1, 3}}, {"y", true, {-1, 3}}}), "");
  expect("batch plus fixed input",
         refusal(true, {{"x", true, {-1, 3}}, {"y", true, {5}}}), "");
  expect("two symbolic dims", refusal(true, {{"x", true, {-1, -1, 16}}}),
         "input 'x' has dynamic dim 1 besides the batch");
  expect("no dynamic dim 0", refusal(true, {{"x", true, {1, 3}}}),
         "no input has a dynamic dim 0");
  expect("unknown shape", refusal(true, {{"x", false, {}}}),
         "input 'x' has an unknown shape");
  expect("rocmlir off", refusal(false, {{"x", true, {-1, 3}}}).substr(0, 20),
         "they need the rocMLI");
  // Bytecode that holds an initializer by ORT memory address cannot be
  // compiled again after the session is built.
  expect("copied weights",
         std::to_string(referencesOrtMemory("onnx.Constant value dense")), "0");
  expect("mem-addr weights",
         std::to_string(referencesOrtMemory(
             "onnx.Constant location=\"*/_ORT_MEM_ADDR_/*\" offset=1")),
         "1");
  expect("spec", inputShapeSpec("images", {-1, 3, 640, 640}, 4),
         "images:4x3x640x640");
  expect("spec rank 1", inputShapeSpec("x", {-1}, 2), "x:2");
  if (g_failures)
    std::printf("%d check(s) failed\n", g_failures);
  return g_failures ? 1 : 0;
}
