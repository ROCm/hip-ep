/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ssm_conv_ggml_test.hip - GGML's SSM_CONV with its state -----------===//
//
// hip_ssm_conv_ggml_cache_f32 against the host's: a decode step, fewer
// tokens than the window carries, a prompt of several runs of tokens, each
// kernel width, with and without bias and SiLU, the state updated in place
// and into a second buffer; and a cache of token-major rows whose window
// rows are named (a speculative step's), written over from its first row.
//
//===----------------------------------------------------------------------===//

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using hipdnn_ep::test::checkHip;
using hipdnn_ep::test::DeviceBuffer;

constexpr char kTestName[] = "ssm_conv_ggml_test";

struct Case {
  const char *name;
  int64_t tokens, channels, kernel;
  int silu;
  bool bias;
  bool inPlace;
  // A cache of `rows` token-major rows, its window the rows named; or none.
  int64_t rows = 0;
  std::vector<int32_t> window = {};
};

bool run(const Case &c) {
  const int64_t K = c.kernel;
  std::vector<float> x(static_cast<size_t>(c.tokens * c.channels));
  std::vector<float> weights(static_cast<size_t>(c.channels * K));
  const bool rows = !c.window.empty();
  std::vector<float> state(
      static_cast<size_t>(c.channels * (rows ? c.rows : K - 1)));
  std::vector<float> bias(static_cast<size_t>(c.channels));
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = std::sin(0.37f * static_cast<float>(i)) * 2.0f;
  for (size_t i = 0; i < weights.size(); ++i)
    weights[i] = std::cos(0.11f * static_cast<float>(i));
  for (size_t i = 0; i < state.size(); ++i)
    state[i] = std::sin(0.23f * static_cast<float>(i) + 1.0f);
  for (size_t i = 0; i < bias.size(); ++i)
    bias[i] = 0.1f * std::cos(0.7f * static_cast<float>(i));

  // The host's: column t of channel ch's sequence, the state's first.
  const auto column = [&](int64_t ch, int64_t t) {
    if (t >= 0)
      return x[static_cast<size_t>(t * c.channels + ch)];
    if (rows)
      return state[static_cast<size_t>(
          c.window[static_cast<size_t>(K - 1 + t)] * c.channels + ch)];
    return state[static_cast<size_t>(ch * (K - 1) + (K - 1) + t)];
  };
  std::vector<float> expected(x.size());
  // Rows the kernel does not write keep the state's (compared in place).
  std::vector<float> expectedState(state);
  for (int64_t ch = 0; ch < c.channels; ++ch) {
    for (int64_t t = 0; t < c.tokens; ++t) {
      float sum = 0.0f;
      for (int64_t k = 0; k < K; ++k)
        sum += column(ch, t - (K - 1) + k) *
               weights[static_cast<size_t>(ch * K + k)];
      if (c.bias)
        sum += bias[static_cast<size_t>(ch)];
      if (c.silu)
        sum = sum / (1.0f + std::exp(-sum));
      expected[static_cast<size_t>(t * c.channels + ch)] = sum;
    }
    if (rows) {
      for (int64_t j = 0; j < K - 1 + c.tokens; ++j)
        expectedState[static_cast<size_t>(j * c.channels + ch)] =
            column(ch, j - (K - 1));
    } else {
      for (int64_t j = 0; j < K - 1; ++j)
        expectedState[static_cast<size_t>(ch * (K - 1) + j)] =
            column(ch, c.tokens - (K - 1) + j);
    }
  }

  const size_t xBytes = (x.empty() ? 1 : x.size()) * sizeof(float);
  const size_t stateBytes = state.size() * sizeof(float);
  DeviceBuffer dX(xBytes), dWeights(weights.size() * sizeof(float)),
      dState(stateBytes), dNewState(stateBytes), dBias(bias.size() * 4),
      dOutput(xBytes), dWindow(c.window.size() * 4 + 4);
  if (!dX.get() || !dWeights.get() || !dState.get() || !dNewState.get() ||
      !dBias.get() || !dOutput.get()) {
    std::fprintf(stderr, "%s: allocation failed\n", kTestName);
    return false;
  }
  if (!checkHip(hipMemcpy(dX.get(), x.data(), x.size() * sizeof(float),
                          hipMemcpyHostToDevice),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(dWeights.get(), weights.data(),
                          weights.size() * sizeof(float),
                          hipMemcpyHostToDevice),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(dState.get(), state.data(), stateBytes,
                          hipMemcpyHostToDevice),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(dBias.get(), bias.data(), bias.size() * 4,
                          hipMemcpyHostToDevice),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(dWindow.get(), c.window.data(),
                          c.window.size() * 4, hipMemcpyHostToDevice),
                "hipMemcpy", kTestName) ||
      // A second buffer starts as the state: its unwritten rows compare so.
      !checkHip(hipMemcpy(dNewState.get(), state.data(), stateBytes,
                          hipMemcpyHostToDevice),
                "hipMemcpy", kTestName))
    return false;
  auto *newState = static_cast<float *>(c.inPlace ? dState.get()
                                                  : dNewState.get());
  if (hip_ssm_conv_ggml_cache_f32(
          nullptr, static_cast<const float *>(dX.get()),
          static_cast<const float *>(dWeights.get()),
          static_cast<const float *>(dState.get()),
          static_cast<float *>(dOutput.get()), newState, c.tokens, c.channels,
          K, c.silu,
          c.bias ? static_cast<const float *>(dBias.get()) : nullptr,
          rows ? static_cast<const int32_t *>(dWindow.get()) : nullptr,
          c.rows) != 0 ||
      !checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize", kTestName))
    return false;
  std::vector<float> output(x.size());
  std::vector<float> outState(state.size());
  if (!checkHip(hipMemcpy(output.data(), dOutput.get(),
                          output.size() * sizeof(float),
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(outState.data(), newState, stateBytes,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName))
    return false;
  double maxError = 0.0;
  for (size_t i = 0; i < output.size(); ++i)
    maxError = std::fmax(maxError, std::fabs(output[i] - expected[i]));
  bool stateExact = true;
  for (size_t i = 0; i < outState.size(); ++i)
    stateExact = stateExact && outState[i] == expectedState[i];
  const bool passed = maxError <= 1e-5 && stateExact;
  std::printf("  %-44s %s (max error %.3g%s)\n", c.name,
              passed ? "passed" : "FAILED", maxError,
              stateExact ? "" : ", state differs");
  return passed;
}

} // namespace

int main() {
  const int device = hipdnn_ep::test::findGfx1151Device(kTestName);
  if (device == -1) {
    std::printf("%s: no gfx1151 device, skipped\n", kTestName);
    return 77;
  }
  if (device < 0 ||
      !checkHip(hipSetDevice(device), "hipSetDevice", kTestName))
    return 1;
  const Case cases[] = {
      {"decode step, in place", 1, 300, 4, 1, false, true},
      {"two tokens, fewer than the window", 2, 70, 4, 1, true, true},
      {"no tokens: the state kept", 0, 33, 4, 0, false, false},
      {"prompt of several runs, in place", 100, 520, 4, 1, true, true},
      {"prompt, a second state buffer", 517, 256, 4, 1, false, false},
      {"width 3, no activation", 40, 96, 3, 0, true, true},
      {"width 2", 17, 64, 2, 1, false, false},
      {"rows: window of rows 3 4 5, in place", 3, 256, 4, 1, false, true, 6,
       {3, 4, 5}},
      {"rows: window of rows 1 0 2, one token", 1, 300, 4, 1, true, true, 11,
       {1, 0, 2}},
      {"rows: a second buffer, all rows", 8, 128, 4, 0, false, false, 11,
       {8, 9, 10}},
  };
  std::printf("%s:\n", kTestName);
  bool passed = true;
  for (const Case &c : cases)
    passed = run(c) && passed;
  return passed ? 0 : 1;
}
