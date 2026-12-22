/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_qmoe_topk_routing_with_guess against two hip_qmoe_topk_routing calls on
// the same tensors: every index and weight bit for bit, and nothing written
// past an output. Qwen3.6's routing (top 8 of 256, guesses 8), Flash-Next's
// (top 10 of 512), router weights, no normalization, guesses past k, ties, a
// NaN logit, and more experts than the one-launch kernel takes, which falls
// back to the block kernel.

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr char kTestName[] = "qmoe_topk_routing_test";
using hipdnn_ep::test::DeviceBuffer;

constexpr size_t kGuardBytes = 64;
constexpr uint8_t kGuardValue = 0xa5;

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

struct Case {
  const char *name;
  int64_t tokens;
  int64_t experts;
  int64_t k;
  int64_t guessK;
  bool normalize;
  bool routerWeights;
  bool ties;
  bool nanLogit;
};

/// Distinct fp16 logits a token (a permutation of steps 1/16 apart), or one
/// value for every expert (`ties`).
std::vector<__half> makeLogits(const Case &c, uint32_t seed) {
  std::vector<__half> logits(static_cast<size_t>(c.tokens * c.experts));
  std::mt19937 generator(seed);
  std::vector<int> order(static_cast<size_t>(c.experts));
  for (int64_t token = 0; token < c.tokens; ++token) {
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), generator);
    for (int64_t expert = 0; expert < c.experts; ++expert)
      logits[token * c.experts + expert] = __float2half(
          c.ties ? 0.25f : 4.0f - static_cast<float>(order[expert]) / 16.0f);
  }
  if (c.nanLogit)
    logits[0] = __float2half(std::numeric_limits<float>::quiet_NaN());
  return logits;
}

struct Outputs {
  DeviceBuffer indices;
  DeviceBuffer weights;
  DeviceBuffer guessIndices;
  DeviceBuffer guessWeights;
  size_t indexBytes;
  size_t weightBytes;
  size_t guessIndexBytes;
  size_t guessWeightBytes;

  explicit Outputs(const Case &c)
      : indices(c.tokens * c.k * sizeof(int32_t) + kGuardBytes),
        weights(c.tokens * c.k * sizeof(__half) + kGuardBytes),
        guessIndices(c.tokens * c.guessK * sizeof(int32_t) + kGuardBytes),
        guessWeights(c.tokens * c.guessK * sizeof(__half) + kGuardBytes),
        indexBytes(c.tokens * c.k * sizeof(int32_t)),
        weightBytes(c.tokens * c.k * sizeof(__half)),
        guessIndexBytes(c.tokens * c.guessK * sizeof(int32_t)),
        guessWeightBytes(c.tokens * c.guessK * sizeof(__half)) {}

  bool allocated() const {
    return indices.get() && weights.get() && guessIndices.get() &&
           guessWeights.get();
  }

  bool fill() {
    return checkHip(hipMemset(indices.get(), kGuardValue,
                              indexBytes + kGuardBytes),
                    "indices fill") &&
           checkHip(hipMemset(weights.get(), kGuardValue,
                              weightBytes + kGuardBytes),
                    "weights fill") &&
           checkHip(hipMemset(guessIndices.get(), kGuardValue,
                              guessIndexBytes + kGuardBytes),
                    "guess indices fill") &&
           checkHip(hipMemset(guessWeights.get(), kGuardValue,
                              guessWeightBytes + kGuardBytes),
                    "guess weights fill");
  }

  /// Every byte of every output, guards included.
  bool download(std::vector<uint8_t> &bytes) {
    bytes.clear();
    const std::pair<const DeviceBuffer *, size_t> parts[] = {
        {&indices, indexBytes + kGuardBytes},
        {&weights, weightBytes + kGuardBytes},
        {&guessIndices, guessIndexBytes + kGuardBytes},
        {&guessWeights, guessWeightBytes + kGuardBytes}};
    for (const auto &[buffer, size] : parts) {
      const size_t at = bytes.size();
      bytes.resize(at + size);
      if (!checkHip(hipMemcpy(bytes.data() + at, buffer->get(), size,
                              hipMemcpyDeviceToHost),
                    "download"))
        return false;
      for (size_t i = size - kGuardBytes; i < size; ++i) {
        if (bytes[at + i] != kGuardValue) {
          std::fprintf(stderr, "%s: wrote past an output\n", kTestName);
          return false;
        }
      }
    }
    return true;
  }
};

bool runCase(hipStream_t stream, const Case &c, uint32_t seed) {
  const std::vector<__half> logits = makeLogits(c, seed);
  const std::vector<__half> guess = makeLogits(c, seed + 1000);
  // Weights that order the experts differently from the logits.
  std::vector<__half> routerWeights(logits.size());
  for (size_t i = 0; i < routerWeights.size(); ++i)
    routerWeights[i] =
        __float2half(0.001f * static_cast<float>((i * 37) % 101));
  const size_t logitBytes = logits.size() * sizeof(__half);
  DeviceBuffer logitsDevice(logitBytes);
  DeviceBuffer guessDevice(logitBytes);
  DeviceBuffer weightsDevice(logitBytes);
  Outputs separate(c), merged(c);
  if (!logitsDevice.get() || !guessDevice.get() || !weightsDevice.get() ||
      !separate.allocated() || !merged.allocated()) {
    std::fprintf(stderr, "%s: %s: allocation failed\n", kTestName, c.name);
    return false;
  }
  if (!checkHip(hipMemcpy(logitsDevice.get(), logits.data(), logitBytes,
                          hipMemcpyHostToDevice),
                "logits upload") ||
      !checkHip(hipMemcpy(guessDevice.get(), guess.data(), logitBytes,
                          hipMemcpyHostToDevice),
                "guess upload") ||
      !checkHip(hipMemcpy(weightsDevice.get(), routerWeights.data(),
                          logitBytes, hipMemcpyHostToDevice),
                "router weights upload") ||
      !separate.fill() || !merged.fill())
    return false;

  const void *rw = c.routerWeights ? weightsDevice.get() : nullptr;
  const int64_t normalize = c.normalize ? 1 : 0;
  int status = hip_qmoe_topk_routing(
      stream, logitsDevice.get(), rw, separate.indices.get(),
      separate.weights.get(), c.tokens, c.experts, c.k, normalize, 2);
  if (status == 0)
    status = hip_qmoe_topk_routing(
        stream, guessDevice.get(), nullptr, separate.guessIndices.get(),
        separate.guessWeights.get(), c.tokens, c.experts, c.guessK, 0, 2);
  const int mergedStatus = hip_qmoe_topk_routing_with_guess(
      stream, logitsDevice.get(), rw, merged.indices.get(),
      merged.weights.get(), c.tokens, c.experts, c.k, normalize,
      guessDevice.get(), merged.guessIndices.get(), merged.guessWeights.get(),
      c.guessK, 2);
  if (status != 0 || mergedStatus != 0 ||
      !checkHip(hipStreamSynchronize(stream), "synchronize")) {
    std::fprintf(stderr, "%s: %s: routing returned %d / %d\n", kTestName,
                 c.name, status, mergedStatus);
    return false;
  }

  std::vector<uint8_t> expected, actual;
  if (!separate.download(expected) || !merged.download(actual))
    return false;
  if (expected != actual) {
    std::fprintf(stderr, "%s: %s: outputs differ from two separate calls\n",
                 kTestName, c.name);
    return false;
  }
  std::printf("%s: %s: passed\n", kTestName, c.name);
  return true;
}

} // namespace

int main() {
  const int device = hipdnn_ep::test::findGfx1151Device(kTestName);
  if (device == -1) {
    std::fprintf(stderr, "%s: no gfx1151 device; skipping\n", kTestName);
    return 77;
  }
  if (device < 0 || !checkHip(hipSetDevice(device), "hipSetDevice"))
    return 1;
  hipStream_t stream = nullptr;
  if (!checkHip(hipStreamCreate(&stream), "hipStreamCreate"))
    return 1;

  bool passed = true;
  // name, tokens, experts, k, guess k, normalize, router weights, ties, NaN
  passed &= runCase(stream,
                    {"top 8 of 256, guesses 8, normalized", 1, 256, 8, 8, true,
                     false, false, false},
                    1);
  passed &= runCase(stream,
                    {"top 8 of 256, guesses 8, 37 tokens", 37, 256, 8, 8, true,
                     false, false, false},
                    2);
  passed &= runCase(stream,
                    {"top 10 of 512, guesses 16", 5, 512, 10, 16, true, false,
                     false, false},
                    3);
  passed &= runCase(stream,
                    {"top 4 of 32, guesses 1, router weights", 9, 32, 4, 1,
                     true, true, false, false},
                    4);
  passed &= runCase(stream,
                    {"top 2 of 60, guesses 32, not normalized", 3, 60, 2, 32,
                     false, false, false, false},
                    5);
  passed &= runCase(stream,
                    {"ties to the lower expert", 2, 128, 6, 8, true, false,
                     true, false},
                    6);
  passed &= runCase(stream,
                    {"a NaN logit", 2, 16, 4, 16, true, false, false, true},
                    7);
  passed &= runCase(stream,
                    {"600 experts: block kernel", 4, 600, 8, 8, true, true,
                     false, false},
                    8);
  if (hip_qmoe_topk_routing_with_guess(stream, nullptr, nullptr, nullptr,
                                       nullptr, 0, 256, 8, 1, nullptr, nullptr,
                                       nullptr, 8, 2) != 0) {
    std::fprintf(stderr, "%s: refused no tokens\n", kTestName);
    passed = false;
  }
  void *any = reinterpret_cast<void *>(16);
  if (hip_qmoe_topk_routing_with_guess(stream, any, nullptr, any, any, 1, 256,
                                       HIP_QMOE_MAX_TOP_K + 1, 1, any, any, any,
                                       8, 2) == 0) {
    std::fprintf(stderr, "%s: accepted k past HIP_QMOE_MAX_TOP_K\n",
                 kTestName);
    passed = false;
  }
  if (hip_qmoe_topk_routing_with_guess(stream, any, nullptr, any, any, 1, 256,
                                       8, 1, any, any, any, 8, 4) == 0) {
    std::fprintf(stderr, "%s: accepted fp32\n", kTestName);
    passed = false;
  }

  const bool destroyed = checkHip(hipStreamDestroy(stream), "stream destroy");
  return passed && destroyed ? 0 : 1;
}
