/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_moe_route against a host routing in double precision: the expert ids
// exactly, the weights to a relative 1e-5. The routers of Qwen3-30B-A3B
// (softmax, top 8 of 128, normalized) and gpt-oss (raw logits, top 4 of 32, a
// softmax over them), Laguna's (sigmoid, selected with a bias, top 8 of 256,
// normalized, scaled), Qwen3.8-Flash-Next's (softmax, top 10 of 512), a
// scale, an additive floor, fewer experts than lanes,
// the most experts and selections, ties, NaN logits under each gate; and the
// arguments it refuses.

#include "HipTestSupport.h"
#include "hip/moe_route_abi.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr char kTestName[] = "moe_route_test";
using hipdnn_ep::test::DeviceBuffer;

// Bytes past each output the kernel must leave alone.
constexpr size_t kGuardBytes = 64;
constexpr uint8_t kGuardValue = 0xa5;

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

struct Route {
  const char *name;
  int64_t rows;
  int64_t experts;
  int64_t selected;
  int gate;
  float floor;
  bool delayedSoftmax;
  float scale;
  bool additiveFloor;
};

void softmax(std::vector<double> &values) {
  const double maximum = *std::max_element(values.begin(), values.end());
  double sum = 0.0;
  for (double &value : values) {
    value = std::exp(value - maximum);
    sum += value;
  }
  for (double &value : values)
    value /= sum;
}

/// One row: the gate, top-k by repeated arg-max with ties to the lower expert,
/// then the weights. As the kernel takes them, a NaN logit is an expert of
/// probability 0 under the softmax, and a NaN or -inf logit is -FLT_MAX under
/// no gate.
void routeRow(const Route &route, const float *logits, const float *bias,
              float *weights, int32_t *ids) {
  std::vector<double> gate(logits, logits + route.experts);
  // The sigmoid gate selects by the sigmoid plus the bias (a NaN sum below
  // every value) and weighs by the sigmoid.
  std::vector<double> sigmoid(gate.size());
  if (route.gate == HIP_MOE_ROUTE_GATE_SIGMOID) {
    for (size_t expert = 0; expert < gate.size(); ++expert) {
      sigmoid[expert] = 1.0 / (1.0 + std::exp(-gate[expert]));
      const double selected = sigmoid[expert] + bias[expert];
      gate[expert] = std::isnan(selected) ? -DBL_MAX : selected;
    }
  } else if (route.gate == HIP_MOE_ROUTE_GATE_SOFTMAX) {
    double maximum = -INFINITY;
    for (double value : gate)
      if (!std::isnan(value))
        maximum = std::max(maximum, value);
    double sum = 0.0;
    for (double &value : gate) {
      value = std::isnan(value) ? 0.0 : std::exp(value - maximum);
      sum += value;
    }
    for (double &value : gate)
      value /= sum;
  } else {
    for (double &value : gate)
      if (std::isnan(value) || value == -INFINITY)
        value = -FLT_MAX;
  }
  std::vector<double> picked;
  for (int64_t k = 0; k < route.selected; ++k) {
    int64_t best = -1;
    for (int64_t expert = 0; expert < route.experts; ++expert)
      if (gate[expert] != -INFINITY && (best < 0 || gate[expert] > gate[best]))
        best = expert;
    ids[k] = static_cast<int32_t>(best);
    picked.push_back(route.gate == HIP_MOE_ROUTE_GATE_SIGMOID ? sigmoid[best]
                                                              : gate[best]);
    gate[best] = -INFINITY;
  }
  if (route.floor > 0.0f) {
    const double sum = std::accumulate(picked.begin(), picked.end(), 0.0);
    const double divisor =
        route.additiveFloor ? sum + route.floor
                            : std::max(sum, static_cast<double>(route.floor));
    for (double &value : picked)
      value /= divisor;
  }
  if (route.delayedSoftmax)
    softmax(picked);
  for (int64_t k = 0; k < route.selected; ++k)
    weights[k] = static_cast<float>(picked[k] * route.scale);
}

/// Distinct logits a row (each expert's a permutation of steps of 0.37 apart,
/// far beyond float rounding), or one value for every expert (`ties`).
std::vector<float> makeLogits(const Route &route, uint32_t seed, bool ties) {
  std::vector<float> logits(static_cast<size_t>(route.rows * route.experts));
  std::mt19937 generator(seed);
  std::vector<int> order(static_cast<size_t>(route.experts));
  for (int64_t row = 0; row < route.rows; ++row) {
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), generator);
    for (int64_t expert = 0; expert < route.experts; ++expert)
      logits[row * route.experts + expert] =
          ties ? 0.25f
               : -0.37f * static_cast<float>(order[expert]) +
                     0.01f * static_cast<float>(route.experts);
  }
  return logits;
}

bool runRoute(hipStream_t stream, const Route &route, uint32_t seed,
              bool ties = false, bool nanLogit = false) {
  std::vector<float> logits = makeLogits(route, seed, ties);
  if (nanLogit)
    logits[0] = std::numeric_limits<float>::quiet_NaN();
  const bool sigmoid = route.gate == HIP_MOE_ROUTE_GATE_SIGMOID;
  // A bias that reorders the experts: as large as the sigmoids' spread.
  std::vector<float> bias(static_cast<size_t>(route.experts));
  for (int64_t expert = 0; expert < route.experts; ++expert)
    bias[expert] = ties ? 0.0f : 0.013f * static_cast<float>((expert * 7) % 11);
  const size_t outputs = static_cast<size_t>(route.rows * route.selected);
  std::vector<float> expectedWeights(outputs);
  std::vector<int32_t> expectedIds(outputs);
  for (int64_t row = 0; row < route.rows; ++row)
    routeRow(route, logits.data() + row * route.experts, bias.data(),
             expectedWeights.data() + row * route.selected,
             expectedIds.data() + row * route.selected);

  const size_t weightBytes = outputs * sizeof(float);
  const size_t idBytes = outputs * sizeof(int32_t);
  DeviceBuffer logitsDevice(logits.size() * sizeof(float));
  DeviceBuffer biasDevice(bias.size() * sizeof(float));
  DeviceBuffer weightsDevice(weightBytes + kGuardBytes);
  DeviceBuffer idsDevice(idBytes + kGuardBytes);
  if (!logitsDevice.get() || !biasDevice.get() || !weightsDevice.get() ||
      !idsDevice.get()) {
    std::fprintf(stderr, "%s: %s: allocation failed\n", kTestName, route.name);
    return false;
  }
  if (!checkHip(hipMemcpy(logitsDevice.get(), logits.data(),
                          logits.size() * sizeof(float), hipMemcpyHostToDevice),
                "logits upload") ||
      !checkHip(hipMemcpy(biasDevice.get(), bias.data(),
                          bias.size() * sizeof(float), hipMemcpyHostToDevice),
                "bias upload") ||
      !checkHip(hipMemset(weightsDevice.get(), kGuardValue,
                          weightBytes + kGuardBytes),
                "weights fill") ||
      !checkHip(hipMemset(idsDevice.get(), kGuardValue, idBytes + kGuardBytes),
                "ids fill"))
    return false;

  const int status = hip_moe_route(
      stream, static_cast<const float *>(logitsDevice.get()),
      static_cast<float *>(weightsDevice.get()),
      static_cast<int32_t *>(idsDevice.get()), route.rows, route.experts,
      route.selected, route.gate, route.floor, route.delayedSoftmax ? 1 : 0,
      route.scale, route.additiveFloor ? 1 : 0,
      sigmoid ? static_cast<const float *>(biasDevice.get()) : nullptr);
  if (status != 0 || !checkHip(hipStreamSynchronize(stream), "synchronize")) {
    std::fprintf(stderr, "%s: %s: hip_moe_route returned %d\n", kTestName,
                 route.name, status);
    return false;
  }

  std::vector<uint8_t> weightBytesOut(weightBytes + kGuardBytes);
  std::vector<uint8_t> idBytesOut(idBytes + kGuardBytes);
  if (!checkHip(hipMemcpy(weightBytesOut.data(), weightsDevice.get(),
                          weightBytesOut.size(), hipMemcpyDeviceToHost),
                "weights download") ||
      !checkHip(hipMemcpy(idBytesOut.data(), idsDevice.get(),
                          idBytesOut.size(), hipMemcpyDeviceToHost),
                "ids download"))
    return false;
  for (size_t i = 0; i < kGuardBytes; ++i) {
    if (weightBytesOut[weightBytes + i] != kGuardValue ||
        idBytesOut[idBytes + i] != kGuardValue) {
      std::fprintf(stderr, "%s: %s: wrote past the outputs\n", kTestName,
                   route.name);
      return false;
    }
  }

  std::vector<float> weights(outputs);
  std::vector<int32_t> ids(outputs);
  std::memcpy(weights.data(), weightBytesOut.data(), weightBytes);
  std::memcpy(ids.data(), idBytesOut.data(), idBytes);
  for (size_t i = 0; i < outputs; ++i) {
    const double error = std::fabs(static_cast<double>(weights[i]) -
                                   static_cast<double>(expectedWeights[i]));
    const double tolerance =
        1.0e-5 * std::max(1.0, std::fabs(static_cast<double>(
                                   expectedWeights[i])));
    if (ids[i] != expectedIds[i] || !(error <= tolerance)) {
      std::fprintf(stderr,
                   "%s: %s: row %lld slot %lld: expert %d weight %.9g, "
                   "expected expert %d weight %.9g\n",
                   kTestName, route.name,
                   static_cast<long long>(i / route.selected),
                   static_cast<long long>(i % route.selected), ids[i],
                   weights[i], expectedIds[i], expectedWeights[i]);
      return false;
    }
  }
  std::printf("%s: %s: passed\n", kTestName, route.name);
  return true;
}

bool refuses(hipStream_t stream, const char *name, int64_t rows,
             int64_t experts, int64_t selected, int gate, float floor,
             int delayedSoftmax, float scale, bool nullTensors = false,
             const float *bias = nullptr) {
  float *any = reinterpret_cast<float *>(16);
  const int status = hip_moe_route(
      stream, nullTensors ? nullptr : any, nullTensors ? nullptr : any,
      nullTensors ? nullptr : reinterpret_cast<int32_t *>(16), rows, experts,
      selected, gate, floor, delayedSoftmax, scale, 0, bias);
  if (status == 0) {
    std::fprintf(stderr, "%s: accepted %s\n", kTestName, name);
    return false;
  }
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

  constexpr int kSoftmax = HIP_MOE_ROUTE_GATE_SOFTMAX;
  constexpr int kNone = HIP_MOE_ROUTE_GATE_NONE;
  constexpr int kSigmoid = HIP_MOE_ROUTE_GATE_SIGMOID;
  bool passed = true;
  // name, rows, experts, selected, gate, floor, delayed softmax, scale,
  // additive floor
  passed &= runRoute(stream,
                     {"softmax top 8 of 128, normalized", 13, 128, 8, kSoftmax,
                      6.103515625e-05f, false, 1.0f, false},
                     1);
  passed &= runRoute(
      stream,
      {"logits top 4 of 32, softmax over them", 9, 32, 4, kNone, 0.0f, true,
       1.0f, false},
      2);
  passed &= runRoute(stream,
                     {"softmax top 8 of 40, scaled", 8, 40, 8, kSoftmax, 0.0f,
                      false, 2.5f, false},
                     3);
  passed &= runRoute(stream,
                     {"softmax top 2 of 8, additive floor", 5, 8, 2, kSoftmax,
                      0.5f, false, 1.0f, true},
                     4);
  passed &= runRoute(stream,
                     {"logits top 8 of 256, normalized", 17, 256, 8, kNone,
                      1.0e-20f, false, 1.0f, false},
                     5);
  passed &= runRoute(stream,
                     {"softmax, the most experts and selections", 3,
                      HIP_MOE_ROUTE_MAX_EXPERTS,
                      HIP_MOE_ROUTE_MAX_SELECTED, kSoftmax, 6.103515625e-05f,
                      false, 1.0f, false},
                     6);
  passed &= runRoute(stream,
                     {"ties to the lower expert", 2, 64, 6, kSoftmax,
                      6.103515625e-05f, false, 1.0f, false},
                     7, /*ties=*/true);
  passed &= runRoute(stream,
                     {"a NaN logit, no gate", 1, 16, 16, kNone, 0.0f, false,
                      1.0f, false},
                     8, /*ties=*/false, /*nanLogit=*/true);
  passed &= runRoute(stream,
                     {"a NaN logit, softmax", 2, 16, 16, kSoftmax,
                      6.103515625e-05f, false, 1.0f, false},
                     9, /*ties=*/false, /*nanLogit=*/true);
  passed &= runRoute(stream,
                     {"softmax top 10 of 512, normalized", 7, 512, 10, kSoftmax,
                      6.103515625e-05f, false, 1.0f, false},
                     14);
  passed &= runRoute(stream,
                     {"sigmoid with a bias top 8 of 384", 5, 384, 8, kSigmoid,
                      6.103515625e-05f, false, 2.5f, false},
                     15);
  passed &=
      runRoute(stream,
               {"sigmoid with a bias top 8 of 256, normalized, scaled", 11, 256,
                8, kSigmoid, 6.103515625e-05f, false, 2.5f, false},
               10);
  passed &= runRoute(stream,
                     {"sigmoid with a bias top 4 of 20", 4, 20, 4, kSigmoid,
                      0.0f, false, 1.0f, false},
                     11);
  passed &= runRoute(stream,
                     {"sigmoid ties to the lower expert", 2, 64, 6, kSigmoid,
                      6.103515625e-05f, false, 1.0f, false},
                     12, /*ties=*/true);
  passed &= runRoute(stream,
                     {"a NaN logit, sigmoid", 2, 16, 4, kSigmoid,
                      6.103515625e-05f, false, 1.0f, false},
                     13, /*ties=*/false, /*nanLogit=*/true);
  // No rows: nothing to read or write, and no error.
  if (hip_moe_route(stream, nullptr, nullptr, nullptr, 0, 32, 4, kSoftmax, 0.0f,
                    0, 1.0f, 0, nullptr) != 0) {
    std::fprintf(stderr, "%s: refused no rows\n", kTestName);
    passed = false;
  }

  passed &= refuses(stream, "too many experts", 1,
                    HIP_MOE_ROUTE_MAX_EXPERTS + 1, 8, kSoftmax, 0.0f, 0, 1.0f);
  passed &= refuses(stream, "too many selected", 1, 64,
                    HIP_MOE_ROUTE_MAX_SELECTED + 1, kSoftmax, 0.0f, 0, 1.0f);
  passed &= refuses(stream, "more selected than experts", 1, 4, 8, kSoftmax,
                    0.0f, 0, 1.0f);
  passed &= refuses(stream, "an unknown gate", 1, 32, 4, 3, 0.0f, 0, 1.0f);
  passed &= refuses(stream, "a sigmoid gate without a bias", 1, 32, 4, kSigmoid,
                    0.0f, 0, 1.0f);
  passed &=
      refuses(stream, "a bias without the sigmoid gate", 1, 32, 4, kSoftmax,
              0.0f, 0, 1.0f, false, reinterpret_cast<const float *>(16));
  passed &= refuses(stream, "a negative floor", 1, 32, 4, kSoftmax, -1.0f, 0,
                    1.0f);
  passed &= refuses(stream, "an infinite scale", 1, 32, 4, kSoftmax, 0.0f, 0,
                    INFINITY);
  passed &= refuses(stream, "a delayed softmax after a softmax gate", 1, 32, 4,
                    kSoftmax, 0.0f, 1, 1.0f);
  passed &= refuses(stream, "a delayed softmax with a floor", 1, 32, 4, kNone,
                    0.5f, 1, 1.0f);
  passed &= refuses(stream, "rows past int", int64_t{1} << 31, 32, 4, kSoftmax,
                    0.0f, 0, 1.0f);
  passed &= refuses(stream, "null tensors", 1, 32, 4, kSoftmax, 0.0f, 0, 1.0f,
                    /*nullTensors=*/true);

  const bool destroyed = checkHip(hipStreamDestroy(stream), "stream destroy");
  return passed && destroyed ? 0 : 1;
}
