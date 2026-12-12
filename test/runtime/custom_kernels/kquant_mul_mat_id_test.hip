/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The routed K-quant products (hip_kquant_mul_mat_id_*: a mixture of
// experts' MUL_MAT_ID) against the host's Q8_1 dot products: each route by
// its expert's matrix, their SwiGLU, and the routes' weighted sum, for every
// format and SwiGLU format pair the entry points dispatch, also with the
// experts' biases and SWIGLU_OAI (gpt-oss's). One token and one route (integer
// Q8_1 sums), a few tokens, and a prompt's 130 (two output columns a lane
// group, and the expert-sorted MMQ path, also with duplicate expert ids: one
// expert taking more rows than there are tokens); an expert id out of range
// sets the error flag.

#include "KQuantTestSupport.h"
#include "HipTestSupport.h"
#include "hip_custom_kernels.h"
#include "hip/kquant_abi.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using hip::kquant::Q4KBlock;
using hip::kquant::Q5KBlock;
using hip::kquant::Q6KBlock;
using hipdnn_ep::test::DeviceBuffer;
using hipdnn_ep::test::kquant::makeKQuantWeights;
using hipdnn_ep::test::kquant::Q8_1Block;
using hipdnn_ep::test::kquant::referenceDotQ8_1;

constexpr int64_t kK = 512;
constexpr int64_t kN = 24;
constexpr int64_t kExperts = 6;
constexpr int64_t kSelected = 3;
constexpr int64_t kGroupsPerRow = kK / HIP_Q8_1_BLOCK_ELEMENTS;
constexpr int64_t kBlocksPerRow = kK / HIP_KQUANT_BLOCK_ELEMENTS;
constexpr char kTestName[] = "kquant_mul_mat_id_test";

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

template <typename T> bool upload(DeviceBuffer &device, const std::vector<T> &host) {
  return device.get() &&
         checkHip(hipMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                            hipMemcpyHostToDevice),
                  "H2D");
}

template <typename T>
bool download(std::vector<T> &host, const DeviceBuffer &device) {
  return checkHip(hipMemcpy(host.data(), device.get(), host.size() * sizeof(T),
                            hipMemcpyDeviceToHost),
                  "D2H");
}

/// `rows` F32 activation rows of K, quantized to Q8_1 on the device as the
/// compiled code quantizes them; the blocks on the device and on the host.
struct Activations {
  std::vector<Q8_1Block> host;
  DeviceBuffer device;
  explicit Activations(hipStream_t stream, int64_t rows)
      : host(static_cast<size_t>(rows * kGroupsPerRow)),
        device(host.size() * sizeof(Q8_1Block)) {
    std::vector<float> values(static_cast<size_t>(rows * kK));
    for (size_t i = 0; i < values.size(); ++i)
      values[i] = 0.7f * std::sin(static_cast<float>(i) * 0.031f) +
                  static_cast<float>(static_cast<int>(i % 23) - 11) * 0.02f;
    DeviceBuffer f32(values.size() * sizeof(float));
    if (!upload(f32, values) || !device.get() ||
        hip_quantize_q8_1(stream, static_cast<const float *>(f32.get()),
                          device.get(), rows, kK, 1) != 0 ||
        !checkHip(hipStreamSynchronize(stream), "quantize") ||
        !download(host, device))
      host.clear();
  }
};

std::vector<int32_t> makeExpertIds(int64_t tokens,
                                   int64_t selected = kSelected) {
  std::vector<int32_t> ids(static_cast<size_t>(tokens * selected));
  for (size_t i = 0; i < ids.size(); ++i)
    ids[i] = static_cast<int32_t>((i * 5 + i / selected) % kExperts);
  return ids;
}

bool close(float actual, float expected) {
  return std::fabs(actual - expected) <=
         2e-3f * std::fmax(1.0f, std::fabs(expected));
}

/// A bias row [kExperts, kN] per expert, or none.
std::vector<float> makeBias(bool present, float phase) {
  std::vector<float> bias;
  if (present) {
    bias.resize(static_cast<size_t>(kExperts * kN));
    for (size_t i = 0; i < bias.size(); ++i)
      bias[i] = 0.3f * std::sin(static_cast<float>(i) * 0.37f + phase);
  }
  return bias;
}

float biasOf(const std::vector<float> &bias, int32_t expert, int64_t column) {
  return bias.empty() ? 0.0f : bias[static_cast<size_t>(expert * kN + column)];
}

/// A device copy of `host`, or a null pointer for an empty one.
struct OptionalDevice {
  DeviceBuffer buffer;
  bool ok;
  explicit OptionalDevice(const std::vector<float> &host)
      : buffer(std::max<size_t>(host.size(), 1) * sizeof(float)),
        ok(host.empty() || upload(buffer, host)) {}
  const float *pointer(const std::vector<float> &host) const {
    return host.empty() ? nullptr : static_cast<const float *>(buffer.get());
  }
};

template <typename Block>
float routeDot(const std::vector<Block> &weights, int32_t expert,
               int64_t column, const Q8_1Block *activation, bool integerSum) {
  return referenceDotQ8_1(
      weights.data() + (static_cast<int64_t>(expert) * kN + column) *
                           kBlocksPerRow,
      static_cast<size_t>(kBlocksPerRow), activation, integerSum);
}

struct ErrorFlag {
  DeviceBuffer device{sizeof(int)};
  bool clear() {
    return device.get() &&
           checkHip(hipMemset(device.get(), 0, sizeof(int)), "flag clear");
  }
  int read() {
    int value = 0;
    (void)hipMemcpy(&value, device.get(), sizeof(int), hipMemcpyDeviceToHost);
    return value;
  }
};

template <typename Block>
bool mulMatId(hipStream_t stream, int format, int64_t tokens, int64_t routes,
              const char *name, bool withBias = false) {
  const std::vector<Block> weights =
      makeKQuantWeights<Block>(kExperts * kN * kBlocksPerRow, 11);
  Activations activations(stream, tokens * routes);
  const std::vector<int32_t> ids = makeExpertIds(tokens);
  std::vector<float> actual(static_cast<size_t>(tokens * kSelected * kN));
  DeviceBuffer weightDevice(weights.size() * sizeof(Block));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer outputDevice(actual.size() * sizeof(float));
  const std::vector<float> bias = makeBias(withBias, 0.5f);
  OptionalDevice biasDevice(bias);
  ErrorFlag flag;
  if (activations.host.empty() || !upload(weightDevice, weights) ||
      !upload(idDevice, ids) || !outputDevice.get() || !biasDevice.ok ||
      !flag.clear())
    return false;
  if (hip_kquant_mul_mat_id_q8_1(
          stream, activations.device.get(), weightDevice.get(),
          static_cast<const int32_t *>(idDevice.get()),
          biasDevice.pointer(bias), static_cast<float *>(outputDevice.get()),
          tokens, routes, kSelected, kExperts, kN, kK, format,
          flag.device.get()) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "mul_mat_id") ||
      !download(actual, outputDevice) || flag.read() != 0) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  const bool integerSum = tokens * routes == 1;
  for (int64_t t = 0; t < tokens; ++t)
    for (int64_t s = 0; s < kSelected; ++s)
      for (int64_t n = 0; n < kN; ++n) {
        const Q8_1Block *row =
            activations.host.data() + (t * routes + s % routes) * kGroupsPerRow;
        const int32_t expert = ids[t * kSelected + s];
        const float expected = routeDot(weights, expert, n, row, integerSum) +
                               biasOf(bias, expert, n);
        const float got = actual[(t * kSelected + s) * kN + n];
        if (!close(got, expected)) {
          std::fprintf(stderr, "%s: %s [%lld,%lld,%lld] = %g, expected %g\n",
                       kTestName, name, (long long)t, (long long)s,
                       (long long)n, got, expected);
          return false;
        }
      }
  return true;
}

/// With `oai`, gpt-oss's: the projections' biases and SWIGLU_OAI.
template <typename GateBlock, typename UpBlock>
bool swiglu(hipStream_t stream, int gateFormat, int upFormat, int64_t tokens,
            const char *name, bool oai = false) {
  const std::vector<GateBlock> gate =
      makeKQuantWeights<GateBlock>(kExperts * kN * kBlocksPerRow, 5);
  const std::vector<UpBlock> up =
      makeKQuantWeights<UpBlock>(kExperts * kN * kBlocksPerRow, 97);
  Activations activations(stream, tokens);
  const std::vector<int32_t> ids = makeExpertIds(tokens);
  std::vector<float> actual(static_cast<size_t>(tokens * kSelected * kN));
  DeviceBuffer gateDevice(gate.size() * sizeof(GateBlock));
  DeviceBuffer upDevice(up.size() * sizeof(UpBlock));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer outputDevice(actual.size() * sizeof(float));
  const std::vector<float> gateBias = makeBias(oai, 0.1f);
  const std::vector<float> upBias = makeBias(oai, 1.3f);
  OptionalDevice gateBiasDevice(gateBias);
  OptionalDevice upBiasDevice(upBias);
  const float alpha = oai ? 1.702f : 1.0f;
  const float beta = oai ? 1.0f : 0.0f;
  // A limit the projections reach, so both clamps take effect.
  const float limit = oai ? 0.5f : 0.0f;
  ErrorFlag flag;
  if (activations.host.empty() || !upload(gateDevice, gate) ||
      !upload(upDevice, up) || !upload(idDevice, ids) || !outputDevice.get() ||
      !gateBiasDevice.ok || !upBiasDevice.ok || !flag.clear())
    return false;
  if (hip_kquant_mul_mat_id_glu_q8_1(
          stream, activations.device.get(), gateDevice.get(), upDevice.get(),
          static_cast<const int32_t *>(idDevice.get()),
          static_cast<float *>(outputDevice.get()), tokens, 1, kSelected,
          kExperts, kN, kK, gateFormat, upFormat,
          gateBiasDevice.pointer(gateBias), upBiasDevice.pointer(upBias),
          alpha, beta, limit, /*gelu=*/0, /*expert_rows=*/0,
          /*gate_row_offset=*/0, /*up_row_offset=*/0, flag.device.get(),
          /*q8_output=*/nullptr, /*block_counters=*/nullptr) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "mul_mat_id_swiglu") ||
      !download(actual, outputDevice) || flag.read() != 0) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  const bool integerSum = tokens == 1;
  for (int64_t t = 0; t < tokens; ++t)
    for (int64_t s = 0; s < kSelected; ++s)
      for (int64_t n = 0; n < kN; ++n) {
        const Q8_1Block *row = activations.host.data() + t * kGroupsPerRow;
        const int32_t expert = ids[t * kSelected + s];
        float g = routeDot(gate, expert, n, row, integerSum) +
                  biasOf(gateBias, expert, n);
        float u = routeDot(up, expert, n, row, integerSum) +
                  biasOf(upBias, expert, n);
        if (oai) {
          g = std::fmin(g, limit);
          u = std::fmin(std::fmax(u, -limit), limit);
        }
        const float expected = g / (1.0f + std::exp(-alpha * g)) * (u + beta);
        const float got = actual[(t * kSelected + s) * kN + n];
        if (!close(got, expected)) {
          std::fprintf(stderr, "%s: %s [%lld,%lld,%lld] = %g, expected %g\n",
                       kTestName, name, (long long)t, (long long)s,
                       (long long)n, got, expected);
          return false;
        }
      }
  return true;
}

template <typename Block>
bool weightedSum(hipStream_t stream, int format, int64_t tokens,
                 int64_t selected, const char *name,
                 bool withBias = false,
                 bool withAddend = false) {
  const std::vector<Block> weights =
      makeKQuantWeights<Block>(kExperts * kN * kBlocksPerRow, 23);
  Activations activations(stream, tokens * selected);
  const std::vector<int32_t> ids = makeExpertIds(tokens, selected);
  std::vector<float> routeWeights(ids.size());
  for (size_t i = 0; i < routeWeights.size(); ++i)
    routeWeights[i] = 0.1f + 0.05f * static_cast<float>(i % 7);
  std::vector<float> actual(static_cast<size_t>(tokens * kN));
  DeviceBuffer weightDevice(weights.size() * sizeof(Block));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer routeWeightDevice(routeWeights.size() * sizeof(float));
  DeviceBuffer outputDevice(actual.size() * sizeof(float));
  const std::vector<float> bias = makeBias(withBias, 2.1f);
  OptionalDevice biasDevice(bias);
  // A shared expert's output [T, N] and its gate's logit a token.
  std::vector<float> addend, addendGate;
  if (withAddend) {
    for (int64_t i = 0; i < tokens * kN; ++i)
      addend.push_back(0.4f * std::cos(static_cast<float>(i) * 0.29f));
    for (int64_t t = 0; t < tokens; ++t)
      addendGate.push_back(-1.5f + 0.7f * static_cast<float>(t));
  }
  OptionalDevice addendDevice(addend), addendGateDevice(addendGate);
  ErrorFlag flag;
  if (activations.host.empty() || !upload(weightDevice, weights) ||
      !upload(idDevice, ids) || !upload(routeWeightDevice, routeWeights) ||
      !outputDevice.get() || !biasDevice.ok || !addendDevice.ok ||
      !addendGateDevice.ok || !flag.clear())
    return false;
  if (hip_kquant_mul_mat_id_weighted_sum_q8_1(
          stream, activations.device.get(), weightDevice.get(),
          static_cast<const int32_t *>(idDevice.get()),
          static_cast<const float *>(routeWeightDevice.get()),
          biasDevice.pointer(bias), static_cast<float *>(outputDevice.get()),
          tokens, selected, kExperts, kN, kK, format, flag.device.get(),
          addendDevice.pointer(addend),
          addendGateDevice.pointer(addendGate), /*shared_activation=*/nullptr,
          /*shared_weights=*/nullptr, /*shared_K=*/0, /*shared_format_id=*/0,
          /*expert_scale=*/nullptr) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "mul_mat_id_weighted_sum") ||
      !download(actual, outputDevice) || flag.read() != 0) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  const bool integerSum = tokens * selected == 1;
  for (int64_t t = 0; t < tokens; ++t)
    for (int64_t n = 0; n < kN; ++n) {
      float expected = 0.0f;
      for (int64_t s = 0; s < selected; ++s) {
        const Q8_1Block *row =
            activations.host.data() + (t * selected + s) * kGroupsPerRow;
        const int32_t expert = ids[t * selected + s];
        expected += routeWeights[t * selected + s] *
                    (routeDot(weights, expert, n, row, integerSum) +
                     biasOf(bias, expert, n));
      }
      if (withAddend)
        expected += addend[t * kN + n] /
                    (1.0f + std::exp(-addendGate[static_cast<size_t>(t)]));
      const float got = actual[t * kN + n];
      if (!close(got, expected)) {
        std::fprintf(stderr, "%s: %s [%lld,%lld] = %g, expected %g\n",
                     kTestName, name, (long long)t, (long long)n, got,
                     expected);
        return false;
      }
    }
  return true;
}

/// A prompt's routed products by MMQ: the rows sorted by expert, then each
/// expert's tile products, against the host's dot products.
template <typename Block>
bool mmqMulMatId(hipStream_t stream, int format, int64_t tokens, int64_t routes,
                 const char *name, bool duplicateIds = false,
                 int tileWidth = 0) {
  constexpr int64_t kMmqN = 128;
  if (!hip_kquant_mmq_moe_is_supported(tokens, kSelected, kExperts, kMmqN, kK,
                                       format)) {
    std::printf("%s: %s: MMQ not supported here, skipped\n", kTestName, name);
    return true;
  }
  const std::vector<Block> weights =
      makeKQuantWeights<Block>(kExperts * kMmqN * kBlocksPerRow, 31);
  Activations activations(stream, tokens * routes);
  std::vector<int32_t> ids = makeExpertIds(tokens);
  // Expert 0 for two routes of every token: twice the tokens' rows.
  if (duplicateIds)
    for (int64_t t = 0; t < tokens; ++t)
      ids[t * kSelected] = ids[t * kSelected + 1] = 0;
  std::vector<float> actual(static_cast<size_t>(tokens * kSelected * kMmqN));
  DeviceBuffer weightDevice(weights.size() * sizeof(Block));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer outputDevice(actual.size() * sizeof(float));
  DeviceBuffer workspace(
      hip_kquant_mmq_moe_workspace_bytes(tokens, kSelected, kExperts, kK));
  ErrorFlag flag;
  if (activations.host.empty() || !upload(weightDevice, weights) ||
      !upload(idDevice, ids) || !outputDevice.get() || !workspace.get() ||
      !flag.clear())
    return false;
  if (hip_kquant_mmq_moe_prepare(stream, activations.device.get(),
                                 static_cast<const int32_t *>(idDevice.get()),
                                 tokens, routes, kSelected, kExperts, kK,
                                 format, workspace.get(),
                                 flag.device.get()) != 0 ||
      hip_kquant_mmq_moe_matmul_configured(
          stream, workspace.get(), activations.device.get(),
          weightDevice.get(), static_cast<float *>(outputDevice.get()), tokens,
          kSelected, kExperts, kMmqN, kK, format, tileWidth) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "mmq moe") ||
      !download(actual, outputDevice) || flag.read() != 0) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  std::vector<float> expected(actual.size());
  for (int64_t t = 0; t < tokens; ++t)
    for (int64_t s = 0; s < kSelected; ++s)
      for (int64_t n = 0; n < kMmqN; ++n) {
        const Q8_1Block *row =
            activations.host.data() + (t * routes + s % routes) * kGroupsPerRow;
        expected[(t * kSelected + s) * kMmqN + n] = referenceDotQ8_1(
            weights.data() +
                (static_cast<int64_t>(ids[t * kSelected + s]) * kMmqN + n) *
                    kBlocksPerRow,
            static_cast<size_t>(kBlocksPerRow), row);
      }
  // As kquant_matmul_test bounds MMQ: Q4_K and Q5_K round their scale and
  // minimum coefficients to F16, whose error on a large minimum term can
  // exceed a small result's own bound, so they are held to the outputs'
  // scale; each output also has to be the one its route and expert chose
  // (cosine over all of them).
  const bool readsSums = format != HIP_KQUANT_FORMAT_Q6_K;
  double largest = 0.0, dot = 0.0, actualNorm = 0.0, expectedNorm = 0.0;
  for (float value : expected)
    largest = std::max(largest, static_cast<double>(std::fabs(value)));
  for (size_t i = 0; i < actual.size(); ++i) {
    const double difference = std::fabs(actual[i] - expected[i]);
    const double tolerance =
        readsSums ? 1.0e-2 * largest
                  : 0.03 + 5.0e-4 * std::fabs(expected[i]);
    if (!(difference <= tolerance)) {
      std::fprintf(stderr, "%s: %s output %zu = %g, expected %g\n", kTestName,
                   name, i, actual[i], expected[i]);
      return false;
    }
    dot += static_cast<double>(actual[i]) * expected[i];
    actualNorm += static_cast<double>(actual[i]) * actual[i];
    expectedNorm += static_cast<double>(expected[i]) * expected[i];
  }
  if (!(dot / std::sqrt(actualNorm * expectedNorm) >= 0.99999)) {
    std::fprintf(stderr, "%s: %s cosine %g\n", kTestName, name,
                 dot / std::sqrt(actualNorm * expectedNorm));
    return false;
  }
  return true;
}

/// A tile width MMQ does not have is refused before anything runs.
bool refusedTileWidth(hipStream_t stream, int width) {
  DeviceBuffer buffer(1 << 20);
  if (!buffer.get() || !hip_kquant_mmq_moe_is_supported(
                           130, kSelected, kExperts, 128, kK,
                           HIP_KQUANT_FORMAT_Q4_K))
    return buffer.get() != nullptr;
  const bool refused =
      hip_kquant_mmq_moe_matmul_configured(
          stream, buffer.get(), buffer.get(), buffer.get(),
          static_cast<float *>(buffer.get()), 130, kSelected, kExperts, 128,
          kK, HIP_KQUANT_FORMAT_Q4_K, width) == -1;
  if (!refused)
    std::fprintf(stderr, "%s: tile width %d was not refused\n", kTestName,
                 width);
  return refused;
}

/// An expert id the model does not have: the flag set, NaN written.
bool outOfRange(hipStream_t stream) {
  const std::vector<Q4KBlock> weights =
      makeKQuantWeights<Q4KBlock>(kExperts * kN * kBlocksPerRow, 11);
  Activations activations(stream, 1);
  const std::vector<int32_t> ids = {0, static_cast<int32_t>(kExperts), 1};
  std::vector<float> actual(static_cast<size_t>(kSelected * kN));
  DeviceBuffer weightDevice(weights.size() * sizeof(Q4KBlock));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer outputDevice(actual.size() * sizeof(float));
  ErrorFlag flag;
  if (activations.host.empty() || !upload(weightDevice, weights) ||
      !upload(idDevice, ids) || !outputDevice.get() || !flag.clear())
    return false;
  if (hip_kquant_mul_mat_id_q8_1(
          stream, activations.device.get(), weightDevice.get(),
          static_cast<const int32_t *>(idDevice.get()), /*bias=*/nullptr,
          static_cast<float *>(outputDevice.get()), 1, 1, kSelected, kExperts,
          kN, kK, HIP_KQUANT_FORMAT_Q4_K, flag.device.get()) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "out of range") ||
      !download(actual, outputDevice))
    return false;
  if (flag.read() == 0 || !std::isnan(actual[kN])) {
    std::fprintf(stderr, "%s: an expert out of range went unnoticed\n",
                 kTestName);
    return false;
  }
  return true;
}

/// An up format the SwiGLU does not know: refused, not divided by.
bool invalidFormat(hipStream_t stream) {
  DeviceBuffer buffer(kExperts * kN * kBlocksPerRow * sizeof(Q4KBlock));
  ErrorFlag flag;
  if (!buffer.get() || !flag.clear())
    return false;
  if (hip_kquant_mul_mat_id_glu_q8_1(
          stream, buffer.get(), buffer.get(), buffer.get(),
          static_cast<const int32_t *>(buffer.get()),
          static_cast<float *>(buffer.get()), 1, 1, kSelected, kExperts, kN, kK,
          HIP_KQUANT_FORMAT_Q4_K, -1, /*gate_bias=*/nullptr,
          /*up_bias=*/nullptr, /*alpha=*/0.0f, /*beta=*/0.0f, /*limit=*/0.0f,
          /*gelu=*/0, /*expert_rows=*/0, /*gate_row_offset=*/0,
          /*up_row_offset=*/0, flag.device.get(), /*q8_output=*/nullptr,
          /*block_counters=*/nullptr) != -1) {
    std::fprintf(stderr, "%s: an unknown up format was accepted\n", kTestName);
    return false;
  }
  return true;
}

} // namespace

int main() {
  const int device = hipdnn_ep::test::findGfx1151Device(kTestName);
  if (device == -1) {
    std::printf("%s: no gfx1151 device, skipped\n", kTestName);
    return 77;
  }
  if (device < 0 || !checkHip(hipSetDevice(device), "hipSetDevice"))
    return 1;
  hipStream_t stream = nullptr;
  if (!checkHip(hipStreamCreate(&stream), "hipStreamCreate"))
    return 1;
  bool passed = true;
  for (int64_t tokens : {int64_t{1}, int64_t{5}, int64_t{130}}) {
    passed &= mulMatId<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, tokens, 1,
                                 "Q4_K, one route");
    passed &= mulMatId<Q5KBlock>(stream, HIP_KQUANT_FORMAT_Q5_K, tokens, 1,
                                 "Q5_K, one route");
    passed &= mulMatId<Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K, tokens,
                                 kSelected, "Q6_K, a row per route");
    passed &= swiglu<Q4KBlock, Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K,
                                         HIP_KQUANT_FORMAT_Q4_K, tokens,
                                         "SwiGLU Q4_K/Q4_K");
    passed &= swiglu<Q4KBlock, Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K,
                                         HIP_KQUANT_FORMAT_Q6_K, tokens,
                                         "SwiGLU Q4_K/Q6_K");
    passed &= swiglu<Q6KBlock, Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K,
                                         HIP_KQUANT_FORMAT_Q4_K, tokens,
                                         "SwiGLU Q6_K/Q4_K");
    passed &= swiglu<Q6KBlock, Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K,
                                         HIP_KQUANT_FORMAT_Q6_K, tokens,
                                         "SwiGLU Q6_K/Q6_K");
    passed &= weightedSum<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, tokens,
                                    kSelected, "weighted sum Q4_K");
    passed &= weightedSum<Q5KBlock>(stream, HIP_KQUANT_FORMAT_Q5_K, tokens,
                                    kSelected, "weighted sum Q5_K");
    passed &= weightedSum<Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K, tokens,
                                    kSelected, "weighted sum Q6_K");
    // gpt-oss's: the experts' biases (GGML's ADD_ID), and SWIGLU_OAI.
    passed &= mulMatId<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, tokens, 1,
                                 "Q4_K with a bias", /*withBias=*/true);
    passed &= swiglu<Q4KBlock, Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K,
                                         HIP_KQUANT_FORMAT_Q4_K, tokens,
                                         "SwiGLU OAI with biases",
                                         /*oai=*/true);
    passed &= weightedSum<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, tokens,
                                    kSelected, "weighted sum with a bias",
                                    /*withBias=*/true);
    // Qwen3-Next's: a shared expert's output, by its sigmoid gate.
    passed &= weightedSum<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, tokens,
                                    kSelected,
                                    "weighted sum with a gated addend",
                                    /*withBias=*/false, /*withAddend=*/true);
  }
  // One token on one route: the weighted sum's integer Q8_1 sums.
  passed &= weightedSum<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, 1, 1,
                                  "weighted sum Q4_K, one route");
  passed &= weightedSum<Q5KBlock>(stream, HIP_KQUANT_FORMAT_Q5_K, 1, 1,
                                  "weighted sum Q5_K, one route");
  passed &= weightedSum<Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K, 1, 1,
                                  "weighted sum Q6_K, one route");
  passed &= mmqMulMatId<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, 130, 1,
                                  "MMQ Q4_K, one route");
  passed &= mmqMulMatId<Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K, 130,
                                  kSelected, "MMQ Q6_K, a row per route");
  passed &= mmqMulMatId<Q5KBlock>(stream, HIP_KQUANT_FORMAT_Q5_K, 40, 1,
                                  "MMQ Q5_K, one route");
  passed &= mmqMulMatId<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, 130,
                                  kSelected, "MMQ Q4_K, a row per route");
  passed &= mmqMulMatId<Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K, 130, 1,
                                  "MMQ Q6_K, one route");
  passed &= mmqMulMatId<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, 130, 1,
                                  "MMQ Q4_K, duplicate expert ids",
                                  /*duplicateIds=*/true);
  // Every tile width that runs the product gives the same products; one
  // whose row tile does not divide its rows, or no width at all, is refused.
  for (const int width : {16, 32, 48, 64, 80, 96, 112, 128}) {
    const int tileRows = hip_kquant_mmq_tile_rows(HIP_KQUANT_FORMAT_Q4_K, width);
    char name[64];
    std::snprintf(name, sizeof(name), "MMQ Q4_K, tile width %d", width);
    if (tileRows > 0 && 128 % tileRows == 0)
      passed &= mmqMulMatId<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, 130,
                                      kSelected, name, false, width);
  }
  passed &= refusedTileWidth(stream, 40) && refusedTileWidth(stream, 7);
  passed &= invalidFormat(stream);
  passed &= outOfRange(stream);
  (void)hipStreamDestroy(stream);
  std::printf("%s: %s\n", kTestName, passed ? "passed" : "FAILED");
  return passed ? 0 : 1;
}
