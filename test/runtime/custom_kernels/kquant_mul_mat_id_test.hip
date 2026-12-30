/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The routed K-quant products (hip_kquant_mul_mat_id_*: a mixture of
// experts' MUL_MAT_ID) against the host's Q8_1 dot products: each route by
// its expert's matrix, their SwiGLU, and the routes' weighted sum, for every
// format and SwiGLU format pair the entry points dispatch, also with the
// experts' biases, SWIGLU_OAI (gpt-oss's) and the clamped form with no clamp.
// One token and one route (integer Q8_1 sums), a few tokens, and a prompt's
// 130 (two output columns a lane group, and the expert-sorted MMQ path, also
// with duplicate expert ids: one expert taking more rows than there are
// tokens), and the MMQ path's F32 epilogues (bias, GLU, weighted sum) on
// their own; an expert id out of range sets the error flag and makes its
// route NaN, on either path.

#include "KQuantTestSupport.h"
#include "HipTestSupport.h"
#include "hip_custom_kernels.h"
#include "hip/kquant_abi.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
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

/// A routed GLU: hip.swiglu's attributes, and whether the gate and up
/// projections carry their experts' biases.
struct GluCase {
  float alpha = 1.0f;
  float beta = 0.0f;
  float limit = 0.0f;
  bool biases = false;
};
constexpr GluCase kPlainGlu{};
constexpr GluCase kBiasedGlu{1.0f, 0.0f, 0.0f, true};
/// gpt-oss's: biases and SWIGLU_OAI, at a limit the projections reach so both
/// clamps take effect.
constexpr GluCase kOaiGlu{1.702f, 1.0f, 0.5f, true};
/// The clamped form with no clamp: alpha and beta still apply.
constexpr GluCase kUnclampedGlu{1.702f, 1.0f, 0.0f, false};

float referenceGlu(float gate, float up, const GluCase &glu) {
  if (glu.limit > 0.0f) {
    gate = std::fmin(gate, glu.limit);
    up = std::fmin(std::fmax(up, -glu.limit), glu.limit);
  }
  return gate / (1.0f + std::exp(-glu.alpha * gate)) * (up + glu.beta);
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

/// With `lead` or `trail`, the products go into a column window of wider
/// output rows (hip_kquant_mul_mat_id_q8_1_columns), the rest kept.
template <typename Block>
bool mulMatId(hipStream_t stream, int format, int64_t tokens, int64_t routes,
              const char *name, bool withBias = false, int64_t lead = 0,
              int64_t trail = 0) {
  constexpr float kKept = -7.0f;
  const int64_t width = lead + kN + trail;
  const std::vector<Block> weights =
      makeKQuantWeights<Block>(kExperts * kN * kBlocksPerRow, 11);
  Activations activations(stream, tokens * routes);
  const std::vector<int32_t> ids = makeExpertIds(tokens);
  std::vector<float> actual(static_cast<size_t>(tokens * kSelected * width),
                            kKept);
  DeviceBuffer weightDevice(weights.size() * sizeof(Block));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer outputDevice(actual.size() * sizeof(float));
  const std::vector<float> bias = makeBias(withBias, 0.5f);
  OptionalDevice biasDevice(bias);
  ErrorFlag flag;
  if (activations.host.empty() || !upload(weightDevice, weights) ||
      !upload(idDevice, ids) || !upload(outputDevice, actual) ||
      !biasDevice.ok || !flag.clear())
    return false;
  const bool columns = width != kN;
  if ((columns ? hip_kquant_mul_mat_id_q8_1_columns(
                     stream, activations.device.get(), weightDevice.get(),
                     static_cast<const int32_t *>(idDevice.get()),
                     biasDevice.pointer(bias),
                     static_cast<float *>(outputDevice.get()), tokens, routes,
                     kSelected, kExperts, kN, kK, format, flag.device.get(),
                     width, lead)
               : hip_kquant_mul_mat_id_q8_1(
                     stream, activations.device.get(), weightDevice.get(),
                     static_cast<const int32_t *>(idDevice.get()),
                     biasDevice.pointer(bias),
                     static_cast<float *>(outputDevice.get()), tokens, routes,
                     kSelected, kExperts, kN, kK, format,
                     flag.device.get())) != 0 ||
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
        const float got = actual[(t * kSelected + s) * width + lead + n];
        if (!close(got, expected)) {
          std::fprintf(stderr, "%s: %s [%lld,%lld,%lld] = %g, expected %g\n",
                       kTestName, name, (long long)t, (long long)s,
                       (long long)n, got, expected);
          return false;
        }
      }
  // The rows' other columns as they were.
  for (int64_t row = 0; row < tokens * kSelected; ++row)
    for (int64_t c = 0; c < width; ++c)
      if ((c < lead || c >= lead + kN) && actual[row * width + c] != kKept) {
        std::fprintf(stderr, "%s: %s wrote column %lld of row %lld\n",
                     kTestName, name, (long long)c, (long long)row);
        return false;
      }
  return true;
}

/// With `oai`, gpt-oss's: the projections' biases and SWIGLU_OAI.
template <typename GateBlock, typename UpBlock>
bool swiglu(hipStream_t stream, int gateFormat, int upFormat, int64_t tokens,
            const char *name, const GluCase &glu = kPlainGlu) {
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
  const std::vector<float> gateBias = makeBias(glu.biases, 0.1f);
  const std::vector<float> upBias = makeBias(glu.biases, 1.3f);
  OptionalDevice gateBiasDevice(gateBias);
  OptionalDevice upBiasDevice(upBias);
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
          glu.alpha, glu.beta, glu.limit, /*gelu=*/0, /*expert_rows=*/0,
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
        const float expected =
            referenceGlu(routeDot(gate, expert, n, row, integerSum) +
                             biasOf(gateBias, expert, n),
                         routeDot(up, expert, n, row, integerSum) +
                             biasOf(upBias, expert, n),
                         glu);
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

/// The expert ids of a routed MMQ test: spread over the experts, duplicated,
/// or some out of range.
enum class MmqIds { Spread, Duplicate, OutOfRange };

/// A prompt's routed products by MMQ: the rows sorted by expert, then each
/// expert's tile products, against the host's dot products.
template <typename Block>
bool mmqMulMatId(hipStream_t stream, int format, int64_t tokens, int64_t routes,
                 const char *name, MmqIds idCase = MmqIds::Spread,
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
  if (idCase == MmqIds::Duplicate)
    for (int64_t t = 0; t < tokens; ++t)
      ids[t * kSelected] = ids[t * kSelected + 1] = 0;
  // Past the last expert or negative, on every seventh token's last route.
  if (idCase == MmqIds::OutOfRange)
    for (int64_t t = 0; t < tokens; t += 7)
      ids[(t + 1) * kSelected - 1] =
          t % 2 ? -1 : static_cast<int32_t>(kExperts);
  std::vector<float> actual(static_cast<size_t>(tokens * kSelected * kMmqN));
  DeviceBuffer weightDevice(weights.size() * sizeof(Block));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer outputDevice(actual.size() * sizeof(float));
  const size_t workspaceBytes =
      hip_kquant_mmq_moe_workspace_bytes(tokens, kSelected, kExperts, kK);
  DeviceBuffer workspace(workspaceBytes);
  ErrorFlag flag;
  // The workspace holds stale bytes, as a session's does: a slot prepare did
  // not write would send the packing to an address far outside the
  // activations.
  if (activations.host.empty() || !upload(weightDevice, weights) ||
      !upload(idDevice, ids) || !outputDevice.get() || !workspace.get() ||
      !checkHip(hipMemset(workspace.get(), 0x7f, workspaceBytes),
                "workspace fill") ||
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
      !download(actual, outputDevice)) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  if ((flag.read() != 0) != (idCase == MmqIds::OutOfRange)) {
    std::fprintf(stderr, "%s: %s: error flag %d\n", kTestName, name,
                 flag.read());
    return false;
  }
  // A route whose expert id is out of range is NaN, as on the MMVQ path.
  std::vector<float> expected(actual.size());
  for (int64_t t = 0; t < tokens; ++t)
    for (int64_t s = 0; s < kSelected; ++s)
      for (int64_t n = 0; n < kMmqN; ++n) {
        const int32_t expert = ids[t * kSelected + s];
        float &value = expected[(t * kSelected + s) * kMmqN + n];
        if (expert < 0 || expert >= kExperts) {
          value = std::numeric_limits<float>::quiet_NaN();
          continue;
        }
        const Q8_1Block *row =
            activations.host.data() + (t * routes + s % routes) * kGroupsPerRow;
        value = referenceDotQ8_1(
            weights.data() +
                (static_cast<int64_t>(expert) * kMmqN + n) * kBlocksPerRow,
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
    if (!std::isnan(value))
      largest = std::max(largest, static_cast<double>(std::fabs(value)));
  for (size_t i = 0; i < actual.size(); ++i) {
    if (std::isnan(expected[i])) {
      if (!std::isnan(actual[i])) {
        std::fprintf(stderr, "%s: %s output %zu = %g, expected NaN\n",
                     kTestName, name, i, actual[i]);
        return false;
      }
      continue;
    }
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

/// The gated routed product in one MMQ pass (hip_kquant_mmq_moe_glu) is the
/// gate's and up's routed products and their GLU, bit for bit.
template <typename Block>
bool mmqGlu(hipStream_t stream, int format, int64_t tokens, bool gelu,
            const char *name, bool outOfRange = false) {
  constexpr int64_t kMmqN = 128;
  if (!hip_kquant_mmq_moe_is_supported(tokens, kSelected, kExperts, kMmqN, kK,
                                       format)) {
    std::printf("%s: %s: MMQ not supported here, skipped\n", kTestName, name);
    return true;
  }
  const std::vector<Block> gate =
      makeKQuantWeights<Block>(kExperts * kMmqN * kBlocksPerRow, 31);
  const std::vector<Block> up =
      makeKQuantWeights<Block>(kExperts * kMmqN * kBlocksPerRow, 47);
  Activations activations(stream, tokens);
  std::vector<int32_t> ids = makeExpertIds(tokens);
  if (outOfRange) {
    ids[0] = -1;
    ids[1] = static_cast<int32_t>(kExperts);
  }
  const size_t outputs = static_cast<size_t>(tokens * kSelected * kMmqN);
  DeviceBuffer gateDevice(gate.size() * sizeof(Block));
  DeviceBuffer upDevice(up.size() * sizeof(Block));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer gated(outputs * sizeof(float)), gateOut(outputs * sizeof(float)),
      upOut(outputs * sizeof(float));
  DeviceBuffer workspace(
      hip_kquant_mmq_moe_workspace_bytes(tokens, kSelected, kExperts, kK));
  ErrorFlag flag;
  if (activations.host.empty() || !upload(gateDevice, gate) ||
      !upload(upDevice, up) || !upload(idDevice, ids) || !gated.get() ||
      !gateOut.get() || !upOut.get() || !workspace.get() || !flag.clear())
    return false;
  auto *gatedOut = static_cast<float *>(gated.get());
  auto *g = static_cast<float *>(gateOut.get());
  auto *u = static_cast<float *>(upOut.get());
  const int activation = gelu ? HIP_KQUANT_GLU_GELU_TANH : HIP_KQUANT_GLU_SILU;
  if (hip_kquant_mmq_moe_prepare(stream, activations.device.get(),
                                 static_cast<const int32_t *>(idDevice.get()),
                                 tokens, 1, kSelected, kExperts, kK, format,
                                 workspace.get(), flag.device.get()) != 0 ||
      hip_kquant_mmq_moe_glu(stream, workspace.get(), gateDevice.get(),
                             upDevice.get(), gatedOut, tokens, kSelected,
                             kExperts, kMmqN, kK, format, activation) != 0 ||
      hip_kquant_mmq_moe_matmul(stream, workspace.get(),
                                activations.device.get(), gateDevice.get(), g,
                                tokens, kSelected, kExperts, kMmqN, kK,
                                format) != 0 ||
      hip_kquant_mmq_moe_matmul(stream, workspace.get(),
                                activations.device.get(), upDevice.get(), u,
                                tokens, kSelected, kExperts, kMmqN, kK,
                                format) != 0 ||
      hip_kquant_glu_f32(stream, g, u, u, static_cast<int64_t>(outputs),
                         activation) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "mmq moe glu") ||
      (flag.read() != 0) != outOfRange) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  std::vector<float> actual(outputs), expected(outputs);
  if (!download(actual, gated) || !download(expected, upOut))
    return false;
  size_t differing = 0;
  for (size_t index = 0; index < outputs; ++index) {
    const int32_t expert = ids[index / kMmqN];
    differing += expert < 0 || expert >= kExperts
                     ? !std::isnan(actual[index])
                     : actual[index] != expected[index];
  }
  std::printf("%s: %s %s (%zu of %zu outputs differ)\n", kTestName, name,
              differing == 0 ? "passed" : "FAILED", differing, outputs);
  return differing == 0;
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

/// The routed MMQ down projection's epilogue (hip_kquant_moe_weighted_sum_f32):
/// projected rows [T, S, N], plus their experts' bias rows, times their
/// weights (by an expert's scale), added in route order, then an addend by
/// its sigmoid gate; four columns a thread where N allows, one else.
bool projectedWeightedSum(hipStream_t stream, int64_t tokens, int64_t N,
                          bool withBias, bool withAddend, bool withScale,
                          const char *name) {
  const int64_t rows = tokens * kSelected;
  std::vector<float> projected(static_cast<size_t>(rows * N));
  std::vector<float> bias(static_cast<size_t>(kExperts * N));
  std::vector<float> weights(static_cast<size_t>(rows));
  std::vector<float> scales(static_cast<size_t>(kExperts));
  std::vector<float> addend(static_cast<size_t>(tokens * N));
  std::vector<float> gate(static_cast<size_t>(tokens));
  std::vector<int32_t> ids(static_cast<size_t>(rows));
  for (size_t i = 0; i < projected.size(); ++i)
    projected[i] = std::sin(0.013f * static_cast<float>(i)) * 1.5f;
  for (size_t i = 0; i < bias.size(); ++i)
    bias[i] = 0.05f * std::cos(0.7f * static_cast<float>(i));
  for (size_t i = 0; i < weights.size(); ++i) {
    weights[i] = 0.2f + 0.1f * static_cast<float>(i % 5);
    ids[i] = static_cast<int32_t>((i * 5 + i / kSelected) % kExperts);
  }
  for (size_t i = 0; i < scales.size(); ++i)
    scales[i] = 0.5f + 0.25f * static_cast<float>(i);
  for (size_t i = 0; i < addend.size(); ++i)
    addend[i] = std::cos(0.029f * static_cast<float>(i));
  for (size_t i = 0; i < gate.size(); ++i)
    gate[i] = 0.3f * static_cast<float>(static_cast<int>(i % 7) - 3);

  std::vector<float> expected(static_cast<size_t>(tokens * N));
  for (int64_t t = 0; t < tokens; ++t)
    for (int64_t n = 0; n < N; ++n) {
      float sum = 0.0f;
      for (int64_t r = 0; r < kSelected; ++r) {
        const int64_t row = t * kSelected + r;
        const int expert = ids[static_cast<size_t>(row)];
        float value = projected[static_cast<size_t>(row * N + n)];
        if (withBias)
          value += bias[static_cast<size_t>(expert * N + n)];
        float weight = weights[static_cast<size_t>(row)];
        if (withScale)
          weight = scales[static_cast<size_t>(expert)] * weight;
        const float weighted = value * weight;
        sum = r == 0 ? weighted : sum + weighted;
      }
      if (withAddend) {
        const float g = 1.0f / (1.0f + std::exp(-gate[static_cast<size_t>(t)]));
        const float value = addend[static_cast<size_t>(t * N + n)] * g;
        sum += value;
      }
      expected[static_cast<size_t>(t * N + n)] = sum;
    }

  DeviceBuffer dProjected(projected.size() * 4), dBias(bias.size() * 4),
      dWeights(weights.size() * 4), dScales(scales.size() * 4),
      dAddend(addend.size() * 4), dGate(gate.size() * 4),
      dIds(ids.size() * 4), dOutput(expected.size() * 4), dFlag(sizeof(int));
  if (!upload(dProjected, projected) || !upload(dBias, bias) ||
      !upload(dWeights, weights) || !upload(dScales, scales) ||
      !upload(dAddend, addend) || !upload(dGate, gate) || !upload(dIds, ids) ||
      !dOutput.get() || !dFlag.get() ||
      !checkHip(hipMemset(dFlag.get(), 0, sizeof(int)), "memset"))
    return false;
  const auto f = [](const DeviceBuffer &b) {
    return static_cast<const float *>(b.get());
  };
  if (hip_kquant_moe_weighted_sum_f32(
          stream, f(dProjected), static_cast<const int32_t *>(dIds.get()),
          f(dWeights), withBias ? f(dBias) : nullptr,
          static_cast<float *>(dOutput.get()), tokens, kSelected, N, kExperts,
          dFlag.get(), withAddend ? f(dAddend) : nullptr,
          withAddend ? f(dGate) : nullptr,
          withScale ? f(dScales) : nullptr) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "weighted sum"))
    return false;
  std::vector<float> output(expected.size());
  int flag = 0;
  if (!download(output, dOutput) ||
      !checkHip(hipMemcpy(&flag, dFlag.get(), sizeof(int),
                          hipMemcpyDeviceToHost),
                "D2H"))
    return false;
  double maxError = 0.0;
  for (size_t i = 0; i < output.size(); ++i)
    maxError = std::max(maxError,
                        static_cast<double>(std::fabs(output[i] - expected[i])));
  // A product and its sum may be fused (either side), the gate's exponential
  // differ by an ulp: a few ulps of the sums' magnitude.
  const bool passed = flag == 0 && maxError <= 1e-6;
  std::printf("%s: %s T=%lld N=%lld %s (max error %.3g)\n", kTestName, name,
              static_cast<long long>(tokens), static_cast<long long>(N),
              passed ? "passed" : "FAILED", maxError);
  return passed;
}

/// A prompt whose routed outputs (rows x N) overflow int: refused, so the
/// routed wrappers take MMVQ; with fewer tokens, taken.
bool mmqTooLarge() {
  const auto supported = [](int64_t tokens) {
    return hip_kquant_mmq_moe_is_supported(tokens, 8, 128, 7168, 2048,
                                           HIP_KQUANT_FORMAT_Q4_K) != 0;
  };
  if (!supported(30000)) {
    std::printf("%s: MMQ not supported here, overflow check skipped\n",
                kTestName);
    return true;
  }
  if (supported(40000)) {
    std::fprintf(stderr, "%s: a routed product overflowing int was taken\n",
                 kTestName);
    return false;
  }
  return true;
}

// The routed MMQ path's epilogues (hip_kquant_moe_*_f32), which the wrappers
// run after the expert-sorted products on F32 rows [T * S, N] in route order:
// tested on their own, so they run whatever MMQ this device takes.

/// F32 rows [rows, N] as a routed product leaves them.
std::vector<float> makeRows(int64_t rows, float phase) {
  std::vector<float> values(static_cast<size_t>(rows * kN));
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = 1.2f * std::sin(static_cast<float>(i) * 0.13f + phase);
  return values;
}

/// With `outOfRange`, route 1 of token 0 chose an expert the model does not
/// have.
std::vector<int32_t> epilogueIds(int64_t tokens, bool outOfRange) {
  std::vector<int32_t> ids = makeExpertIds(tokens);
  if (outOfRange)
    ids[1] = static_cast<int32_t>(kExperts);
  return ids;
}

bool validExpert(int32_t expert) { return expert >= 0 && expert < kExperts; }

/// The flag set exactly when an id was out of range, and `actual` close to
/// `expected`, NaN where it is.
bool epilogueMatches(ErrorFlag &flag, bool outOfRange,
                     const std::vector<float> &actual,
                     const std::vector<float> &expected, const char *name) {
  if ((flag.read() != 0) != outOfRange) {
    std::fprintf(stderr, "%s: %s: error flag %d\n", kTestName, name,
                 flag.read());
    return false;
  }
  for (size_t i = 0; i < actual.size(); ++i) {
    if (std::isnan(expected[i]) ? std::isnan(actual[i])
                                : close(actual[i], expected[i]))
      continue;
    std::fprintf(stderr, "%s: %s output %zu = %g, expected %g\n", kTestName,
                 name, i, actual[i], expected[i]);
    return false;
  }
  return true;
}

/// A routed product's bias (hip_kquant_moe_bias_f32): each row plus its
/// expert's bias row.
bool moeBias(hipStream_t stream, int64_t tokens, const char *name,
             bool outOfRange = false) {
  const int64_t rows = tokens * kSelected;
  const std::vector<int32_t> ids = epilogueIds(tokens, outOfRange);
  const std::vector<float> products = makeRows(rows, 0.4f);
  const std::vector<float> bias = makeBias(true, 0.9f);
  std::vector<float> actual(products.size());
  DeviceBuffer outputDevice(actual.size() * sizeof(float));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  OptionalDevice biasDevice(bias);
  ErrorFlag flag;
  if (!upload(outputDevice, products) || !upload(idDevice, ids) ||
      !biasDevice.ok || !flag.clear())
    return false;
  if (hip_kquant_moe_bias_f32(stream, static_cast<float *>(outputDevice.get()),
                              static_cast<const int32_t *>(idDevice.get()),
                              biasDevice.pointer(bias), rows, kN, kExperts,
                              flag.device.get()) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "moe bias") ||
      !download(actual, outputDevice)) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  std::vector<float> expected(actual.size());
  for (int64_t row = 0; row < rows; ++row)
    for (int64_t n = 0; n < kN; ++n) {
      const int32_t expert = ids[row];
      expected[row * kN + n] =
          validExpert(expert) ? products[row * kN + n] + biasOf(bias, expert, n)
                              : std::numeric_limits<float>::quiet_NaN();
    }
  return epilogueMatches(flag, outOfRange, actual, expected, name);
}

/// The routed gate and up products' GLU (hip_kquant_moe_glu_f32), written
/// over the up rows as the wrapper calls it.
bool moeGlu(hipStream_t stream, int64_t tokens, const GluCase &glu,
            const char *name, bool outOfRange = false) {
  const int64_t rows = tokens * kSelected;
  const std::vector<int32_t> ids = epilogueIds(tokens, outOfRange);
  const std::vector<float> gate = makeRows(rows, 0.2f);
  const std::vector<float> up = makeRows(rows, 1.7f);
  const std::vector<float> gateBias = makeBias(glu.biases, 0.1f);
  const std::vector<float> upBias = makeBias(glu.biases, 1.3f);
  std::vector<float> actual(up.size());
  DeviceBuffer gateDevice(gate.size() * sizeof(float));
  DeviceBuffer upDevice(up.size() * sizeof(float));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  OptionalDevice gateBiasDevice(gateBias);
  OptionalDevice upBiasDevice(upBias);
  ErrorFlag flag;
  if (!upload(gateDevice, gate) || !upload(upDevice, up) ||
      !upload(idDevice, ids) || !gateBiasDevice.ok || !upBiasDevice.ok ||
      !flag.clear())
    return false;
  if (hip_kquant_moe_glu_f32(
          stream, static_cast<const float *>(gateDevice.get()),
          static_cast<const float *>(upDevice.get()),
          static_cast<float *>(upDevice.get()),
          static_cast<const int32_t *>(idDevice.get()),
          gateBiasDevice.pointer(gateBias), upBiasDevice.pointer(upBias), rows,
          kN, kExperts, glu.alpha, glu.beta, glu.limit,
          flag.device.get()) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "moe glu") ||
      !download(actual, upDevice)) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  std::vector<float> expected(actual.size());
  for (int64_t row = 0; row < rows; ++row)
    for (int64_t n = 0; n < kN; ++n) {
      const int32_t expert = ids[row];
      const size_t i = static_cast<size_t>(row * kN + n);
      expected[i] = validExpert(expert)
                        ? referenceGlu(gate[i] + biasOf(gateBias, expert, n),
                                       up[i] + biasOf(upBias, expert, n), glu)
                        : std::numeric_limits<float>::quiet_NaN();
    }
  return epilogueMatches(flag, outOfRange, actual, expected, name);
}

/// The routed down products' combination (hip_kquant_moe_weighted_sum_f32):
/// each token's routes, plus their experts' bias rows when there are, times
/// their weights, added in route order.
bool moeWeightedSum(hipStream_t stream, int64_t tokens, bool withBias,
                    const char *name, bool outOfRange = false) {
  const std::vector<int32_t> ids = epilogueIds(tokens, outOfRange);
  const std::vector<float> projected = makeRows(tokens * kSelected, 0.6f);
  std::vector<float> routeWeights(ids.size());
  for (size_t i = 0; i < routeWeights.size(); ++i)
    routeWeights[i] = 0.1f + 0.05f * static_cast<float>(i % 7);
  const std::vector<float> bias = makeBias(withBias, 2.1f);
  std::vector<float> actual(static_cast<size_t>(tokens * kN));
  DeviceBuffer projectedDevice(projected.size() * sizeof(float));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer routeWeightDevice(routeWeights.size() * sizeof(float));
  DeviceBuffer outputDevice(actual.size() * sizeof(float));
  OptionalDevice biasDevice(bias);
  ErrorFlag flag;
  if (!upload(projectedDevice, projected) || !upload(idDevice, ids) ||
      !upload(routeWeightDevice, routeWeights) || !outputDevice.get() ||
      !biasDevice.ok || !flag.clear())
    return false;
  if (hip_kquant_moe_weighted_sum_f32(
          stream, static_cast<const float *>(projectedDevice.get()),
          static_cast<const int32_t *>(idDevice.get()),
          static_cast<const float *>(routeWeightDevice.get()),
          biasDevice.pointer(bias), static_cast<float *>(outputDevice.get()),
          tokens, kSelected, kN, kExperts, flag.device.get(), nullptr, nullptr,
          nullptr) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "moe weighted sum") ||
      !download(actual, outputDevice)) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  std::vector<float> expected(actual.size());
  for (int64_t t = 0; t < tokens; ++t)
    for (int64_t n = 0; n < kN; ++n) {
      float sum = 0.0f;
      for (int64_t s = 0; s < kSelected; ++s) {
        const int64_t row = t * kSelected + s;
        const int32_t expert = ids[row];
        if (!validExpert(expert)) {
          sum = std::numeric_limits<float>::quiet_NaN();
          break;
        }
        sum += (projected[row * kN + n] + biasOf(bias, expert, n)) *
               routeWeights[row];
      }
      expected[t * kN + n] = sum;
    }
  return epilogueMatches(flag, outOfRange, actual, expected, name);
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
    // A part of concatenated rows: the products' columns of wider rows.
    passed &= mulMatId<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, tokens,
                                 kSelected, "Q4_K into wider rows", true, 0,
                                 24);
    passed &= mulMatId<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, tokens, 1,
                                 "Q4_K inside wider rows", false, 8, 16);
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
                                         "SwiGLU OAI with biases", kOaiGlu);
    passed &= swiglu<Q4KBlock, Q4KBlock>(
        stream, HIP_KQUANT_FORMAT_Q4_K, HIP_KQUANT_FORMAT_Q4_K, tokens,
        "clamped-form GLU, no clamp", kUnclampedGlu);
    passed &= weightedSum<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, tokens,
                                    kSelected, "weighted sum with a bias",
                                    /*withBias=*/true);
    passed &= weightedSum<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, tokens,
                                    kSelected,
                                    "weighted sum with a gated addend",
                                    false, true);
  }
  // One token on one route: the weighted sum's integer Q8_1 sums.
  passed &= weightedSum<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, 1, 1,
                                  "weighted sum Q4_K, one route");
  passed &= weightedSum<Q5KBlock>(stream, HIP_KQUANT_FORMAT_Q5_K, 1, 1,
                                  "weighted sum Q5_K, one route");
  passed &= weightedSum<Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K, 1, 1,
                                  "weighted sum Q6_K, one route");
  // Every tile width that runs the product gives the same products; one
  // whose row tile does not divide its rows, or no width at all, is refused.
  for (const int width : {16, 32, 48, 64, 80, 96, 112, 128}) {
    const int tileRows = hip_kquant_mmq_tile_rows(HIP_KQUANT_FORMAT_Q4_K, width);
    char name[64];
    std::snprintf(name, sizeof(name), "MMQ Q4_K, tile width %d", width);
    if (tileRows > 0 && 128 % tileRows == 0)
      passed &= mmqMulMatId<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, 130,
                                      kSelected, name, MmqIds::Spread, width);
  }
  passed &= refusedTileWidth(stream, 40) && refusedTileWidth(stream, 7);
  passed &= invalidFormat(stream);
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
                                  MmqIds::Duplicate);
  passed &= mmqMulMatId<Q5KBlock>(stream, HIP_KQUANT_FORMAT_Q5_K, 130,
                                  kSelected, "MMQ Q5_K, ids out of range",
                                  MmqIds::OutOfRange);
  passed &= mmqTooLarge();
  for (int64_t tokens : {int64_t{1}, int64_t{130}}) {
    passed &= moeBias(stream, tokens, "MMQ bias epilogue");
    passed &=
        moeGlu(stream, tokens, kBiasedGlu, "MMQ SwiGLU epilogue with biases");
    passed &=
        moeGlu(stream, tokens, kOaiGlu, "MMQ SWIGLU_OAI epilogue with biases");
    passed &= moeGlu(stream, tokens, kUnclampedGlu,
                     "MMQ clamped-form GLU epilogue, no clamp");
    passed &= moeWeightedSum(stream, tokens, /*withBias=*/false,
                             "MMQ weighted-sum epilogue");
    passed &= moeWeightedSum(stream, tokens, /*withBias=*/true,
                             "MMQ weighted-sum epilogue with a bias");
  }
  passed &= mmqGlu<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, 130, false,
                             "MMQ SwiGLU Q4_K in one pass");
  passed &= mmqGlu<Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K, 77, true,
                             "MMQ GEGLU Q6_K in one pass");
  passed &= mmqGlu<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, 130, false,
                            "MMQ SwiGLU Q4_K, invalid expert ids", true);
  passed &= mmqGlu<Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K, 77, true,
                            "MMQ GEGLU Q6_K, invalid expert ids", true);
  passed &= projectedWeightedSum(stream, 130, 2048, false, false, false,
                                 "projected weighted sum");
  passed &= projectedWeightedSum(stream, 37, 2048, true, true, true,
                                 "projected weighted sum, bias, scale, addend");
  passed &= projectedWeightedSum(stream, 9, 30, true, false, true,
                                 "projected weighted sum, a column a thread");
  passed &= refusedTileWidth(stream, 40) && refusedTileWidth(stream, 7);
  passed &= invalidFormat(stream);
  passed &= moeBias(stream, 5, "MMQ bias epilogue, id out of range",
                    /*outOfRange=*/true);
  passed &= moeGlu(stream, 5, kOaiGlu, "MMQ GLU epilogue, id out of range",
                   /*outOfRange=*/true);
  passed &= moeWeightedSum(stream, 5, /*withBias=*/true,
                           "MMQ weighted-sum epilogue, id out of range",
                           /*outOfRange=*/true);
  passed &= outOfRange(stream);
  (void)hipStreamDestroy(stream);
  std::printf("%s: %s\n", kTestName, passed ? "passed" : "FAILED");
  return passed ? 0 : 1;
}
