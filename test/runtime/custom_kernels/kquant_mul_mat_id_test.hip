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
  if (hip_kquant_mul_mat_id_swiglu_q8_1(
          stream, activations.device.get(), gateDevice.get(), upDevice.get(),
          static_cast<const int32_t *>(idDevice.get()),
          static_cast<float *>(outputDevice.get()), tokens, 1, kSelected,
          kExperts, kN, kK, gateFormat, upFormat,
          gateBiasDevice.pointer(gateBias), upBiasDevice.pointer(upBias),
          glu.alpha, glu.beta, glu.limit, flag.device.get()) != 0 ||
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
                 int64_t selected, const char *name, bool withBias = false) {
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
  ErrorFlag flag;
  if (activations.host.empty() || !upload(weightDevice, weights) ||
      !upload(idDevice, ids) || !upload(routeWeightDevice, routeWeights) ||
      !outputDevice.get() || !biasDevice.ok || !flag.clear())
    return false;
  if (hip_kquant_mul_mat_id_weighted_sum_q8_1(
          stream, activations.device.get(), weightDevice.get(),
          static_cast<const int32_t *>(idDevice.get()),
          static_cast<const float *>(routeWeightDevice.get()),
          biasDevice.pointer(bias), static_cast<float *>(outputDevice.get()),
          tokens, selected, kExperts, kN, kK, format,
          flag.device.get()) != 0 ||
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
                 const char *name, MmqIds idCase = MmqIds::Spread) {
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
      hip_kquant_mmq_moe_matmul(stream, workspace.get(),
                                activations.device.get(), weightDevice.get(),
                                static_cast<float *>(outputDevice.get()),
                                tokens, kSelected, kExperts, kMmqN, kK,
                                format) != 0 ||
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
          tokens, kSelected, kN, kExperts, flag.device.get()) != 0 ||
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
  if (hip_kquant_mul_mat_id_swiglu_q8_1(
          stream, buffer.get(), buffer.get(), buffer.get(),
          static_cast<const int32_t *>(buffer.get()),
          static_cast<float *>(buffer.get()), 1, 1, kSelected, kExperts, kN, kK,
          HIP_KQUANT_FORMAT_Q4_K, -1, /*gate_bias=*/nullptr,
          /*up_bias=*/nullptr, /*alpha=*/0.0f, /*beta=*/0.0f, /*limit=*/0.0f,
          flag.device.get()) != -1) {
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
                                         "SwiGLU OAI with biases", kOaiGlu);
    passed &= swiglu<Q4KBlock, Q4KBlock>(
        stream, HIP_KQUANT_FORMAT_Q4_K, HIP_KQUANT_FORMAT_Q4_K, tokens,
        "clamped-form GLU, no clamp", kUnclampedGlu);
    passed &= weightedSum<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, tokens,
                                    kSelected, "weighted sum with a bias",
                                    /*withBias=*/true);
  }
  // One token on one route: the weighted sum's integer Q8_1 sums.
  passed &= weightedSum<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, 1, 1,
                                  "weighted sum Q4_K, one route");
  passed &= weightedSum<Q5KBlock>(stream, HIP_KQUANT_FORMAT_Q5_K, 1, 1,
                                  "weighted sum Q5_K, one route");
  passed &= weightedSum<Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K, 1, 1,
                                  "weighted sum Q6_K, one route");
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
