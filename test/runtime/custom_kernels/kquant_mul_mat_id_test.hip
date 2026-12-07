/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The routed K-quant products (hip_kquant_mul_mat_id_*: a mixture of
// experts' MUL_MAT_ID) against the host's Q8_1 dot products: each route by
// its expert's matrix, their SwiGLU, and the routes' weighted sum, for every
// format and SwiGLU format pair the entry points dispatch. One token and one
// route (integer Q8_1 sums), a few tokens, and a prompt's 130 (two output
// columns a lane group); an expert id out of range sets the error flag.

#include "KQuantTestSupport.h"
#include "HipTestSupport.h"
#include "hip_custom_kernels.h"
#include "hip/kquant_abi.h"

#include <hip/hip_runtime.h>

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
              const char *name) {
  const std::vector<Block> weights =
      makeKQuantWeights<Block>(kExperts * kN * kBlocksPerRow, 11);
  Activations activations(stream, tokens * routes);
  const std::vector<int32_t> ids = makeExpertIds(tokens);
  std::vector<float> actual(static_cast<size_t>(tokens * kSelected * kN));
  DeviceBuffer weightDevice(weights.size() * sizeof(Block));
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer outputDevice(actual.size() * sizeof(float));
  ErrorFlag flag;
  if (activations.host.empty() || !upload(weightDevice, weights) ||
      !upload(idDevice, ids) || !outputDevice.get() || !flag.clear())
    return false;
  if (hip_kquant_mul_mat_id_q8_1(
          stream, activations.device.get(), weightDevice.get(),
          static_cast<const int32_t *>(idDevice.get()),
          static_cast<float *>(outputDevice.get()), tokens, routes, kSelected,
          kExperts, kN, kK, format, flag.device.get()) != 0 ||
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
        const float expected =
            routeDot(weights, ids[t * kSelected + s], n, row, integerSum);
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
            const char *name) {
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
  ErrorFlag flag;
  if (activations.host.empty() || !upload(gateDevice, gate) ||
      !upload(upDevice, up) || !upload(idDevice, ids) || !outputDevice.get() ||
      !flag.clear())
    return false;
  if (hip_kquant_mul_mat_id_swiglu_q8_1(
          stream, activations.device.get(), gateDevice.get(), upDevice.get(),
          static_cast<const int32_t *>(idDevice.get()),
          static_cast<float *>(outputDevice.get()), tokens, 1, kSelected,
          kExperts, kN, kK, gateFormat, upFormat, flag.device.get()) != 0 ||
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
        const float g = routeDot(gate, expert, n, row, integerSum);
        const float u = routeDot(up, expert, n, row, integerSum);
        const float expected = g / (1.0f + std::exp(-g)) * u;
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
                 int64_t selected, const char *name) {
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
  ErrorFlag flag;
  if (activations.host.empty() || !upload(weightDevice, weights) ||
      !upload(idDevice, ids) || !upload(routeWeightDevice, routeWeights) ||
      !outputDevice.get() || !flag.clear())
    return false;
  if (hip_kquant_mul_mat_id_weighted_sum_q8_1(
          stream, activations.device.get(), weightDevice.get(),
          static_cast<const int32_t *>(idDevice.get()),
          static_cast<const float *>(routeWeightDevice.get()),
          static_cast<float *>(outputDevice.get()), tokens, selected, kExperts,
          kN, kK, format, flag.device.get()) != 0 ||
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
        expected +=
            routeWeights[t * selected + s] *
            routeDot(weights, ids[t * selected + s], n, row, integerSum);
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
          static_cast<const int32_t *>(idDevice.get()),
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
          HIP_KQUANT_FORMAT_Q4_K, -1, flag.device.get()) != -1) {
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
  }
  // One token on one route: the weighted sum's integer Q8_1 sums.
  passed &= weightedSum<Q4KBlock>(stream, HIP_KQUANT_FORMAT_Q4_K, 1, 1,
                                  "weighted sum Q4_K, one route");
  passed &= weightedSum<Q5KBlock>(stream, HIP_KQUANT_FORMAT_Q5_K, 1, 1,
                                  "weighted sum Q5_K, one route");
  passed &= weightedSum<Q6KBlock>(stream, HIP_KQUANT_FORMAT_Q6_K, 1, 1,
                                  "weighted sum Q6_K, one route");
  passed &= invalidFormat(stream);
  passed &= outOfRange(stream);
  (void)hipStreamDestroy(stream);
  std::printf("%s: %s\n", kTestName, passed ? "passed" : "FAILED");
  return passed ? 0 : 1;
}
