/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Products by weights in 32-value blocks (Q8_0, Q4_0, MXFP4) whose K is not a
// whole number of MMQ's 256-value steps (2880, as gpt-oss's) and N no whole
// number of its row tiles: one row (MMVQ), a few rows (row tiles), a prompt's
// rows (MMQ, its last step shifted back into the rows), two batches of them,
// a mixture of experts' routes by MMQ with experts chosen twice by a token,
// which gives an expert more rows than tokens, and rows of a few Q8_1 groups
// routed each to a matrix of its own (MMVQ's narrow lane groups). Each against
// the host's sum of the dequantized weights times the device's Q8_1
// activations.

#include "HipTestSupport.h"
#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using hipdnn_ep::test::DeviceBuffer;

constexpr char kTestName[] = "kquant_small_block_test";
// The case's K: gpt-oss's 2880 (MMQ's 256-value steps and 64 values more),
// 640 (two steps and a half: Qwen3.8's expert down projections), 320 (one
// step and 64 values: a hyper-connection's), and 448 (one step and 192: a
// last step shifted into its first half too).
int64_t kK = 2880;
// Not a whole number of MMQ's 64- or 128-row tiles: the last is bounded.
constexpr int64_t kN = 200;
int64_t kGroups = kK / HIP_Q8_1_BLOCK_ELEMENTS;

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

float halfToFloat(uint16_t bits) {
  _Float16 value;
  std::memcpy(&value, &bits, sizeof(bits));
  return static_cast<float>(value);
}

uint16_t floatToHalf(float value) {
  const _Float16 half = static_cast<_Float16>(value);
  uint16_t bits;
  std::memcpy(&bits, &half, sizeof(bits));
  return bits;
}

uint32_t nextRandom(uint32_t &state) {
  state = state * 1664525u + 1013904223u;
  return state >> 8;
}

/// `count` random blocks of `format`, and their values dequantized.
struct Weights {
  std::vector<uint8_t> bytes;
  std::vector<float> values;
};

Weights makeWeights(int format, int64_t rows) {
  const int64_t blocks = rows * kGroups;
  Weights weights;
  weights.values.resize(static_cast<size_t>(blocks * 32));
  uint32_t state = 0x1234u + static_cast<uint32_t>(format);
  if (format == HIP_KQUANT_FORMAT_Q8_0) {
    std::vector<hip_kquant_q8_0_block_t> packed(static_cast<size_t>(blocks));
    for (int64_t b = 0; b < blocks; ++b) {
      auto &block = packed[static_cast<size_t>(b)];
      block.d = floatToHalf(0.002f + 0.0001f * (nextRandom(state) % 50));
      for (int i = 0; i < 32; ++i) {
        block.qs[i] = static_cast<int8_t>(nextRandom(state) % 255 - 127);
        weights.values[static_cast<size_t>(b * 32 + i)] =
            halfToFloat(block.d) * block.qs[i];
      }
    }
    weights.bytes.resize(packed.size() * sizeof(packed[0]));
    std::memcpy(weights.bytes.data(), packed.data(), weights.bytes.size());
  } else if (format == HIP_KQUANT_FORMAT_Q4_0) {
    std::vector<hip_kquant_q4_0_block_t> packed(static_cast<size_t>(blocks));
    for (int64_t b = 0; b < blocks; ++b) {
      auto &block = packed[static_cast<size_t>(b)];
      block.d = floatToHalf(0.02f + 0.001f * (nextRandom(state) % 50));
      for (int i = 0; i < 16; ++i) {
        block.qs[i] = static_cast<uint8_t>(nextRandom(state));
        const float d = halfToFloat(block.d);
        weights.values[static_cast<size_t>(b * 32 + i)] =
            d * ((block.qs[i] & 0x0f) - 8);
        weights.values[static_cast<size_t>(b * 32 + 16 + i)] =
            d * ((block.qs[i] >> 4) - 8);
      }
    }
    weights.bytes.resize(packed.size() * sizeof(packed[0]));
    std::memcpy(weights.bytes.data(), packed.data(), weights.bytes.size());
  } else {
    static constexpr float kLevels[16] = {0, 1,  2,  3,  4,  6,  8,  12,
                                          0, -1, -2, -3, -4, -6, -8, -12};
    std::vector<hip_kquant_mxfp4_block_t> packed(static_cast<size_t>(blocks));
    for (int64_t b = 0; b < blocks; ++b) {
      auto &block = packed[static_cast<size_t>(b)];
      // Exponents 118-124: halves of 2^-9 to 2^-3.
      block.e = static_cast<uint8_t>(118 + nextRandom(state) % 7);
      const float scale = std::ldexp(1.0f, block.e - 127) * 0.5f;
      for (int i = 0; i < 16; ++i) {
        block.qs[i] = static_cast<uint8_t>(nextRandom(state));
        weights.values[static_cast<size_t>(b * 32 + i)] =
            scale * kLevels[block.qs[i] & 0x0f];
        weights.values[static_cast<size_t>(b * 32 + 16 + i)] =
            scale * kLevels[block.qs[i] >> 4];
      }
    }
    weights.bytes.resize(packed.size() * sizeof(packed[0]));
    std::memcpy(weights.bytes.data(), packed.data(), weights.bytes.size());
  }
  return weights;
}

/// `rows` F32 rows quantized to Q8_1 on the device, and their values as the
/// host reads the blocks back.
struct Activations {
  DeviceBuffer device;
  std::vector<float> values;
  Activations(hipStream_t stream, int64_t rows)
      : device(static_cast<size_t>(rows * kGroups) * HIP_Q8_1_BLOCK_SIZE),
        values(static_cast<size_t>(rows * kK)) {
    std::vector<float> f32(values.size());
    for (size_t i = 0; i < f32.size(); ++i)
      f32[i] = 0.8f * std::sin(static_cast<float>(i) * 0.013f) +
               0.05f * static_cast<float>(static_cast<int>(i % 17) - 8);
    DeviceBuffer f32Device(f32.size() * sizeof(float));
    std::vector<hip_q8_1_block_t> blocks(static_cast<size_t>(rows * kGroups));
    if (!upload(f32Device, f32) || !device.get() ||
        hip_quantize_q8_1(stream, static_cast<const float *>(f32Device.get()),
                          device.get(), rows, kK, 1) != 0 ||
        !checkHip(hipStreamSynchronize(stream), "quantize") ||
        !download(blocks, device)) {
      values.clear();
      return;
    }
    for (size_t b = 0; b < blocks.size(); ++b)
      for (int i = 0; i < 32; ++i)
        values[b * 32 + i] = halfToFloat(blocks[b].d) * blocks[b].qs[i];
  }
};

/// Whether `actual` [rows, N] is weights[expert(r)] . activation[source(r)]
/// for each row r, within F32 rounding of the sum of the products' sizes.
template <typename Expert, typename Source>
bool matches(const std::vector<float> &actual, const Weights &weights,
             const Activations &activations, int64_t rows, Expert expertOf,
             Source sourceOf, const char *name) {
  for (int64_t r = 0; r < rows; ++r) {
    const float *a = activations.values.data() + sourceOf(r) * kK;
    for (int64_t n = 0; n < kN; ++n) {
      const float *w =
          weights.values.data() + (expertOf(r) * kN + n) * kK;
      double sum = 0.0, size = 0.0;
      for (int64_t k = 0; k < kK; ++k) {
        sum += static_cast<double>(w[k]) * a[k];
        size += std::fabs(static_cast<double>(w[k]) * a[k]);
      }
      const float got = actual[static_cast<size_t>(r * kN + n)];
      if (!(std::fabs(got - sum) <= 1e-4 * size + 1e-6)) {
        std::fprintf(stderr, "%s: %s: row %lld column %lld: %.7g, expected "
                             "%.7g\n",
                     kTestName, name, static_cast<long long>(r),
                     static_cast<long long>(n), got, sum);
        return false;
      }
    }
  }
  return true;
}

bool dense(hipStream_t stream, int format, int64_t M, const char *name,
           int64_t batch = 1) {
  const int64_t rows = M * batch;
  const Weights weights = makeWeights(format, 1 * kN);
  Activations activations(stream, rows);
  DeviceBuffer weightDevice(weights.bytes.size());
  DeviceBuffer outputDevice(static_cast<size_t>(rows * kN) * sizeof(float));
  const size_t mmqBytes = hip_kquant_mmq_scratch_bytes(rows, kN, kK, format);
  DeviceBuffer mmqScratch(mmqBytes);
  if (activations.values.empty() || !upload(weightDevice, weights.bytes) ||
      !outputDevice.get() || !mmqScratch.get())
    return false;
  const bool mmq = hip_kquant_mmq_is_supported(M, kN, kK, batch, format) != 0;
  if (M >= 9 && (!mmq || !hip_kquant_mmq_reads_q8_1(kK, format))) {
    std::fprintf(stderr, "%s: %s: MMQ should take K=%lld from Q8_1 rows\n",
                 kTestName, name, static_cast<long long>(kK));
    return false;
  }
  const int status =
      mmq ? hip_kquant_mmq_from_q8_1(stream, activations.device.get(),
                                     mmqScratch.get(), weightDevice.get(),
                                     static_cast<float *>(outputDevice.get()),
                                     M, kN, kK, batch, format)
          : hip_kquant_matmul_q8_1(stream, activations.device.get(),
                                   weightDevice.get(),
                                   static_cast<float *>(outputDevice.get()), M,
                                   kN, kK, batch, format);
  std::vector<float> actual(static_cast<size_t>(rows * kN));
  if (status != 0 || !checkHip(hipStreamSynchronize(stream), name) ||
      !download(actual, outputDevice)) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  return matches(
      actual, weights, activations, rows, [](int64_t) { return int64_t{0}; },
      [](int64_t r) { return r; }, name);
}

/// Routes by MMQ: tokens choose kSelected of kExperts experts, the first two
/// routes of every token expert 0, which so has twice as many rows as there
/// are tokens.
bool routed(hipStream_t stream, int format, const char *name) {
  constexpr int64_t kTokens = 40;
  constexpr int64_t kSelected = 4;
  constexpr int64_t kExperts = 8;
  const int64_t rows = kTokens * kSelected;
  const Weights weights = makeWeights(format, kExperts * kN);
  Activations activations(stream, kTokens);
  std::vector<int32_t> ids(static_cast<size_t>(rows));
  for (int64_t t = 0; t < kTokens; ++t)
    for (int64_t s = 0; s < kSelected; ++s)
      ids[static_cast<size_t>(t * kSelected + s)] =
          static_cast<int32_t>(s < 2 ? 0 : (t * 3 + s * 5) % kExperts);
  DeviceBuffer weightDevice(weights.bytes.size());
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer outputDevice(static_cast<size_t>(rows * kN) * sizeof(float));
  DeviceBuffer workspace(
      hip_kquant_mmq_moe_workspace_bytes(kTokens, kSelected, kExperts, kK));
  DeviceBuffer flag(sizeof(int));
  if (activations.values.empty() || !upload(weightDevice, weights.bytes) ||
      !upload(idDevice, ids) || !outputDevice.get() || !workspace.get() ||
      !flag.get() || !checkHip(hipMemset(flag.get(), 0, sizeof(int)), "flag"))
    return false;
  if (!hip_kquant_mmq_moe_is_supported(kTokens, kSelected, kExperts, kN, kK,
                                       format) ||
      hip_kquant_mmq_moe_prepare(stream, activations.device.get(),
                                 static_cast<const int32_t *>(idDevice.get()),
                                 kTokens, 1, kSelected, kExperts, kK, format,
                                 workspace.get(), flag.get()) != 0 ||
      hip_kquant_mmq_moe_matmul(stream, workspace.get(),
                                activations.device.get(), weightDevice.get(),
                                static_cast<float *>(outputDevice.get()),
                                kTokens, kSelected, kExperts, kN, kK,
                                format) != 0 ||
      !checkHip(hipStreamSynchronize(stream), name)) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  std::vector<float> actual(static_cast<size_t>(rows * kN));
  int flagValue = -1;
  if (!download(actual, outputDevice) ||
      !checkHip(hipMemcpy(&flagValue, flag.get(), sizeof(int),
                          hipMemcpyDeviceToHost),
                "flag read") ||
      flagValue != 0)
    return false;
  return matches(
      actual, weights, activations, rows,
      [&](int64_t r) { return static_cast<int64_t>(ids[r]); },
      [](int64_t r) { return r / kSelected; }, name);
}

/// Routes each by a matrix of its own (a latent attention's per-head
/// products: every token routed to each of kMatrices in turn, a row a route)
/// on the routed MMVQ kernel, whose lane groups a row of few Q8_1 groups
/// narrows.
bool routedRows(hipStream_t stream, int format, int64_t tokens,
                const char *name) {
  constexpr int64_t kMatrices = 8;
  const int64_t rows = tokens * kMatrices;
  const Weights weights = makeWeights(format, kMatrices * kN);
  Activations activations(stream, rows);
  std::vector<int32_t> ids(static_cast<size_t>(rows));
  for (int64_t r = 0; r < rows; ++r)
    ids[static_cast<size_t>(r)] = static_cast<int32_t>(r % kMatrices);
  DeviceBuffer weightDevice(weights.bytes.size());
  DeviceBuffer idDevice(ids.size() * sizeof(int32_t));
  DeviceBuffer outputDevice(static_cast<size_t>(rows * kN) * sizeof(float));
  DeviceBuffer flag(sizeof(int));
  if (activations.values.empty() || !upload(weightDevice, weights.bytes) ||
      !upload(idDevice, ids) || !outputDevice.get() || !flag.get() ||
      !checkHip(hipMemset(flag.get(), 0, sizeof(int)), "flag"))
    return false;
  if (hip_kquant_mul_mat_id_q8_1(
          stream, activations.device.get(), weightDevice.get(),
          static_cast<const int32_t *>(idDevice.get()), /*bias=*/nullptr,
          static_cast<float *>(outputDevice.get()), tokens, kMatrices,
          kMatrices, kMatrices, kN, kK, format, flag.get()) != 0 ||
      !checkHip(hipStreamSynchronize(stream), name)) {
    std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
    return false;
  }
  std::vector<float> actual(static_cast<size_t>(rows * kN));
  int flagValue = -1;
  if (!download(actual, outputDevice) ||
      !checkHip(hipMemcpy(&flagValue, flag.get(), sizeof(int),
                          hipMemcpyDeviceToHost),
                "flag read") ||
      flagValue != 0)
    return false;
  return matches(
      actual, weights, activations, rows,
      [](int64_t r) { return r % kMatrices; }, [](int64_t r) { return r; },
      name);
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

  bool ok = true;
  const struct {
    int format;
    const char *name;
  } formats[] = {{HIP_KQUANT_FORMAT_Q8_0, "q8_0"},
                 {HIP_KQUANT_FORMAT_Q4_0, "q4_0"},
                 {HIP_KQUANT_FORMAT_MXFP4, "mxfp4"}};
  for (const int64_t K :
       {int64_t{2880}, int64_t{640}, int64_t{320}, int64_t{448}}) {
    kK = K;
    kGroups = kK / HIP_Q8_1_BLOCK_ELEMENTS;
    for (const auto &format : formats) {
      char name[64];
      for (const int64_t M : {int64_t{1}, int64_t{4}, int64_t{24}}) {
        std::snprintf(name, sizeof(name), "%s, K=%lld, %lld rows", format.name,
                      static_cast<long long>(K), static_cast<long long>(M));
        ok &= dense(stream, format.format, M, name);
      }
      // A batch of two by MMQ: the second sample's packed rows start
      // packedValues(K) / 128 blocks a row after the first's.
      std::snprintf(name, sizeof(name), "%s, K=%lld, 24 rows x 2 batches",
                    format.name, static_cast<long long>(K));
      ok &= dense(stream, format.format, 24, name, 2);
      std::snprintf(name, sizeof(name), "%s, K=%lld, routed", format.name,
                    static_cast<long long>(K));
      ok &= routed(stream, format.format, name);
    }
  }
  // Rows of two and four Q8_1 groups.
  for (const int64_t K : {int64_t{64}, int64_t{128}}) {
    kK = K;
    kGroups = kK / HIP_Q8_1_BLOCK_ELEMENTS;
    for (const auto &format : formats)
      for (const int64_t tokens : {int64_t{1}, int64_t{40}}) {
        char name[64];
        std::snprintf(name, sizeof(name), "%s, K=%lld, %lld tokens a matrix "
                                          "a route",
                      format.name, static_cast<long long>(K),
                      static_cast<long long>(tokens));
        ok &= routedRows(stream, format.format, tokens, name);
      }
  }
  ok &= checkHip(hipStreamDestroy(stream), "stream destroy");
  return ok ? 0 : 1;
}
