/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The K-quant products that write their outputs in Q8_1 as they write them
// (hip_kquant_*_q8out): the dense projection (with a squared ReLU first) and
// GLU, the routed projection and GLU, each's Q8_1 blocks byte for byte those
// hip_quantize_q8_1(_prologue) makes of its F32 output, for one row (the
// decode kernels, integer sums) and a few (quantized after), twice over the
// same counters (left zero). And the routes' weighted sum that makes a
// shared expert's down projection itself, against the projection made apart
// and added.

#include "KQuantTestSupport.h"
#include "HipTestSupport.h"
#include "hip_custom_kernels.h"
#include "hip/kquant_abi.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

namespace {

using hip::kquant::Q4KBlock;
using hip::kquant::Q6KBlock;
using hipdnn_ep::test::DeviceBuffer;
using hipdnn_ep::test::kquant::makeKQuantWeights;

constexpr int64_t kK = 512;
constexpr int64_t kN = 96;
constexpr int64_t kExperts = 5;
constexpr int64_t kSelected = 3;
constexpr int64_t kQ8RowBytes = kK / 32 * 36;
constexpr int64_t kOutputQ8RowBytes = kN / 32 * 36;
constexpr char kTestName[] = "kquant_q8_output_test";

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

template <typename T>
bool upload(DeviceBuffer &device, const std::vector<T> &host) {
  return device.get() &&
         checkHip(hipMemcpy(device.get(), host.data(), host.size() * sizeof(T),
                            hipMemcpyHostToDevice),
                  "H2D");
}

template <typename T>
std::vector<T> download(const DeviceBuffer &device, size_t count) {
  std::vector<T> host(count);
  checkHip(hipMemcpy(host.data(), device.get(), count * sizeof(T),
                     hipMemcpyDeviceToHost),
           "D2H");
  return host;
}

/// Runs `product(output, q8, counters)` twice, then quantizes its F32 output
/// as the graph would: the blocks alike, the counters zero.
bool check(hipStream_t stream, const char *name, int64_t rows, int activation,
           const std::function<int(float *, void *, unsigned *)> &product) {
  DeviceBuffer output(rows * kN * sizeof(float)), q8(rows * kOutputQ8RowBytes),
      expected(rows * kOutputQ8RowBytes),
      counters(rows * kN / 32 * sizeof(unsigned));
  if (!checkHip(hipMemset(counters.get(), 0, rows * kN / 32 * 4), "zero"))
    return false;
  for (int pass = 0; pass < 2; ++pass)
    if (product(static_cast<float *>(output.get()), q8.get(),
                static_cast<unsigned *>(counters.get())) != 0) {
      std::fprintf(stderr, "%s: %s did not run\n", kTestName, name);
      return false;
    }
  const int quantized =
      activation == 0
          ? hip_quantize_q8_1(stream, static_cast<float *>(output.get()),
                              expected.get(), rows, kN, 1)
          : hip_quantize_q8_1_prologue(
                stream, static_cast<float *>(output.get()), expected.get(),
                rows, kN, 1, 1.0f, activation, nullptr, 0);
  if (quantized != 0 || !checkHip(hipStreamSynchronize(stream), "sync"))
    return false;
  const auto actual = download<uint8_t>(q8, rows * kOutputQ8RowBytes);
  const auto wanted = download<uint8_t>(expected, rows * kOutputQ8RowBytes);
  const auto left = download<unsigned>(counters, rows * kN / 32);
  bool zero = true;
  for (unsigned c : left)
    zero &= c == 0;
  const bool passed = actual == wanted && zero;
  std::printf("  %s %s, %lld rows%s\n", passed ? "ok  " : "FAIL", name,
              static_cast<long long>(rows),
              zero ? "" : " (counters left non-zero)");
  return passed;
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
  if (!checkHip(hipStreamCreate(&stream), "stream"))
    return 1;

  const auto gate = makeKQuantWeights<Q4KBlock>(kExperts * kN * kK / 256, 3);
  const auto up = makeKQuantWeights<Q6KBlock>(kExperts * kN * kK / 256, 7);
  const std::vector<int32_t> ids = {4, 1, 3, 0, 2, 4, 1, 1, 0};
  DeviceBuffer gateDevice(gate.size() * sizeof(Q4KBlock)),
      upDevice(up.size() * sizeof(Q6KBlock)), idDevice(ids.size() * 4),
      flag(4), scratch(8 * kN * sizeof(float));
  // Activations of up to 3 tokens' rows and their routes.
  std::vector<float> values(9 * kK);
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = 0.6f * std::sin(static_cast<float>(i) * 0.043f) - 0.05f;
  DeviceBuffer f32(values.size() * sizeof(float)), q8(9 * kQ8RowBytes);
  if (!upload(gateDevice, gate) || !upload(upDevice, up) ||
      !upload(idDevice, ids) || !upload(f32, values) ||
      !checkHip(hipMemset(flag.get(), 0, 4), "flag") ||
      hip_quantize_q8_1(stream, static_cast<const float *>(f32.get()),
                        q8.get(), 9, kK, 1) != 0)
    return 1;

  bool passed = true;
  for (int64_t rows : {1, 3}) {
    passed &= check(stream, "dense projection, squared ReLU", rows, 2,
                    [&](float *out, void *q, unsigned *c) {
                      return hip_kquant_matmul_q8_1_q8out(
                          stream, q8.get(), gateDevice.get(), out, rows, kN,
                          kK, 1, HIP_KQUANT_FORMAT_Q4_K, q, 2, c);
                    });
    passed &= check(stream, "dense GLU", rows, 0,
                    [&](float *out, void *q, unsigned *c) {
                      return hip_kquant_swiglu_q8_1_q8out(
                          stream, q8.get(), gateDevice.get(), upDevice.get(),
                          out, rows, kN, kK, 1, HIP_KQUANT_FORMAT_Q4_K,
                          HIP_KQUANT_FORMAT_Q6_K, HIP_KQUANT_GLU_SILU,
                          scratch.get(), 8 * kN * sizeof(float), q, c);
                    });
  }
  for (int64_t tokens : {1, 3}) {
    const int64_t rows = tokens * kSelected;
    passed &= check(stream, "routed projection, squared ReLU", rows, 2,
                    [&](float *out, void *q, unsigned *c) {
                      return hip_kquant_mul_mat_id_q8_1_q8out(
                          stream, q8.get(), gateDevice.get(),
                          static_cast<const int32_t *>(idDevice.get()),
                          nullptr, out, tokens, 1, kSelected, kExperts, kN,
                          kK, HIP_KQUANT_FORMAT_Q4_K, flag.get(), q, 2, c);
                    });
    passed &= check(stream, "routed GLU", rows, 0,
                    [&](float *out, void *q, unsigned *c) {
                      return hip_kquant_mul_mat_id_glu_q8_1(
                          stream, q8.get(), gateDevice.get(), upDevice.get(),
                          static_cast<const int32_t *>(idDevice.get()), out,
                          tokens, kSelected, kSelected, kExperts, kN, kK,
                          HIP_KQUANT_FORMAT_Q4_K, HIP_KQUANT_FORMAT_Q6_K,
                          nullptr, nullptr, 1.0f, 0.0f, 0.0f, /*gelu=*/0,
                          /*expert_rows=*/0, 0, 0, flag.get(), q, c);
                    });
  }
  // A shared expert: Q8_0 weights [kN, kK], its Q8_1 activation the tokens'
  // rows, gated.
  {
    constexpr int64_t kTokens = 2;
    std::vector<uint8_t> shared(kN * kK / 32 * 34);
    for (size_t i = 0; i < shared.size(); ++i)
      shared[i] = static_cast<uint8_t>((i * 37 + 11) % 251);
    for (size_t block = 0; block < shared.size() / 34; ++block) {
      shared[block * 34] = 0x66; // d: a small half
      shared[block * 34 + 1] = 0x1e;
    }
    std::vector<float> routeWeights(kTokens * kSelected), gates(kTokens);
    for (size_t i = 0; i < routeWeights.size(); ++i)
      routeWeights[i] = 0.2f + 0.1f * static_cast<float>(i);
    gates[0] = -0.7f;
    gates[1] = 1.3f;
    DeviceBuffer sharedDevice(shared.size()), weightDevice(routeWeights.size() * 4),
        gateDevice2(gates.size() * 4), addend(kTokens * kN * 4),
        apart(kTokens * kN * 4), fused(kTokens * kN * 4);
    if (!upload(sharedDevice, shared) || !upload(weightDevice, routeWeights) ||
        !upload(gateDevice2, gates))
      return 1;
    const auto *ids = static_cast<const int32_t *>(idDevice.get());
    const auto *weights = static_cast<const float *>(weightDevice.get());
    const auto *gate = static_cast<const float *>(gateDevice2.get());
    const bool ran =
        hip_kquant_matmul_q8_1(stream, q8.get(), sharedDevice.get(),
                               static_cast<float *>(addend.get()), kTokens, kN,
                               kK, 1, HIP_KQUANT_FORMAT_Q8_0) == 0 &&
        hip_kquant_mul_mat_id_weighted_sum_q8_1(
            stream, q8.get(), gateDevice.get(), ids, weights, nullptr,
            static_cast<float *>(apart.get()), kTokens, kSelected, kExperts,
            kN, kK, HIP_KQUANT_FORMAT_Q4_K, flag.get(),
            static_cast<const float *>(addend.get()), gate, nullptr, nullptr,
            0, 0, nullptr) == 0 &&
        hip_kquant_mul_mat_id_weighted_sum_q8_1(
            stream, q8.get(), gateDevice.get(), ids, weights, nullptr,
            static_cast<float *>(fused.get()), kTokens, kSelected, kExperts,
            kN, kK, HIP_KQUANT_FORMAT_Q4_K, flag.get(), nullptr, gate,
            q8.get(), sharedDevice.get(), kK, HIP_KQUANT_FORMAT_Q8_0,
            nullptr) == 0 &&
        checkHip(hipStreamSynchronize(stream), "sync");
    const auto want = download<float>(apart, kTokens * kN);
    const auto got = download<float>(fused, kTokens * kN);
    double worst = 0.0;
    for (size_t i = 0; i < want.size(); ++i)
      worst = std::max(worst, std::fabs(double(got[i]) - want[i]) /
                                  std::max(1.0, std::fabs(double(want[i]))));
    const bool ok = ran && worst < 1e-5;
    std::printf("  %s routes' weighted sum making the shared expert's down "
                "projection (worst %.2e)\n",
                ok ? "ok  " : "FAIL", worst);
    passed &= ok;
  }
  // A fused gate-up weight (each expert's gate rows, then its up rows) as
  // one routed GEGLU, against the GLU of the product's halves; and the
  // routes' expert scale, against weights scaled before.
  {
    constexpr int64_t kTokens = 2;
    const int64_t rows = kTokens * kSelected;
    // The fused weight: kExperts matrices of 2 * kN rows; gate rows of an
    // expert from `gate`, up rows from `up` (both Q4_K here).
    const auto fusedHost = makeKQuantWeights<Q4KBlock>(kExperts * 2 * kN * kK / 256, 11);
    DeviceBuffer fusedDevice(fusedHost.size() * sizeof(Q4KBlock)),
        full(rows * 2 * kN * 4), glu(rows * kN * 4), expected(rows * kN * 4);
    if (!upload(fusedDevice, fusedHost))
      return 1;
    const auto *idPointer = static_cast<const int32_t *>(idDevice.get());
    const bool ran =
        hip_kquant_mul_mat_id_q8_1(stream, q8.get(), fusedDevice.get(), idPointer,
                                   nullptr, static_cast<float *>(full.get()),
                                   kTokens, 1, kSelected, kExperts, 2 * kN, kK,
                                   HIP_KQUANT_FORMAT_Q4_K, flag.get()) == 0 &&
        hip_kquant_moe_glu_fused_f32(
            stream, static_cast<const float *>(full.get()),
            static_cast<float *>(expected.get()), idPointer, rows, kN, kExperts,
            2 * kN, 0, kN, /*gelu=*/1, 1.0f, 0.0f, 0.0f, flag.get()) == 0 &&
        hip_kquant_mul_mat_id_glu_q8_1(
            stream, q8.get(), fusedDevice.get(), fusedDevice.get(), idPointer,
            static_cast<float *>(glu.get()), kTokens, 1, kSelected, kExperts,
            kN, kK, HIP_KQUANT_FORMAT_Q4_K, HIP_KQUANT_FORMAT_Q4_K, nullptr,
            nullptr, 1.0f, 0.0f, 0.0f, /*gelu=*/1, 2 * kN, 0, kN, flag.get(),
            nullptr, nullptr) == 0 &&
        checkHip(hipStreamSynchronize(stream), "sync");
    const auto want = download<float>(expected, rows * kN);
    const auto got = download<float>(glu, rows * kN);
    double worst = 0.0;
    for (size_t i = 0; i < want.size(); ++i)
      worst = std::max(worst, std::fabs(double(got[i]) - want[i]) /
                                  std::max(1.0, std::fabs(double(want[i]))));
    const bool ok = ran && worst < 1e-4;
    std::printf("  %s routed GEGLU of a fused gate-up weight (worst %.2e)\n",
                ok ? "ok  " : "FAIL", worst);
    passed &= ok;

    std::vector<float> scale(kExperts), weights(rows), scaled(rows);
    std::vector<int32_t> idHost(ids.begin(), ids.begin() + rows);
    for (int64_t e = 0; e < kExperts; ++e)
      scale[e] = 0.5f + 0.25f * static_cast<float>(e);
    for (int64_t i = 0; i < rows; ++i) {
      weights[i] = 0.3f + 0.05f * static_cast<float>(i);
      scaled[i] = scale[idHost[i]] * weights[i];
    }
    DeviceBuffer dScale(kExperts * 4), dWeights(rows * 4), dScaled(rows * 4),
        withScale(kTokens * kN * 4), prescaled(kTokens * kN * 4);
    if (!upload(dScale, scale) || !upload(dWeights, weights) ||
        !upload(dScaled, scaled))
      return 1;
    const bool sumRan =
        hip_kquant_mul_mat_id_weighted_sum_q8_1(
            stream, q8.get(), gateDevice.get(), idPointer,
            static_cast<const float *>(dWeights.get()), nullptr,
            static_cast<float *>(withScale.get()), kTokens, kSelected,
            kExperts, kN, kK, HIP_KQUANT_FORMAT_Q4_K, flag.get(), nullptr,
            nullptr, nullptr, nullptr, 0, 0,
            static_cast<const float *>(dScale.get())) == 0 &&
        hip_kquant_mul_mat_id_weighted_sum_q8_1(
            stream, q8.get(), gateDevice.get(), idPointer,
            static_cast<const float *>(dScaled.get()), nullptr,
            static_cast<float *>(prescaled.get()), kTokens, kSelected,
            kExperts, kN, kK, HIP_KQUANT_FORMAT_Q4_K, flag.get(), nullptr,
            nullptr, nullptr, nullptr, 0, 0, nullptr) == 0 &&
        checkHip(hipStreamSynchronize(stream), "sync");
    const bool same = download<float>(withScale, kTokens * kN) ==
                      download<float>(prescaled, kTokens * kN);
    std::printf("  %s routes' weighted sum with an expert scale\n",
                sumRan && same ? "ok  " : "FAIL");
    passed &= sumRan && same;
  }
  int raised = 0;
  hipMemcpy(&raised, flag.get(), 4, hipMemcpyDeviceToHost);
  hipStreamDestroy(stream);
  return passed && raised == 0 ? 0 : 1;
}
