/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ggml_dense_test.hip - F32 rows by a dense f32/f16/bf16 weight -----===//
//
// hip_ggml_gemv (a few rows) and hip_ggml_narrow_matmul (a prompt's rows by
// a weight of at most 8 outputs) against a double-precision host product of
// the widened weight: one, four, five and eight outputs (a block's columns
// whole and in part), a row count no block's rows divide, K shorter than a
// block's stride, each weight format; and the calls they refuse.
//
//===----------------------------------------------------------------------===//

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using hipdnn_ep::test::checkHip;
using hipdnn_ep::test::DeviceBuffer;

constexpr char kTestName[] = "ggml_dense_test";

/// The weight value as `format` stores it: its bits, and the value widened.
uint16_t halfBits(float value, int format) {
  if (format == HIP_GGML_GEMV_F16) {
    const __half_raw raw = static_cast<__half_raw>(__float2half(value));
    return raw.x;
  }
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

float widened(uint16_t bits, int format) {
  if (format == HIP_GGML_GEMV_F16) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
  }
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

bool run(int64_t rows, int64_t N, int64_t K, int format, bool narrow,
         const char *name) {
  std::vector<float> input(static_cast<size_t>(rows * K));
  for (size_t i = 0; i < input.size(); ++i)
    input[i] = std::sin(0.013f * static_cast<float>(i)) +
               0.1f * static_cast<float>(static_cast<int>(i % 7) - 3);
  std::vector<float> weight(static_cast<size_t>(N * K));
  std::vector<uint16_t> weightBits(weight.size());
  for (size_t i = 0; i < weight.size(); ++i) {
    const float value = 0.05f * std::cos(0.007f * static_cast<float>(i) + 0.3f);
    if (format == HIP_GGML_GEMV_F32) {
      weight[i] = value;
    } else {
      weightBits[i] = halfBits(value, format);
      weight[i] = widened(weightBits[i], format);
    }
  }
  std::vector<double> expected(static_cast<size_t>(rows * N));
  double largest = 0.0;
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t n = 0; n < N; ++n) {
      double sum = 0.0;
      for (int64_t k = 0; k < K; ++k)
        sum += static_cast<double>(input[static_cast<size_t>(r * K + k)]) *
               weight[static_cast<size_t>(n * K + k)];
      expected[static_cast<size_t>(r * N + n)] = sum;
      largest = std::fmax(largest, std::fabs(sum));
    }

  const size_t weightBytes =
      weight.size() * (format == HIP_GGML_GEMV_F32 ? 4 : 2);
  DeviceBuffer dInput(input.size() * 4), dWeight(weightBytes),
      dOutput(expected.size() * 4);
  if (!dInput.get() || !dWeight.get() || !dOutput.get() ||
      !checkHip(hipMemcpy(dInput.get(), input.data(), input.size() * 4,
                          hipMemcpyHostToDevice),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(dWeight.get(),
                          format == HIP_GGML_GEMV_F32
                              ? static_cast<const void *>(weight.data())
                              : static_cast<const void *>(weightBits.data()),
                          weightBytes, hipMemcpyHostToDevice),
                "hipMemcpy", kTestName))
    return false;
  const auto *in = static_cast<const float *>(dInput.get());
  auto *out = static_cast<float *>(dOutput.get());
  const bool supported =
      narrow ? hip_ggml_narrow_matmul_supported(in, dWeight.get(), rows, N, K,
                                                format)
             : hip_ggml_gemv_supported(in, dWeight.get(), rows, N, K, format);
  if (!supported) {
    std::printf("  %-48s FAILED (not supported)\n", name);
    return false;
  }
  const int status =
      narrow ? hip_ggml_narrow_matmul(nullptr, in, dWeight.get(), out, rows, N,
                                      K, format)
             : hip_ggml_gemv(nullptr, in, dWeight.get(), out, rows, N, K,
                             format);
  if (status != 0 ||
      !checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize", kTestName))
    return false;
  std::vector<float> output(expected.size());
  if (!checkHip(hipMemcpy(output.data(), out, output.size() * 4,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName))
    return false;
  double maxError = 0.0;
  for (size_t i = 0; i < output.size(); ++i)
    maxError = std::fmax(maxError, std::fabs(output[i] - expected[i]));
  const double relative = maxError / std::fmax(largest, 1e-30);
  const bool passed = relative <= 1e-5;
  std::printf("  %-48s %s (relative error %.3g)\n", name,
              passed ? "passed" : "FAILED", relative);
  return passed;
}

/// Rows as F16 and back: each norm below one, also of a row past F16's range
/// and of zeros, and the values as F16 rounds them.
bool runHalfRows() {
  constexpr int64_t rows = 3, K = 1000;
  std::vector<float> input(rows * K);
  for (int64_t k = 0; k < K; ++k) {
    input[k] = std::sin(0.37f * static_cast<float>(k) + 0.2f);
    input[K + k] = 1.0e6f * input[k];
  }
  DeviceBuffer dInput(rows * K * 4), dHalf(rows * K * 2), dScales(rows * 4),
      dBack(rows * K * 4);
  std::vector<uint16_t> half(rows * K);
  std::vector<float> back(rows * K);
  if (!checkHip(hipMemcpy(dInput.get(), input.data(), rows * K * 4,
                          hipMemcpyHostToDevice),
                "hipMemcpy", kTestName) ||
      hip_ggml_half_rows(nullptr, static_cast<const float *>(dInput.get()),
                         dHalf.get(), static_cast<float *>(dScales.get()), rows,
                         K) != 0 ||
      hip_ggml_scale_rows(nullptr, dHalf.get(),
                          static_cast<const float *>(dScales.get()),
                          static_cast<float *>(dBack.get()), rows, K) != 0 ||
      !checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize", kTestName) ||
      !checkHip(hipMemcpy(half.data(), dHalf.get(), rows * K * 2,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(back.data(), dBack.get(), rows * K * 4,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName))
    return false;
  bool passed = true;
  for (int64_t r = 0; r < rows; ++r) {
    double norm = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      const double value = widened(half[r * K + k], HIP_GGML_GEMV_F16);
      norm += value * value;
      // F16's rounding, or its smallest step for the smallest values.
      const double largest = r == 0 ? 1.0 : r == 1 ? 1.0e6 : 0.0;
      passed &= std::fabs(back[r * K + k] - input[r * K + k]) <=
                4.9e-4 * std::fabs(input[r * K + k]) + 3.0e-6 * largest;
    }
    passed &= norm < 1.001;
  }
  std::printf("  %-48s %s\n", "half rows: in range, and back",
              passed ? "passed" : "FAILED");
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
  std::printf("%s:\n", kTestName);
  bool passed = true;
  passed &= run(3, 40, 2048, HIP_GGML_GEMV_F32, false, "gemv: three rows");
  passed &= run(1, 7, 1024, HIP_GGML_GEMV_BF16, false, "gemv: bf16 weight");
  passed &= run(512, 1, 2560, HIP_GGML_GEMV_F32, true, "narrow: one output");
  passed &= run(130, 4, 10240, HIP_GGML_GEMV_F32, true,
                "narrow: four outputs, long rows");
  passed &= run(37, 5, 1032, HIP_GGML_GEMV_F32, true,
                "narrow: five outputs, odd rows");
  passed &= run(100, 8, 2560, HIP_GGML_GEMV_F32, true,
                "narrow: eight outputs, two rows a block");
  passed &= run(19, 8, 2048, HIP_GGML_GEMV_F16, true,
                "narrow: f16 weight, eight outputs");
  passed &= run(9, 3, 168, HIP_GGML_GEMV_BF16, true,
                "narrow: bf16 weight, K shorter than a stride");
  passed &= runHalfRows();
  // Refused: more than 8 outputs, K not whole 16-byte chunks.
  const bool refused =
      !hip_ggml_narrow_matmul_supported(nullptr, nullptr, 512, 9, 2048,
                                        HIP_GGML_GEMV_F32) &&
      !hip_ggml_narrow_matmul_supported(nullptr, nullptr, 512, 4, 2050,
                                        HIP_GGML_GEMV_F32) &&
      !hip_ggml_narrow_matmul_supported(nullptr, nullptr, 512, 4, 2052,
                                        HIP_GGML_GEMV_BF16);
  std::printf("  %-48s %s\n", "narrow: unsupported calls refused",
              refused ? "passed" : "FAILED");
  passed &= refused;
  return passed ? 0 : 1;
}
