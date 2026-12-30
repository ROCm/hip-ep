/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- quantize_q8_1_columns_test.hip - Q8_1 of a column window ----------===//
//
// hip_quantize_q8_1_columns, the K columns from column_offset of wider rows,
// against hip_quantize_q8_1 of those columns copied out: the same blocks, to
// the bit. A window at a row's start, in its middle, at its end, one row
// (an integer sum) and many; and the windows it refuses.
//
//===----------------------------------------------------------------------===//

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr char kTestName[] = "quantize_q8_1_columns_test";
using hipdnn_ep::test::DeviceBuffer;

// A Q8_1 block's bytes: 32 values, a scale and a sum.
constexpr int64_t kBlockBytes = 36;

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

bool runCase(int64_t rows, int64_t K, int64_t rowWidth, int64_t offset,
             const char *label) {
  std::vector<float> wide(static_cast<size_t>(rows * rowWidth));
  for (size_t i = 0; i < wide.size(); ++i)
    wide[i] = std::sin(0.61f * static_cast<float>(i)) * 4.0f;
  std::vector<float> window(static_cast<size_t>(rows * K));
  for (int64_t r = 0; r < rows; ++r)
    std::memcpy(&window[r * K], &wide[r * rowWidth + offset], K * 4);
  const size_t bytes = static_cast<size_t>(rows * K / 32 * kBlockBytes);
  DeviceBuffer dWide(wide.size() * 4), dWindow(window.size() * 4),
      dExpected(bytes), dActual(bytes);
  std::vector<uint8_t> expected(bytes), actual(bytes);
  const bool ran =
      checkHip(hipMemcpy(dWide.get(), wide.data(), wide.size() * 4,
                         hipMemcpyHostToDevice),
               "H2D") &&
      checkHip(hipMemcpy(dWindow.get(), window.data(), window.size() * 4,
                         hipMemcpyHostToDevice),
               "H2D") &&
      hip_quantize_q8_1(nullptr, static_cast<const float *>(dWindow.get()),
                        dExpected.get(), rows, K, 1) == 0 &&
      hip_quantize_q8_1_columns(nullptr,
                                static_cast<const float *>(dWide.get()),
                                dActual.get(), rows, K, rowWidth,
                                offset) == 0 &&
      checkHip(hipDeviceSynchronize(), "sync") &&
      checkHip(hipMemcpy(expected.data(), dExpected.get(), bytes,
                         hipMemcpyDeviceToHost),
               "D2H") &&
      checkHip(hipMemcpy(actual.data(), dActual.get(), bytes,
                         hipMemcpyDeviceToHost),
               "D2H");
  const bool passed = ran && expected == actual;
  std::printf("  %-44s %s\n", label, passed ? "passed" : "FAILED");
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
  std::printf("%s:\n", kTestName);
  bool passed = true;
  // A latent query's heads: the first 192 of each 256.
  passed &= runCase(20, 192, 256, 0, "a row's first columns, many rows");
  passed &= runCase(1, 64, 256, 192, "a row's last columns, one row");
  passed &= runCase(7, 128, 320, 96, "columns inside a row");
  // Refused: a window past the row, K not whole Q8_1 blocks.
  const auto *input = reinterpret_cast<const float *>(4);
  auto *output = reinterpret_cast<void *>(64);
  const bool refused =
      hip_quantize_q8_1_columns(nullptr, input, output, 1, 64, 96, 64) != 0 &&
      hip_quantize_q8_1_columns(nullptr, input, output, 1, 48, 96, 0) != 0;
  std::printf("  %-44s %s\n", "windows past a row refused",
              refused ? "passed" : "FAILED");
  passed &= refused;
  return passed ? 0 : 1;
}
