/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr char kTestName[] = "rms_norm_f32_test";
using hipdnn_ep::test::DeviceBuffer;

constexpr int64_t kGuard = 16;
constexpr float kGuardValue = -12345.0f;
constexpr float kEpsilon = 1.0e-6f;

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

// y[r, :] = x[r, :] / sqrt(mean(x[r, :]^2) + eps) * g[r % scaleRows, :] for
// `outer` rows of `width` floats, against a double-precision reference. A few
// wide rows take the wide-block kernel, many or narrow ones the 256-thread
// one; the floats past the output must stay as they were.
bool runCase(hipStream_t stream, int64_t outer, int64_t width,
             int64_t scaleRows, const char *label) {
  const int64_t count = outer * width;
  std::vector<float> x(count), g(scaleRows * width);
  uint32_t state = 0x9e3779b9u ^ static_cast<uint32_t>(outer * 131 + width);
  auto next = [&state] {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8) / 16777216.0f * 2.0f - 1.0f;
  };
  for (float &value : x)
    value = 3.0f * next();
  for (float &value : g)
    value = next();

  DeviceBuffer deviceX(count * sizeof(float));
  DeviceBuffer deviceG(g.size() * sizeof(float));
  DeviceBuffer deviceY((count + kGuard) * sizeof(float));
  if (!deviceX.get() || !deviceG.get() || !deviceY.get()) {
    std::fprintf(stderr, "%s: %s: allocation failed\n", kTestName, label);
    return false;
  }
  std::vector<float> y(count + kGuard, kGuardValue);
  if (!checkHip(hipMemcpy(deviceX.get(), x.data(), count * sizeof(float),
                          hipMemcpyHostToDevice),
                "copy x") ||
      !checkHip(hipMemcpy(deviceG.get(), g.data(), g.size() * sizeof(float),
                          hipMemcpyHostToDevice),
                "copy g") ||
      !checkHip(hipMemcpy(deviceY.get(), y.data(), y.size() * sizeof(float),
                          hipMemcpyHostToDevice),
                "copy y"))
    return false;

  const int status =
      hip_rms_norm(stream, deviceX.get(), deviceG.get(), deviceY.get(), outer,
                   width, scaleRows, kEpsilon, HIP_DTYPE_FLOAT32);
  if (status != 0) {
    std::fprintf(stderr, "%s: %s: hip_rms_norm returned %d\n", kTestName,
                 label, status);
    return false;
  }
  if (!checkHip(hipStreamSynchronize(stream), "synchronize") ||
      !checkHip(hipMemcpy(y.data(), deviceY.get(), y.size() * sizeof(float),
                          hipMemcpyDeviceToHost),
                "copy back"))
    return false;

  for (int64_t row = 0; row < outer; ++row) {
    double sumSquares = 0.0;
    for (int64_t column = 0; column < width; ++column) {
      const double value = x[row * width + column];
      sumSquares += value * value;
    }
    const double inverseRms =
        1.0 / std::sqrt(sumSquares / static_cast<double>(width) + kEpsilon);
    for (int64_t column = 0; column < width; ++column) {
      const int64_t index = row * width + column;
      const double expected = x[index] * inverseRms *
                              g[(row % scaleRows) * width + column];
      const double tolerance = 2.0e-6 * std::fabs(expected) + 1.0e-6;
      if (!(std::fabs(y[index] - expected) <= tolerance)) {
        std::fprintf(stderr, "%s: %s: y[%lld] = %.7g, expected %.7g\n",
                     kTestName, label, static_cast<long long>(index), y[index],
                     expected);
        return false;
      }
    }
  }
  for (int64_t i = count; i < count + kGuard; ++i) {
    if (y[i] != kGuardValue) {
      std::fprintf(stderr, "%s: %s: wrote past the output at %lld\n",
                   kTestName, label, static_cast<long long>(i));
      return false;
    }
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

  bool ok = true;
  ok &= runCase(stream, 1, 2560, 1, "a decode row, wide block");
  ok &= runCase(stream, 3, 3001, 1, "odd width, wide block");
  ok &= runCase(stream, 64, 4096, 2, "grouped scale, wide block");
  ok &= runCase(stream, 65, 2560, 1, "many rows");
  ok &= runCase(stream, 8, 256, 1, "narrow rows");

  ok &= checkHip(hipStreamDestroy(stream), "stream destroy");
  return ok ? 0 : 1;
}
