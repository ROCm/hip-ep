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

constexpr char kTestName[] = "gemv_f32_test";
using hipdnn_ep::test::DeviceBuffer;

constexpr int64_t kGuard = 16;
constexpr float kGuardValue = -12345.0f;

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

// out[n] = a . B[n, :] for B [N, K] (hip_gemv_f32_nk), or a . B[:, n] for B
// [K, N] with `kn` (hip_gemv_f32_kn). `aOffset` floats shift the activation off
// 16-byte alignment, which (like a K not divisible by four) takes the nk
// kernel's scalar loads. Each output must agree with a double-precision dot
// product within fp32 rounding of the sum of |a_k * b_k|; the floats past N
// must stay as they were.
bool runCase(hipStream_t stream, int64_t N, int64_t K, int64_t aOffset,
             const char *label, bool kn = false) {
  std::vector<float> a(K), B(N * K);
  uint32_t state = 0x9e3779b9u ^ static_cast<uint32_t>(N * 131 + K);
  auto next = [&state] {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8) / 16777216.0f * 2.0f - 1.0f;
  };
  for (float &value : a)
    value = next();
  for (float &value : B)
    value = next();

  DeviceBuffer deviceA((K + aOffset) * sizeof(float));
  DeviceBuffer deviceB(N * K * sizeof(float));
  DeviceBuffer deviceOut((N + kGuard) * sizeof(float));
  if (!deviceA.get() || !deviceB.get() || !deviceOut.get()) {
    std::fprintf(stderr, "%s: %s: allocation failed\n", kTestName, label);
    return false;
  }
  float *activation = static_cast<float *>(deviceA.get()) + aOffset;
  std::vector<float> out(N + kGuard, kGuardValue);
  if (!checkHip(hipMemcpy(activation, a.data(), K * sizeof(float),
                          hipMemcpyHostToDevice),
                "copy a") ||
      !checkHip(hipMemcpy(deviceB.get(), B.data(), N * K * sizeof(float),
                          hipMemcpyHostToDevice),
                "copy B") ||
      !checkHip(hipMemcpy(deviceOut.get(), out.data(),
                          out.size() * sizeof(float), hipMemcpyHostToDevice),
                "copy out"))
    return false;

  const int status =
      kn ? hip_gemv_f32_kn(stream, activation, deviceB.get(), deviceOut.get(),
                           K, N)
         : hip_gemv_f32_nk(stream, activation, deviceB.get(), deviceOut.get(),
                           K, N);
  if (status != 0) {
    std::fprintf(stderr, "%s: %s: hip_gemv_f32_%s returned %d\n", kTestName,
                 label, kn ? "kn" : "nk", status);
    return false;
  }
  if (!checkHip(hipStreamSynchronize(stream), "synchronize") ||
      !checkHip(hipMemcpy(out.data(), deviceOut.get(),
                          out.size() * sizeof(float), hipMemcpyDeviceToHost),
                "copy back"))
    return false;

  for (int64_t n = 0; n < N; ++n) {
    double expected = 0.0, magnitude = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      const double product =
          static_cast<double>(a[k]) * (kn ? B[k * N + n] : B[n * K + k]);
      expected += product;
      magnitude += std::fabs(product);
    }
    const double tolerance = 1.0e-6 * magnitude + 1.0e-6;
    if (!(std::fabs(out[n] - expected) <= tolerance)) {
      std::fprintf(stderr, "%s: %s: out[%lld] = %.7g, expected %.7g\n",
                   kTestName, label, static_cast<long long>(n), out[n],
                   expected);
      return false;
    }
  }
  for (int64_t i = N; i < N + kGuard; ++i) {
    if (out[i] != kGuardValue) {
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
  ok &= runCase(stream, 128, 2048, 0, "router, float4 loads");
  ok &= runCase(stream, 3, 16384, 0, "long rows, float4 loads");
  ok &= runCase(stream, 37, 2881, 0, "K not a multiple of four");
  ok &= runCase(stream, 5, 1024, 1, "unaligned activation");
  ok &= runCase(stream, 1, 3, 0, "shorter than a wave");
  ok &= hip_gemv_f32_nk(stream, nullptr, nullptr, nullptr, 0, 1) != 0;
  ok &= hip_gemv_f32_nk(stream, nullptr, nullptr, nullptr, 1, 0) != 0;

  ok &= runCase(stream, 64, 2048, 0, "B [K, N], GLM router", true);
  ok &= runCase(stream, 128, 2880, 1, "B [K, N], unaligned activation", true);
  ok &= runCase(stream, 1024, 1000, 0, "B [K, N], 32-column tiles", true);
  ok &= runCase(stream, 4100, 4096, 0, "B [K, N], partial last tile", true);
  ok &= runCase(stream, 4, 3, 0, "B [K, N], shorter than a row group", true);
  ok &= hip_gemv_f32_kn(stream, nullptr, nullptr, nullptr, 0, 4) != 0;
  ok &= hip_gemv_f32_kn(stream, nullptr, nullptr, nullptr, 8, 6) != 0;

  ok &= checkHip(hipStreamDestroy(stream), "stream destroy");
  return ok ? 0 : 1;
}
