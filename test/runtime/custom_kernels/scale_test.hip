/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using hipdnn_ep::test::checkHip;
using hipdnn_ep::test::DeviceBuffer;
constexpr char kName[] = "scale_test";

bool run(bool half, bool inplace, float scale, float bias) {
  constexpr size_t count = 1031; // tail after four blocks
  std::vector<float> input(count), expected(count);
  std::vector<__half> halfInput(count), halfExpected(count), halfOutput(count);
  size_t coefficientWitnesses = 0;
  for (size_t i = 0; i < count; ++i) {
    input[i] = (static_cast<int>(i) - 503) * 0.03125f;
    halfInput[i] = __float2half(input[i]);
    if (half)
      input[i] = __half2float(halfInput[i]);
    // Separate F32 operations, then one output conversion; never a half
    // coefficient or an intermediate half product.
    volatile float product = input[i] * scale;
    expected[i] = product + bias;
    halfExpected[i] = __float2half(expected[i]);
    volatile float roundedProduct = input[i] * __half2float(__float2half(scale));
    __half roundedResult = __float2half(roundedProduct + bias);
    if (std::memcmp(&roundedResult, &halfExpected[i], sizeof(__half)))
      ++coefficientWitnesses;
  }
  const size_t bytes = count * (half ? 2 : 4);
  DeviceBuffer x(bytes), y(bytes);
  void *output = inplace ? x.get() : y.get();
  const void *host = half ? static_cast<const void *>(halfInput.data())
                          : static_cast<const void *>(input.data());
  if (!checkHip(hipMemcpy(x.get(), host, bytes, hipMemcpyHostToDevice), "H2D", kName))
    return false;
  if (hip_elementwise_scale(nullptr, x.get(), output, count,
                            half ? HIP_DTYPE_FLOAT16 : HIP_DTYPE_FLOAT32,
                            scale, bias) ||
      !checkHip(hipDeviceSynchronize(), "sync", kName))
    return false;
  std::vector<float> actual(count);
  void *hostOutput = half ? static_cast<void *>(halfOutput.data())
                          : static_cast<void *>(actual.data());
  if (!checkHip(hipMemcpy(hostOutput, output, bytes, hipMemcpyDeviceToHost), "D2H", kName))
    return false;
  bool passed = half ? std::memcmp(halfOutput.data(), halfExpected.data(), bytes) == 0
                     : std::memcmp(actual.data(), expected.data(), bytes) == 0;
  if (half && scale != 1.0f && coefficientWitnesses == 0)
    passed = false;
  std::printf("  %s %s %s scale=%.9g bias=%.9g coefficient_witnesses=%zu\n",
              passed ? "ok" : "FAIL", half ? "f16" : "f32",
              inplace ? "inplace" : "outplace", scale, bias, coefficientWitnesses);
  return passed;
}
} // namespace

int main() {
  int device = hipdnn_ep::test::findGfx1151Device(kName);
  if (device == -1)
    return 77;
  if (device < 0 || !checkHip(hipSetDevice(device), "device", kName))
    return 1;
  bool passed = true;
  for (bool half : {false, true})
    for (bool inplace : {false, true}) {
      passed = run(half, inplace, 1.0f / std::sqrt(128.0f), 0.0f) && passed;
      passed = run(half, inplace, 1.0f / std::sqrt(128.0f), 0.01337f) && passed;
      passed = run(half, inplace, 1.0f, -0.25f) && passed;
    }
  passed = hip_elementwise_scale(nullptr, nullptr, nullptr, 0, HIP_DTYPE_FLOAT16, 1.0f, 0.0f) == 0 && passed;
  passed = hip_elementwise_scale(nullptr, nullptr, nullptr, -1, HIP_DTYPE_FLOAT16, 1.0f, 0.0f) != 0 && passed;
  passed = hip_elementwise_scale(nullptr, nullptr, nullptr, 0, HIP_DTYPE_INT32, 1.0f, 0.0f) != 0 && passed;
  return passed ? 0 : 1;
}
