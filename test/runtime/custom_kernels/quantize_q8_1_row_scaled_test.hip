/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- quantize_q8_1_row_scaled_test.hip - Rows rescaled, then Q8_1 ------===//
//
// hip_quantize_q8_1_row_scaled against a host reference of the same float
// steps: each row's divisor exp(exp_scale * clamp(ceil(log_scale *
// log(amax_scale * max|row|)), exponent_min, exponent_max)) (times the row's
// multiplier, when given), and each Q8_1 block of the row divided by it. Rows
// whose divisor is 1 (small or zero rows, the clamp's floor) and rows of
// several magnitudes; one row (integer block sums) and many; K of 32-value
// steps no power-of-two block divides; and the calls it refuses.
//
//===----------------------------------------------------------------------===//

#include "HipTestSupport.h"
#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr char kTestName[] = "quantize_q8_1_row_scaled_test";
using hipdnn_ep::test::DeviceBuffer;
using Q8_1Block = hip_q8_1_block_t;

// llama.cpp's constants (build_amax_src1_f16): headroom of 1/1024, powers of
// two from 2^0 to 2^127.
constexpr float kAmaxScale = 1.0f / 1024.0f;
constexpr float kLogScale = 1.4426950408889634f;
constexpr float kExponentMin = 0.0f;
constexpr float kExponentMax = 127.0f;
constexpr float kExpScale = 0.6931471805599453f;

// The spacing of F16's subnormal values.
constexpr float kHalfSubnormalStep = 5.9604645e-8f;

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

float halfBitsToFloat(uint16_t bits) {
  _Float16 value;
  std::memcpy(&value, &bits, sizeof(bits));
  return static_cast<float>(value);
}

/// The divisor of a row whose largest magnitude is `maximum`, in the
/// kernel's float steps.
float divisorOf(float maximum) {
  float exponent = std::log(maximum * kAmaxScale);
  exponent = std::ceil(exponent * kLogScale);
  exponent = std::fmax(std::fmin(exponent, kExponentMax), kExponentMin);
  return std::exp(exponent * kExpScale);
}

/// Row `row`'s values: a magnitude of 2^(row % 9) * 1.37 * 1024 (between
/// powers of two, away from the ceiling's steps), the first row zero when
/// `zeroRow`, every fifth row below the headroom (divisor 1).
std::vector<float> makeInput(int64_t rows, int64_t K, bool zeroRow) {
  std::vector<float> input(static_cast<size_t>(rows * K));
  for (int64_t row = 0; row < rows; ++row) {
    const float magnitude =
        row % 5 == 4 ? 300.0f
                     : 1.37f * 1024.0f * static_cast<float>(1 << (row % 9));
    for (int64_t column = 0; column < K; ++column)
      input[static_cast<size_t>(row * K + column)] =
          zeroRow && row == 0
              ? 0.0f
              : magnitude *
                    std::sin(0.37f * static_cast<float>(column) +
                             0.11f * static_cast<float>(row) + 0.5f);
  }
  return input;
}

bool runCase(hipStream_t stream, int64_t rows, int64_t K, bool withMultipliers,
             bool zeroRow, const char *name) {
  const std::vector<float> input = makeInput(rows, K, zeroRow);
  std::vector<float> multipliers(static_cast<size_t>(rows));
  for (int64_t row = 0; row < rows; ++row)
    multipliers[static_cast<size_t>(row)] =
        0.25f + 0.125f * static_cast<float>(row % 7);
  const int64_t blocksPerRow = K / HIP_Q8_1_BLOCK_ELEMENTS;
  const size_t blockCount = static_cast<size_t>(rows * blocksPerRow);
  DeviceBuffer dInput(input.size() * sizeof(float)),
      dQ8(blockCount * sizeof(Q8_1Block)),
      dScales(static_cast<size_t>(rows) * sizeof(float)),
      dMultipliers(static_cast<size_t>(rows) * sizeof(float));
  if (!dInput.get() || !dQ8.get() || !dScales.get() || !dMultipliers.get() ||
      !checkHip(hipMemcpy(dInput.get(), input.data(),
                          input.size() * sizeof(float), hipMemcpyHostToDevice),
                "input H2D") ||
      !checkHip(hipMemcpy(dMultipliers.get(), multipliers.data(),
                          multipliers.size() * sizeof(float),
                          hipMemcpyHostToDevice),
                "multipliers H2D"))
    return false;
  if (hip_quantize_q8_1_row_scaled(
          stream, static_cast<const float *>(dInput.get()), dQ8.get(),
          static_cast<float *>(dScales.get()), rows, K, kAmaxScale, kLogScale,
          kExponentMin, kExponentMax, kExpScale,
          withMultipliers ? static_cast<const float *>(dMultipliers.get())
                          : nullptr) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "quantize sync"))
    return false;
  std::vector<Q8_1Block> blocks(blockCount);
  std::vector<float> scales(static_cast<size_t>(rows));
  if (!checkHip(hipMemcpy(blocks.data(), dQ8.get(),
                          blockCount * sizeof(Q8_1Block),
                          hipMemcpyDeviceToHost),
                "Q8_1 D2H") ||
      !checkHip(hipMemcpy(scales.data(), dScales.get(),
                          scales.size() * sizeof(float),
                          hipMemcpyDeviceToHost),
                "scales D2H"))
    return false;

  for (int64_t row = 0; row < rows; ++row) {
    const float *values = input.data() + row * K;
    float maximum = 0.0f;
    for (int64_t column = 0; column < K; ++column)
      maximum = std::fmax(maximum, std::fabs(values[column]));
    const float divisor = divisorOf(maximum);
    const float expectedScale =
        withMultipliers ? divisor * multipliers[static_cast<size_t>(row)]
                        : divisor;
    const float scale = scales[static_cast<size_t>(row)];
    if (std::fabs(scale - expectedScale) > 1.0e-5f * expectedScale) {
      std::printf("  %-40s FAILED (row %lld divisor %g, expected %g)\n", name,
                  static_cast<long long>(row), scale, expectedScale);
      return false;
    }
    for (int64_t b = 0; b < blocksPerRow; ++b) {
      const Q8_1Block &block = blocks[static_cast<size_t>(row * blocksPerRow + b)];
      const float d = halfBitsToFloat(block.d);
      float blockMaximum = 0.0f;
      for (int lane = 0; lane < HIP_Q8_1_BLOCK_ELEMENTS; ++lane)
        blockMaximum = std::fmax(
            blockMaximum,
            std::fabs(values[b * HIP_Q8_1_BLOCK_ELEMENTS + lane] / divisor));
      const float expectedD = blockMaximum / 127.0f;
      // The scale is stored in F16: half a step of its precision, subnormal
      // ones included.
      if (std::fabs(d - expectedD) > 1.0e-3f * expectedD + kHalfSubnormalStep) {
        std::printf("  %-40s FAILED (row %lld block %lld scale %g, expected "
                    "%g)\n",
                    name, static_cast<long long>(row),
                    static_cast<long long>(b), d, expectedD);
        return false;
      }
      int quantizedSum = 0;
      for (int lane = 0; lane < HIP_Q8_1_BLOCK_ELEMENTS; ++lane) {
        const float value = values[b * HIP_Q8_1_BLOCK_ELEMENTS + lane] / divisor;
        const int expected =
            expectedD == 0.0f
                ? 0
                : std::clamp(static_cast<int>(std::round(value / expectedD)),
                             -127, 127);
        if (std::abs(block.qs[lane] - expected) > 1) {
          std::printf("  %-40s FAILED (row %lld block %lld lane %d: %d, "
                      "expected %d)\n",
                      name, static_cast<long long>(row),
                      static_cast<long long>(b), lane, block.qs[lane],
                      expected);
          return false;
        }
        quantizedSum += block.qs[lane];
      }
      // One row's block sums are the quantized values' integer sum, more
      // rows' that sum times the block's scale.
      int16_t integerSum;
      std::memcpy(&integerSum, &block.s, sizeof(integerSum));
      const float scaledSum = expectedD * static_cast<float>(quantizedSum);
      const bool sumMatches =
          rows == 1 ? integerSum == quantizedSum
                    : std::fabs(halfBitsToFloat(block.s) - scaledSum) <=
                          1.0e-3f * std::fabs(scaledSum) + kHalfSubnormalStep;
      if (!sumMatches) {
        std::printf("  %-40s FAILED (row %lld block %lld sum)\n", name,
                    static_cast<long long>(row), static_cast<long long>(b));
        return false;
      }
    }
  }
  std::printf("  %-40s passed\n", name);
  return true;
}

} // namespace

int main() {
  const int device = hipdnn_ep::test::findGfx1151Device(kTestName);
  if (device == -1) {
    std::printf("%s: no gfx1151 device, skipped\n", kTestName);
    return 77;
  }
  hipStream_t stream = nullptr;
  if (device < 0 || !checkHip(hipSetDevice(device), "hipSetDevice") ||
      !checkHip(hipStreamCreate(&stream), "stream create"))
    return 1;
  std::printf("%s:\n", kTestName);
  bool passed = true;
  passed &= runCase(stream, 1, 2048, false, false, "one row");
  passed &= runCase(stream, 1, 512, false, true, "one zero row");
  passed &= runCase(stream, 37, 2880, false, true, "many rows, K of 90 blocks");
  passed &= runCase(stream, 16, 4096, true, false, "divisors times multipliers");
  // Refused: no output, K not whole Q8_1 blocks, no rows.
  const bool refused =
      hip_quantize_q8_1_row_scaled(stream, reinterpret_cast<const float *>(4),
                                   nullptr, reinterpret_cast<float *>(4), 1,
                                   64, kAmaxScale, kLogScale, kExponentMin,
                                   kExponentMax, kExpScale, nullptr) != 0 &&
      hip_quantize_q8_1_row_scaled(stream, reinterpret_cast<const float *>(4),
                                   reinterpret_cast<void *>(4),
                                   reinterpret_cast<float *>(4), 1, 48,
                                   kAmaxScale, kLogScale, kExponentMin,
                                   kExponentMax, kExpScale, nullptr) != 0 &&
      hip_quantize_q8_1_row_scaled(stream, reinterpret_cast<const float *>(4),
                                   reinterpret_cast<void *>(4),
                                   reinterpret_cast<float *>(4), 0, 64,
                                   kAmaxScale, kLogScale, kExponentMin,
                                   kExponentMax, kExpScale, nullptr) != 0;
  std::printf("  %-40s %s\n", "unsupported calls refused",
              refused ? "passed" : "FAILED");
  passed &= refused;
  passed &= checkHip(hipStreamDestroy(stream), "stream destroy");
  return passed ? 0 : 1;
}
