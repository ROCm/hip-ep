/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- quantize_q8_1_prologue_test.hip - Elementwise work, then Q8_1 -----===//
//
// hip_quantize_q8_1_prologue against a host reference of the same float
// steps: act(activation * input_scale) - nothing, a SiLU or a squared ReLU -
// times the sigmoid of a gate, or the gate itself, or no gate; each Q8_1
// block's scale its largest magnitude over 127, its values within a step of
// the host's rounding, and its sum the values' (an integer for one row). And
// the calls it refuses.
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

constexpr char kTestName[] = "quantize_q8_1_prologue_test";
using hipdnn_ep::test::DeviceBuffer;
using Q8_1Block = hip_q8_1_block_t;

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

/// The value the kernel quantizes, in its float steps.
float prologue(float x, const float *gate, size_t index, float inputScale,
               int inputActivation, int gateActivation) {
  float value = x * inputScale;
  if (inputActivation == HIP_KQUANT_QUANTIZE_INPUT_SILU)
    value = value * (1.0f / (1.0f + std::exp(-value)));
  else if (inputActivation == HIP_KQUANT_QUANTIZE_INPUT_RELU_SQR) {
    value = std::fmax(value, 0.0f);
    value = value * value;
  }
  if (gate) {
    float g = gate[index];
    if (gateActivation == HIP_KQUANT_QUANTIZE_GATE_SIGMOID)
      g = 1.0f / (1.0f + std::exp(-g));
    value = value * g;
  }
  return value;
}

bool runCase(hipStream_t stream, int64_t rows, int64_t K, float inputScale,
             int inputActivation, bool withGate, int gateActivation,
             const char *name) {
  const size_t count = static_cast<size_t>(rows * K);
  std::vector<float> input(count), gate(count);
  for (size_t i = 0; i < count; ++i) {
    input[i] = 2.5f * std::sin(0.013f * static_cast<float>(i) + 0.4f);
    gate[i] = 3.0f * std::cos(0.029f * static_cast<float>(i) + 0.1f);
  }
  const int64_t blocksPerRow = K / HIP_Q8_1_BLOCK_ELEMENTS;
  const size_t blockCount = static_cast<size_t>(rows * blocksPerRow);
  DeviceBuffer dInput(count * sizeof(float)), dGate(count * sizeof(float)),
      dQ8(blockCount * sizeof(Q8_1Block));
  if (!dInput.get() || !dGate.get() || !dQ8.get() ||
      !checkHip(hipMemcpy(dInput.get(), input.data(), count * sizeof(float),
                          hipMemcpyHostToDevice),
                "input H2D") ||
      !checkHip(hipMemcpy(dGate.get(), gate.data(), count * sizeof(float),
                          hipMemcpyHostToDevice),
                "gate H2D"))
    return false;
  if (hip_quantize_q8_1_prologue(
          stream, static_cast<const float *>(dInput.get()), dQ8.get(), rows, K,
          /*batch_count=*/1, inputScale, inputActivation,
          withGate ? static_cast<const float *>(dGate.get()) : nullptr,
          gateActivation) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "quantize sync"))
    return false;
  std::vector<Q8_1Block> blocks(blockCount);
  if (!checkHip(hipMemcpy(blocks.data(), dQ8.get(),
                          blockCount * sizeof(Q8_1Block),
                          hipMemcpyDeviceToHost),
                "Q8_1 D2H"))
    return false;

  for (size_t b = 0; b < blockCount; ++b) {
    float values[HIP_Q8_1_BLOCK_ELEMENTS];
    float blockMaximum = 0.0f;
    for (int lane = 0; lane < HIP_Q8_1_BLOCK_ELEMENTS; ++lane) {
      const size_t index = b * HIP_Q8_1_BLOCK_ELEMENTS + lane;
      values[lane] = prologue(input[index], withGate ? gate.data() : nullptr,
                              index, inputScale, inputActivation,
                              gateActivation);
      blockMaximum = std::fmax(blockMaximum, std::fabs(values[lane]));
    }
    const Q8_1Block &block = blocks[b];
    const float d = halfBitsToFloat(block.d);
    const float expectedD = blockMaximum / 127.0f;
    // The scale is stored in F16: half a step of its precision, subnormal
    // ones included.
    if (std::fabs(d - expectedD) > 1.0e-3f * expectedD + kHalfSubnormalStep) {
      std::printf("  %-44s FAILED (block %zu scale %g, expected %g)\n", name,
                  b, d, expectedD);
      return false;
    }
    int quantizedSum = 0;
    for (int lane = 0; lane < HIP_Q8_1_BLOCK_ELEMENTS; ++lane) {
      const int expected =
          expectedD == 0.0f
              ? 0
              : std::clamp(
                    static_cast<int>(std::round(values[lane] / expectedD)),
                    -127, 127);
      if (std::abs(block.qs[lane] - expected) > 1) {
        std::printf("  %-44s FAILED (block %zu lane %d: %d, expected %d)\n",
                    name, b, lane, block.qs[lane], expected);
        return false;
      }
      quantizedSum += block.qs[lane];
    }
    // One row's block sums are the quantized values' integer sum, more rows'
    // that sum times the block's scale.
    int16_t integerSum;
    std::memcpy(&integerSum, &block.s, sizeof(integerSum));
    const float scaledSum = expectedD * static_cast<float>(quantizedSum);
    const bool sumMatches =
        rows == 1 ? integerSum == quantizedSum
                  : std::fabs(halfBitsToFloat(block.s) - scaledSum) <=
                        1.0e-3f * std::fabs(scaledSum) + kHalfSubnormalStep;
    if (!sumMatches) {
      std::printf("  %-44s FAILED (block %zu sum)\n", name, b);
      return false;
    }
  }
  std::printf("  %-44s passed\n", name);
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
  passed &= runCase(stream, 1, 4096, 0.5f, HIP_KQUANT_QUANTIZE_INPUT_SILU,
                    false, HIP_KQUANT_QUANTIZE_GATE_NONE,
                    "scaled SiLU, one row");
  passed &= runCase(stream, 7, 2880, 1.0f, HIP_KQUANT_QUANTIZE_INPUT_RELU_SQR,
                    false, HIP_KQUANT_QUANTIZE_GATE_NONE,
                    "squared ReLU, K of 90 blocks");
  passed &= runCase(stream, 33, 512, 1.0f, HIP_KQUANT_QUANTIZE_INPUT_NONE,
                    true, HIP_KQUANT_QUANTIZE_GATE_SIGMOID,
                    "sigmoid gate, many rows");
  passed &= runCase(stream, 2, 256, 2.0f, HIP_KQUANT_QUANTIZE_INPUT_SILU, true,
                    HIP_KQUANT_QUANTIZE_GATE_NONE,
                    "scaled SiLU times a plain gate");
  // Refused: no output, K not whole Q8_1 blocks, an unknown activation.
  const auto *input = reinterpret_cast<const float *>(4);
  auto *output = reinterpret_cast<void *>(4);
  const bool refused =
      hip_quantize_q8_1_prologue(stream, input, nullptr, 1, 64, 1, 1.0f,
                                 HIP_KQUANT_QUANTIZE_INPUT_SILU, nullptr,
                                 HIP_KQUANT_QUANTIZE_GATE_NONE) != 0 &&
      hip_quantize_q8_1_prologue(stream, input, output, 1, 48, 1, 1.0f,
                                 HIP_KQUANT_QUANTIZE_INPUT_SILU, nullptr,
                                 HIP_KQUANT_QUANTIZE_GATE_NONE) != 0 &&
      hip_quantize_q8_1_prologue(stream, input, output, 1, 64, 1, 1.0f, 3,
                                 nullptr, HIP_KQUANT_QUANTIZE_GATE_NONE) != 0;
  std::printf("  %-44s %s\n", "unsupported calls refused",
              refused ? "passed" : "FAILED");
  passed &= refused;
  passed &= checkHip(hipStreamDestroy(stream), "stream destroy");
  return passed ? 0 : 1;
}
