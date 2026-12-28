/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"
#include "hip/kquant_abi.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr char kTestName[] = "skip_rms_norm_q8_1_test";
using hipdnn_ep::test::DeviceBuffer;

constexpr int kMaxThreads = 1024;
constexpr int64_t kHiddenSize = 4096;
constexpr float kEpsilon = 1.0e-5f;
constexpr size_t kGuardBytes = 64;
constexpr uint8_t kGuardValue = 0xa5;

using Q8_1Block = hip_q8_1_block_t;

float halfBitsToFloat(uint16_t bits) {
  _Float16 value;
  std::memcpy(&value, &bits, sizeof(bits));
  return static_cast<float>(value);
}

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

// The block size hip_skip_rms_norm_q8_1 launches a row with. The order of the
// sum of squares, and so the bits of inverseRms, depend on it.
int fusedThreads(int64_t rows, int64_t K) {
  if (rows <= 64 && K % 512 != 0)
    for (int64_t turns = 2; turns <= 32; ++turns)
      if (K % turns == 0 && (K / turns) % 32 == 0 && K / turns <= 1024 &&
          K / turns > 256)
        return static_cast<int>(K / turns);
  if (rows <= 64 && K % 1024 == 0)
    return 1024;
  if (rows <= 64 && K % 512 == 0)
    return 512;
  return 256;
}

// Whether hip_skip_rms_norm_q8_1 runs a prompt's rows with its row kernel,
// whose float4 reads sum the squares in an order of their own: more than 64
// rows of at most 8K values (the test's buffers are aligned).
bool rowsKernel(int64_t rows, int64_t K) { return rows > 64 && K <= 8192; }

// This staged reference deliberately uses the same block size (fusedThreads),
// F32 per-thread accumulation and wave-then-block reduction as the fused
// kernel. It materializes normalized, then calls the independently tested
// public Q8_1 preparation entry point. Therefore byte equality below proves
// that fusion did not change the Q8_1 rounding contract by removing the
// normalized intermediate.
__global__ void referenceAddRmsNorm(const float *__restrict__ lhs,
                                    const float *__restrict__ rhs,
                                    const float *__restrict__ scale,
                                    float *__restrict__ residual,
                                    float *__restrict__ normalized, int64_t K,
                                    float epsilon) {
  const int64_t row = blockIdx.x;
  const int64_t rowOffset = row * K;
  __shared__ float reduction[kMaxThreads / 32];
  __shared__ float inverseRms;

  float localSumSquares = 0.0f;
  for (int64_t column = threadIdx.x; column < K; column += blockDim.x) {
    const int64_t index = rowOffset + column;
    const float value = lhs[index] + rhs[index];
    residual[index] = value;
    localSumSquares += value * value;
  }
  const auto waveSum = [](float value) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
      value += __shfl_down(value, offset);
    return value;
  };
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  const float waveSumSquares = waveSum(localSumSquares);
  if (lane == 0)
    reduction[wave] = waveSumSquares;
  __syncthreads();
  if (wave == 0) {
    const float sumSquares = waveSum(
        lane < static_cast<int>(blockDim.x / warpSize) ? reduction[lane]
                                                        : 0.0f);
    if (lane == 0)
      inverseRms = rsqrtf(sumSquares / static_cast<float>(K) + epsilon);
  }
  __syncthreads();
  for (int64_t column = threadIdx.x; column < K; column += blockDim.x) {
    const int64_t index = rowOffset + column;
    normalized[index] = residual[index] * inverseRms * scale[column];
  }
}

bool hasGuard(const std::vector<uint8_t> &bytes, size_t payloadBytes,
              const char *name) {
  for (size_t index = payloadBytes; index < bytes.size(); ++index) {
    if (bytes[index] != kGuardValue) {
      std::fprintf(stderr,
                   "ggml_add_rms_norm_q8_test: %s guard byte %zu changed\n",
                   name, index - payloadBytes);
      return false;
    }
  }
  return true;
}

bool verifyCanonicalSemantics(const std::vector<float> &lhs,
                              const std::vector<float> &rhs,
                              const std::vector<float> &scale,
                              const std::vector<uint8_t> &residualBytes,
                              const std::vector<uint8_t> &q8Bytes, int64_t rows,
                              int64_t K, const char *name) {
  constexpr float kNormalizedAbsoluteTolerance = 2.5e-2f;
  constexpr float kSumAbsoluteTolerance = 5.0e-2f;
  const int64_t blocksPerRow = K / HIP_Q8_1_BLOCK_ELEMENTS;
  for (int64_t row = 0; row < rows; ++row) {
    double sumSquares = 0.0;
    for (int64_t column = 0; column < K; ++column) {
      const size_t index = static_cast<size_t>(row * K + column);
      const float expectedResidual = lhs[index] + rhs[index];
      float actualResidual;
      std::memcpy(&actualResidual, residualBytes.data() + index * sizeof(float),
                  sizeof(actualResidual));
      if (actualResidual != expectedResidual) {
        std::fprintf(stderr,
                     "ggml_add_rms_norm_q8_test: %s canonical residual "
                     "mismatch at %zu\n",
                     name, index);
        return false;
      }
      sumSquares += static_cast<double>(expectedResidual) * expectedResidual;
    }
    const double inverseRms =
        1.0 / std::sqrt(sumSquares / static_cast<double>(K) +
                        static_cast<double>(kEpsilon));
    for (int64_t blockIndex = 0; blockIndex < blocksPerRow; ++blockIndex) {
      Q8_1Block block{};
      const size_t byteOffset =
          static_cast<size_t>(row * blocksPerRow + blockIndex) * sizeof(block);
      std::memcpy(&block, q8Bytes.data() + byteOffset, sizeof(block));
      const float q8Scale = halfBitsToFloat(block.d);
      for (int64_t lane = 0; lane < HIP_Q8_1_BLOCK_ELEMENTS; ++lane) {
        const size_t index = static_cast<size_t>(
            row * K + blockIndex * HIP_Q8_1_BLOCK_ELEMENTS + lane);
        const float residual = lhs[index] + rhs[index];
        const float expectedNormalized =
            static_cast<float>(static_cast<double>(residual) * inverseRms *
                               scale[index % static_cast<size_t>(K)]);
        const float dequantized = q8Scale * static_cast<float>(block.qs[lane]);
        if (std::fabs(dequantized - expectedNormalized) >
            kNormalizedAbsoluteTolerance) {
          std::fprintf(stderr,
                       "ggml_add_rms_norm_q8_test: %s canonical Q8 mismatch "
                       "at %zu: dequantized=%g expected=%g\n",
                       name, index, static_cast<double>(dequantized),
                       static_cast<double>(expectedNormalized));
          return false;
        }
      }
      int integerSum = 0;
      for (int8_t quant : block.qs)
        integerSum += quant;
      // One row stores the integer sum, several d * sum(q)
      // (hip/kquant_abi.h).
      if (rows == 1) {
        int16_t actualIntegerSum;
        std::memcpy(&actualIntegerSum, &block.s, sizeof(actualIntegerSum));
        if (actualIntegerSum != integerSum) {
          std::fprintf(stderr,
                       "ggml_add_rms_norm_q8_test: %s Q8 integer sum "
                       "mismatch at row %lld block %lld: actual=%d "
                       "expected=%d\n",
                       name, static_cast<long long>(row),
                       static_cast<long long>(blockIndex), actualIntegerSum,
                       integerSum);
          return false;
        }
        continue;
      }
      const float storedSum = halfBitsToFloat(block.s);
      const double expectedBlockSum = static_cast<double>(q8Scale) * integerSum;
      const float sumTolerance =
          kSumAbsoluteTolerance +
          2.0e-3f * std::fabs(static_cast<float>(expectedBlockSum));
      if (std::fabs(storedSum - static_cast<float>(expectedBlockSum)) >
          sumTolerance) {
        std::fprintf(stderr,
                     "ggml_add_rms_norm_q8_test: %s Q8 sum mismatch at row "
                     "%lld block %lld: actual=%g expected=%g\n",
                     name, static_cast<long long>(row),
                     static_cast<long long>(blockIndex),
                     static_cast<double>(storedSum), expectedBlockSum);
        return false;
      }
    }
  }
  return true;
}

bool runCase(hipStream_t stream, int64_t rows, int64_t K, const char *name) {
  const size_t elementCount = static_cast<size_t>(rows * K);
  const size_t tensorBytes = elementCount * sizeof(float);
  const size_t q8Bytes = static_cast<size_t>(
      rows * (K / HIP_Q8_1_BLOCK_ELEMENTS) * HIP_Q8_1_BLOCK_SIZE);
  const int threads = fusedThreads(rows, K);

  std::vector<float> lhs(elementCount);
  std::vector<float> rhs(elementCount);
  std::vector<float> scale(static_cast<size_t>(K));
  for (size_t index = 0; index < elementCount; ++index) {
    lhs[index] = 0.75f * std::sin(static_cast<float>(index + 3) * 0.013f);
    rhs[index] = 0.5f * std::cos(static_cast<float>(index + 11) * 0.017f);
  }
  for (size_t index = 0; index < scale.size(); ++index)
    scale[index] = 0.7f + 0.0001f * static_cast<float>(index % 997);

  DeviceBuffer deviceLhs(tensorBytes);
  DeviceBuffer deviceRhs(tensorBytes);
  DeviceBuffer deviceScale(scale.size() * sizeof(float));
  DeviceBuffer referenceResidual(tensorBytes);
  DeviceBuffer referenceNormalized(tensorBytes);
  DeviceBuffer referenceQ8(q8Bytes + kGuardBytes);
  DeviceBuffer fusedResidual(tensorBytes + kGuardBytes);
  DeviceBuffer fusedQ8(q8Bytes + kGuardBytes);
  DeviceBuffer fusedNormalized(tensorBytes);
  if (!deviceLhs.get() || !deviceRhs.get() || !deviceScale.get() ||
      !referenceResidual.get() || !referenceNormalized.get() ||
      !referenceQ8.get() || !fusedResidual.get() || !fusedQ8.get() ||
      !fusedNormalized.get()) {
    std::fprintf(stderr, "ggml_add_rms_norm_q8_test: %s allocation failed\n",
                 name);
    return false;
  }

  std::vector<uint8_t> residualInit(tensorBytes + kGuardBytes, kGuardValue);
  std::vector<uint8_t> q8Init(q8Bytes + kGuardBytes, kGuardValue);
  if (!checkHip(hipMemcpyAsync(deviceLhs.get(), lhs.data(), tensorBytes,
                               hipMemcpyHostToDevice, stream),
                "lhs H2D") ||
      !checkHip(hipMemcpyAsync(deviceRhs.get(), rhs.data(), tensorBytes,
                               hipMemcpyHostToDevice, stream),
                "rhs H2D") ||
      !checkHip(hipMemcpyAsync(deviceScale.get(), scale.data(),
                               scale.size() * sizeof(float),
                               hipMemcpyHostToDevice, stream),
                "scale H2D") ||
      !checkHip(hipMemcpyAsync(fusedResidual.get(), residualInit.data(),
                               residualInit.size(), hipMemcpyHostToDevice,
                               stream),
                "fused residual init H2D") ||
      !checkHip(hipMemcpyAsync(referenceQ8.get(), q8Init.data(), q8Init.size(),
                               hipMemcpyHostToDevice, stream),
                "reference Q8 init H2D") ||
      !checkHip(hipMemcpyAsync(fusedQ8.get(), q8Init.data(), q8Init.size(),
                               hipMemcpyHostToDevice, stream),
                "fused Q8 init H2D")) {
    return false;
  }

  hipLaunchKernelGGL(
      referenceAddRmsNorm, dim3(static_cast<unsigned>(rows)), dim3(threads), 0,
      stream, static_cast<const float *>(deviceLhs.get()),
      static_cast<const float *>(deviceRhs.get()),
      static_cast<const float *>(deviceScale.get()),
      static_cast<float *>(referenceResidual.get()),
      static_cast<float *>(referenceNormalized.get()), K, kEpsilon);
  if (!checkHip(hipGetLastError(), "reference add/rms launch") ||
      hip_quantize_q8_1(
          stream, static_cast<const float *>(referenceNormalized.get()),
          referenceQ8.get(), rows, K, /*batch_count=*/1) != 0 ||
      hip_skip_rms_norm_q8_1(
          stream, static_cast<const float *>(deviceLhs.get()),
          static_cast<const float *>(deviceRhs.get()),
          static_cast<const float *>(deviceScale.get()),
          static_cast<float *>(fusedResidual.get()), fusedQ8.get(), rows, K,
          kEpsilon, static_cast<float *>(fusedNormalized.get()),
          /*rhs_scale=*/nullptr, /*rhs_epsilon=*/0.0f) != 0) {
    std::fprintf(stderr, "ggml_add_rms_norm_q8_test: %s kernel launch failed\n",
                 name);
    return false;
  }

  std::vector<float> expectedResidual(elementCount);
  std::vector<uint8_t> actualResidual(tensorBytes + kGuardBytes);
  std::vector<uint8_t> expectedQ8(q8Bytes + kGuardBytes);
  std::vector<uint8_t> actualQ8(q8Bytes + kGuardBytes);
  std::vector<float> expectedNormalized(elementCount);
  std::vector<float> actualNormalized(elementCount);
  if (!checkHip(hipMemcpyAsync(expectedNormalized.data(),
                               referenceNormalized.get(), tensorBytes,
                               hipMemcpyDeviceToHost, stream),
                "reference normalized D2H") ||
      !checkHip(hipMemcpyAsync(actualNormalized.data(), fusedNormalized.get(),
                               tensorBytes, hipMemcpyDeviceToHost, stream),
                "fused normalized D2H") ||
      !checkHip(hipMemcpyAsync(expectedResidual.data(), referenceResidual.get(),
                               tensorBytes, hipMemcpyDeviceToHost, stream),
                "reference residual D2H") ||
      !checkHip(hipMemcpyAsync(actualResidual.data(), fusedResidual.get(),
                               actualResidual.size(), hipMemcpyDeviceToHost,
                               stream),
                "fused residual D2H") ||
      !checkHip(hipMemcpyAsync(expectedQ8.data(), referenceQ8.get(),
                               expectedQ8.size(), hipMemcpyDeviceToHost,
                               stream),
                "reference Q8 D2H") ||
      !checkHip(hipMemcpyAsync(actualQ8.data(), fusedQ8.get(), actualQ8.size(),
                               hipMemcpyDeviceToHost, stream),
                "fused Q8 D2H") ||
      !checkHip(hipStreamSynchronize(stream), "hipStreamSynchronize")) {
    return false;
  }

  if (std::memcmp(actualResidual.data(), expectedResidual.data(),
                  tensorBytes) != 0) {
    std::fprintf(stderr,
                 "ggml_add_rms_norm_q8_test: %s residual bytes differ\n", name);
    return false;
  }
  // The row kernel's sum of squares rounds otherwise: its normalized values
  // are the reference's within a few ulps, and its Q8_1 rows are exactly
  // hip_quantize_q8_1's of its own normalized values.
  const bool ownOrder = rowsKernel(rows, K);
  if (ownOrder) {
    double largest = 0.0, worst = 0.0;
    for (size_t index = 0; index < elementCount; ++index) {
      largest = std::fmax(largest, std::fabs(expectedNormalized[index]));
      worst = std::fmax(worst, std::fabs(static_cast<double>(
                                   actualNormalized[index] -
                                   expectedNormalized[index])));
    }
    if (worst > 1.0e-6 * largest) {
      std::fprintf(stderr,
                   "ggml_add_rms_norm_q8_test: %s normalized values differ "
                   "(worst %g of %g)\n",
                   name, worst, largest);
      return false;
    }
    if (hip_quantize_q8_1(stream,
                          static_cast<const float *>(fusedNormalized.get()),
                          referenceQ8.get(), rows, K, /*batch_count=*/1) != 0 ||
        !checkHip(hipMemcpy(expectedQ8.data(), referenceQ8.get(), q8Bytes,
                            hipMemcpyDeviceToHost),
                  "requantized D2H"))
      return false;
  } else if (std::memcmp(actualNormalized.data(), expectedNormalized.data(),
                         tensorBytes) != 0) {
    std::fprintf(stderr,
                 "ggml_add_rms_norm_q8_test: %s normalized values differ\n",
                 name);
    return false;
  }
  if (std::memcmp(actualQ8.data(), expectedQ8.data(), q8Bytes) != 0) {
    size_t first = 0;
    while (first < q8Bytes && actualQ8[first] == expectedQ8[first])
      ++first;
    std::fprintf(stderr,
                 "ggml_add_rms_norm_q8_test: %s Q8_1 bytes differ at %zu "
                 "(actual=%u expected=%u)\n",
                 name, first, static_cast<unsigned>(actualQ8[first]),
                 static_cast<unsigned>(expectedQ8[first]));
    return false;
  }
  if (!hasGuard(actualResidual, tensorBytes, "residual") ||
      !hasGuard(actualQ8, q8Bytes, "fused Q8") ||
      !hasGuard(expectedQ8, q8Bytes, "reference Q8") ||
      !verifyCanonicalSemantics(lhs, rhs, scale, actualResidual, actualQ8, rows,
                                K, name)) {
    return false;
  }

  std::printf("%s rows=%lld K=%lld threads=%d passed with byte-identical "
              "residual and Q8_1 output\n",
              name, static_cast<long long>(rows), static_cast<long long>(K),
              threads);
  return true;
}

/// The addend RMS-normalized by its own weight first (a sandwich norm's
/// post-norm): the residual and the normalized sum against the host's.
bool runSkipNormCase(hipStream_t stream, int64_t rows, int64_t K,
                     const char *name) {
  const size_t count = static_cast<size_t>(rows * K);
  const size_t q8Bytes = static_cast<size_t>(
      rows * (K / HIP_Q8_1_BLOCK_ELEMENTS) * HIP_Q8_1_BLOCK_SIZE);
  std::vector<float> lhs(count), rhs(count), scale(K), rhsScale(K);
  for (size_t i = 0; i < count; ++i) {
    lhs[i] = 0.75f * std::sin(static_cast<float>(i + 3) * 0.013f);
    rhs[i] = 4.0f * std::cos(static_cast<float>(i + 11) * 0.017f);
  }
  for (int64_t i = 0; i < K; ++i) {
    scale[i] = 0.7f + 0.0001f * static_cast<float>(i % 997);
    rhsScale[i] = 0.2f + 0.001f * static_cast<float>(i % 89);
  }
  constexpr float kRhsEpsilon = 1e-6f;
  std::vector<double> residual(count), normalized(count);
  for (int64_t r = 0; r < rows; ++r) {
    double rhsSquares = 0.0;
    for (int64_t k = 0; k < K; ++k)
      rhsSquares += double(rhs[r * K + k]) * rhs[r * K + k];
    const double rhsInverse = 1.0 / std::sqrt(rhsSquares / K + kRhsEpsilon);
    double squares = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      const size_t i = static_cast<size_t>(r * K + k);
      residual[i] = lhs[i] + rhs[i] * rhsInverse * rhsScale[k];
      squares += residual[i] * residual[i];
    }
    const double inverse = 1.0 / std::sqrt(squares / K + kEpsilon);
    for (int64_t k = 0; k < K; ++k) {
      const size_t i = static_cast<size_t>(r * K + k);
      normalized[i] = residual[i] * inverse * scale[k];
    }
  }
  DeviceBuffer dLhs(count * 4), dRhs(count * 4), dScale(K * 4),
      dRhsScale(K * 4), dResidual(count * 4), dQ8(q8Bytes),
      dNormalized(count * 4);
  if (!checkHip(hipMemcpy(dLhs.get(), lhs.data(), count * 4,
                          hipMemcpyHostToDevice), "lhs H2D") ||
      !checkHip(hipMemcpy(dRhs.get(), rhs.data(), count * 4,
                          hipMemcpyHostToDevice), "rhs H2D") ||
      !checkHip(hipMemcpy(dScale.get(), scale.data(), K * 4,
                          hipMemcpyHostToDevice), "scale H2D") ||
      !checkHip(hipMemcpy(dRhsScale.get(), rhsScale.data(), K * 4,
                          hipMemcpyHostToDevice), "rhs scale H2D"))
    return false;
  if (hip_skip_rms_norm_q8_1(
          stream, static_cast<const float *>(dLhs.get()),
          static_cast<const float *>(dRhs.get()),
          static_cast<const float *>(dScale.get()),
          static_cast<float *>(dResidual.get()), dQ8.get(), rows, K, kEpsilon,
          static_cast<float *>(dNormalized.get()),
          static_cast<const float *>(dRhsScale.get()), kRhsEpsilon) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "skip-norm sync"))
    return false;
  std::vector<float> actualResidual(count), actualNormalized(count);
  if (!checkHip(hipMemcpy(actualResidual.data(), dResidual.get(), count * 4,
                          hipMemcpyDeviceToHost), "residual D2H") ||
      !checkHip(hipMemcpy(actualNormalized.data(), dNormalized.get(),
                          count * 4, hipMemcpyDeviceToHost),
                "normalized D2H"))
    return false;
  double worst = 0.0;
  for (size_t i = 0; i < count; ++i) {
    worst = std::max(worst, std::fabs(actualResidual[i] - residual[i]) /
                                std::max(1.0, std::fabs(residual[i])));
    worst = std::max(worst, std::fabs(actualNormalized[i] - normalized[i]) /
                                std::max(1.0, std::fabs(normalized[i])));
  }
  const bool passed = worst <= 1e-5;
  std::printf("%s rows=%lld K=%lld %s (worst relative error %.3g)\n", name,
              static_cast<long long>(rows), static_cast<long long>(K),
              passed ? "passed" : "FAILED", worst);
  return passed;
}

/// hip_rms_norm_q8_1: each `width` values of a row (times the gate's SiLU
/// first, with a gate) normalized by gamma (a weight a group when
/// `perGroup`), each Q8_1 value within half a step of the host's and the
/// block sums the quantized values' (integers for one row).
bool runGroupNormCase(hipStream_t stream, int64_t rows, int64_t K,
                      int64_t width, bool gated, bool perGroup,
                      const char *name) {
  const size_t count = static_cast<size_t>(rows * K);
  const int64_t blocks = rows * K / HIP_Q8_1_BLOCK_ELEMENTS;
  const int64_t gammaCount = perGroup ? K : width;
  std::vector<float> input(count), gate(count), gamma(gammaCount);
  for (size_t i = 0; i < count; ++i) {
    input[i] = 1.5f * std::sin(static_cast<float>(i + 5) * 0.011f);
    gate[i] = 3.0f * std::cos(static_cast<float>(i + 7) * 0.023f);
  }
  for (int64_t i = 0; i < gammaCount; ++i)
    gamma[i] = 0.5f + 0.001f * static_cast<float>(i % 613);
  std::vector<double> expected(count);
  for (int64_t start = 0; start < rows * K; start += width) {
    double squares = 0.0;
    for (int64_t i = start; i < start + width; ++i) {
      double value = input[i];
      if (gated)
        value *= gate[i] / (1.0 + std::exp(-double(gate[i])));
      expected[i] = value;
      squares += value * value;
    }
    const double inverse = 1.0 / std::sqrt(squares / width + kEpsilon);
    for (int64_t i = start; i < start + width; ++i)
      expected[i] *= inverse * gamma[i % gammaCount];
  }
  DeviceBuffer dInput(count * 4), dGate(count * 4), dGamma(gammaCount * 4),
      dQ8(blocks * sizeof(Q8_1Block));
  if (!checkHip(hipMemcpy(dInput.get(), input.data(), count * 4,
                          hipMemcpyHostToDevice), "input H2D") ||
      !checkHip(hipMemcpy(dGate.get(), gate.data(), count * 4,
                          hipMemcpyHostToDevice), "gate H2D") ||
      !checkHip(hipMemcpy(dGamma.get(), gamma.data(), gammaCount * 4,
                          hipMemcpyHostToDevice), "gamma H2D"))
    return false;
  if (hip_rms_norm_q8_1(stream, static_cast<const float *>(dInput.get()),
                        gated ? static_cast<const float *>(dGate.get())
                              : nullptr,
                        static_cast<const float *>(dGamma.get()), gammaCount,
                        dQ8.get(), rows, K, width, kEpsilon) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "group norm sync"))
    return false;
  std::vector<Q8_1Block> q8(static_cast<size_t>(blocks));
  if (!checkHip(hipMemcpy(q8.data(), dQ8.get(), q8.size() * sizeof(Q8_1Block),
                          hipMemcpyDeviceToHost), "q8 D2H"))
    return false;
  bool passed = true;
  for (int64_t block = 0; block < blocks && passed; ++block) {
    const float d = halfBitsToFloat(q8[block].d);
    int sum = 0;
    for (int lane = 0; lane < HIP_Q8_1_BLOCK_ELEMENTS; ++lane) {
      const double value = expected[block * HIP_Q8_1_BLOCK_ELEMENTS + lane];
      sum += q8[block].qs[lane];
      // Half a step, and the step's own half-precision rounding.
      if (std::fabs(d * q8[block].qs[lane] - value) > 0.51 * d + 1e-3 * std::fabs(value))
        passed = false;
    }
    int16_t integerSum = 0;
    std::memcpy(&integerSum, &q8[block].s, sizeof(integerSum));
    const bool sumOk =
        rows == 1 ? integerSum == sum
                  : std::fabs(halfBitsToFloat(q8[block].s) - d * sum) <=
                        1e-2 * std::max(1.0f, std::fabs(d * sum));
    if (!sumOk)
      passed = false;
    if (!passed)
      std::fprintf(stderr, "%s: block %lld differs\n", name,
                   static_cast<long long>(block));
  }
  std::printf("%s rows=%lld K=%lld groups of %lld %s\n", name,
              static_cast<long long>(rows), static_cast<long long>(K),
              static_cast<long long>(width), passed ? "passed" : "FAILED");
  return passed;
}

} // namespace

int main() {
  const int device = hipdnn_ep::test::findGfx1151Device(kTestName);
  if (device == -1) {
    std::fprintf(stderr,
                 "ggml_add_rms_norm_q8_test: no gfx1151 device; skipping\n");
    return 77;
  }
  if (device < 0 || !checkHip(hipSetDevice(device), "hipSetDevice"))
    return 1;

  hipStream_t stream = nullptr;
  if (!checkHip(hipStreamCreate(&stream), "hipStreamCreate"))
    return 1;

  // 1024 threads: up to 64 rows and K a multiple of 1024.
  const bool decode = runCase(stream, 1, kHiddenSize, "integer-sum decode");
  const bool batchedDecode =
      runCase(stream, 8, kHiddenSize, "scaled-sum batched decode");
  const bool prefill = runCase(stream, 40, kHiddenSize, "scaled-sum prefill");
  // 512 threads: K an odd multiple of 512. At K=16896 a thread has more
  // columns than it keeps in registers and reads them back.
  const bool decode512 = runCase(stream, 1, 2560, "512-thread decode");
  const bool prefill512 = runCase(stream, 40, 2560, "512-thread prefill");
  const bool readBack512 = runCase(stream, 1, 16896, "512-thread read-back");
  // 256 threads: K an odd multiple of 256, or more than 64 rows.
  const bool decode256 = runCase(stream, 1, 2304, "256-thread decode");
  const bool prefill256 =
      runCase(stream, 65, kHiddenSize, "256-thread prefill");
  // K=3072: a decode step's row at 1024 threads, a 512-token prefill at 256.
  const bool decode3072 = runCase(stream, 1, 3072, "3072-wide decode");
  const bool prefill3072 = runCase(stream, 512, 3072, "3072-wide prefill");
  // K of 32-value steps but not of 256 (hidden sizes 2688, 2880).
  const bool decode2688 = runCase(stream, 1, 2688, "2688-wide decode");
  const bool prefill2880 = runCase(stream, 7, 2880, "2880-wide prefill");
  const bool skipNorm2880 =
      runSkipNormCase(stream, 2, 2880, "normalized-addend 2880-wide");
  const bool skipNormDecode =
      runSkipNormCase(stream, 1, 2560, "normalized-addend decode");
  const bool skipNormPrefill =
      runSkipNormCase(stream, 40, kHiddenSize, "normalized-addend prefill");
  const bool skipNormWide =
      runSkipNormCase(stream, 3, 16896, "normalized-addend read-back");
  // Mamba-2's gated norm of 512-value groups, a weight a group; a row's
  // norm of 2688 values; groups of 1184 (37 blocks) read back.
  const bool gatedGroups =
      runGroupNormCase(stream, 1, 4096, 512, true, true, "gated groups");
  const bool gatedPrefill =
      runGroupNormCase(stream, 9, 4096, 512, true, true, "gated prefill");
  const bool rowNorm =
      runGroupNormCase(stream, 5, 2688, 2688, false, false, "row norm");
  const bool readBackGroups =
      runGroupNormCase(stream, 3, 2368, 1184, true, false, "read-back groups");
  const bool rejectsNull =
      hip_skip_rms_norm_q8_1(stream, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, 1, kHiddenSize, kEpsilon,
                                 nullptr, nullptr, 0.0f) != 0;
  const bool rejectsK =
      hip_skip_rms_norm_q8_1(stream, reinterpret_cast<const float *>(1),
                                 reinterpret_cast<const float *>(1),
                                 reinterpret_cast<const float *>(1),
                                 reinterpret_cast<float *>(1),
                                 reinterpret_cast<void *>(4), 1, 100,
                                 kEpsilon, nullptr, nullptr, 0.0f) != 0;
  const bool rejectsEpsilon =
      hip_skip_rms_norm_q8_1(stream, reinterpret_cast<const float *>(1),
                                 reinterpret_cast<const float *>(1),
                                 reinterpret_cast<const float *>(1),
                                 reinterpret_cast<float *>(1),
                                 reinterpret_cast<void *>(4), 1, kHiddenSize,
                                 -1.0f, nullptr, nullptr, 0.0f) != 0;

  const bool destroyed = checkHip(hipStreamDestroy(stream), "stream destroy");
  return decode && batchedDecode && prefill && decode512 && prefill512 &&
                 readBack512 && decode256 && prefill256 && decode3072 &&
                 prefill3072 && decode2688 && prefill2880 && skipNorm2880 &&
                 skipNormDecode && skipNormPrefill &&
                 skipNormWide && gatedGroups && gatedPrefill && rowNorm &&
                 readBackGroups && rejectsNull && rejectsK && rejectsEpsilon &&
                 destroyed
             ? 0
             : 1;
}
