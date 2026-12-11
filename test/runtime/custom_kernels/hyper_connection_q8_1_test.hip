/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- hyper_connection_q8_1_test.hip - HC mixes that also write Q8_1 ----===//
//
// hip_hyper_connection_pre_mix_q8_1 and
// hip_hyper_connection_post_mix_norm_q8_1 against the F32 kernels they stand
// for (hip_hyper_connection_pre_mix, hip_hyper_connection_post_mix_norm)
// followed by hip_quantize_q8_1: the same F32 values, and the same Q8_1
// blocks (one row's sums integers, more rows' scaled). Gates per branch and
// per feature, the sigmoid and the plain gate, one row and several; and the
// calls they refuse.
//
//===----------------------------------------------------------------------===//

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

constexpr char kTestName[] = "hyper_connection_q8_1_test";
constexpr float kEpsilon = 1.0e-6f;
using hipdnn_ep::test::DeviceBuffer;
using Q8_1Block = hip_q8_1_block_t;

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

std::vector<float> wave(size_t count, float amplitude, float step,
                        float phase) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i)
    values[i] = amplitude * std::sin(step * static_cast<float>(i) + phase);
  return values;
}

bool upload(DeviceBuffer &buffer, const std::vector<float> &values) {
  return buffer.get() &&
         checkHip(hipMemcpy(buffer.get(), values.data(),
                            values.size() * sizeof(float),
                            hipMemcpyHostToDevice),
                  "H2D");
}

template <typename T>
bool download(std::vector<T> &values, const DeviceBuffer &buffer) {
  return checkHip(hipMemcpy(values.data(), buffer.get(),
                            values.size() * sizeof(T), hipMemcpyDeviceToHost),
                  "D2H");
}

/// The fused call's F32 values and Q8_1 blocks against the reference's.
bool compare(const char *name, const DeviceBuffer &fusedValues,
             const DeviceBuffer &referenceValues, const DeviceBuffer &fusedQ8,
             const DeviceBuffer &referenceQ8, size_t count) {
  std::vector<float> fused(count), reference(count);
  const size_t blocks = count / HIP_Q8_1_BLOCK_ELEMENTS;
  std::vector<Q8_1Block> fusedBlocks(blocks), referenceBlocks(blocks);
  if (!download(fused, fusedValues) || !download(reference, referenceValues) ||
      !download(fusedBlocks, fusedQ8) || !download(referenceBlocks, referenceQ8))
    return false;
  for (size_t i = 0; i < count; ++i)
    if (fused[i] != reference[i]) {
      std::printf("  %-44s FAILED (value %zu: %g, expected %g)\n", name, i,
                  fused[i], reference[i]);
      return false;
    }
  if (std::memcmp(fusedBlocks.data(), referenceBlocks.data(),
                  blocks * sizeof(Q8_1Block)) != 0) {
    std::printf("  %-44s FAILED (Q8_1 blocks differ)\n", name);
    return false;
  }
  std::printf("  %-44s passed\n", name);
  return true;
}

bool runPreMix(hipStream_t stream, int64_t rows, int64_t branches,
               int64_t hidden, int featureGate, int gateSigmoid,
               const char *name) {
  const size_t count = static_cast<size_t>(rows * hidden);
  const size_t gateCount =
      static_cast<size_t>(rows * branches * (featureGate ? hidden : 1));
  DeviceBuffer dStreams(static_cast<size_t>(rows * branches * hidden) * 4),
      dGate(gateCount * 4), dFused(count * 4), dReference(count * 4),
      dFusedQ8(count / HIP_Q8_1_BLOCK_ELEMENTS * sizeof(Q8_1Block)),
      dReferenceQ8(count / HIP_Q8_1_BLOCK_ELEMENTS * sizeof(Q8_1Block));
  constexpr float kReductionScale = 0.5f;
  if (!upload(dStreams, wave(static_cast<size_t>(rows * branches * hidden),
                             1.7f, 0.011f, 0.3f)) ||
      !upload(dGate, wave(gateCount, 2.0f, 0.37f, 0.9f)))
    return false;
  const auto *streams = static_cast<const float *>(dStreams.get());
  const auto *gate = static_cast<const float *>(dGate.get());
  if (hip_hyper_connection_pre_mix_q8_1(
          stream, streams, gate, static_cast<float *>(dFused.get()),
          dFusedQ8.get(), rows, branches, hidden, featureGate, gateSigmoid,
          kReductionScale, rows == 1) != 0 ||
      hip_hyper_connection_pre_mix(stream, streams, gate, dReference.get(),
                                   rows, branches, hidden, featureGate,
                                   gateSigmoid, kReductionScale,
                                   HIP_DTYPE_FLOAT32) != 0 ||
      hip_quantize_q8_1(stream, static_cast<const float *>(dReference.get()),
                        dReferenceQ8.get(), rows, hidden, 1) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "pre-mix sync"))
    return false;
  return compare(name, dFused, dReference, dFusedQ8, dReferenceQ8, count);
}

bool runPostMixNorm(hipStream_t stream, int64_t rows, int64_t branches,
                    int64_t hidden, int featureGate, int gateActivation,
                    const char *name) {
  const size_t count = static_cast<size_t>(rows * branches * hidden);
  const size_t gateCount =
      static_cast<size_t>(rows * branches * (featureGate ? hidden : 1));
  const size_t mixCount = static_cast<size_t>(rows * branches * branches);
  DeviceBuffer dStreams(count * 4), dBlock(static_cast<size_t>(rows * hidden) * 4),
      dGate(gateCount * 4), dMix(mixCount * 4),
      dScale(static_cast<size_t>(branches * hidden) * 4),
      dFusedResidual(count * 4), dReferenceResidual(count * 4),
      dFused(count * 4), dReference(count * 4),
      dFusedQ8(count / HIP_Q8_1_BLOCK_ELEMENTS * sizeof(Q8_1Block)),
      dReferenceQ8(count / HIP_Q8_1_BLOCK_ELEMENTS * sizeof(Q8_1Block));
  if (!upload(dStreams, wave(count, 1.3f, 0.017f, 0.1f)) ||
      !upload(dBlock, wave(static_cast<size_t>(rows * hidden), 0.8f, 0.023f,
                           0.7f)) ||
      !upload(dGate, wave(gateCount, 2.5f, 0.41f, 0.2f)) ||
      !upload(dMix, wave(mixCount, 0.6f, 0.53f, 0.4f)) ||
      !upload(dScale, wave(static_cast<size_t>(branches * hidden), 0.2f, 0.07f,
                           1.4f)))
    return false;
  const auto *streams = static_cast<const float *>(dStreams.get());
  const auto *block = static_cast<const float *>(dBlock.get());
  const auto *gate = static_cast<const float *>(dGate.get());
  const auto *mix = static_cast<const float *>(dMix.get());
  const auto *scale = static_cast<const float *>(dScale.get());
  if (hip_hyper_connection_post_mix_norm_q8_1(
          stream, streams, block, gate, mix, scale,
          static_cast<float *>(dFusedResidual.get()),
          static_cast<float *>(dFused.get()), dFusedQ8.get(), rows, branches,
          hidden, featureGate, gateActivation, kEpsilon, rows == 1) != 0 ||
      hip_hyper_connection_post_mix_norm(
          stream, streams, block, gate, mix, scale, dReferenceResidual.get(),
          dReference.get(), rows, branches, hidden, featureGate,
          gateActivation, kEpsilon, HIP_DTYPE_FLOAT32) != 0 ||
      hip_quantize_q8_1(stream, static_cast<const float *>(dReference.get()),
                        dReferenceQ8.get(), rows, branches * hidden, 1) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "post-mix-norm sync"))
    return false;
  std::vector<float> fusedResidual(count), referenceResidual(count);
  if (!download(fusedResidual, dFusedResidual) ||
      !download(referenceResidual, dReferenceResidual))
    return false;
  if (fusedResidual != referenceResidual) {
    std::printf("  %-44s FAILED (residual differs)\n", name);
    return false;
  }
  return compare(name, dFused, dReference, dFusedQ8, dReferenceQ8, count);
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
  passed &= runPreMix(stream, 1, 4, 2560, 0, 1,
                      "pre-mix: one row, sigmoid gate per branch");
  passed &= runPreMix(stream, 9, 4, 1024, 1, 0,
                      "pre-mix: rows, plain gate per feature");
  passed &= runPostMixNorm(stream, 1, 4, 2560, 0, 1,
                           "post-mix-norm: one row, injection gate");
  passed &= runPostMixNorm(stream, 5, 2, 512, 1, 0,
                           "post-mix-norm: rows, plain gate per feature");
  // Refused: a row of whole Q8_1 blocks only, and every buffer.
  const bool refused =
      hip_hyper_connection_pre_mix_q8_1(
          stream, reinterpret_cast<const float *>(4),
          reinterpret_cast<const float *>(4), reinterpret_cast<float *>(4),
          reinterpret_cast<void *>(4), 1, 4, 48, 0, 1, 1.0f, 1) != 0 &&
      hip_hyper_connection_pre_mix_q8_1(
          stream, reinterpret_cast<const float *>(4),
          reinterpret_cast<const float *>(4), reinterpret_cast<float *>(4),
          nullptr, 1, 4, 64, 0, 1, 1.0f, 1) != 0;
  std::printf("  %-44s %s\n", "unsupported calls refused",
              refused ? "passed" : "FAILED");
  passed &= refused;
  passed &= checkHip(hipStreamDestroy(stream), "stream destroy");
  return passed ? 0 : 1;
}
