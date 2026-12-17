/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The fused launches of hip.kquant_matmul_q8_1_parts against a
// hip_kquant_matmul_q8_1 per part, bitwise, with guards after every output:
//  - hip_kquant_matmul_q8_1_parts, one row, parts of mixed K-quant formats;
//  - hip_kquant_matmul_q8_1_parts_columns, every row count 2..8, two to four
//    parts, uniform and mixed Q4_K / Q5_K / Q6_K, unequal widths, K of 256,
//    2048 and 2304 (an odd number of blocks), one and two batches.
// With HIPEP_KQUANT_PARTS_FUSE=0 (a second registration) both must return -2
// and write nothing (one row of one format still runs). Calls the columns
// launch must refuse, writing nothing: M = 1 and 9, a K that is not a whole
// number of blocks, a missing output, a Q8_0 part, one part.

#include "HipTestSupport.h"
#include "KQuantTestSupport.h"
#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

using hip::kquant::Q4KBlock;
using hip::kquant::Q5KBlock;
using hip::kquant::Q6KBlock;
using hipdnn_ep::test::DeviceBuffer;
using hipdnn_ep::test::kquant::makeKQuantWeights;
constexpr int64_t kK = 2048;
constexpr float kGuard = -9876.5f;
constexpr size_t kGuardElements = 16;
constexpr char kTestName[] = "kquant_parts_test";

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

bool fuseEnabled() {
  const char *value = std::getenv("HIPEP_KQUANT_PARTS_FUSE");
  return !(value && *value && std::strcmp(value, "0") == 0);
}

template <typename Block> int formatOf();
template <> int formatOf<Q4KBlock>() { return HIP_KQUANT_FORMAT_Q4_K; }
template <> int formatOf<Q5KBlock>() { return HIP_KQUANT_FORMAT_Q5_K; }
template <> int formatOf<Q6KBlock>() { return HIP_KQUANT_FORMAT_Q6_K; }

struct Part {
  std::vector<uint8_t> bytes;
  int64_t n = 0;
  int64_t k = 0;
  int format = 0;
};

template <typename Block>
Part makePart(int64_t n, uint32_t seed, int64_t k = kK) {
  const int64_t blocks = n * (k / hip::kquant::kKQuantBlockElements);
  const std::vector<Block> weights = makeKQuantWeights<Block>(blocks, seed);
  Part part;
  part.bytes.resize(weights.size() * sizeof(Block));
  std::memcpy(part.bytes.data(), weights.data(), part.bytes.size());
  part.n = n;
  part.k = k;
  part.format = formatOf<Block>();
  return part;
}

/// Runs `parts` (two to four) by M rows in `batchCount` batches through the
/// fused launch (hip_kquant_matmul_q8_1_parts for one row, ..._columns for
/// more) and compares each output with its separate product.
bool runCase(hipStream_t stream, const std::vector<Part> &parts, int64_t M,
             int64_t batchCount, const char *name) {
  const int count = static_cast<int>(parts.size());
  const int64_t K = parts[0].k;
  const size_t activationElements = static_cast<size_t>(batchCount * M * K);
  const size_t q8Bytes =
      activationElements / HIP_Q8_1_BLOCK_ELEMENTS * HIP_Q8_1_BLOCK_SIZE;
  std::vector<float> activation(activationElements);
  for (size_t i = 0; i < activation.size(); ++i)
    activation[i] = 0.7f * std::sin(static_cast<float>(i + 3) * 0.023f) +
                    static_cast<float>(static_cast<int>(i % 29) - 14) * 0.015f;
  DeviceBuffer activationDevice(activation.size() * sizeof(float));
  DeviceBuffer q8Device(q8Bytes);
  std::vector<std::unique_ptr<DeviceBuffer>> weightDevice, expectedDevice,
      actualDevice;
  std::vector<size_t> outputElements;
  for (const Part &part : parts) {
    outputElements.push_back(static_cast<size_t>(batchCount * M * part.n));
    weightDevice.push_back(std::make_unique<DeviceBuffer>(part.bytes.size()));
    expectedDevice.push_back(std::make_unique<DeviceBuffer>(
        (outputElements.back() + kGuardElements) * 4));
    actualDevice.push_back(std::make_unique<DeviceBuffer>(
        (outputElements.back() + kGuardElements) * 4));
  }
  if (!checkHip(hipMemcpyAsync(activationDevice.get(), activation.data(),
                               activation.size() * 4, hipMemcpyHostToDevice,
                               stream),
                "activation H2D"))
    return false;
  for (int i = 0; i < count; ++i) {
    const std::vector<float> guard(outputElements[i] + kGuardElements, kGuard);
    if (!checkHip(hipMemcpyAsync(weightDevice[i]->get(), parts[i].bytes.data(),
                                 parts[i].bytes.size(), hipMemcpyHostToDevice,
                                 stream),
                  "weights H2D") ||
        !checkHip(hipMemcpyAsync(expectedDevice[i]->get(), guard.data(),
                                 guard.size() * 4, hipMemcpyHostToDevice,
                                 stream),
                  "expected init H2D") ||
        !checkHip(hipMemcpyAsync(actualDevice[i]->get(), guard.data(),
                                 guard.size() * 4, hipMemcpyHostToDevice,
                                 stream),
                  "actual init H2D") ||
        !checkHip(hipStreamSynchronize(stream), "init sync"))
      return false;
  }
  if (hip_quantize_q8_1(stream,
                        static_cast<const float *>(activationDevice.get()),
                        q8Device.get(), M, K, batchCount) != 0)
    return false;
  for (int i = 0; i < count; ++i)
    if (hip_kquant_matmul_q8_1(stream, q8Device.get(), weightDevice[i]->get(),
                               static_cast<float *>(expectedDevice[i]->get()),
                               M, parts[i].n, K, batchCount,
                               parts[i].format) != 0) {
      std::fprintf(stderr, "%s: %s separate product %d failed\n", kTestName,
                   name, i);
      return false;
    }
  const void *weights[HIP_KQUANT_MAX_PARTS] = {};
  float *outputs[HIP_KQUANT_MAX_PARTS] = {};
  int64_t ns[HIP_KQUANT_MAX_PARTS] = {};
  int formats[HIP_KQUANT_MAX_PARTS] = {};
  bool uniform = true;
  for (int i = 0; i < count; ++i) {
    weights[i] = weightDevice[i]->get();
    outputs[i] = static_cast<float *>(actualDevice[i]->get());
    ns[i] = parts[i].n;
    formats[i] = parts[i].format;
    uniform = uniform && formats[i] == formats[0];
  }
  const bool oneRow = M == 1 && batchCount == 1;
  const int status =
      oneRow ? hip_kquant_matmul_q8_1_parts(stream, q8Device.get(), weights,
                                            outputs, ns, count, K, formats)
             : hip_kquant_matmul_q8_1_parts_columns(
                   stream, q8Device.get(), weights, outputs, ns, count, M, K,
                   batchCount, formats);
  // One row of one format always runs, as before the fused launches.
  const int wantStatus = fuseEnabled() || (oneRow && uniform) ? 0 : -2;
  if (status != wantStatus) {
    std::fprintf(stderr, "%s: %s returned %d, expected %d\n", kTestName, name,
                 status, wantStatus);
    return false;
  }
  if (!checkHip(hipStreamSynchronize(stream), "fused sync"))
    return false;
  for (int i = 0; i < count; ++i) {
    std::vector<float> expected(outputElements[i] + kGuardElements);
    std::vector<float> actual(outputElements[i] + kGuardElements);
    if (!checkHip(hipMemcpy(expected.data(), expectedDevice[i]->get(),
                            expected.size() * 4, hipMemcpyDeviceToHost),
                  "expected D2H") ||
        !checkHip(hipMemcpy(actual.data(), actualDevice[i]->get(),
                            actual.size() * 4, hipMemcpyDeviceToHost),
                  "actual D2H"))
      return false;
    for (size_t j = outputElements[i]; j < actual.size(); ++j)
      if (actual[j] != kGuard || expected[j] != kGuard) {
        std::fprintf(stderr, "%s: %s part %d guard changed\n", kTestName, name,
                     i);
        return false;
      }
    if (status == -2) {
      for (size_t j = 0; j < outputElements[i]; ++j)
        if (actual[j] != kGuard) {
          std::fprintf(stderr, "%s: %s wrote part %d after -2\n", kTestName,
                       name, i);
          return false;
        }
    } else if (std::memcmp(actual.data(), expected.data(),
                           outputElements[i] * 4) != 0) {
      std::fprintf(stderr, "%s: %s part %d differs from the separate product\n",
                   kTestName, name, i);
      return false;
    }
  }
  std::printf("%s M=%lld batch=%lld parts=%d %s\n", name,
              static_cast<long long>(M), static_cast<long long>(batchCount),
              count, status == 0 ? "passed bitwise" : "not taken (-2), untouched");
  return true;
}

/// Calls the columns launch must refuse with -2 and no launch: each case is
/// invalid in one respect only, and the guarded outputs must stay untouched.
bool runRefusals(hipStream_t stream, const std::vector<Part> &parts) {
  constexpr int64_t kMaxRows = 9;
  DeviceBuffer q8Device(static_cast<size_t>(
      kMaxRows * kK / HIP_Q8_1_BLOCK_ELEMENTS * HIP_Q8_1_BLOCK_SIZE));
  std::vector<std::unique_ptr<DeviceBuffer>> w, out;
  std::vector<size_t> elements;
  for (int i = 0; i < 3; ++i) {
    w.push_back(std::make_unique<DeviceBuffer>(parts[i].bytes.size()));
    elements.push_back(static_cast<size_t>(kMaxRows * parts[i].n));
    out.push_back(std::make_unique<DeviceBuffer>(elements.back() * 4));
  }
  auto fill = [&]() {
    for (int i = 0; i < 3; ++i) {
      const std::vector<float> guard(elements[i], kGuard);
      if (!checkHip(hipMemcpy(out[i]->get(), guard.data(), guard.size() * 4,
                              hipMemcpyHostToDevice),
                    "refusal init H2D"))
        return false;
    }
    return true;
  };
  auto untouched = [&]() {
    if (!checkHip(hipStreamSynchronize(stream), "refusal sync"))
      return false;
    for (int i = 0; i < 3; ++i) {
      std::vector<float> host(elements[i]);
      if (!checkHip(hipMemcpy(host.data(), out[i]->get(), host.size() * 4,
                              hipMemcpyDeviceToHost),
                    "refusal D2H"))
        return false;
      for (float value : host)
        if (value != kGuard)
          return false;
    }
    return true;
  };
  const void *weights[3] = {w[0]->get(), w[1]->get(), w[2]->get()};
  float *outputs[3] = {static_cast<float *>(out[0]->get()),
                       static_cast<float *>(out[1]->get()),
                       static_cast<float *>(out[2]->get())};
  float *missing[3] = {outputs[0], nullptr, outputs[2]};
  const int64_t ns[3] = {parts[0].n, parts[1].n, parts[2].n};
  const int formats[3] = {parts[0].format, parts[1].format, parts[2].format};
  const int withQ8_0[3] = {parts[0].format, HIP_KQUANT_FORMAT_Q8_0,
                           parts[2].format};
  struct {
    int count;
    int64_t m, k;
    float *const *outs;
    const int *formats;
    const char *what;
  } cases[] = {{3, 1, kK, outputs, formats, "M = 1"},
               {3, 9, kK, outputs, formats, "M = 9"},
               {3, 4, kK - 32, outputs, formats,
                "K not a whole number of blocks"},
               {3, 4, kK, missing, formats, "a missing output"},
               {3, 4, kK, outputs, withQ8_0, "a Q8_0 part"},
               {1, 4, kK, outputs, formats, "one part"}};
  bool passed = true;
  for (const auto &c : cases) {
    if (!fill())
      return false;
    const int status = hip_kquant_matmul_q8_1_parts_columns(
        stream, q8Device.get(), weights, c.outs, ns, c.count, c.m, c.k, 1,
        c.formats);
    if (status != -2 || !untouched()) {
      std::fprintf(stderr, "%s: %s returned %d (expected -2) or wrote\n",
                   kTestName, c.what, status);
      passed = false;
    }
  }
  if (passed)
    std::printf("refusals (M = 1, M = 9, partial K block, missing output, "
                "Q8_0 part, one part) passed, outputs untouched\n");
  return passed;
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

  // Q wider than K / V, as in grouped-query attention.
  const std::vector<Part> uniformQ4 = {makePart<Q4KBlock>(384, 11),
                                       makePart<Q4KBlock>(128, 12),
                                       makePart<Q4KBlock>(128, 13)};
  // The Q4_K_M layout: Q4_K Q / K with a Q6_K V.
  const std::vector<Part> q4q4q6 = {makePart<Q4KBlock>(256, 21),
                                    makePart<Q4KBlock>(64, 22),
                                    makePart<Q6KBlock>(64, 23)};
  const std::vector<Part> q5q4q6 = {makePart<Q5KBlock>(192, 31),
                                    makePart<Q4KBlock>(96, 32),
                                    makePart<Q6KBlock>(32, 33)};
  const std::vector<Part> uniformQ6 = {makePart<Q6KBlock>(160, 41),
                                       makePart<Q6KBlock>(48, 42),
                                       makePart<Q6KBlock>(48, 43)};
  const std::vector<Part> twoParts = {makePart<Q4KBlock>(200, 51),
                                      makePart<Q5KBlock>(56, 52)};
  const std::vector<Part> uniformQ5 = {makePart<Q5KBlock>(176, 71),
                                       makePart<Q5KBlock>(40, 72),
                                       makePart<Q5KBlock>(40, 73)};
  // K of one weight block, and of an odd number of them.
  const std::vector<Part> shortK = {makePart<Q4KBlock>(96, 81, 256),
                                    makePart<Q6KBlock>(32, 82, 256),
                                    makePart<Q5KBlock>(32, 83, 256)};
  const std::vector<Part> oddK = {makePart<Q4KBlock>(96, 91, 2304),
                                  makePart<Q4KBlock>(32, 92, 2304),
                                  makePart<Q6KBlock>(32, 93, 2304)};
  const std::vector<Part> fourParts = {
      makePart<Q4KBlock>(160, 61), makePart<Q6KBlock>(40, 62),
      makePart<Q5KBlock>(40, 63), makePart<Q4KBlock>(24, 64)};

  bool passed = true;
  // One row.
  passed &= runCase(stream, q4q4q6, 1, 1, "one row Q4/Q4/Q6");
  passed &= runCase(stream, q5q4q6, 1, 1, "one row Q5/Q4/Q6");
  passed &= runCase(stream, fourParts, 1, 1, "one row Q4/Q6/Q5/Q4");
  passed &= runCase(stream, uniformQ4, 1, 1, "one row Q4/Q4/Q4");
  // Two to eight rows.
  for (int64_t m = 2; m <= 8; ++m) {
    passed &= runCase(stream, uniformQ4, m, 1, "Q4/Q4/Q4");
    passed &= runCase(stream, q4q4q6, m, 1, "Q4/Q4/Q6");
  }
  passed &= runCase(stream, uniformQ4, 3, 2, "Q4/Q4/Q4 two batches");
  passed &= runCase(stream, q4q4q6, 8, 2, "Q4/Q4/Q6 two batches");
  passed &= runCase(stream, q5q4q6, 2, 1, "Q5/Q4/Q6");
  passed &= runCase(stream, q5q4q6, 5, 2, "Q5/Q4/Q6 two batches");
  passed &= runCase(stream, uniformQ6, 4, 1, "Q6/Q6/Q6");
  passed &= runCase(stream, uniformQ6, 7, 1, "Q6/Q6/Q6");
  passed &= runCase(stream, twoParts, 4, 1, "Q4/Q5");
  passed &= runCase(stream, fourParts, 6, 1, "Q4/Q6/Q5/Q4");
  passed &= runCase(stream, fourParts, 2, 2, "Q4/Q6/Q5/Q4 two batches");
  for (int64_t m : {2, 5, 8}) {
    passed &= runCase(stream, uniformQ5, m, 1, "Q5/Q5/Q5");
    passed &= runCase(stream, shortK, m, 1, "Q4/Q6/Q5 K=256");
    passed &= runCase(stream, oddK, m, 1, "Q4/Q4/Q6 K=2304");
  }
  passed &= runCase(stream, shortK, 1, 1, "one row Q4/Q6/Q5 K=256");
  passed &= runCase(stream, oddK, 1, 1, "one row Q4/Q4/Q6 K=2304");
  passed &= runRefusals(stream, uniformQ4);

  const bool destroyed = checkHip(hipStreamDestroy(stream), "stream destroy");
  return passed && destroyed ? 0 : 1;
}
