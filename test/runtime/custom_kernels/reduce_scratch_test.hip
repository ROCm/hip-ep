/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- reduce_scratch_test.hip - fp64 split-row reduce scratch contract ---===//
//
// hip_reduce_sum / hip_reduce_mean over fp64 rows long enough to be split
// across blocks. The split path stores one double partial per (row, chunk) in
// the caller's scratch, so it must be taken only when the scratch holds that
// many doubles. With exact-size scratch the partials land in the scratch and
// nothing past it is written; with one byte less, or none, the launch falls
// back to one block per row, writes no scratch, and still gives the right
// answer.
//
//===----------------------------------------------------------------------===//

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using hipdnn_ep::test::DeviceBuffer;

constexpr char kTestName[] = "reduce_scratch_test";
constexpr uint8_t kSentinel = 0xCD;
// Bytes past the scratch the kernel is allowed to use; they must stay intact.
constexpr size_t kGuardBytes = 256;

enum class Scratch { Exact, OneByteShort, Null };

const char *scratchName(Scratch s) {
  switch (s) {
  case Scratch::Exact:
    return "exact-size scratch";
  case Scratch::OneByteShort:
    return "one byte short";
  case Scratch::Null:
    return "null scratch";
  }
  return "?";
}

bool run(bool mean, int64_t outer, int64_t reduce, Scratch scratchKind) {
  const int64_t inputCount = outer * reduce;
  // A large common offset: a float accumulator would lose about 1e-7 of the
  // sum, far above the tolerance below.
  std::mt19937_64 rng(1234);
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  std::vector<double> input(static_cast<size_t>(inputCount));
  for (double &v : input)
    v = 1.0e8 + dist(rng);
  std::vector<double> expected(static_cast<size_t>(outer));
  for (int64_t r = 0; r < outer; ++r) {
    long double sum = 0.0L;
    for (int64_t i = 0; i < reduce; ++i)
      sum += input[static_cast<size_t>(r * reduce + i)];
    expected[static_cast<size_t>(r)] =
        static_cast<double>(mean ? sum / reduce : sum);
  }

  const size_t needed = hip_reduce_scratch_bytes(inputCount, outer, 1);
  // The shape must take the split path, or this test proves nothing.
  const size_t partialsBytes = static_cast<size_t>(outer) * 4 * sizeof(double);
  if (needed != partialsBytes) {
    std::printf("  FAIL %s %s: hip_reduce_scratch_bytes = %zu, expected %zu\n",
                mean ? "mean" : "sum", scratchName(scratchKind), needed,
                partialsBytes);
    return false;
  }

  DeviceBuffer dInput(static_cast<size_t>(inputCount) * sizeof(double));
  DeviceBuffer dOutput(static_cast<size_t>(outer) * sizeof(double));
  DeviceBuffer dScratch(needed + kGuardBytes);
  std::vector<uint8_t> sentinel(needed + kGuardBytes, kSentinel);
  bool ok = hipdnn_ep::test::checkHip(
                hipMemcpy(dInput.get(), input.data(),
                          input.size() * sizeof(double),
                          hipMemcpyHostToDevice),
                "H2D input", kTestName) &&
            hipdnn_ep::test::checkHip(
                hipMemcpy(dScratch.get(), sentinel.data(), sentinel.size(),
                          hipMemcpyHostToDevice),
                "H2D scratch", kTestName);
  if (!ok)
    return false;

  void *scratch = dScratch.get();
  size_t scratchBytes = needed;
  if (scratchKind == Scratch::OneByteShort)
    scratchBytes = needed - 1;
  if (scratchKind == Scratch::Null) {
    scratch = nullptr;
    scratchBytes = 0;
  }
  auto fn = mean ? hip_reduce_mean : hip_reduce_sum;
  const int status = fn(nullptr, dInput.get(), dOutput.get(), inputCount, outer,
                        1, HIP_DTYPE_FLOAT64, scratch, scratchBytes);
  std::vector<double> output(static_cast<size_t>(outer));
  std::vector<uint8_t> scratchAfter(sentinel.size());
  ok = status == 0 &&
       hipdnn_ep::test::checkHip(hipDeviceSynchronize(), "sync", kTestName) &&
       hipdnn_ep::test::checkHip(
           hipMemcpy(output.data(), dOutput.get(),
                     output.size() * sizeof(double), hipMemcpyDeviceToHost),
           "D2H output", kTestName) &&
       hipdnn_ep::test::checkHip(
           hipMemcpy(scratchAfter.data(), dScratch.get(), scratchAfter.size(),
                     hipMemcpyDeviceToHost),
           "D2H scratch", kTestName);
  if (!ok) {
    std::printf("  FAIL %s %s: launch status %d\n", mean ? "mean" : "sum",
                scratchName(scratchKind), status);
    return false;
  }

  bool correct = true;
  for (int64_t r = 0; r < outer; ++r) {
    const double e = expected[static_cast<size_t>(r)];
    const double a = output[static_cast<size_t>(r)];
    if (!(std::fabs(a - e) <= 1e-12 * std::fabs(e)))
      correct = false;
  }

  // Exact size: the partials replaced the sentinel. Otherwise the fallback
  // must not have touched any scratch byte. Either way the guard is intact.
  const size_t overwritten = static_cast<size_t>(std::count_if(
      scratchAfter.begin(), scratchAfter.begin() + static_cast<ptrdiff_t>(needed),
      [](uint8_t b) { return b != kSentinel; }));
  const bool guardIntact =
      std::all_of(scratchAfter.begin() + static_cast<ptrdiff_t>(needed),
                  scratchAfter.end(), [](uint8_t b) { return b == kSentinel; });
  const bool scratchUse = scratchKind == Scratch::Exact ? overwritten > 0
                                                        : overwritten == 0;
  const bool passed = correct && scratchUse && guardIntact;
  std::printf("  %s %s, %s%s%s%s\n", passed ? "ok  " : "FAIL",
              mean ? "mean" : "sum", scratchName(scratchKind),
              correct ? "" : " [wrong result]",
              scratchUse ? "" : " [scratch use wrong]",
              guardIntact ? "" : " [wrote past scratch]");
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
      !hipdnn_ep::test::checkHip(hipSetDevice(device), "hipSetDevice",
                                 kTestName))
    return 1;
  std::printf("%s:\n", kTestName);
  bool passed = true;
  // 2 rows of 16384: R / kReduceMinChunk = 4 chunks of 4096, so 8 double
  // partials (64 bytes), which float-sized scratch (32 bytes) could not hold.
  for (bool mean : {false, true})
    for (Scratch kind :
         {Scratch::Exact, Scratch::OneByteShort, Scratch::Null})
      passed = run(mean, 2, 16384, kind) && passed;
  return passed ? 0 : 1;
}
