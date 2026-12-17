/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- gather_rows_window_test.hip - rows, a column window, f16 -> f32 ---===//
//
// hip_gather_rows_window against the host's gather, column slice and widening
// of the same rows, bit for bit (f16 -> f32 is exact; NaNs compare as NaNs):
// a k-pool indexer's pooled half (256-wide rows, columns 128 to 255) with
// int32 and int64 indices, negative and out-of-range indices, two outer
// slices, a 4-column window of one row, windows, data and an output the
// 4-wide path cannot take, f16 specials, no indices, an empty table, the
// 64-bit kernel, and geometry the kernel refuses.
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
#include <vector>

namespace {

using hipdnn_ep::test::DeviceBuffer;

constexpr char kTestName[] = "gather_rows_window_test";

float halfBitsToFloat(uint16_t bits) {
  _Float16 half;
  std::memcpy(&half, &bits, sizeof(bits));
  return static_cast<float>(half);
}

struct Case {
  const char *name;
  int64_t outer, axisSize, rowElems, colOffset, colCount, indexCount;
  int indexBytes;
  // Bytes the output starts past a 16-byte boundary (0: aligned).
  size_t outputMisalign;
  // Bytes the data starts past an 8-byte boundary (0: aligned; even).
  size_t dataMisalign;
};

bool run(const Case &c) {
  const size_t dataElements =
      static_cast<size_t>(c.outer * c.axisSize * c.rowElems);
  std::vector<uint16_t> data(dataElements);
  for (size_t i = 0; i < dataElements; ++i)
    data[i] = static_cast<uint16_t>((i * 2654435761u) >> 7);
  // f16 specials somewhere in the window: +-inf, NaN, -0, a subnormal.
  const uint16_t specials[] = {0x7C00, 0xFC00, 0x7E01, 0x8000, 0x0001};
  for (size_t s = 0; s < sizeof(specials) / sizeof(specials[0]); ++s) {
    const size_t at = static_cast<size_t>(c.colOffset) +
                      s * static_cast<size_t>(c.rowElems) + s % 3;
    if (at < dataElements)
      data[at] = specials[s];
  }

  std::vector<int64_t> indices(static_cast<size_t>(c.indexCount));
  for (int64_t r = 0; r < c.indexCount; ++r) {
    if (c.axisSize == 0) { // every index out of range: zero rows
      indices[static_cast<size_t>(r)] = r - 1;
      continue;
    }
    int64_t index = (r * 7919) % c.axisSize;
    if (r % 97 == 5)
      index = -1 - (r % c.axisSize); // from the end
    if (r % 131 == 7)
      index = c.axisSize + r;        // out of range: a zero row
    if (r % 149 == 11)
      index = -c.axisSize - 1;       // out of range below: a zero row
    indices[static_cast<size_t>(r)] = index;
  }
  std::vector<uint8_t> indexBytes(indices.size() * c.indexBytes);
  for (size_t r = 0; r < indices.size(); ++r) {
    if (c.indexBytes == 4) {
      const int32_t v = static_cast<int32_t>(indices[r]);
      std::memcpy(&indexBytes[r * 4], &v, 4);
    } else {
      std::memcpy(&indexBytes[r * 8], &indices[r], 8);
    }
  }

  const size_t outputElements =
      static_cast<size_t>(c.outer * c.indexCount * c.colCount);
  std::vector<float> expected(outputElements, 0.0F);
  for (int64_t o = 0; o < c.outer; ++o)
    for (int64_t r = 0; r < c.indexCount; ++r) {
      int64_t index = indices[static_cast<size_t>(r)];
      if (index < 0)
        index += c.axisSize;
      for (int64_t col = 0; col < c.colCount; ++col) {
        float value = 0.0F;
        if (index >= 0 && index < c.axisSize)
          value = halfBitsToFloat(data[static_cast<size_t>(
              (o * c.axisSize + index) * c.rowElems + c.colOffset + col)]);
        expected[static_cast<size_t>((o * c.indexCount + r) * c.colCount +
                                     col)] = value;
      }
    }

  constexpr float kGuard = -12345.0F;
  const size_t guard = 8;
  DeviceBuffer dData(std::max<size_t>(1, dataElements * 2 + c.dataMisalign));
  auto *dataPtr = static_cast<uint8_t *>(dData.get()) + c.dataMisalign;
  DeviceBuffer dIndices(std::max<size_t>(1, indexBytes.size()));
  DeviceBuffer dOutput((outputElements + guard) * 4 + c.outputMisalign);
  std::vector<float> actual(outputElements + guard, kGuard);
  auto *output = static_cast<uint8_t *>(dOutput.get()) + c.outputMisalign;
  if (!hipdnn_ep::test::checkHip(
          hipMemcpy(dataPtr, data.data(), dataElements * 2,
                    hipMemcpyHostToDevice),
          "data H2D", kTestName) ||
      (!indexBytes.empty() &&
       !hipdnn_ep::test::checkHip(
           hipMemcpy(dIndices.get(), indexBytes.data(), indexBytes.size(),
                     hipMemcpyHostToDevice),
           "indices H2D", kTestName)) ||
      !hipdnn_ep::test::checkHip(hipMemcpy(output, actual.data(),
                                           actual.size() * 4,
                                           hipMemcpyHostToDevice),
                                 "output H2D", kTestName))
    return false;

  const int status = hip_gather_rows_window(
      nullptr, dataPtr, dIndices.get(), output, c.outer, c.axisSize,
      c.rowElems, c.colOffset, c.colCount, c.indexCount, 2, 4, c.indexBytes);
  const bool copied =
      status == 0 &&
      hipdnn_ep::test::checkHip(hipDeviceSynchronize(), "sync", kTestName) &&
      hipdnn_ep::test::checkHip(hipMemcpy(actual.data(), output,
                                          actual.size() * 4,
                                          hipMemcpyDeviceToHost),
                                "output D2H", kTestName);
  bool passed = copied;
  for (size_t i = 0; passed && i < outputElements; ++i) {
    const bool same =
        std::isnan(expected[i])
            ? std::isnan(actual[i])
            : std::memcmp(&actual[i], &expected[i], sizeof(float)) == 0;
    if (!same) {
      std::fprintf(stderr, "%s: %s mismatch at %zu: %g vs %g\n", kTestName,
                   c.name, i, static_cast<double>(actual[i]),
                   static_cast<double>(expected[i]));
      passed = false;
    }
  }
  for (size_t i = outputElements; passed && i < actual.size(); ++i)
    if (actual[i] != kGuard) {
      std::fprintf(stderr, "%s: %s wrote guard %zu\n", kTestName, c.name,
                   i - outputElements);
      passed = false;
    }
  std::printf("  %s %s\n", passed ? "ok  " : "FAIL", c.name);
  return passed;
}

// Geometry the kernel does not take fails instead of running.
bool rejected() {
  DeviceBuffer buffer(1 << 12);
  void *p = buffer.get();
  const bool f32Data = hip_gather_rows_window(nullptr, p, p, p, 1, 8, 16, 0,
                                              8, 4, 4, 4, 4) != 0;
  const bool f16Output = hip_gather_rows_window(nullptr, p, p, p, 1, 8, 16, 0,
                                                8, 4, 2, 2, 4) != 0;
  const bool pastRow = hip_gather_rows_window(nullptr, p, p, p, 1, 8, 16, 12,
                                              8, 4, 2, 4, 4) != 0;
  const bool indexWidth = hip_gather_rows_window(nullptr, p, p, p, 1, 8, 16,
                                                 0, 8, 4, 2, 4, 2) != 0;
  // Negative extents are errors, not empty gathers.
  const bool negativeAxis = hip_gather_rows_window(nullptr, p, p, p, 1, -8,
                                                   16, 0, 8, 4, 2, 4, 4) != 0;
  const bool negativeCount = hip_gather_rows_window(nullptr, p, p, p, 1, 8, 16,
                                                    0, -8, 4, 2, 4, 4) != 0;
  const bool negativeIndices = hip_gather_rows_window(
                                   nullptr, p, p, p, 1, 8, 16, 0, 8, -4, 2, 4,
                                   4) != 0;
  // Sizes whose products overflow int64 are refused before any arithmetic.
  constexpr int64_t kBig = int64_t(1) << 62;
  const bool rowsOverflow = hip_gather_rows_window(nullptr, p, p, p, kBig, 8,
                                                   16, 0, 8, 4, 2, 4, 4) != 0;
  const bool windowOverflow = hip_gather_rows_window(
                                  nullptr, p, p, p, 1, 8, 16, kBig, kBig, 4, 2,
                                  4, 4) != 0;
  const bool outputOverflow = hip_gather_rows_window(
                                  nullptr, p, p, p, 1, 8, 16, 0, 8, kBig, 2, 4,
                                  4) != 0;
  const bool tableOverflow = hip_gather_rows_window(nullptr, p, p, p, 2, kBig,
                                                    16, 0, 8, 1, 2, 4, 4) != 0;
  // Nothing to gather from or into: a null or misaligned pointer is refused.
  const bool nullIndices = hip_gather_rows_window(nullptr, p, nullptr, p, 1, 8,
                                                  16, 0, 8, 4, 2, 4, 4) != 0;
  const bool nullOutput = hip_gather_rows_window(nullptr, p, p, nullptr, 1, 8,
                                                 16, 0, 8, 4, 2, 4, 4) != 0;
  const bool oddOutput =
      hip_gather_rows_window(nullptr, p, p, static_cast<char *>(p) + 2, 1, 8,
                             16, 0, 8, 4, 2, 4, 4) != 0;
  const bool hugeIndices = hip_gather_rows_window(
                               nullptr, p, p, p, 1, 8, 16, 0, 1,
                               (int64_t(1) << 60) + 1, 2, 4, 8) != 0;
  const bool passed = f32Data && f16Output && pastRow && indexWidth &&
                      nullIndices && nullOutput && oddOutput && hugeIndices &&
                      negativeAxis && negativeCount && negativeIndices &&
                      rowsOverflow && windowOverflow && outputOverflow &&
                      tableOverflow;
  std::printf("  %s rejected geometry\n", passed ? "ok  " : "FAIL");
  return passed;
}

// The 64-bit kernel: an axis of 2^31 rows (only the first rows are read, so
// a small table backs it), a window [4, +4) of 8-wide rows.
bool wideGeometry() {
  constexpr int64_t kRows = 16, kRow = 8, kAxis = int64_t(1) << 31;
  std::vector<uint16_t> data(kRows * kRow);
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = static_cast<uint16_t>(0x3C00 + i); // 1.0 and up
  const int32_t indices[] = {0, 3, 15, 7, 15};
  constexpr int64_t kIndices = sizeof(indices) / sizeof(indices[0]);
  DeviceBuffer dData(data.size() * 2), dIndices(sizeof(indices)),
      dOutput(kIndices * 4 * 4);
  std::vector<float> actual(kIndices * 4, -1.0F);
  bool passed =
      hipdnn_ep::test::checkHip(hipMemcpy(dData.get(), data.data(),
                                          data.size() * 2,
                                          hipMemcpyHostToDevice),
                                "data H2D", kTestName) &&
      hipdnn_ep::test::checkHip(hipMemcpy(dIndices.get(), indices,
                                          sizeof(indices),
                                          hipMemcpyHostToDevice),
                                "indices H2D", kTestName) &&
      hip_gather_rows_window(nullptr, dData.get(), dIndices.get(),
                             dOutput.get(), 1, kAxis, kRow, 4, 4, kIndices, 2,
                             4, 4) == 0 &&
      hipdnn_ep::test::checkHip(hipDeviceSynchronize(), "sync", kTestName) &&
      hipdnn_ep::test::checkHip(hipMemcpy(actual.data(), dOutput.get(),
                                          actual.size() * 4,
                                          hipMemcpyDeviceToHost),
                                "output D2H", kTestName);
  for (int64_t r = 0; passed && r < kIndices; ++r)
    for (int64_t c = 0; c < 4; ++c) {
      const float want = halfBitsToFloat(
          data[static_cast<size_t>(indices[r] * kRow + 4 + c)]);
      if (std::memcmp(&want, &actual[static_cast<size_t>(r * 4 + c)], 4) !=
          0) {
        std::fprintf(stderr, "%s: 64-bit geometry mismatch at %lld\n",
                     kTestName, static_cast<long long>(r * 4 + c));
        passed = false;
        break;
      }
    }
  std::printf("  %s 64-bit geometry\n", passed ? "ok  " : "FAIL");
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
  const Case cases[] = {
      // Qwen4's indexer: 256-wide rows (raw | pooled), the pooled half, of
      // 4608 pools, 2048 picked; int32 and int64 indices.
      {"pooled half, i32", 1, 4608, 256, 128, 128, 2048, 4, 0, 0},
      {"pooled half, i64", 1, 4608, 256, 128, 128, 2048, 8, 0, 0},
      {"raw half, rows not a multiple of 64", 1, 1001, 256, 0, 128, 777, 4, 0,
       0},
      {"two outer slices", 2, 300, 64, 32, 32, 129, 4, 0, 0},
      {"four columns, one row", 1, 64, 64, 60, 4, 1, 4, 0, 0},
      // The 1-wide path: an odd window, an output 4 bytes off 16, data 2
      // bytes off 8.
      {"odd window", 1, 64, 20, 3, 5, 33, 4, 0, 0},
      {"misaligned output", 1, 64, 256, 128, 128, 17, 4, 4, 0},
      {"misaligned data", 1, 64, 256, 128, 128, 17, 4, 0, 2},
      {"one column", 1, 9, 8, 7, 1, 5, 8, 0, 0},
      {"no indices", 1, 9, 8, 0, 8, 0, 4, 0, 0},
      {"no rows to gather from", 1, 0, 8, 4, 4, 6, 4, 0, 0},
  };
  std::printf("%s:\n", kTestName);
  bool passed = true;
  for (const Case &c : cases)
    passed = run(c) && passed;
  passed = rejected() && passed;
  passed = wideGeometry() && passed;
  return passed ? 0 : 1;
}
