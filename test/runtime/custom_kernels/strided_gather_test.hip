/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- strided_gather_test.hip - any strided read, made dense ------------===//
//
// hip_strided_gather against the host's reading of the same strides:
// overlapping windows along rows (a convolution's states), a transposing
// read, an offset into a larger buffer, and 2- and 8-byte elements.
//
//===----------------------------------------------------------------------===//

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using hipdnn_ep::test::DeviceBuffer;

constexpr char kTestName[] = "strided_gather_test";

struct Case {
  const char *name;
  int64_t elementBytes;
  int64_t extents[4];
  int64_t offset;
  int64_t strides[4];
  int64_t sourceElements;
};

bool run(const Case &c) {
  const size_t sourceBytes = static_cast<size_t>(c.sourceElements) *
                             static_cast<size_t>(c.elementBytes);
  std::vector<uint8_t> source(sourceBytes);
  for (size_t i = 0; i < sourceBytes; ++i)
    source[i] = static_cast<uint8_t>(i * 131 + 7);
  int64_t count = 1;
  for (int64_t extent : c.extents)
    count *= extent;
  const size_t outputBytes =
      static_cast<size_t>(count) * static_cast<size_t>(c.elementBytes);
  std::vector<uint8_t> expected(outputBytes);
  int64_t index = 0;
  for (int64_t i0 = 0; i0 < c.extents[0]; ++i0)
    for (int64_t i1 = 0; i1 < c.extents[1]; ++i1)
      for (int64_t i2 = 0; i2 < c.extents[2]; ++i2)
        for (int64_t i3 = 0; i3 < c.extents[3]; ++i3, ++index) {
          const int64_t at = c.offset + i0 * c.strides[0] +
                             i1 * c.strides[1] + i2 * c.strides[2] +
                             i3 * c.strides[3];
          std::memcpy(&expected[static_cast<size_t>(index * c.elementBytes)],
                      &source[static_cast<size_t>(at * c.elementBytes)],
                      static_cast<size_t>(c.elementBytes));
        }
  DeviceBuffer dSource(sourceBytes), dOutput(outputBytes);
  std::vector<uint8_t> output(outputBytes);
  if (!hipdnn_ep::test::checkHip(hipMemcpy(dSource.get(), source.data(),
                                           sourceBytes, hipMemcpyHostToDevice),
                                 "H2D", kTestName))
    return false;
  const int status =
      hip_strided_gather(nullptr, dOutput.get(), dSource.get(), c.elementBytes,
                         c.extents, c.offset, c.strides);
  const bool copied =
      status == 0 &&
      hipdnn_ep::test::checkHip(hipDeviceSynchronize(), "sync", kTestName) &&
      hipdnn_ep::test::checkHip(hipMemcpy(output.data(), dOutput.get(),
                                          outputBytes, hipMemcpyDeviceToHost),
                                "D2H", kTestName);
  const bool passed = copied && output == expected;
  std::printf("  %s %s\n", passed ? "ok  " : "FAIL", c.name);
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
      // [1, windows 3, channels 2, columns 4] of rows of 8 columns, window w
      // columns 1 + w to 4 + w: columns and windows both step by one.
      {"overlapping windows", 4, {1, 3, 2, 4}, 1, {0, 1, 8, 1}, 16},
      // A [5, 7] matrix read transposed.
      {"transposed", 4, {1, 1, 7, 5}, 0, {0, 0, 1, 7}, 35},
      // Rows 2 to 4 of a [10, 6] buffer, every other column.
      {"offset, every other column", 2, {1, 1, 3, 3}, 12, {0, 0, 6, 2}, 60},
      {"8-byte elements", 8, {2, 1, 2, 2}, 3, {10, 0, 4, 1}, 30},
      {"nothing", 4, {1, 0, 2, 2}, 0, {0, 0, 2, 1}, 4},
  };
  std::printf("%s:\n", kTestName);
  bool passed = true;
  for (const Case &c : cases)
    passed = run(c) && passed;
  return passed ? 0 : 1;
}
