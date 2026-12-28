/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- kquant_get_rows_test.hip - rows of a packed table on the GPU ------===//
//
// hip_kquant_get_rows against the host's decode of the same blocks: Q4_K, Q5_K
// and Q6_K (the kernel's own decoders, against ggml's dequantize_row_*), Q8_0
// and Q4_1 (through the group view, the latter with its minimum), rows chosen
// in any order and more than once; and an index out of range, which sets the
// error flag.
//
//===----------------------------------------------------------------------===//

#include "HipTestSupport.h"
#include "KQuantTestSupport.h"
#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using hipdnn_ep::test::DeviceBuffer;

constexpr char kTestName[] = "kquant_get_rows_test";
constexpr int64_t kRows = 12;
constexpr int64_t kWidth = 512;

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

float halfToFloat(uint16_t bits) {
  _Float16 value;
  std::memcpy(&value, &bits, sizeof(bits));
  return static_cast<float>(value);
}

uint32_t nextRandom(uint32_t &state) {
  state = state * 1664525u + 1013904223u;
  return state >> 8;
}

/// A table's bytes and its values as the host decodes them.
struct Table {
  std::vector<uint8_t> bytes;
  std::vector<float> values;
};

template <typename Block> Table pack(const std::vector<Block> &blocks) {
  Table table;
  table.bytes.resize(blocks.size() * sizeof(Block));
  std::memcpy(table.bytes.data(), blocks.data(), table.bytes.size());
  return table;
}

Table makeTable(int format) {
  using namespace hipdnn_ep::test::kquant;
  const int64_t superBlocks = kRows * kWidth / 256;
  Table table;
  if (format == HIP_KQUANT_FORMAT_Q4_K) {
    auto blocks = makeKQuantWeights<Q4KBlock>(superBlocks, 3);
    table = pack(blocks);
    table.values.resize(static_cast<size_t>(kRows * kWidth));
    hip::kquant::dequantizeQ4K(blocks.data(), blocks.size(),
                               table.values.data());
  } else if (format == HIP_KQUANT_FORMAT_Q5_K) {
    auto blocks = makeKQuantWeights<Q5KBlock>(superBlocks, 5);
    table = pack(blocks);
    table.values.resize(static_cast<size_t>(kRows * kWidth));
    hip::kquant::dequantizeQ5K(blocks.data(), blocks.size(),
                               table.values.data());
  } else if (format == HIP_KQUANT_FORMAT_Q6_K) {
    auto blocks = makeKQuantWeights<Q6KBlock>(superBlocks, 7);
    table = pack(blocks);
    table.values.resize(static_cast<size_t>(kRows * kWidth));
    hip::kquant::dequantizeQ6K(blocks.data(), blocks.size(),
                               table.values.data());
  } else if (format == HIP_KQUANT_FORMAT_Q8_0) {
    uint32_t state = 11;
    std::vector<hip_kquant_q8_0_block_t> blocks(
        static_cast<size_t>(kRows * kWidth / 32));
    for (size_t b = 0; b < blocks.size(); ++b) {
      blocks[b].d = floatToHalfBits(0.002f + 0.0001f * (nextRandom(state) % 50));
      for (int i = 0; i < 32; ++i) {
        blocks[b].qs[i] = static_cast<int8_t>(nextRandom(state) % 255 - 127);
        table.values.push_back(halfToFloat(blocks[b].d) * blocks[b].qs[i]);
      }
    }
    const std::vector<float> values = std::move(table.values);
    table = pack(blocks);
    table.values = values;
  } else {
    uint32_t state = 13;
    std::vector<hip_kquant_q4_1_block_t> blocks(
        static_cast<size_t>(kRows * kWidth / 32));
    for (size_t b = 0; b < blocks.size(); ++b) {
      blocks[b].d = floatToHalfBits(0.02f + 0.001f * (nextRandom(state) % 50));
      blocks[b].m = floatToHalfBits(-0.1f + 0.01f * (nextRandom(state) % 20));
      std::vector<float> values(32);
      for (int i = 0; i < 16; ++i) {
        blocks[b].qs[i] = static_cast<uint8_t>(nextRandom(state));
        const float d = halfToFloat(blocks[b].d);
        const float m = halfToFloat(blocks[b].m);
        values[i] = d * (blocks[b].qs[i] & 0x0f) + m;
        values[16 + i] = d * (blocks[b].qs[i] >> 4) + m;
      }
      table.values.insert(table.values.end(), values.begin(), values.end());
    }
    const std::vector<float> values = std::move(table.values);
    table = pack(blocks);
    table.values = values;
  }
  return table;
}

bool runFormat(const char *name, int format) {
  const Table table = makeTable(format);
  // Rows in any order, one twice.
  const std::vector<int32_t> indices = {11, 0, 5, 5, 7, 2, 10};
  const size_t outputs = indices.size() * kWidth;
  DeviceBuffer dTable(table.bytes.size()), dIndices(indices.size() * 4),
      dOutput(outputs * 4), dFlag(sizeof(int));
  const int zero = 0;
  if (!checkHip(hipMemcpy(dTable.get(), table.bytes.data(), table.bytes.size(),
                          hipMemcpyHostToDevice),
                "H2D") ||
      !checkHip(hipMemcpy(dIndices.get(), indices.data(), indices.size() * 4,
                          hipMemcpyHostToDevice),
                "H2D") ||
      !checkHip(hipMemcpy(dFlag.get(), &zero, sizeof(int),
                          hipMemcpyHostToDevice),
                "H2D"))
    return false;
  const int status = hip_kquant_get_rows(
      nullptr, dTable.get(), static_cast<const int32_t *>(dIndices.get()),
      static_cast<float *>(dOutput.get()), static_cast<int64_t>(indices.size()),
      kRows, kWidth, format, static_cast<int *>(dFlag.get()));
  std::vector<float> output(outputs);
  int flag = 1;
  if (status != 0 || !checkHip(hipDeviceSynchronize(), "sync") ||
      !checkHip(hipMemcpy(output.data(), dOutput.get(), outputs * 4,
                          hipMemcpyDeviceToHost),
                "D2H") ||
      !checkHip(hipMemcpy(&flag, dFlag.get(), sizeof(int),
                          hipMemcpyDeviceToHost),
                "D2H")) {
    std::printf("  FAIL %s: the kernel failed (%d)\n", name, status);
    return false;
  }
  double error = 0.0;
  for (size_t r = 0; r < indices.size(); ++r)
    for (int64_t i = 0; i < kWidth; ++i) {
      const float expected =
          table.values[static_cast<size_t>(indices[r] * kWidth + i)];
      error = std::max(error,
                       static_cast<double>(std::abs(output[r * kWidth + i] -
                                                    expected)) /
                           (std::abs(expected) + 1e-3));
    }
  const bool passed = error < 1e-6 && flag == 0;
  std::printf("  %s %s: relative error %.2e, flag %d\n",
              passed ? "ok  " : "FAIL", name, error, flag);
  return passed;
}

/// An index past the table: NaNs where its row would be, and the flag.
bool outOfRange() {
  const Table table = makeTable(HIP_KQUANT_FORMAT_Q8_0);
  const std::vector<int32_t> indices = {1, kRows};
  DeviceBuffer dTable(table.bytes.size()), dIndices(indices.size() * 4),
      dOutput(indices.size() * kWidth * 4), dFlag(sizeof(int));
  const int zero = 0;
  if (!checkHip(hipMemcpy(dTable.get(), table.bytes.data(), table.bytes.size(),
                          hipMemcpyHostToDevice),
                "H2D") ||
      !checkHip(hipMemcpy(dIndices.get(), indices.data(), indices.size() * 4,
                          hipMemcpyHostToDevice),
                "H2D") ||
      !checkHip(hipMemcpy(dFlag.get(), &zero, sizeof(int),
                          hipMemcpyHostToDevice),
                "H2D"))
    return false;
  const int status = hip_kquant_get_rows(
      nullptr, dTable.get(), static_cast<const int32_t *>(dIndices.get()),
      static_cast<float *>(dOutput.get()), 2, kRows, kWidth,
      HIP_KQUANT_FORMAT_Q8_0, static_cast<int *>(dFlag.get()));
  std::vector<float> output(indices.size() * kWidth);
  int flag = 0;
  if (status != 0 || !checkHip(hipDeviceSynchronize(), "sync") ||
      !checkHip(hipMemcpy(output.data(), dOutput.get(), output.size() * 4,
                          hipMemcpyDeviceToHost),
                "D2H") ||
      !checkHip(hipMemcpy(&flag, dFlag.get(), sizeof(int),
                          hipMemcpyDeviceToHost),
                "D2H"))
    return false;
  const bool passed = flag == -1 && std::isnan(output[kWidth]) &&
                      !std::isnan(output[0]);
  std::printf("  %s an index out of range: flag %d\n",
              passed ? "ok  " : "FAIL", flag);
  return passed;
}

} // namespace

int main() {
  const int device = hipdnn_ep::test::findGfx1151Device(kTestName);
  if (device == -1) {
    std::printf("%s: no gfx1151 device, skipped\n", kTestName);
    return 77;
  }
  if (device < 0 || !checkHip(hipSetDevice(device), "hipSetDevice"))
    return 1;
  std::printf("%s:\n", kTestName);
  bool passed = true;
  passed = runFormat("q4_k", HIP_KQUANT_FORMAT_Q4_K) && passed;
  passed = runFormat("q5_k", HIP_KQUANT_FORMAT_Q5_K) && passed;
  passed = runFormat("q6_k", HIP_KQUANT_FORMAT_Q6_K) && passed;
  passed = runFormat("q8_0", HIP_KQUANT_FORMAT_Q8_0) && passed;
  passed = runFormat("q4_1", HIP_KQUANT_FORMAT_Q4_1) && passed;
  passed = outOfRange() && passed;
  return passed ? 0 : 1;
}
