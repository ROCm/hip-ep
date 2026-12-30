/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- set_rows_test.hip - rows written into a state, rotated first ------===//
//
// hip_ggml_set_rows against the host's: F32 rows into f16 and f32 states at
// i64 and i32 indices, unrotated and rotated as hip.rope rotates (adjacent
// pairs and pairs half the rotation apart, a rotation shorter than the
// head), each head RMS-normalized first or not, an index out of range
// writing nothing, rows the state's other rows keep around, and rows written
// into columns of wider state rows (a part of a concatenated row); and
// hip_ggml_head_norm_rope's F32 rows, scaled, read from wider rows too (each
// head a part of its share of a projection's row) and written into wider
// rows (each head a part of a concatenated row, the rest kept).
//
//===----------------------------------------------------------------------===//

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using hipdnn_ep::test::checkHip;
using hipdnn_ep::test::DeviceBuffer;

constexpr char kTestName[] = "set_rows_test";

struct Case {
  const char *name;
  int stateBytes;
  int indexBytes;
  int64_t tokens, heads, headWidth, capacity;
  int64_t rotary; // 0: unrotated
  int interleaved;
  bool normed = false;
  bool dense = false; // hip_ggml_head_norm_rope, rows in order, scaled
  // State columns before and after the rows' (set rows only), or each head's
  // columns before and after it in the rows read (head_norm_rope only).
  int64_t leading = 0, trailing = 0;
  // Each head's output columns before and after it (head_norm_rope only).
  int64_t outLeading = 0, outTrailing = 0;
};

constexpr float kEpsilon = 1e-6f;
constexpr float kScale = 0.5f;

float rounded(float value, int stateBytes) {
  return stateBytes == 2 ? __half2float(__float2half(value)) : value;
}

bool run(const Case &c) {
  const int64_t width = c.heads * c.headWidth;
  // A dense case's output head: its share of a row and its first column.
  const int64_t outShare = c.outLeading + c.headWidth + c.outTrailing;
  const int64_t stateWidth =
      c.dense ? c.heads * outShare : c.leading + width + c.trailing;
  // The rows read: a head's share of a row its columns and the ones around
  // them (dense rows, read from wider ones).
  const int64_t share = c.dense ? c.leading + c.headWidth + c.trailing
                                : c.headWidth;
  const int64_t rowsWidth = c.heads * share;
  std::vector<float> read(static_cast<size_t>(c.tokens * rowsWidth));
  for (size_t i = 0; i < read.size(); ++i)
    read[i] = std::sin(0.37f * static_cast<float>(i)) * 3.0f;
  // The rows the transform takes, [tokens, width].
  std::vector<float> rows(static_cast<size_t>(c.tokens * width));
  for (int64_t t = 0; t < c.tokens; ++t)
    for (int64_t h = 0; h < c.heads; ++h)
      for (int64_t d = 0; d < c.headWidth; ++d)
        rows[(t * c.heads + h) * c.headWidth + d] =
            read[t * rowsWidth + h * share + (c.dense ? c.leading : 0) + d];
  const int64_t half = c.rotary / 2;
  std::vector<float> cos(static_cast<size_t>(c.tokens * (half ? half : 1)));
  std::vector<float> sin(cos.size());
  for (int64_t t = 0; t < c.tokens; ++t)
    for (int64_t p = 0; p < half; ++p) {
      const float angle = 0.5f * static_cast<float>(t + 1) /
                          std::pow(10.0f, static_cast<float>(p) / half);
      cos[t * half + p] = std::cos(angle);
      sin[t * half + p] = std::sin(angle);
    }
  // Token t to slot capacity - 1 - 2t; the last token's index is out of
  // range. Dense rows go in order.
  std::vector<int64_t> slots(static_cast<size_t>(c.tokens));
  for (int64_t t = 0; t < c.tokens; ++t)
    slots[t] = c.dense ? t
               : t + 1 == c.tokens ? c.capacity
                                   : c.capacity - 1 - 2 * t;
  std::vector<float> weight(static_cast<size_t>(c.headWidth));
  for (int64_t d = 0; d < c.headWidth; ++d)
    weight[d] = 0.5f + 0.01f * static_cast<float>(d);
  const float scale = c.dense ? kScale : 1.0f;

  // The state starts as values the write must leave where it does not write.
  std::vector<float> expected(static_cast<size_t>(c.capacity * stateWidth));
  for (size_t i = 0; i < expected.size(); ++i)
    expected[i] = rounded(-1.0f - static_cast<float>(i % 7), c.stateBytes);
  std::vector<float> initial = expected;
  for (int64_t t = 0; t < c.tokens; ++t) {
    if (slots[t] < 0 || slots[t] >= c.capacity)
      continue;
    for (int64_t h = 0; h < c.heads; ++h) {
      std::vector<float> x(&rows[(t * c.heads + h) * c.headWidth],
                           &rows[(t * c.heads + h + 1) * c.headWidth]);
      if (c.normed) {
        double squares = 0.0;
        for (float v : x)
          squares += double(v) * v;
        const float inverse = 1.0f / std::sqrt(static_cast<float>(
                                         squares / c.headWidth) +
                                     kEpsilon);
        for (int64_t d = 0; d < c.headWidth; ++d)
          x[d] = x[d] * inverse * weight[d];
      }
      float *y = &expected[slots[t] * stateWidth +
                           (c.dense ? h * outShare + c.outLeading
                                    : c.leading + h * c.headWidth)];
      for (int64_t d = 0; d < c.headWidth; ++d)
        y[d] = rounded(x[d] * scale, c.stateBytes);
      for (int64_t p = 0; p < half; ++p) {
        const int64_t i0 = c.interleaved ? 2 * p : p;
        const int64_t i1 = c.interleaved ? 2 * p + 1 : p + half;
        const float co = cos[t * half + p], si = sin[t * half + p];
        y[i0] = rounded((x[i0] * co - x[i1] * si) * scale, c.stateBytes);
        y[i1] = rounded((x[i0] * si + x[i1] * co) * scale, c.stateBytes);
      }
    }
  }

  std::vector<uint8_t> state(static_cast<size_t>(c.capacity * stateWidth) *
                             c.stateBytes);
  for (size_t i = 0; i < initial.size(); ++i) {
    if (c.stateBytes == 2) {
      const __half value = __float2half(initial[i]);
      std::memcpy(&state[i * 2], &value, 2);
    } else {
      std::memcpy(&state[i * 4], &initial[i], 4);
    }
  }
  std::vector<uint8_t> indices(static_cast<size_t>(c.tokens) * c.indexBytes);
  for (int64_t t = 0; t < c.tokens; ++t) {
    if (c.indexBytes == 8) {
      std::memcpy(&indices[t * 8], &slots[t], 8);
    } else {
      const int32_t slot = static_cast<int32_t>(slots[t]);
      std::memcpy(&indices[t * 4], &slot, 4);
    }
  }
  DeviceBuffer dRows(read.size() * 4), dCos(cos.size() * 4),
      dSin(sin.size() * 4), dIndices(indices.size()), dState(state.size()),
      dWeight(weight.size() * 4);
  if (!checkHip(hipMemcpy(dRows.get(), read.data(), read.size() * 4,
                          hipMemcpyHostToDevice), "H2D", kTestName) ||
      !checkHip(hipMemcpy(dCos.get(), cos.data(), cos.size() * 4,
                          hipMemcpyHostToDevice), "H2D", kTestName) ||
      !checkHip(hipMemcpy(dSin.get(), sin.data(), sin.size() * 4,
                          hipMemcpyHostToDevice), "H2D", kTestName) ||
      !checkHip(hipMemcpy(dIndices.get(), indices.data(), indices.size(),
                          hipMemcpyHostToDevice), "H2D", kTestName) ||
      !checkHip(hipMemcpy(dState.get(), state.data(), state.size(),
                          hipMemcpyHostToDevice), "H2D", kTestName) ||
      !checkHip(hipMemcpy(dWeight.get(), weight.data(), weight.size() * 4,
                          hipMemcpyHostToDevice), "H2D", kTestName))
    return false;
  const bool rotated = c.rotary > 0;
  const auto *cosArgument =
      rotated ? static_cast<const float *>(dCos.get()) : nullptr;
  const auto *sinArgument =
      rotated ? static_cast<const float *>(dSin.get()) : nullptr;
  const auto *normArgument =
      c.normed ? static_cast<const float *>(dWeight.get()) : nullptr;
  const int status =
      c.dense
          ? hip_ggml_head_norm_rope(
                nullptr, static_cast<const float *>(dRows.get()), cosArgument,
                sinArgument, normArgument, c.headWidth, kEpsilon, kScale,
                static_cast<float *>(dState.get()), c.tokens, width,
                c.interleaved, rotated ? c.heads : 1, c.rotary, rowsWidth,
                c.leading, stateWidth, c.outLeading)
          : hip_ggml_set_rows(
                nullptr, static_cast<const float *>(dRows.get()),
                dIndices.get(), c.indexBytes, cosArgument, sinArgument,
                normArgument, c.headWidth, kEpsilon, dState.get(),
                c.stateBytes, c.tokens, width, c.capacity, c.interleaved,
                rotated ? c.heads : 1, c.rotary, stateWidth, c.leading);
  if (status != 0 || !checkHip(hipDeviceSynchronize(), "sync", kTestName) ||
      !checkHip(hipMemcpy(state.data(), dState.get(), state.size(),
                          hipMemcpyDeviceToHost), "D2H", kTestName)) {
    std::printf("  FAIL %s (did not run)\n", c.name);
    return false;
  }
  double worst = 0.0;
  for (size_t i = 0; i < expected.size(); ++i) {
    float actual;
    if (c.stateBytes == 2) {
      __half value;
      std::memcpy(&value, &state[i * 2], 2);
      actual = __half2float(value);
    } else {
      std::memcpy(&actual, &state[i * 4], 4);
    }
    // One f16 rounding step apart at most: the device's products may round
    // differently.
    const double tolerance = c.stateBytes == 2 ? 4e-3 : 1e-5;
    worst = std::max(worst, std::fabs(actual - expected[i]) /
                                std::max(1.0, std::fabs(double(expected[i]))) /
                                tolerance);
  }
  const bool passed = worst <= 1.0;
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
      !checkHip(hipSetDevice(device), "hipSetDevice", kTestName))
    return 1;
  const Case cases[] = {
      {"f16 state, i64 indices", 2, 8, 5, 4, 64, 16, 0, 0},
      {"f32 state, i32 indices", 4, 4, 3, 2, 6, 9, 0, 0},
      {"odd width", 2, 8, 3, 1, 7, 8, 0, 0},
      // A recurrent state's row: many blocks a row.
      {"long state row", 4, 8, 3, 1, 70001, 4, 0, 0},
      {"rotated, pairs half apart", 2, 8, 4, 8, 128, 16, 128, 0},
      {"rotated, adjacent pairs", 2, 8, 4, 8, 128, 16, 128, 1},
      {"rotated in part, pairs half apart", 4, 4, 3, 2, 64, 8, 32, 0},
      {"rotated in part, adjacent pairs", 2, 4, 3, 2, 64, 8, 16, 1},
      {"normalized heads", 2, 8, 4, 4, 256, 16, 0, 0, true},
      {"normalized and rotated heads", 2, 8, 4, 4, 128, 16, 128, 0, true},
      {"normalized, rotated in part", 4, 8, 3, 2, 64, 8, 32, 1, true},
      {"query rows: rotated, scaled", 4, 8, 3, 8, 128, 3, 128, 0, false,
       true},
      {"query rows: normalized, rotated, scaled", 4, 8, 5, 8, 256, 5, 256, 1,
       true, true},
      {"query rows: normalized, scaled", 4, 8, 2, 16, 64, 2, 0, 0, true, true},
      // A latent key's row: its normalized part, then its rotated part.
      {"normalized, a row's leading columns", 2, 8, 4, 1, 512, 16, 0, 0, true,
       false, 0, 64},
      {"rotated, a row's trailing columns", 2, 8, 4, 1, 64, 16, 64, 1, false,
       false, 512, 0},
      {"columns inside a row", 4, 4, 3, 2, 32, 8, 0, 0, false, false, 8, 24},
      // A latent query's rotated parts, each the last of its head's share of
      // the projection's row.
      {"query rows read from wider rows: rotated", 4, 8, 3, 4, 64, 3, 64, 1,
       false, true, 192, 0},
      {"query rows read from wider rows: normalized", 4, 8, 2, 2, 32, 2, 0, 0,
       true, true, 8, 24},
      // A latent query's rotated parts, read from the projection's rows and
      // written after each head's latent product in the concatenated rows.
      {"query rows into wider rows: rotated", 4, 8, 3, 4, 64, 3, 64, 1,
       false, true, 192, 0, 512, 0},
      {"query rows into wider rows: inside a head", 4, 8, 2, 2, 16, 2, 16, 0,
       false, true, 0, 0, 8, 8},
  };
  std::printf("%s:\n", kTestName);
  bool passed = true;
  for (const Case &c : cases)
    passed = run(c) && passed;
  return passed ? 0 : 1;
}
