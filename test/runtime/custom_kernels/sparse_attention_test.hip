/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- sparse_attention_test.hip - A sparse attention's GGML kernels -----===//
//
// hip_lightning_indexer, hip_select_top_k and hip_top_k_mask against host
// references: the indexer's scores sum_h w[t, h] * max(q[t, h] . k[n], 0) +
// mask[t or 0, n] for a decode step's few tokens, a prompt's tile kernel and
// (f16 keys of 128 values) its WMMA kernel, f16 and f32 keys and masks; each
// row's k largest (with ties: every larger one in index order, then the equal ones of the
// lowest indices, the same every run); and the mask that keeps the picks' cells -
// plain picks, picks of blocks, picks dropped by a score of minus infinity or
// outside the picks, extra cells. And the calls they refuse.
//
//===----------------------------------------------------------------------===//

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr char kTestName[] = "sparse_attention_test";
using hipdnn_ep::test::DeviceBuffer;

bool checkHip(hipError_t error, const char *operation) {
  return hipdnn_ep::test::checkHip(error, operation, kTestName);
}

uint16_t toHalf(float value) {
  const __half_raw raw = static_cast<__half_raw>(__float2half(value));
  return raw.x;
}

float fromHalf(uint16_t bits) {
  __half_raw raw;
  raw.x = bits;
  return __half2float(__half(raw));
}

template <typename T>
bool upload(DeviceBuffer &buffer, const std::vector<T> &values) {
  return buffer.get() &&
         checkHip(hipMemcpy(buffer.get(), values.data(),
                            values.size() * sizeof(T), hipMemcpyHostToDevice),
                  "H2D");
}

template <typename T>
bool download(std::vector<T> &values, const DeviceBuffer &buffer) {
  return checkHip(hipMemcpy(values.data(), buffer.get(),
                            values.size() * sizeof(T), hipMemcpyDeviceToHost),
                  "D2H");
}

/// Keys and masks in f16 (`halfKey`, `halfMask`) or f32; the reference reads
/// the values as stored.
bool runIndexer(hipStream_t stream, int64_t tokens, int64_t heads,
                int64_t width, int64_t keys, bool oneMaskRow, bool halfKey,
                bool halfMask, const char *name) {
  const int64_t maskRows = oneMaskRow ? 1 : tokens;
  std::vector<float> q(static_cast<size_t>(tokens * heads * width));
  std::vector<float> k(static_cast<size_t>(keys * width));
  std::vector<float> weights(static_cast<size_t>(tokens * heads));
  std::vector<float> mask(static_cast<size_t>(maskRows * keys));
  for (size_t i = 0; i < q.size(); ++i)
    q[i] = 0.5f * std::sin(0.031f * static_cast<float>(i) + 0.2f);
  for (size_t i = 0; i < k.size(); ++i)
    k[i] = 0.5f * std::cos(0.017f * static_cast<float>(i) + 0.7f);
  for (size_t i = 0; i < weights.size(); ++i)
    weights[i] = 0.25f + 0.01f * static_cast<float>(i % 13);
  for (size_t i = 0; i < mask.size(); ++i)
    mask[i] = i % 5 == 3 ? -std::numeric_limits<float>::infinity() : 0.0f;
  std::vector<uint16_t> kHalf(k.size()), maskHalf(mask.size());
  for (size_t i = 0; i < k.size(); ++i) {
    kHalf[i] = toHalf(k[i]);
    if (halfKey)
      k[i] = fromHalf(kHalf[i]);
  }
  for (size_t i = 0; i < mask.size(); ++i)
    maskHalf[i] = toHalf(mask[i]);

  std::vector<double> expected(static_cast<size_t>(tokens * keys));
  double largest = 0.0;
  for (int64_t t = 0; t < tokens; ++t)
    for (int64_t n = 0; n < keys; ++n) {
      double sum = 0.0;
      for (int64_t h = 0; h < heads; ++h) {
        double dot = 0.0;
        for (int64_t d = 0; d < width; ++d)
          dot += static_cast<double>(q[(t * heads + h) * width + d]) *
                 k[n * width + d];
        sum += weights[t * heads + h] * std::max(dot, 0.0);
      }
      largest = std::max(largest, std::fabs(sum));
      sum += mask[(oneMaskRow ? 0 : t) * keys + n];
      expected[t * keys + n] = sum;
    }

  DeviceBuffer dQ(q.size() * 4), dK(k.size() * (halfKey ? 2 : 4)),
      dWeights(weights.size() * 4), dMask(mask.size() * (halfMask ? 2 : 4)),
      dOutput(expected.size() * 4);
  if (!upload(dQ, q) || !upload(dWeights, weights) ||
      !(halfKey ? upload(dK, kHalf) : upload(dK, k)) ||
      !(halfMask ? upload(dMask, maskHalf) : upload(dMask, mask)))
    return false;
  if (hip_lightning_indexer(stream, static_cast<const float *>(dQ.get()),
                            dK.get(), static_cast<const float *>(dWeights.get()),
                            dMask.get(), static_cast<float *>(dOutput.get()),
                            tokens, heads, width, keys, maskRows,
                            halfKey ? 2 : 4, halfMask ? 2 : 4) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "indexer sync"))
    return false;
  std::vector<float> output(expected.size());
  if (!download(output, dOutput))
    return false;
  // A WMMA product rounds q to f16 too: a tolerance of f16's precision.
  const double tolerance = 2.0e-3 * std::max(largest, 1.0);
  for (size_t i = 0; i < output.size(); ++i) {
    const bool bothMasked = std::isinf(expected[i]) && std::isinf(output[i]) &&
                            output[i] < 0.0f;
    if (!bothMasked && !(std::fabs(output[i] - expected[i]) <= tolerance)) {
      std::printf("  %-48s FAILED (score %zu: %g, expected %g)\n", name, i,
                  output[i], expected[i]);
      return false;
    }
  }
  std::printf("  %-48s passed\n", name);
  return true;
}

bool runSelect(hipStream_t stream, int64_t rows, int64_t n, int64_t k,
               const char *name) {
  std::vector<float> input(static_cast<size_t>(rows * n));
  for (size_t i = 0; i < input.size(); ++i)
    input[i] = std::sin(0.73f * static_cast<float>(i) + 0.11f) *
               static_cast<float>(1 + i % 17);
  DeviceBuffer dInput(input.size() * 4), dOutput(static_cast<size_t>(rows * k) * 4);
  if (!upload(dInput, input) ||
      hip_select_top_k(stream, static_cast<const float *>(dInput.get()),
                       static_cast<int32_t *>(dOutput.get()), rows, n, k) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "select sync"))
    return false;
  std::vector<int32_t> output(static_cast<size_t>(rows * k));
  if (!download(output, dOutput))
    return false;
  for (int64_t r = 0; r < rows; ++r) {
    const float *row = input.data() + r * n;
    std::vector<float> sorted(row, row + n);
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());
    const float kth = sorted[static_cast<size_t>(k - 1)];
    std::vector<int32_t> picks(output.begin() + r * k,
                               output.begin() + (r + 1) * k);
    std::sort(picks.begin(), picks.end());
    const bool distinct =
        std::adjacent_find(picks.begin(), picks.end()) == picks.end();
    const bool large = std::all_of(picks.begin(), picks.end(), [&](int32_t p) {
      return p >= 0 && p < n && row[p] >= kth;
    });
    if (!distinct || !large) {
      std::printf("  %-48s FAILED (row %lld)\n", name,
                  static_cast<long long>(r));
      return false;
    }
  }
  std::printf("  %-48s passed\n", name);
  return true;
}

/// The host's view of the kernel's order: an F32's bits ordered as the values
/// are, so -0 sorts below +0 and the tie rule is on identical keys.
uint32_t orderedKey(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, 4);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

/// hip_select_top_k on `input` (rows of n) four times: every run must give the
/// same picks, and they must be exactly every larger element in index order,
/// then the equal ones of the lowest indices.
bool runSelectExact(hipStream_t stream, const std::vector<float> &input,
                    int64_t rows, int64_t n, int64_t k, const char *name) {
  DeviceBuffer dInput(input.size() * 4), dOutput(static_cast<size_t>(rows * k) * 4);
  if (!upload(dInput, input))
    return false;
  std::vector<int32_t> first;
  for (int repeat = 0; repeat < 4; ++repeat) {
    if (hip_select_top_k(stream, static_cast<const float *>(dInput.get()),
                         static_cast<int32_t *>(dOutput.get()), rows, n, k) != 0 ||
        !checkHip(hipStreamSynchronize(stream), "select ties sync"))
      return false;
    std::vector<int32_t> output(static_cast<size_t>(rows * k));
    if (!download(output, dOutput))
      return false;
    if (repeat == 0)
      first = output;
    else if (output != first) {
      std::printf("  %-48s FAILED (run %d differs)\n", name, repeat);
      return false;
    }
  }
  for (int64_t r = 0; r < rows; ++r) {
    const float *row = input.data() + r * n;
    std::vector<uint32_t> keys(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
      keys[static_cast<size_t>(i)] = orderedKey(row[i]);
    std::vector<uint32_t> sorted(keys);
    std::sort(sorted.begin(), sorted.end(), std::greater<uint32_t>());
    const uint32_t kth = sorted[static_cast<size_t>(k - 1)];
    std::vector<int32_t> want;
    for (int64_t i = 0; i < n; ++i)
      if (keys[static_cast<size_t>(i)] > kth)
        want.push_back(static_cast<int32_t>(i));
    for (int64_t i = 0; i < n && static_cast<int64_t>(want.size()) < k; ++i)
      if (keys[static_cast<size_t>(i)] == kth)
        want.push_back(static_cast<int32_t>(i));
    if (!std::equal(want.begin(), want.end(), first.begin() + r * k)) {
      std::printf("  %-48s FAILED (row %lld)\n", name,
                  static_cast<long long>(r));
      return false;
    }
  }
  std::printf("  %-48s passed\n", name);
  return true;
}

/// Rows with many ties at the k-th value (a few distinct values).
bool runSelectTies(hipStream_t stream, int64_t rows, int64_t n, int64_t k,
                   const char *name) {
  std::vector<float> input(static_cast<size_t>(rows * n));
  for (size_t i = 0; i < input.size(); ++i)
    input[i] = std::floor(4.0f * std::sin(0.37f * static_cast<float>(i)));
  return runSelectExact(stream, input, rows, n, k, name);
}

/// Boundary rows, each checked against the exact rule:
///  - a partial last tile that must supply picks: n = 300, the larger values
///    and the tie quota both reach into elements 256..299;
///  - every element equal (the quota spans whole tiles), k = 1 and k = n;
///  - masked rows: ties at minus infinity, and -0 against +0 (ordered keys).
bool runSelectBoundaries(hipStream_t stream) {
  const float inf = std::numeric_limits<float>::infinity();
  bool passed = true;
  {  // n = 300, k = 7: larger 5.0 at 10, 260, 299; ties 1.0 at 5, 256, 270, 280, 290
    std::vector<float> row(300, 0.0f);
    for (int i : {10, 260, 299})
      row[static_cast<size_t>(i)] = 5.0f;
    for (int i : {5, 256, 270, 280, 290})
      row[static_cast<size_t>(i)] = 1.0f;
    passed &= runSelectExact(stream, row, 1, 300, 7, "select: picks from a partial tile");
  }
  {
    std::vector<float> row(513, 2.0f);
    passed &= runSelectExact(stream, row, 1, 513, 257, "select: all equal, 257 of 513");
  }
  {
    std::vector<float> row(257);
    for (size_t i = 0; i < row.size(); ++i)
      row[i] = static_cast<float>(i % 3);
    passed &= runSelectExact(stream, row, 1, 257, 1, "select: ties, k = 1");
  }
  {
    std::vector<float> row(300);
    for (size_t i = 0; i < row.size(); ++i)
      row[i] = std::floor(3.0f * std::cos(0.11f * static_cast<float>(i)));
    passed &= runSelectExact(stream, row, 1, 300, 300, "select: k = n");
  }
  {  // masked scores: 4 finite values, the rest minus infinity; k reaches into the ties
    std::vector<float> row(600, -inf);
    for (int i : {3, 299, 400, 512})
      row[static_cast<size_t>(i)] = 1.0f;
    passed &= runSelectExact(stream, row, 1, 600, 64, "select: ties at minus infinity");
  }
  {  // distinct scores, shuffled over three tiles: the picks in index order, with
     // the k-th largest (99.0 at index 7) before larger ones at higher indices
    std::vector<float> row(700);
    for (size_t i = 0; i < row.size(); ++i)
      row[i] = static_cast<float>((i * 389) % 700) * 0.1f;
    row[7] = 99.0f;
    for (int i : {300, 512, 699})
      row[static_cast<size_t>(i)] = 100.0f + static_cast<float>(i);
    passed &= runSelectExact(stream, row, 1, 700, 4, "select: distinct, k-th before larger");
    passed &= runSelectExact(stream, row, 1, 700, 37, "select: distinct, 37 of 700");
  }
  {  // NaN and infinity keys: +NaN above +inf, -NaN below -inf
    std::vector<float> row = {1.0f, -std::numeric_limits<float>::quiet_NaN(), inf, 2.0f,
                              std::numeric_limits<float>::quiet_NaN(), -inf, 0.5f};
    passed &= runSelectExact(stream, row, 1, 7, 3, "select: NaN and infinity keys");
    passed &= runSelectExact(stream, row, 1, 7, 1, "select: +NaN above +infinity");
    passed &= runSelectExact(stream, row, 1, 7, 6, "select: -NaN below -infinity");
    // two positive NaN payloads: the larger payload ranks higher
    uint32_t bitsA = 0x7fc00001u, bitsB = 0x7fc00002u;
    std::vector<float> payloads(4, 1.0f);
    std::memcpy(&payloads[1], &bitsA, 4);
    std::memcpy(&payloads[3], &bitsB, 4);
    passed &= runSelectExact(stream, payloads, 1, 4, 1, "select: NaN payloads distinct");
  }
  {  // -0 sorts below +0: k = 1 picks the +0 at index 1
    std::vector<float> row = {-0.0f, 0.0f, -1.0f};
    passed &= runSelectExact(stream, row, 1, 3, 1, "select: -0 below +0");
  }
  return passed;
}

/// Picks of plain cells or of blocks of `members` cells; with `score` a pick
/// whose score is minus infinity keeps nothing; extra cells kept too.
bool runMask(hipStream_t stream, bool withBlocks, bool withScore,
             bool withExtra, const char *name) {
  constexpr int64_t kRows = 3, kCells = 40, kPicks = 4, kMembers = 3;
  const int64_t pickCount = withBlocks ? 10 : kCells;
  std::vector<float> mask(static_cast<size_t>(kCells));
  for (int64_t c = 0; c < kCells; ++c)
    mask[c] = 0.5f * static_cast<float>(c % 7) - 1.0f;
  // Picks, one outside the picks and one negative a row.
  std::vector<int32_t> topK = {1, 7, -1, 3, 0, 2, 9, 99, 5, 4, 3, 8};
  std::vector<float> score(static_cast<size_t>(kRows * pickCount), 1.0f);
  score[0 * pickCount + 7] = -std::numeric_limits<float>::infinity();
  score[2 * pickCount + 4] = -std::numeric_limits<float>::infinity();
  std::vector<int32_t> blocks(static_cast<size_t>(10 * kMembers));
  for (size_t i = 0; i < blocks.size(); ++i)
    blocks[i] = static_cast<int32_t>((i * 7 + 3) % (kCells + 4)) - 2;
  std::vector<int32_t> extra = {39, -3, 12, 41, 0, 20};
  const int64_t extraWidth = 2;

  std::vector<float> expected(static_cast<size_t>(kRows * kCells),
                              -std::numeric_limits<float>::infinity());
  const auto keep = [&](int64_t r, int64_t c) {
    if (c >= 0 && c < kCells)
      expected[r * kCells + c] = mask[c];
  };
  for (int64_t r = 0; r < kRows; ++r) {
    for (int64_t j = 0; j < kPicks; ++j) {
      const int32_t p = topK[r * kPicks + j];
      if (p < 0 || p >= pickCount ||
          (withScore && !(score[r * pickCount + p] >
                          -std::numeric_limits<float>::infinity())))
        continue;
      if (withBlocks)
        for (int64_t m = 0; m < kMembers; ++m)
          keep(r, blocks[p * kMembers + m]);
      else
        keep(r, p);
    }
    if (withExtra)
      for (int64_t j = 0; j < extraWidth; ++j)
        keep(r, extra[r * extraWidth + j]);
  }

  DeviceBuffer dMask(mask.size() * 4), dTopK(topK.size() * 4),
      dScore(score.size() * 4), dBlocks(blocks.size() * 4),
      dExtra(extra.size() * 4), dOutput(expected.size() * 4);
  if (!upload(dMask, mask) || !upload(dTopK, topK) || !upload(dScore, score) ||
      !upload(dBlocks, blocks) || !upload(dExtra, extra))
    return false;
  if (hip_top_k_mask(
          stream, dMask.get(), static_cast<const int32_t *>(dTopK.get()),
          dOutput.get(), kRows, kCells, /*mask_rows=*/1, kPicks,
          withScore ? static_cast<const float *>(dScore.get()) : nullptr,
          pickCount,
          withBlocks ? static_cast<const int32_t *>(dBlocks.get()) : nullptr,
          withBlocks ? 10 : 0, kMembers,
          withExtra ? static_cast<const int32_t *>(dExtra.get()) : nullptr,
          extraWidth, /*element_bytes=*/4) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "mask sync"))
    return false;
  std::vector<float> output(expected.size());
  if (!download(output, dOutput))
    return false;
  if (std::memcmp(output.data(), expected.data(), output.size() * 4) != 0) {
    std::printf("  %-48s FAILED\n", name);
    return false;
  }
  std::printf("  %-48s passed\n", name);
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
  passed &= runIndexer(stream, 2, 4, 256, 17, false, false, false,
                       "indexer: wide rows");
  passed &= runIndexer(stream, 2, 96, 128, 17, true, true, true,
                       "indexer: large head count");
  passed &= runIndexer(stream, 65536, 1, 4, 1, false, false, true,
                       "indexer: more tokens than grid rows");
  passed &= runIndexer(stream, 2, 8, 64, 300, true, false, false,
                       "indexer: decode, f32 key and mask");
  passed &= runIndexer(stream, 37, 4, 128, 200, false, false, true,
                       "indexer: prompt tiles, f16 mask a token");
  passed &= runIndexer(stream, 33, 8, 128, 260, true, true, true,
                       "indexer: prompt WMMA, f16 key and mask");
  passed &= runIndexer(stream, 9, 16, 128, 70, true, true, false,
                       "indexer: prompt WMMA, 16 heads");
  passed &= runSelect(stream, 5, 48, 40, "select: 40 of 48");
  passed &= runSelect(stream, 3, 2048, 512, "select: 512 of 2048");
  passed &= runSelectTies(stream, 3, 2048, 512, "select: ties, lowest indices");
  passed &= runSelectTies(stream, 2, 300, 7, "select: ties, a short tail tile");
  passed &= runSelectBoundaries(stream);
  passed &= runMask(stream, false, false, false, "mask: plain picks");
  passed &= runMask(stream, false, true, true, "mask: scored picks, extra");
  passed &= runMask(stream, true, true, false, "mask: picks of blocks");
  // Refused: a key that is neither f16 nor f32, k above the row, a mask of
  // neither element size.
  const bool refused =
      hip_lightning_indexer(stream, reinterpret_cast<const float *>(4),
                            reinterpret_cast<const void *>(4),
                            reinterpret_cast<const float *>(4),
                            reinterpret_cast<const void *>(4),
                            reinterpret_cast<float *>(4), 1, 1, 64, 8, 1, 8,
                            4) != 0 &&
      hip_select_top_k(stream, reinterpret_cast<const float *>(4),
                       reinterpret_cast<int32_t *>(4), 1, 8, 9) != 0 &&
      hip_top_k_mask(stream, reinterpret_cast<const void *>(4),
                     reinterpret_cast<const int32_t *>(4),
                     reinterpret_cast<void *>(4), 1, 8, 1, 1, nullptr, 0,
                     nullptr, 0, 0, nullptr, 0, 8) != 0;
  std::printf("  %-48s %s\n", "unsupported calls refused",
              refused ? "passed" : "FAILED");
  passed &= refused;
  passed &= checkHip(hipStreamDestroy(stream), "stream destroy");
  return passed ? 0 : 1;
}
