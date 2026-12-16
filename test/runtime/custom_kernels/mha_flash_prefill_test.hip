/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- mha_flash_prefill_test.hip - unmasked self-attention --------------===//
//
// hip_mha_flash_prefill (what hip.mha_flash_prefill calls) against a host
// softmax(scale * Q K^T) V on the same f16 inputs: widths that are and are
// not multiples of 16 (64, 72, 80, 128), token counts that do not fill a
// tile, several heads and batches.
//
//===----------------------------------------------------------------------===//

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr const char *kTestName = "mha_flash_prefill_test";

struct Case {
  const char *name;
  int batch, heads, tokens, width;
};

bool run(const Case &c) {
  const size_t count = static_cast<size_t>(c.batch) * c.heads * c.tokens *
                       c.width;
  std::mt19937 random(1234);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  // query [B, S, N, D]; key and value [B, N, S, D]; output [B, S, N, D].
  std::vector<_Float16> query(count), key(count), value(count), output(count);
  for (size_t i = 0; i < count; ++i) {
    query[i] = static_cast<_Float16>(uniform(random));
    key[i] = static_cast<_Float16>(uniform(random));
    value[i] = static_cast<_Float16>(uniform(random));
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(c.width));

  hipdnn_ep::test::DeviceBuffer q(count * 2), k(count * 2), v(count * 2),
      o(count * 2);
  if (!q.get() || !k.get() || !v.get() || !o.get()) {
    std::fprintf(stderr, "%s: %s: allocation failed\n", kTestName, c.name);
    return false;
  }
  if (!hipdnn_ep::test::checkHip(
          hipMemcpy(q.get(), query.data(), count * 2, hipMemcpyHostToDevice),
          "hipMemcpy", kTestName) ||
      !hipdnn_ep::test::checkHip(
          hipMemcpy(k.get(), key.data(), count * 2, hipMemcpyHostToDevice),
          "hipMemcpy", kTestName) ||
      !hipdnn_ep::test::checkHip(
          hipMemcpy(v.get(), value.data(), count * 2, hipMemcpyHostToDevice),
          "hipMemcpy", kTestName))
    return false;
  if (hip_mha_flash_prefill(nullptr, q.get(), k.get(), v.get(), o.get(),
                            c.batch, c.heads, c.tokens, c.tokens, c.width,
                            c.tokens, scale) != 0) {
    std::fprintf(stderr, "%s: %s: launch failed\n", kTestName, c.name);
    return false;
  }
  if (!hipdnn_ep::test::checkHip(hipDeviceSynchronize(),
                                 "hipDeviceSynchronize", kTestName) ||
      !hipdnn_ep::test::checkHip(
          hipMemcpy(output.data(), o.get(), count * 2, hipMemcpyDeviceToHost),
          "hipMemcpy", kTestName))
    return false;

  double worst = 0.0;
  bool finite = true;
  std::vector<double> scores(c.tokens);
  for (int b = 0; b < c.batch; ++b)
    for (int n = 0; n < c.heads; ++n)
      for (int s = 0; s < c.tokens; ++s) {
        const _Float16 *qRow =
            &query[((static_cast<size_t>(b) * c.tokens + s) * c.heads + n) *
                   c.width];
        double top = -INFINITY;
        for (int t = 0; t < c.tokens; ++t) {
          const _Float16 *kRow =
              &key[((static_cast<size_t>(b) * c.heads + n) * c.tokens + t) *
                   c.width];
          double dot = 0.0;
          for (int d = 0; d < c.width; ++d)
            dot += static_cast<double>(qRow[d]) * static_cast<double>(kRow[d]);
          scores[t] = dot * scale;
          top = std::max(top, scores[t]);
        }
        double sum = 0.0;
        for (double &score : scores)
          sum += (score = std::exp(score - top));
        for (int d = 0; d < c.width; ++d) {
          double expected = 0.0;
          for (int t = 0; t < c.tokens; ++t)
            expected +=
                scores[t] *
                static_cast<double>(
                    value[((static_cast<size_t>(b) * c.heads + n) * c.tokens +
                           t) *
                              c.width +
                          d]);
          expected /= sum;
          const double got = static_cast<double>(
              output[((static_cast<size_t>(b) * c.tokens + s) * c.heads + n) *
                         c.width +
                     d]);
          // (std::max would keep `worst` past a NaN.)
          if (!std::isfinite(got)) {
            if (finite)
              std::printf("  %s: non-finite output at batch %d head %d "
                          "token %d column %d\n",
                          c.name, b, n, s, d);
            finite = false;
            continue;
          }
          worst = std::max(worst, std::fabs(got - expected));
        }
      }
  // f16 probabilities and output: a few f16 ulps of values below one.
  const bool passed = finite && worst <= 4e-3;
  std::printf("  %-34s max |error| %.2e %s\n", c.name, worst,
              passed ? "ok" : "FAILED");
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
      {"width 72, 4 heads, 257 tokens", 1, 4, 257, 72},
      {"width 72, 2 batches, 100 tokens", 2, 2, 100, 72},
      {"width 64, 3 heads, 129 tokens", 1, 3, 129, 64},
      {"width 80, 1 head, 33 tokens", 1, 1, 33, 80},
      {"width 128, 2 heads, 64 tokens", 1, 2, 64, 128},
      {"width 72, 1 head, 2 tokens", 1, 1, 2, 72},
  };
  std::printf("%s:\n", kTestName);
  bool passed = true;
  for (const Case &c : cases)
    passed = run(c) && passed;
  return passed ? 0 : 1;
}
