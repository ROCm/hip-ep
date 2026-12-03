// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
#include "hip_custom_kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <vector>

namespace {
void check(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct Buffer {
  explicit Buffer(size_t bytes) {
    check(hipMalloc(&data, bytes) == hipSuccess, "hipMalloc");
  }
  ~Buffer() { hipFree(data); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  void *data{};
};

void test_selection() {
  constexpr int vocab = 100352;
  const int32_t eos[] = {vocab - 1, vocab - 2};
  std::vector<__half> row(vocab, __float2half(-100.f));
  for (int rank = 0; rank < 80; ++rank)
    row[vocab - 1 - rank] = __float2half(-rank / 8.f);
  Buffer logits(row.size() * sizeof(row[0]));
  const size_t capacity = hip_token_selection_scratch_v1(vocab, 64, 2);
  check(capacity > 0, "unsupported test shape");
  Buffer scratch(capacity);
  auto upload = [&] {
    check(hipMemcpy(logits.data, row.data(), row.size() * sizeof(row[0]),
                    hipMemcpyHostToDevice) == hipSuccess,
          "logits upload");
  };
  auto pick = [&](int k, float p, double draw, int masked) {
    int32_t result = -2;
    check(hip_token_selection_pick_v1(logits.data, vocab, k, p, 1.f, draw, eos,
                                      masked, scratch.data, capacity,
                                      &result) == 0,
          "selection failed");
    return result;
  };
  upload();
  check(pick(1, 1.f, 0., 2) == vocab - 3, "greedy mask");
  check(pick(1, 1.f, 0., 0) == vocab - 1, "mask transition");
  for (int k : {20, 50, 64}) {
    for (float p : {0.f, .01f, .5f, .95f, 1.f}) {
      std::vector<float> probs(k);
      float total = 0;
      for (int j = 0; j < k; ++j)
        total += probs[j] = std::exp(-j / 8.f);
      float mass = 0;
      int count = 0;
      do {
        mass += probs[count++] / total;
      } while (count < k && (p == 0 || p == 1 || mass < p));
      for (double draw : {.0, .137, .522, .999999}) {
        int rank = 0;
        double cutoff = draw * mass;
        while (rank < count - 1 && cutoff >= probs[rank] / total)
          cutoff -= probs[rank++] / total;
        check(pick(k, p, draw, 2) == vocab - 3 - rank, "masked top-k/top-p");
      }
    }
  }
  row[vocab - 2] = row.back();
  upload();
  check(pick(1, 1.f, 0., 0) == vocab - 2, "greedy tie order");
  check(pick(2, .1f, .5, 0) == -1, "tied nucleus cutoff");
  row[vocab - 3] = row.back();
  upload();
  check(pick(2, 1.f, .5, 0) == -1, "tied top-k cutoff");
}
} // namespace

int main() {
  if (!hip_token_selection_supported_v1())
    return 0;
  try {
    test_selection();
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
