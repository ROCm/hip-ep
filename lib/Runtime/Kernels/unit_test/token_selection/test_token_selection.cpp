// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
#include "hip_custom_kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <thread>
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

struct HostSlot {
  HostSlot() {
    check(hipHostMalloc(&data, 2 * sizeof(int32_t),
                        hipHostMallocMapped | hipHostMallocCoherent) ==
              hipSuccess,
          "hipHostMalloc");
  }
  ~HostSlot() { hipHostFree(data); }
  HostSlot(const HostSlot &) = delete;
  HostSlot &operator=(const HostSlot &) = delete;
  int32_t *data{};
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
  HostSlot slot;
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
  auto pick_v2 = [&](int k, float p, double draw, int masked, int mapped,
                     int radix) {
    check(hip_token_selection_pick_v2(
              logits.data, vocab, k, p, 1.f, draw, eos, masked, scratch.data,
              capacity, slot.data, slot.data + 1, mapped, radix) == 0,
          "v2 selection failed");
    return std::pair<int32_t, int32_t>{slot.data[0], slot.data[1]};
  };
  upload();
  check(pick(1, 1.f, 0., 2) == vocab - 3, "greedy mask");
  check(pick(1, 1.f, 0., 0) == vocab - 1, "mask transition");
  check(pick_v2(1, 1.f, 0., 2, 0, 1).first == vocab - 3,
        "v2 stream greedy mask");
  check(pick_v2(1, 1.f, 0., 2, 1, 1).first == vocab - 3,
        "v2 mapped greedy mask");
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
        check(pick_v2(k, p, draw, 2, 0, 1).first == vocab - 3 - rank,
              "v2 stream radix top-k/top-p");
        check(pick_v2(k, p, draw, 2, 1, 1).first == vocab - 3 - rank,
              "v2 mapped radix top-k/top-p");
        check(pick_v2(k, p, draw, 2, 1, 0).first == vocab - 3 - rank,
              "v2 mapped legacy top-k/top-p");
      }
    }
  }
  row[vocab - 2] = row.back();
  upload();
  check(pick(1, 1.f, 0., 0) == vocab - 2, "greedy tie order");
  check(pick(2, .1f, .5, 0) == -1, "tied nucleus cutoff");
  check(pick_v2(2, .1f, .5, 0, 1, 1) ==
            std::pair<int32_t, int32_t>{-1, 3},
        "v2 tied nucleus cutoff reason");
  row[vocab - 3] = row.back();
  upload();
  check(pick(2, 1.f, .5, 0) == -1, "tied top-k cutoff");
  check(pick_v2(2, 1.f, .5, 0, 1, 1) ==
            std::pair<int32_t, int32_t>{-1, 2},
        "v2 tied top-k cutoff reason");
  row[vocab - 2] = __float2half(NAN);
  upload();
  check(pick_v2(64, 1.f, .5, 0, 1, 1) ==
            std::pair<int32_t, int32_t>{-1, 4},
        "v2 non-finite fallback reason");
}

void test_concurrent() {
  constexpr int vocab = 100352;
  const int32_t eos[] = {vocab - 1, vocab - 2};
  std::vector<__half> row(vocab, __float2half(-100.f));
  for (int rank = 0; rank < 80; ++rank)
    row[vocab - 1 - rank] = __float2half(-rank / 8.f);
  Buffer logits1(row.size() * sizeof(row[0]));
  Buffer logits2(row.size() * sizeof(row[0]));
  check(hipMemcpy(logits1.data, row.data(), row.size() * sizeof(row[0]),
                  hipMemcpyHostToDevice) == hipSuccess,
        "concurrent logits upload 1");
  check(hipMemcpy(logits2.data, row.data(), row.size() * sizeof(row[0]),
                  hipMemcpyHostToDevice) == hipSuccess,
        "concurrent logits upload 2");
  const size_t capacity = hip_token_selection_scratch_v1(vocab, 64, 2);
  Buffer scratch1(capacity);
  Buffer scratch2(capacity);
  HostSlot slot1;
  HostSlot slot2;
  auto worker = [&](void *logits, void *scratch, HostSlot &slot) {
    for (int i = 0; i < 8; ++i) {
      check(hip_token_selection_pick_v2(
                logits, vocab, 64, 1.f, 1.f, .5, eos, 2, scratch, capacity,
                slot.data, slot.data + 1, 1, 1) == 0,
            "concurrent v2 selection");
      check(slot.data[0] == vocab - 8, "concurrent v2 token");
    }
  };
  std::thread first(worker, logits1.data, scratch1.data, std::ref(slot1));
  std::thread second(worker, logits2.data, scratch2.data, std::ref(slot2));
  first.join();
  second.join();
}
} // namespace

int main() {
  if (!hip_token_selection_supported_v1())
    return 0;
  try {
    test_selection();
    test_concurrent();
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
