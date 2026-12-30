/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
/*
 * ClassLRU is adapted from llama.cpp.
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */
#ifndef HIPDNN_EP_REAL_QMOE_CLASS_LRU_H
#define HIPDNN_EP_REAL_QMOE_CLASS_LRU_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace hipdnn_ep {

// ClassLRU follows the host policy in llama.cpp, commit
// 9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe, src/llama-moe-cache.cpp
// (Copyright (c) 2023-2026 The ggml authors, MIT). HipEP supplies the live
// ownership and free-slot maps, so both eviction policies share one cache.
class QMoEClassLRU {
  static constexpr int kClasses = 8;
  static constexpr float kHalfLife = 128.0f;

  struct History {
    float frequency = 0.0f;
    int64_t last_use = -1;
  };

  struct Slot {
    int32_t prev = -1;
    int32_t next = -1;
    int list = -1;
  };

  struct Lists {
    std::array<int32_t, kClasses> head;
    std::array<int32_t, kClasses> tail;
    std::vector<Slot> slots;

    Lists() {
      head.fill(-1);
      tail.fill(-1);
    }

    void remove(int32_t index) {
      Slot &slot = slots[index];
      if (slot.list < 0) {
        return;
      }
      if (slot.prev >= 0) {
        slots[slot.prev].next = slot.next;
      } else {
        head[slot.list] = slot.next;
      }
      if (slot.next >= 0) {
        slots[slot.next].prev = slot.prev;
      } else {
        tail[slot.list] = slot.prev;
      }
      slot = {};
    }

    void touch(int32_t index, int list) {
      if (tail[list] == index) {
        return;
      }
      remove(index);
      Slot &slot = slots[index];
      slot.prev = tail[list];
      slot.list = list;
      if (slot.prev >= 0) {
        slots[slot.prev].next = index;
      } else {
        head[list] = index;
      }
      tail[list] = index;
    }
  };

  int64_t experts_;
  std::vector<int64_t> clocks_;
  std::vector<History> history_;
  std::vector<Lists> pools_;

  int frequencyClass(int64_t key) const {
    const float frequency = history_[key].frequency;
    return frequency <= 1.0f
               ? 0
               : std::min(kClasses - 1, static_cast<int>(std::log2(frequency)));
  }

public:
  QMoEClassLRU(int64_t layers, int64_t experts, size_t pools)
      : experts_(experts), clocks_(layers),
        history_(static_cast<size_t>(layers) * experts), pools_(pools) {}

  // Demand contains distinct experts in their first routed order.
  void observe(size_t pool, int64_t layer, const std::vector<int32_t> &demand,
               const std::vector<int64_t> &owners,
               const std::vector<int32_t> &key_slot) {
    Lists &lists = pools_[pool];
    if (lists.slots.size() != owners.size()) {
      lists = Lists{};
      lists.slots.resize(owners.size());
      for (size_t slot = 0; slot < owners.size(); ++slot) {
        if (owners[slot] >= 0) {
          lists.touch(static_cast<int32_t>(slot), frequencyClass(owners[slot]));
        }
      }
    }

    const int64_t clock = clocks_[layer];
    for (int32_t expert : demand) {
      const int64_t key = layer * experts_ + expert;
      History &entry = history_[key];
      const int64_t age = clock - entry.last_use;
      entry.frequency =
          std::fma(entry.frequency, std::exp2(-age / kHalfLife), 1.0f);
      entry.last_use = clock;
      if (key_slot[key] >= 0) {
        lists.touch(key_slot[key], frequencyClass(key));
      }
    }
  }

  // Slots with a nonzero `skip` entry are never victims.
  bool selectVictims(size_t pool, int64_t layer,
                     const std::vector<int64_t> &owners,
                     const std::vector<uint8_t> &demanded, size_t count,
                     std::vector<int32_t> &victims,
                     const std::vector<uint8_t> *skip = nullptr) const {
    victims.clear();
    const Lists &lists = pools_[pool];
    // A reserved victim leaves its list for this plan. Newly admitted
    // experts are demanded and do not participate in victim selection.
    auto candidates = lists.head;
    while (victims.size() < count) {
      int selected = -1;
      double best_score = -1.0;
      for (int list = 0; list < kClasses; ++list) {
        int32_t &slot = candidates[list];
        while (slot >= 0) {
          const int64_t key = owners[slot];
          const bool protected_expert =
              (skip && (*skip)[slot]) ||
              (key / experts_ == layer && demanded[key % experts_]);
          if (!protected_expert) {
            break;
          }
          slot = lists.slots[slot].next;
        }
        if (slot < 0) {
          continue;
        }
        const int64_t key = owners[slot];
        const int64_t age = clocks_[key / experts_] - history_[key].last_use;
        const double score = std::ldexp(static_cast<double>(age), -list);
        if (score > best_score) {
          best_score = score;
          selected = list;
        }
      }
      if (selected < 0) {
        victims.clear();
        return false;
      }
      int32_t &slot = candidates[selected];
      victims.push_back(slot);
      slot = lists.slots[slot].next;
    }
    return true;
  }

  void commit(size_t pool, int64_t layer, int64_t rows,
              const std::vector<int64_t> &owners,
              const std::vector<std::pair<int32_t, int32_t>> &fills) {
    // The upload path sorts the fills by expert.
    for (const auto &fill : fills) {
      pools_[pool].touch(fill.first, frequencyClass(owners[fill.first]));
    }
    clocks_[layer] += rows;
  }

  // A slot filled without a use, such as by a prefetch, joins its class so
  // that it can be evicted. Lists not built yet pick it up when observe
  // builds them.
  void admit(size_t pool, const std::vector<int64_t> &owners, int32_t slot) {
    Lists &lists = pools_[pool];
    if (lists.slots.size() == owners.size()) {
      lists.touch(slot, frequencyClass(owners[slot]));
    }
  }

  void discardSlot(size_t pool, int32_t slot) {
    if (static_cast<size_t>(slot) < pools_[pool].slots.size()) {
      pools_[pool].remove(slot);
    }
  }

  void discardPool(size_t pool) { pools_[pool] = Lists{}; }
};

} // namespace hipdnn_ep

#endif // HIPDNN_EP_REAL_QMOE_CLASS_LRU_H
