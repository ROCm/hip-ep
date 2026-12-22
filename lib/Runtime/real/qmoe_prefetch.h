/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_REAL_QMOE_PREFETCH_H
#define HIPDNN_EP_REAL_QMOE_PREFETCH_H

#include "qmoe_lcnu.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hipdnn_ep {

// Picks the slots that the guessed experts of the next layer are copied into
// while the current layer computes. Expert keys are layer * experts + expert,
// as in QMoELayerCycleNextUse.
class QMoEPrefetchPlanner {
public:
  struct Copy {
    int32_t expert;
    int32_t slot;
  };

  explicit QMoEPrefetchPlanner(int64_t experts)
      : experts_(experts), count_(experts), guessed_(experts) {}

  // `guesses` holds the layer's guessed experts, rank-major per row. The most
  // often guessed come first, then by first guess, among those `needs_copy`
  // accepts. Vacant slots are taken first, from the back of `free_slots`,
  // then the policy's victims among `owners`, which skip the guessed experts
  // and `busy`, the slots that queued kernels still read. Fills `copies` in
  // copy order and returns how many of them take a vacant slot; there are
  // fewer copies than wanted when the pool runs out of candidates.
  template <typename NeedsCopy>
  size_t plan(QMoELayerCycleNextUse &policy, int64_t layer, int64_t top_k,
              const std::vector<int32_t> &guesses, NeedsCopy needs_copy,
              const std::vector<int64_t> &owners,
              const std::vector<int32_t> &free_slots,
              const std::vector<int32_t> &busy, std::vector<Copy> &copies) {
    copies.clear();
    std::fill(count_.begin(), count_.end(), 0);
    std::fill(guessed_.begin(), guessed_.end(), 0);
    order_.clear();
    for (const int32_t e : guesses) {
      if (e >= 0 && e < experts_ && count_[e]++ == 0) {
        order_.push_back(e);
      }
    }
    std::stable_sort(order_.begin(), order_.end(), [&](int32_t a, int32_t b) {
      return count_[a] > count_[b];
    });
    size_t wanted = 0;
    for (const int32_t e : order_) {
      guessed_[e] = 1;
      if (needs_copy(e)) {
        order_[wanted++] = e;
      }
    }
    if (wanted == 0) {
      return 0;
    }

    // The policy skips vacant entries, so busy slots pose as such.
    owners_ = owners;
    for (const int32_t s : busy) {
      owners_[s] = -1;
    }
    size_t eligible = 0;
    for (const int64_t key : owners_) {
      eligible +=
          key >= 0 && !(key / experts_ == layer && guessed_[key % experts_]);
    }
    const size_t vacant = std::min(wanted, free_slots.size());
    wanted = std::min(wanted, free_slots.size() + eligible);
    if (!policy.selectVictims(layer, top_k, owners_, guessed_, wanted - vacant,
                              victims_)) {
      return 0;
    }
    for (size_t i = 0; i < wanted; ++i) {
      const int32_t slot = i < vacant ? free_slots[free_slots.size() - 1 - i]
                                      : victims_[i - vacant];
      copies.push_back({order_[i], slot});
    }
    return vacant;
  }

private:
  int64_t experts_;
  std::vector<int32_t> count_, order_, victims_;
  std::vector<uint8_t> guessed_;
  std::vector<int64_t> owners_;
};

} // namespace hipdnn_ep

#endif // HIPDNN_EP_REAL_QMOE_PREFETCH_H
