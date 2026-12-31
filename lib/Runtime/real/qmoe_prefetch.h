/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_REAL_QMOE_PREFETCH_H
#define HIPDNN_EP_REAL_QMOE_PREFETCH_H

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
      : experts_(experts), count_(experts), first_(experts), guessed_(experts) {
  }

  // `guesses` holds the layer's guessed experts, rank-major per row. The most
  // often guessed come first, then by first guess, among those `needs_copy`
  // accepts. Vacant slots are taken first, from the back of `free_slots`,
  // then the eviction policy's victims among `owners`: `select(guessed, skip,
  // count, victims)` returns `count` victims in eviction order, never the
  // slot of a guessed expert of `layer` (`guessed` is indexed by expert) nor
  // one marked in `skip`, here `busy`, the slots that queued kernels still
  // read. Fills `copies` in copy order and returns how many of them take a
  // vacant slot; there are fewer copies than wanted when the pool runs out of
  // candidates.
  template <typename NeedsCopy, typename Select>
  size_t plan(int64_t layer, const std::vector<int32_t> &guesses,
              NeedsCopy needs_copy, const std::vector<int64_t> &owners,
              const std::vector<int32_t> &free_slots,
              const std::vector<int32_t> &busy, Select select,
              std::vector<Copy> &copies) {
    copies.clear();
    std::fill(count_.begin(), count_.end(), 0);
    std::fill(guessed_.begin(), guessed_.end(), 0);
    order_.clear();
    for (const int32_t e : guesses) {
      if (e >= 0 && e < experts_ && count_[e]++ == 0) {
        first_[e] = static_cast<int32_t>(order_.size());
        order_.push_back(e);
      }
    }
    // Ties keep the first guess first. std::stable_sort would pull in CRT
    // helpers (nothrow new, __std_reverse_*) the model JIT does not resolve.
    std::sort(order_.begin(), order_.end(), [&](int32_t a, int32_t b) {
      return count_[a] != count_[b] ? count_[a] > count_[b]
                                    : first_[a] < first_[b];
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

    busy_.assign(owners.size(), 0);
    for (const int32_t s : busy) {
      busy_[s] = 1;
    }
    size_t eligible = 0;
    for (size_t s = 0; s < owners.size(); ++s) {
      const int64_t key = owners[s];
      eligible += key >= 0 && !busy_[s] &&
                  !(key / experts_ == layer && guessed_[key % experts_]);
    }
    const size_t vacant = std::min(wanted, free_slots.size());
    wanted = std::min(wanted, free_slots.size() + eligible);
    if (!select(guessed_, busy_, wanted - vacant, victims_)) {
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
  std::vector<int32_t> count_, first_, order_, victims_;
  std::vector<uint8_t> guessed_, busy_;
};

// Whether calls guess, from the misses each would take without prefetch:
// on while their running average is at least kOn, off below kOff. With
// fewer misses, the guesses and their copies cost more than they save.
class QMoEGuessGate {
public:
  static constexpr double kOn = 0.4;
  static constexpr double kOff = 0.3;
  static constexpr double kAlpha = 1.0 / 64;

  void observe(size_t would_miss) {
    average_ += kAlpha * (static_cast<double>(would_miss) - average_);
    on_ = average_ >= (on_ ? kOff : kOn);
  }

  bool on() const { return on_; }

private:
  double average_ = kOn;
  bool on_ = true;
};

} // namespace hipdnn_ep

#endif // HIPDNN_EP_REAL_QMOE_PREFETCH_H
