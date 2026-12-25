/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_REAL_QMOE_LCNU_H
#define HIPDNN_EP_REAL_QMOE_LCNU_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hipdnn_ep {

// Row-aware variant of Layer-Cycle Next-Use (LCNU) from MoE-Infinity.
// The caller owns the slots and passes one pool at a time. Expert keys are
// layer * experts_per_layer + expert.
class QMoELayerCycleNextUse {
  struct Layer {
    uint64_t visits = 0;
    uint64_t rows = 0;
    uint64_t total_demand = 0;
    int64_t distinct = 0;
    int64_t top_k = 1;
  };

  struct History {
    uint64_t last_visit = 0;
    uint64_t routed_visits = 0;
    uint64_t selections = 0;
    int64_t copies = 0;
    double ema = 0.0;
    double medium = 0.0;

    // Other layers revisit this slot without changing its reuse estimate.
    uint64_t scored_visit = 0;
    bool used_medium = false;
    double cycles = 0.0;
  };

  struct Candidate {
    double distance;
    int64_t key;
    int32_t slot;
  };

  static constexpr double kAlpha = 0.3;
  static constexpr double kMediumAlpha = 1.0 / 16.0;
  // The remaining weight is negligible well before this cutoff. A fixed
  // table makes memory independent of the number of visits in a session.
  struct Decay {
    double recent;
    double medium;
  };
  static constexpr auto kDecay = [] {
    std::array<Decay, 2048> decay{};
    decay[0] = {1.0, 1.0};
    for (size_t i = 1; i < decay.size(); ++i) {
      decay[i] = {decay[i - 1].recent * (1.0 - kAlpha),
                  decay[i - 1].medium * (1.0 - kMediumAlpha)};
    }
    return decay;
  }();

  int64_t layers_;
  int64_t experts_;
  std::vector<Layer> stats_;
  std::vector<History> history_;
  std::vector<Candidate> candidates_;

  static Decay decay(uint64_t visits) {
    return visits < kDecay.size() ? kDecay[visits] : Decay{0.0, 0.0};
  }

  double prior(int64_t top_k) const {
    return static_cast<double>(top_k) / experts_;
  }

  // Estimate the number of unsuccessful cycles before the next use.
  double expectedCycles(History &h, const Layer &layer, bool use_medium) const {
    if (h.last_visit == 0) {
      return 1.0 / prior(layer.top_k) - 1.0;
    }
    if (h.scored_visit == layer.visits && h.used_medium == use_medium) {
      return h.cycles;
    }

    // Smooth the per-row rate with four rows of uniform routing. Scale it
    // to the latest call's distinct demand to seed the per-visit estimate.
    const double rate =
        (h.selections + 4.0 * prior(layer.top_k)) / (layer.rows + 4.0);
    const double initial = std::min(1.0, rate * layer.distinct / layer.top_k);
    const double frequency =
        (h.routed_visits + 4.0 * initial) / (layer.visits + 4.0);
    const uint64_t age = layer.visits - h.last_visit;
    const Decay d = decay(age);
    const double recent = h.ema * d.recent;
    double p = 0.5 * (recent + frequency);
    if (use_medium) {
      const double medium =
          h.medium * d.medium + frequency * decay(layer.visits).medium;
      p = (recent + medium + frequency) / 3.0;
    }

    // Repeated routes shorten the estimated wait for this visit only.
    h.cycles = 1.0 / std::max(1e-12, p) - 1.0;
    if (age == 0 && h.copies > 1) {
      h.cycles *= std::pow(1.0 - p, h.copies - 1);
    }
    h.scored_visit = layer.visits;
    h.used_medium = use_medium;
    return h.cycles;
  }

public:
  QMoELayerCycleNextUse(int64_t layers, int64_t experts, size_t pool_slots)
      : layers_(layers), experts_(experts), stats_(layers),
        history_(static_cast<size_t>(layers) * experts) {
    candidates_.reserve(pool_slots);
  }

  // Count every valid route but advance each expert's averages only once
  // per layer visit, even when several rows request the same expert.
  void observe(int64_t layer, int64_t rows, int64_t top_k,
               const int32_t *routes) {
    Layer &stats = stats_[layer];
    const uint64_t visit = ++stats.visits;
    stats.rows += rows;
    stats.top_k = top_k;
    stats.distinct = 0;
    for (int64_t i = 0; i < rows * top_k; ++i) {
      const int32_t expert = routes[i];
      if (expert < 0 || expert >= experts_) {
        continue;
      }
      History &h = history_[layer * experts_ + expert];
      if (h.last_visit != visit) {
        const Decay d = decay(visit - h.last_visit);
        h.ema = h.last_visit ? h.ema * d.recent : (1.0 - kAlpha) * prior(top_k);
        h.ema += kAlpha;
        h.medium = h.medium * d.medium + kMediumAlpha;
        h.last_visit = visit;
        h.copies = 0;
        ++h.routed_visits;
        ++stats.distinct;
      }
      ++h.copies;
      ++h.selections;
    }
    stats.total_demand += stats.distinct;
  }

  bool selectVictims(int64_t layer, int64_t pool_layers,
                     const std::vector<int64_t> &owners,
                     const std::vector<uint8_t> &demanded, size_t count,
                     std::vector<int32_t> &victims) {
    victims.clear();
    if (count == 0) {
      return true;
    }
    candidates_.clear();
    for (size_t slot = 0; slot < owners.size(); ++slot) {
      const int64_t key = owners[slot];
      if (key < 0) {
        continue;
      }
      const int64_t owner_layer = key / experts_;
      if (owner_layer == layer && demanded[key % experts_]) {
        continue;
      }
      // Include a slower average only when the pool can cover more than
      // two passes at this layer's average demand. Reclaim can change this.
      const Layer &stats = stats_[owner_layer];
      const bool use_medium = 2.0 * stats.total_demand * pool_layers <
                              static_cast<double>(owners.size()) * stats.visits;
      const double cycles = expectedCycles(history_[key], stats, use_medium);
      // Unrequested experts in this layer wait a full cycle.
      int64_t steps = owner_layer - layer;
      if (steps <= 0) {
        steps += layers_;
      }
      const double distance = steps + layers_ * cycles;
      candidates_.push_back({distance, key, static_cast<int32_t>(slot)});
    }
    if (count > candidates_.size()) {
      return false;
    }
    std::partial_sort(candidates_.begin(), candidates_.begin() + count,
                      candidates_.end(),
                      [](const Candidate &a, const Candidate &b) {
                        return a.distance != b.distance
                                   ? a.distance > b.distance
                                   : a.key < b.key;
                      });
    for (size_t i = 0; i < count; ++i) {
      victims.push_back(candidates_[i].slot);
    }
    return true;
  }
};

} // namespace hipdnn_ep

#endif // HIPDNN_EP_REAL_QMOE_LCNU_H
