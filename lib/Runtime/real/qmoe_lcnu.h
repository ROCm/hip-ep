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
// The caller owns the slots and supplies both live maps. Expert keys are
// layer * experts_per_layer + expert.
class QMoELayerCycleNextUse {
  struct Score {
    double cycles;
    int64_t key;
  };

  struct Layer {
    uint64_t visits = 0;
    uint64_t rows = 0;
    uint64_t total_demand = 0;
    int64_t distinct = 0;
    int64_t top_k = 1;
    bool use_medium = false;
    std::vector<Score> scores;
  };

  struct History {
    uint64_t last_visit = 0;
    uint64_t routed_visits = 0;
    uint64_t selections = 0;
    int64_t copies = 0;
    double ema = 0.0;
    double medium = 0.0;
  };

  struct Candidate {
    double distance;
    int64_t key;
    int32_t slot;

    bool operator<(const Candidate &other) const {
      return distance != other.distance ? distance > other.distance
                                        : key < other.key;
    }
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
  std::vector<int64_t> score_keys_;
  std::vector<Candidate> candidates_;

  static Decay decay(uint64_t visits) {
    return visits < kDecay.size() ? kDecay[visits] : Decay{0.0, 0.0};
  }

  double prior(int64_t top_k) const {
    return static_cast<double>(top_k) / experts_;
  }

  // Estimate the number of unsuccessful cycles before the next use.
  double expectedCycles(const History &h, const Layer &layer) const {
    if (h.last_visit == 0) {
      return 1.0 / prior(layer.top_k) - 1.0;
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
    if (layer.use_medium) {
      const double medium =
          h.medium * d.medium + frequency * decay(layer.visits).medium;
      p = (recent + medium + frequency) / 3.0;
    }

    // Repeated routes shorten the estimated wait for this visit only.
    double cycles = 1.0 / std::max(1e-12, p) - 1.0;
    if (age == 0 && h.copies > 1) {
      cycles *= std::pow(1.0 - p, h.copies - 1);
    }
    return cycles;
  }

  // Between visits a layer can lose residents, but only the observed layer
  // can gain them. Include its pending admissions and check the live slot
  // map at selection time to exclude evictions, failed loads and reclaims.
  void refreshScores(Layer &stats, int64_t base,
                     const std::vector<int32_t> &key_slot,
                     const uint8_t *pending) {
    // Compact the sparse slot map before reading the larger histories.
    size_t n = 0;
    for (int64_t e = 0; e < experts_; ++e) {
      const int64_t key = base + e;
      score_keys_[n] = key;
      const bool requested = pending && pending[e];
      n += key_slot[key] >= 0 || requested;
    }
    stats.scores.clear();
    for (size_t i = 0; i < n; ++i) {
      const int64_t key = score_keys_[i];
      stats.scores.push_back({expectedCycles(history_[key], stats), key});
    }
  }

  // Keep only the requested number of victims. Once full, the heap root
  // is the least preferable victim, so its distance is the next cutoff.
  double addCandidate(Candidate candidate, size_t count) {
    if (candidates_.size() < count) {
      candidates_.push_back(candidate);
      if (candidates_.size() < count) {
        return -1.0;
      }
      std::make_heap(candidates_.begin(), candidates_.end());
    } else {
      std::pop_heap(candidates_.begin(), candidates_.end());
      candidates_.back() = candidate;
      std::push_heap(candidates_.begin(), candidates_.end());
    }
    return candidates_.front().distance;
  }

public:
  QMoELayerCycleNextUse(int64_t layers, int64_t experts, size_t pool_slots)
      : layers_(layers), experts_(experts), stats_(layers),
        history_(static_cast<size_t>(layers) * experts), score_keys_(experts) {
    candidates_.reserve(pool_slots);
    for (Layer &stats : stats_) {
      stats.scores.reserve(experts);
    }
  }

  // Count every valid route but advance each expert's averages only once
  // per layer visit, even when several rows request the same expert.
  void observe(int64_t layer, int64_t rows, int64_t top_k,
               const int32_t *routes) {
    Layer &stats = stats_[layer];
    stats.scores.clear();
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

  // Slots with a nonzero `skip` entry are never victims.
  bool selectVictims(int64_t layer, int64_t pool_slots,
                     const std::vector<int> &node_pool,
                     const std::vector<int32_t> &key_slot,
                     const std::vector<uint8_t> &demanded, size_t count,
                     std::vector<int32_t> &victims,
                     const std::vector<uint8_t> *skip = nullptr) {
    victims.clear();
    if (count == 0) {
      return true;
    }
    candidates_.clear();
    double cutoff = -1.0;
    // A pool merge can change the pressure threshold for every member.
    int64_t pool_layers = 0;
    for (int id : node_pool) {
      pool_layers += id == node_pool[layer];
    }
    for (int64_t owner = 0; owner < layers_; ++owner) {
      if (node_pool[owner] != node_pool[layer]) {
        continue;
      }
      Layer &stats = stats_[owner];
      const bool use_medium = 2.0 * stats.total_demand * pool_layers <
                              static_cast<double>(pool_slots) * stats.visits;
      const int64_t base = owner * experts_;
      if (stats.scores.empty() || stats.use_medium != use_medium) {
        stats.use_medium = use_medium;
        refreshScores(stats, base, key_slot,
                      owner == layer ? demanded.data() : nullptr);
      }
      // Unrequested experts in this layer wait a full cycle.
      int64_t steps = owner - layer;
      if (steps <= 0) {
        steps += layers_;
      }
      for (const Score &score : stats.scores) {
        // Scores are visited in increasing key order, so a tie cannot
        // displace a victim that we have already accepted.
        const double distance = steps + layers_ * score.cycles;
        if (distance <= cutoff) {
          continue;
        }
        const int32_t slot = key_slot[score.key];
        if (slot < 0 || (skip && (*skip)[slot]) ||
            (owner == layer && demanded[score.key - base])) {
          continue;
        }
        cutoff = addCandidate({distance, score.key, slot}, count);
      }
    }
    if (count > candidates_.size()) {
      return false;
    }
    std::sort_heap(candidates_.begin(), candidates_.end());
    for (size_t i = 0; i < count; ++i) {
      victims.push_back(candidates_[i].slot);
    }
    return true;
  }
};

} // namespace hipdnn_ep

#endif // HIPDNN_EP_REAL_QMOE_LCNU_H
