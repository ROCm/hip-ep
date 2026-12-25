/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_REAL_QMOE_EVICTION_H
#define HIPDNN_EP_REAL_QMOE_EVICTION_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace hipdnn_ep {

// Rank the slots in one QMoE pool using only routes already executed. An
// expert key is layer * experts_per_layer + expert. Higher scores retain it.
class QMoEExpertEviction {
  struct Layer {
    uint64_t visits = 0;
    uint64_t rows = 0;
    int64_t distinct = 0;
    float log_width = 0;
  };

  struct History {
    uint64_t last_visit = 0;
    uint64_t selections = 0;
    uint64_t short_visits = 0;
    double rank_sum = 0;
    int64_t copies = 0;
    float last_position = 0;
    float fast = 0;
    float slow = 0;

    // Only the distance term changes between visits to the owner layer,
    // unless the current call switches between short and bulk scoring.
    uint64_t scored_at = 0;
    bool scored_short = false;
    float base_score = 0;
  };

  struct Candidate {
    float score;
    int64_t key;
    int32_t slot;
  };

  // Cover single-token decode and short verification blocks. This is a
  // shape choice, not a phase signal. A short prompt tail also uses it.
  static constexpr int64_t kShortRows = 8;

  // Lazy exponential averages over layer visits. At the end of the table
  // even the slower history has decayed below 1e-28.
  struct Decay {
    float fast;
    float slow;
  };
  static constexpr auto kDecay = [] {
    std::array<Decay, 2048> table{};
    table[0] = {1.0f, 1.0f};
    for (size_t i = 1; i < table.size(); ++i) {
      table[i] = {table[i - 1].fast * 0.5f, table[i - 1].slow * 0.96875f};
    }
    return table;
  }();

  static Decay decay(uint64_t age) {
    return age < kDecay.size() ? kDecay[age] : Decay{0, 0};
  }

  int64_t experts_;
  std::vector<Layer> layers_;
  std::vector<History> history_;
  std::vector<Candidate> candidates_;

  // Fixed coefficients from offline QMoE routing replay. Bulk calls favor
  // frequent routes near the end of the block. Short calls additionally
  // use recent reuse, within-call multiplicity and the average top-k rank.
  float baseScore(const Layer &layer, int64_t owner, const History &h,
                  bool short_call) const {
    const uint64_t age = layer.visits - h.last_visit;
    const float log_age = std::log1p(static_cast<float>(age));
    const float frequency = std::log1p(static_cast<float>(h.selections)) -
                            std::log1p(static_cast<float>(layer.rows));
    if (!short_call) {
      return frequency + 1.7f * h.last_position - 1.6f * log_age;
    }

    const Decay d = decay(age);
    const float fast = h.fast * d.fast;
    const float slow = h.slow * d.slow;
    const float depth = static_cast<float>(owner) / layers_.size();
    const float rank = static_cast<float>(h.rank_sum / h.selections);
    const float burst =
        h.last_position + 0.333f * std::log1p(static_cast<float>(h.copies));
    const float age_weight = slow + 0.125f * depth + 0.125f * layer.log_width;
    const float cold =
        (1.0f - 0.333f * h.last_position) / (1.0f + h.short_visits);
    return std::log1p(32.0f * slow) + 2.2f * (fast * burst) -
           0.9f * (log_age * age_weight) - 1.4f * cold + 0.18f * frequency -
           0.57f * rank;
  }

  float retention(int64_t key, int64_t current, bool short_call,
                  float slots_per_layer) {
    const int64_t owner = key / experts_;
    const Layer &layer = layers_[owner];
    History &h = history_[key];
    if (!h.selections) {
      return std::numeric_limits<float>::lowest();
    }
    if (h.scored_at != layer.visits || h.scored_short != short_call) {
      h.base_score = baseScore(layer, owner, h, short_call);
      h.scored_at = layer.visits;
      h.scored_short = short_call;
    }

    // An unrequested expert in the current layer waits a full cycle.
    int64_t steps = owner - current;
    if (steps <= 0) {
      steps += layers_.size();
    }
    const float distance = static_cast<float>(steps) / layers_.size();
    if (!short_call) {
      return h.base_score - distance * (0.94f * layer.log_width);
    }
    const float pressure = layer.distinct / slots_per_layer;
    return h.base_score + distance * (-0.11f + 0.23f * pressure) -
           distance * distance * (0.48f * pressure);
  }

public:
  QMoEExpertEviction(int64_t layers, int64_t experts, size_t pool_slots)
      : experts_(experts), layers_(layers), history_(layers * experts) {
    candidates_.reserve(pool_slots);
  }

  // Count a hit once per layer visit for the averages, but keep every
  // occurrence for frequency, position and rank. Padding IDs are ignored.
  void observe(int64_t node, int64_t rows, int64_t k, const int32_t *routes) {
    Layer &layer = layers_[node];
    ++layer.visits;
    layer.rows += rows;
    layer.log_width = std::log1p(static_cast<float>(rows));
    layer.distinct = 0;
    for (int64_t row = 0; row < rows; ++row) {
      for (int64_t rank = 0; rank < k; ++rank) {
        const int32_t id = routes[row * k + rank];
        if (id < 0 || id >= experts_) {
          continue;
        }
        History &h = history_[node * experts_ + id];
        if (h.last_visit != layer.visits) {
          const Decay d = decay(layer.visits - h.last_visit);
          h.fast = h.fast * d.fast + 0.5f;
          h.slow = h.slow * d.slow + 0.03125f;
          h.last_visit = layer.visits;
          h.short_visits += rows <= kShortRows;
          h.copies = 0;
          ++layer.distinct;
        }
        ++h.selections;
        ++h.copies;
        h.rank_sum += static_cast<double>(rank) / k;
        h.last_position = static_cast<float>(row + 1) / rows;
      }
    }
  }

  bool selectVictims(int64_t node, int64_t rows, int64_t pool_layers,
                     const std::vector<int64_t> &owners,
                     const std::vector<uint8_t> &demanded, size_t count,
                     std::vector<int32_t> &victims) {
    victims.clear();
    if (count == 0) {
      return true;
    }
    candidates_.clear();
    const float slots_per_layer =
        static_cast<float>(owners.size()) / pool_layers;
    for (size_t slot = 0; slot < owners.size(); ++slot) {
      const int64_t key = owners[slot];
      if (key < 0 || (key / experts_ == node && demanded[key % experts_])) {
        continue;
      }
      const float score =
          retention(key, node, rows <= kShortRows, slots_per_layer);
      candidates_.push_back({score, key, static_cast<int32_t>(slot)});
    }
    if (count > candidates_.size()) {
      return false;
    }
    std::partial_sort(
        candidates_.begin(), candidates_.begin() + count, candidates_.end(),
        [](const Candidate &a, const Candidate &b) {
          return a.score != b.score ? a.score < b.score : a.key < b.key;
        });
    for (size_t i = 0; i < count; ++i) {
      victims.push_back(candidates_[i].slot);
    }
    return true;
  }
};

} // namespace hipdnn_ep

#endif // HIPDNN_EP_REAL_QMOE_EVICTION_H
