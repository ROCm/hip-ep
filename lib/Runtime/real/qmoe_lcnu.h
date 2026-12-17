/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_REAL_QMOE_LCNU_H
#define HIPDNN_EP_REAL_QMOE_LCNU_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hipdnn_ep {

// Prefill-aware Layer-Cycle Next-Use from the MoE-Infinity cache simulator.
// The caller owns the slots and passes one pool at a time. Expert keys are
// layer * experts_per_layer + expert.
class QMoELayerCycleNextUse {
  struct History {
    uint64_t first_visit = 0;
    uint64_t last_visit = 0;
    uint64_t decode_hits = 0;
    double ema = 0.0;
  };

  struct Candidate {
    double distance;
    int64_t key;
    int32_t slot;
  };

  static constexpr double kAlpha = 0.3;
  // The remaining weight is negligible well before this cutoff. A fixed
  // table makes memory independent of the number of visits in a session.
  static constexpr auto kDecay = [] {
    std::array<double, 2048> decay{};
    decay[0] = 1.0;
    for (size_t i = 1; i < decay.size(); ++i) {
      decay[i] = decay[i - 1] * (1.0 - kAlpha);
    }
    return decay;
  }();

  int64_t layers_;
  int64_t experts_;
  std::vector<uint64_t> visits_;
  std::vector<History> history_;
  std::vector<Candidate> candidates_;

  static double decay(uint64_t visits) {
    return visits < kDecay.size() ? kDecay[visits] : 0.0;
  }

  double prior(int64_t top_k) const {
    return static_cast<double>(top_k) / experts_;
  }

  double probability(int64_t key, int64_t layer, double initial) const {
    const History &h = history_[key];
    if (h.last_visit == 0) {
      return initial;
    }
    const uint64_t visit = visits_[layer];
    const double recent = h.ema * decay(visit - h.last_visit);
    const double frequency =
        (h.decode_hits + 4.0 * initial) / (visit - h.first_visit + 4.0);
    return 0.5 * (recent + frequency);
  }

public:
  QMoELayerCycleNextUse(int64_t layers, int64_t experts, size_t pool_slots)
      : layers_(layers), experts_(experts), visits_(layers),
        history_(static_cast<size_t>(layers) * experts) {
    candidates_.reserve(pool_slots);
  }

  // Demand contains unique, valid expert IDs from this layer. Prefill
  // advances the clock but contributes zero positive routing evidence.
  void observe(int64_t layer, int64_t top_k, bool decode,
               const std::vector<int32_t> &demand) {
    const uint64_t visit = ++visits_[layer];
    const double weight = decode ? 1.0 : 0.0;
    for (int32_t expert : demand) {
      History &h = history_[layer * experts_ + expert];
      if (h.last_visit == 0) {
        h.first_visit = visit - 1;
        h.ema = (1.0 - kAlpha) * prior(top_k);
      } else {
        h.ema *= decay(visit - h.last_visit);
      }
      h.ema += kAlpha * weight;
      h.decode_hits += decode;
      h.last_visit = visit;
    }
  }

  bool selectVictims(int64_t layer, int64_t top_k,
                     const std::vector<int64_t> &owners,
                     const std::vector<uint8_t> &demanded, size_t count,
                     std::vector<int32_t> &victims) {
    victims.clear();
    if (count == 0) {
      return true;
    }
    candidates_.clear();
    const double initial = prior(top_k);
    for (size_t slot = 0; slot < owners.size(); ++slot) {
      const int64_t key = owners[slot];
      if (key < 0) {
        continue;
      }
      const int64_t owner_layer = key / experts_;
      if (owner_layer == layer && demanded[key % experts_]) {
        continue;
      }
      const double p = std::max(1e-12, probability(key, owner_layer, initial));
      const int64_t layer_distance = (owner_layer - layer + layers_) % layers_;
      // One cycle costs layers_ visits. The expected number of unsuccessful
      // cycles before the next use is (1 / p - 1).
      const double distance = layer_distance + layers_ * (1.0 / p - 1.0);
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
