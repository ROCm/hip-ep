// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
#pragma once
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace token_selection {
constexpr int max_k = 64;
constexpr int max_eos = 16;
constexpr int max_candidates = max_k + max_eos + 1;
struct Exclusions {
  int count;
  int ids[max_eos];
};
struct alignas(256) Scratch {
  __half values[max_candidates];
  int64_t ids[max_candidates];
  int32_t result;
  int32_t reason;
  uint64_t partials[128];
};

constexpr int fallback_none = 0;
constexpr int fallback_invalid = 1;
constexpr int fallback_topk_tie = 2;
constexpr int fallback_nucleus_tie = 3;
constexpr int fallback_nonfinite = 4;

__device__ inline void pick_sorted(const __half *values, const int64_t *ids,
                                   int candidates, int k, Exclusions eos,
                                   float p, float temperature, double uniform,
                                   int32_t *out, int *reason = nullptr) {
  // Keep the original row intact for the public logits API and tied-cutoff
  // fallback.
  int kept[max_k + 1], n = 0;
  *out = -1;
  if (reason)
    *reason = fallback_none;
  for (int i = 0; i < candidates && n < k + 1; ++i) {
    bool excluded = false;
    for (int j = 0; j < eos.count; ++j)
      excluded |= ids[i] == eos.ids[j];
    if (!excluded)
      kept[n++] = i;
  }
  if (n < k) {
    if (reason)
      *reason = fallback_invalid;
    return;
  }
  if (!isfinite(__half2float(values[kept[k - 1]]))) {
    if (reason)
      *reason = fallback_nonfinite;
    return;
  }
  if (k == 1) {
    *out = static_cast<int32_t>(ids[kept[0]]);
    return;
  }
  if (n > k && __heq(values[kept[k - 1]], values[kept[k]])) {
    if (reason)
      *reason = fallback_topk_tie;
    return;
  }
  float weights[max_k], total = 0;
  const float best = __half2float(values[kept[0]]);
  for (int i = 0; i < k; ++i) {
    weights[i] =
        expf((__half2float(values[kept[i]]) - best) * (1.f / temperature));
    total += weights[i];
  }
  for (int i = 0; i < k; ++i)
    weights[i] /= total;
  float mass = 0;
  int count = 0;
  do {
    mass += weights[count++];
  } while (count < k && (p <= 0 || p >= 1 || mass < p));
  if (count < k && __heq(values[kept[count - 1]], values[kept[count]])) {
    if (reason)
      *reason = fallback_nucleus_tie;
    return;
  }
  double cutoff = uniform * mass;
  for (int i = 0; i < count - 1; ++i) {
    cutoff -= weights[i];
    if (cutoff < 0) {
      *out = static_cast<int32_t>(ids[kept[i]]);
      return;
    }
  }
  *out = static_cast<int32_t>(ids[kept[count - 1]]);
}

// Merge a block's candidate lists and select directly from the sorted result.
int launch_fused(const __half *logits, int64_t vocab, int candidates, int k,
                 Exclusions eos, float p, float temperature, double draw,
                 Scratch *scratch, hipStream_t stream, int32_t *out,
                 int32_t *reason);
} // namespace token_selection
