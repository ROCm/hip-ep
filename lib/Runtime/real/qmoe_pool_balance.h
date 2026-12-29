/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_REAL_QMOE_POOL_BALANCE_H
#define HIPDNN_EP_REAL_QMOE_POOL_BALANCE_H

#include <algorithm>
#include <cstdint>
#include <vector>

namespace hipdnn_ep {

struct QMoEPoolMerge {
  int left, right;
  int64_t boundary;

  int destination(int64_t node) const { return node < boundary ? left : right; }
};

// Only the reclaimed pool lost its contents. Keep all other layers in place
// so their key-to-slot maps and eviction lists remain valid.
template <class Pool>
QMoEPoolMerge planQMoEPoolMerge(const std::vector<Pool> &pools,
                                const std::vector<int> &mapping, int dropped,
                                int largest) {
  const QMoEPoolMerge fallback{largest, largest, 0};
  const auto first = std::find(mapping.begin(), mapping.end(), dropped);
  const auto last = std::find_if(first, mapping.end(),
                                 [dropped](int p) { return p != dropped; });
  if (first == mapping.begin() || last == mapping.end() ||
      std::find(last, mapping.end(), dropped) != mapping.end())
    return fallback;

  // A large allocation can reclaim adjacent pools before either is rebound.
  // Estimate the split across the entire gap, but assign only this pool's
  // layers. Its neighbors are still free to rebuild on their own next bind.
  auto start = first, end = last;
  while (start != mapping.begin() && !pools[*(start - 1)].slots)
    --start;
  while (end != mapping.end() && !pools[*end].slots)
    ++end;
  if (start == mapping.begin() || end == mapping.end())
    return fallback;
  const int left = *(start - 1), right = *end;
  const int64_t a = pools[left].slots, b = pools[right].slots;
  if (left == right || (left != largest && right != largest))
    return fallback;

  // Rounding up permits one partial layer. Splitting an already adequately
  // provisioned pool can increase prefill traffic in its neighbor.
  int64_t total = 0;
  for (const auto &pool : pools)
    total += pool.slots;
  const int64_t nodes = static_cast<int64_t>(mapping.size());
  const int64_t share = (nodes * pools[largest].slots + total - 1) / total;
  const int64_t nl = std::count(mapping.begin(), mapping.end(), left);
  const int64_t nr = std::count(mapping.begin(), mapping.end(), right);
  if ((largest == left ? nl : nr) + (last - first) <= share)
    return fallback;

  // Round the desired combined layer count on the left to the nearest
  // whole layer, then restrict the boundary to the discarded range.
  const int64_t gap = end - start;
  const int64_t target = ((nl + nr + gap) * a + (a + b) / 2) / (a + b);
  const int64_t cut = (start - mapping.begin()) + target - nl;
  if (cut <= first - mapping.begin())
    return {right, right, 0};
  if (cut >= last - mapping.begin())
    return {left, left, 0};
  return {left, right, cut};
}

} // namespace hipdnn_ep

#endif // HIPDNN_EP_REAL_QMOE_POOL_BALANCE_H
