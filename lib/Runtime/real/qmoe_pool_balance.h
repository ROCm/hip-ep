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

// runtime.bc cannot depend on the MSVC vectorized find/count helpers.
// Use predicates for these short scans of the layer-to-pool mapping.
inline int64_t countQMoEPoolLayers(const std::vector<int> &mapping, int pool) {
  return std::count_if(mapping.begin(), mapping.end(),
                       [pool](int p) { return p == pool; });
}

// Only the reclaimed pool lost its contents. Keep all other layers in place
// so their key-to-slot maps and eviction lists remain valid.
template <class Pool>
QMoEPoolMerge planQMoEPoolMerge(const std::vector<Pool> &pools,
                                const std::vector<int> &mapping, int dropped,
                                int largest) {
  const QMoEPoolMerge fallback{largest, largest, 0};
  const auto isDropped = [dropped](int p) { return p == dropped; };
  const auto first = std::find_if(mapping.begin(), mapping.end(), isDropped);
  const auto last = std::find_if(first, mapping.end(),
                                 [dropped](int p) { return p != dropped; });
  if (first == mapping.begin() || last == mapping.end() ||
      std::find_if(last, mapping.end(), isDropped) != mapping.end())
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
  const int64_t nl = countQMoEPoolLayers(mapping, left);
  const int64_t nr = countQMoEPoolLayers(mapping, right);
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

// A pool rebuilt at the minimum can still have many layers. Only its own
// layers are cold. Shift a boundary toward the neighbor with the most room
// after the move, while strictly improving the smaller slots/layer ratio.
template <class Pool, class Update>
void balanceQMoEShrink(const std::vector<Pool> &pools,
                       std::vector<int> &mapping, int p, int64_t minimum,
                       Update update) {
  if (pools[p].slots != minimum)
    return;
  for (const auto &pool : pools)
    if (pool.rebuild_slots || pool.restore_slots)
      return;

  const auto n = static_cast<int64_t>(mapping.size());
  int64_t first = 0;
  while (first < n && mapping[first] != p)
    ++first;
  int64_t end = first;
  while (end < n && mapping[end] == p)
    ++end;
  // An earlier merge may have given this pool disjoint ranges.
  if (end - first < 2 || countQMoEPoolLayers(mapping, p) != end - first)
    return;
  const int left = first > 0 ? mapping[first - 1] : -1;
  const int right = end < n ? mapping[end] : -1;
  while (end - first > 1) {
    int dest = -1;
    int64_t slots = minimum, layers = end - first;
    for (int neighbor : {left, right}) {
      if (neighbor < 0)
        continue;
      const int64_t after = countQMoEPoolLayers(mapping, neighbor) + 1;
      if (pools[neighbor].slots * layers > slots * after) {
        dest = neighbor;
        slots = pools[neighbor].slots;
        layers = after;
      }
    }
    if (dest < 0)
      break;
    const int64_t node = dest == left ? first++ : --end;
    mapping[node] = dest;
    update(node, slots);
  }
}

// Allocate before changing ownership. A failed optional allocation must
// leave the working merged layout and all its warm experts untouched.
// key_slot stores pool-local indices, so a moved layer must drop its old
// slots before looking them up in the new pool.
template <class Pool, class Allocate, class Discard>
bool restoreQMoEPool(int target, int64_t experts, const std::vector<int> &saved,
                     std::vector<int> &mapping, std::vector<Pool> &pools,
                     std::vector<int32_t> &keySlot, Allocate allocate,
                     Discard discard) {
  if (!countQMoEPoolLayers(saved, target) || !allocate())
    return false;
  for (size_t n = 0; n < saved.size(); ++n) {
    if (saved[n] != target || mapping[n] == target)
      continue;
    auto &old = pools[mapping[n]];
    discard(mapping[n]);
    for (int64_t e = 0; e < experts; ++e) {
      int32_t &slot = keySlot[n * experts + e];
      if (slot < 0)
        continue;
      old.owner[slot] = -1;
      old.free_slots.push_back(slot);
      slot = -1;
    }
    mapping[n] = target;
  }
  return true;
}

} // namespace hipdnn_ep

#endif // HIPDNN_EP_REAL_QMOE_POOL_BALANCE_H
