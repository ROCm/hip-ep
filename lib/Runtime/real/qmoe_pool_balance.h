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

// Insert a larger probe only if a fair share of the reported space exceeds
// the original half-size retry. Never skip a size that used to be tried.
inline int64_t qmoeRebuildRetry(int64_t failed, int64_t minimum,
                                int64_t available, int64_t pending) {
  const int64_t fallback = std::max(minimum, failed / 2);
  if (available < minimum || failed <= minimum)
    return fallback;
  const int64_t count =
      std::max<int64_t>(1, std::min(pending, available / minimum));
  const int64_t share = available / count;
  // Leave space for subsequent workspace growth. Bound the retry even
  // when free bytes overstate the largest contiguous allocation.
  const int64_t step = std::max<int64_t>(1, (failed - minimum) / 8);
  return std::max(fallback, std::min(failed - step, share - step));
}

// Move layers out of crowded pools only if this reduces sum(layers^2/slots).
// The saving from removing a layer is (2*n-1)/slots, and the cost of adding
// one is (2*n+1)/slots. A strict improvement prevents cycling. Layer zero
// has already been bound and must keep its current slot count and pointers.
template <class Pool>
std::vector<int>
planQMoEDecode(const std::vector<Pool> &pools, const std::vector<int> &mapping,
               const std::vector<int32_t> &keySlot, int64_t experts) {
  auto plan = mapping;
  std::vector<int64_t> count(pools.size());
  for (int p : mapping)
    ++count[p];
  std::vector<int64_t> warm(mapping.size());
  for (size_t k = 0; k < keySlot.size(); ++k)
    if (keySlot[k] >= 0)
      ++warm[k / experts];
  for (;;) {
    int from = -1, to = -1;
    for (int p = 0; p < static_cast<int>(pools.size()); ++p) {
      if (!count[p] || !pools[p].slots)
        continue;
      if (count[p] > 1 &&
          (from < 0 || (2 * count[p] - 1) * pools[from].slots >
                           (2 * count[from] - 1) * pools[p].slots))
        from = p;
      if (to < 0 || (2 * count[p] + 1) * pools[to].slots <
                        (2 * count[to] + 1) * pools[p].slots)
        to = p;
    }
    if (from < 0 || to < 0 ||
        (2 * count[from] - 1) * pools[to].slots <=
            (2 * count[to] + 1) * pools[from].slots)
      break;
    // Drop as few cached experts as possible. The target pool starts
    // serving this layer on demand, with no proactive weight transfers.
    size_t layer = 0;
    for (size_t n = 1; n < mapping.size(); ++n)
      if (plan[n] == from && (!layer || warm[n] < warm[layer]))
        layer = n;
    if (!layer)
      break;
    plan[layer] = to;
    --count[from];
    ++count[to];
  }
  return plan;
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

// Slot indices are pool-local. Release only the moved layer's entries
// before changing its mapping, including any links in the eviction lists.
template <class Pool, class Discard>
void releaseQMoELayer(size_t layer, int64_t experts, Pool &pool,
                      std::vector<int32_t> &keySlot, Discard discard) {
  for (int64_t e = 0; e < experts; ++e) {
    int32_t &slot = keySlot[layer * experts + e];
    if (slot < 0)
      continue;
    discard(slot);
    pool.owner[slot] = -1;
    pool.free_slots.push_back(slot);
    slot = -1;
  }
}

// Allocate before changing ownership. A failed optional allocation must
// leave the working merged layout and all its warm experts untouched.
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
    releaseQMoELayer(n, experts, old, keySlot, [](int32_t) {});
    mapping[n] = target;
  }
  return true;
}

} // namespace hipdnn_ep

#endif // HIPDNN_EP_REAL_QMOE_POOL_BALANCE_H
