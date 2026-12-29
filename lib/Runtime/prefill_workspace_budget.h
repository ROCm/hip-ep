/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_PREFILL_WORKSPACE_BUDGET_H
#define HIPDNN_EP_PREFILL_WORKSPACE_BUDGET_H

#include <algorithm>
#include <cstddef>
#include <limits>

namespace hipdnn_ep {

constexpr size_t kExpertCacheDesktopReserve = size_t{1} << 30;

constexpr size_t subtractAtMost(size_t bytes, size_t charge) {
  return bytes - std::min(bytes, charge);
}

// The late pool is already charged against free memory. Count it toward the
// reserve as well, then charge the larger of the remainder and QMoE scratch.
// Splitting the subtraction avoids overflowing when adding the forecasts.
struct PrefillWorkspaceBudget {
  size_t available;
  size_t remaining_reserve;

  constexpr PrefillWorkspaceBudget(size_t free, size_t desktop,
                                   size_t late_pool, size_t pending_reserve)
      : available(subtractAtMost(subtractAtMost(free, desktop), late_pool)),
        remaining_reserve(subtractAtMost(pending_reserve, late_pool)) {}

  constexpr size_t forExperts(size_t pending_scratch) const {
    return subtractAtMost(available,
                          std::max(remaining_reserve, pending_scratch));
  }
};

struct WorkspaceGrowth {
  size_t target;
  size_t pending;
};

// Prioritize the requested size. Limit only the geometric growth above that
// size, and count the net driver allocation after freeing the old buffer.
constexpr WorkspaceGrowth
planWorkspaceGrowth(size_t capacity, size_t requested, size_t reclaimable,
                    size_t headroom = std::numeric_limits<size_t>::max()) {
  if (requested <= capacity)
    return {capacity, 0};
  const size_t preferred =
      capacity > std::numeric_limits<size_t>::max() - capacity / 2
          ? requested
          : std::max(requested, capacity + capacity / 2);
  const size_t pending = std::max(requested - reclaimable,
                                  std::min(preferred - reclaimable, headroom));
  return {pending + reclaimable, pending};
}

} // namespace hipdnn_ep

#endif // HIPDNN_EP_PREFILL_WORKSPACE_BUDGET_H
