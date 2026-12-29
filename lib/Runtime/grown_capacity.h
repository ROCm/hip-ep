/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_RUNTIME_GROWN_CAPACITY_H
#define HIPDNN_EP_RUNTIME_GROWN_CAPACITY_H

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hipdnn_ep {

// The capacity a grow-on-demand runtime buffer (a memory-pool domain, the
// shared workspace, an op scratch) is reallocated to when `needed` bytes no
// longer fit its `current` capacity.
//
// Each reallocation synchronizes the stream and frees the old buffer before
// allocating the new one. A demand that rises by a small step per inference
// (a dynamic extent that follows the KV-cache length, say) would pay that on
// every step if the buffer were regrown to exactly `needed`, and the freed
// blocks, each slightly too small for the next request, are not reused by an
// allocator that caches freed memory (the HIP runtime may keep them charged to
// the process). Growing to at least 1.5x the current capacity bounds the
// reallocations to O(log(final / first)) for any demand sequence and keeps the
// capacity at most 1.5x the largest demand; the capacities allocated over a
// buffer's life sum to about 3x the last one. The first allocation is exact,
// so warmup does not inflate a large initial request.
inline size_t grownCapacity(size_t current, size_t needed) {
  if (needed <= current)
    return current;
  if (current == 0)
    return needed;
  const size_t half = current / 2;
  const size_t grown = current > SIZE_MAX - half ? SIZE_MAX : current + half;
  return std::max(needed, grown);
}

} // namespace hipdnn_ep

#endif // HIPDNN_EP_RUNTIME_GROWN_CAPACITY_H
