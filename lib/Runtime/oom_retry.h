/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include <algorithm>
#include <cstddef>

namespace hipdnn_ep {

// Reclaim reports physical bytes freed. Allocators still try the full request;
// only the hint for how much the next victim should shrink is reduced.
template <typename Error, typename Allocate, typename Reclaim>
Error retryOnOom(Error error, Error oom, size_t remaining, Allocate allocate,
                 Reclaim reclaim, bool may_reclaim = true) {
  while (may_reclaim && error == oom) {
    const size_t freed = reclaim(remaining);
    if (!freed)
      break;
    remaining -= std::min(remaining, freed);
    error = allocate();
  }
  return error;
}

} // namespace hipdnn_ep
