/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#pragma once

#include "hip/env.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>

// One process per log. The runtime is also JIT-linked into each graph, so do
// not keep a process-wide ledger in a header static: those copies are distinct.
// The consumer reconstructs ownership from events, including pointer reuse.
namespace hipdnn_ep::memory_trace {
inline bool enabled() {
  static const bool value = env_enabled("HIPDNN_EP_MEMORY_TRACE");
  return value;
}

inline void event(const char *action, const void *owner, const char *category,
                  const char *backing, const void *ptr, size_t bytes = 0,
                  int64_t index = -1, int device = -1, int64_t tokens = -1) {
  if (!enabled())
    return;
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count();
  // A single stdio call keeps each record intact for concurrent allocators.
  fprintf(stderr,
          "[MEMORY] time_ns=%lld action=%s owner=%p category=%s backing=%s "
          "ptr=%p bytes=%zu index=%lld device=%d tokens=%lld\n",
          static_cast<long long>(ns), action, owner, category, backing, ptr,
          bytes, static_cast<long long>(index), device,
          static_cast<long long>(tokens));
}

// A driver allocation reserves capacity AND checks out a live buffer. Arena
// suballocations and allocator-cache hits only check out a live buffer.
inline void allocation(const void *owner, const char *category,
                       const char *backing, const void *ptr, size_t bytes,
                       bool success, int64_t index = -1) {
  if (!enabled())
    return;
  if (success) {
    event("reserve", owner, category, backing, ptr, bytes, index);
    event("alloc", owner, category, backing, ptr, bytes, index);
  } else {
    event("oom", owner, category, backing, nullptr, bytes, index);
  }
}

inline void deallocation(const void *owner, const char *backing,
                         const void *ptr, bool success) {
  if (ptr && success && enabled()) {
    event("free", owner, "unknown", backing, ptr);
    event("release", owner, "unknown", backing, ptr);
  }
}
} // namespace hipdnn_ep::memory_trace
