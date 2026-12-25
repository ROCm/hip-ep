/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DEVICE_MEMORY_ALLOCATOR_H
#define HIP_DEVICE_MEMORY_ALLOCATOR_H

#include "hip/device_memory_budget.h"
#include <hip/hip_runtime.h>

namespace hipdnn_ep::device_budget {

inline hipError_t allocate(void **out, size_t bytes) {
  *out = nullptr;
  Charge pending;
  uint64_t freed = 0;
  for (;;) {
    const bool charged = charge(bytes, pending);
    if (charged) {
      const auto status = hipMalloc(out, bytes);
      if (status == hipSuccess)
        break;
      release(pending);
      *out = nullptr;
      if (status != hipErrorOutOfMemory || !current().account)
        return status;
      (void)hipGetLastError();
    }
    const auto progress = reclaim(bytes, charged, freed);
    if (!progress)
      return hipErrorOutOfMemory;
    freed += progress;
  }
  if (!remember(*out, pending)) {
    (void)hipFree(*out);
    *out = nullptr;
    release(pending);
    return hipErrorOutOfMemory;
  }
  return hipSuccess;
}

inline hipError_t free(void *pointer) {
  const Charge charge = take(pointer);
  const auto status = hipFree(pointer);
  if (status == hipSuccess)
    release(charge);
  else
    (void)remember(pointer, charge);
  return status;
}

} // namespace hipdnn_ep::device_budget
#endif
