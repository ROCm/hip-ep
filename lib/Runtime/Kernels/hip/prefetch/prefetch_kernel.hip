/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// A buffer's bytes read and dropped, so that they sit in the device's
// last-level cache for whatever reads them next (hip_prefetch_bytes): a
// projection's weights, read while latency-bound work leaves the memory idle.

#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

__global__ void prefetchKernel(const uint4 *__restrict__ words, size_t count,
                               int *__restrict__ never) {
  uint32_t folded = 0;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint4 word = words[i];
    folded ^= word.x ^ word.y ^ word.z ^ word.w;
  }
  // Never true for a real sum of the words, but the loads cannot be dropped.
  if (folded == 0x9e3779b9u && never)
    *never = static_cast<int>(folded);
}

} // namespace

extern "C" int hip_prefetch_bytes(void *stream, const void *data, size_t bytes,
                                  int workgroups) {
  if (!data || workgroups <= 0) {
    std::fprintf(stderr, "[custom_kernels] hip_prefetch_bytes: invalid "
                         "arguments\n");
    return -1;
  }
  // The whole 16-byte words inside the range.
  const uintptr_t first = (reinterpret_cast<uintptr_t>(data) + 15) & ~uintptr_t{15};
  const uintptr_t end = reinterpret_cast<uintptr_t>(data) + bytes;
  if (end <= first + 16)
    return 0;
  const size_t count = (end - first) / 16;
  (void)hipGetLastError();
  hipLaunchKernelGGL(prefetchKernel, dim3(static_cast<unsigned>(workgroups)),
                     dim3(256), 0, static_cast<hipStream_t>(stream),
                     reinterpret_cast<const uint4 *>(first), count, nullptr);
  return static_cast<int>(hipGetLastError());
}
