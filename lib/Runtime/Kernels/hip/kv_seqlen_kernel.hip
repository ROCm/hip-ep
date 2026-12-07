/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Valid-row counts to the GQA seqlens_k form on the device, so an attention
// over a nonpad_kv_seqlen-bounded buffer needs no host sync per step.
//
// A count outside [min_len, max_len] is clamped into it and raises the device
// error flag, which the runtime reports after the graph's stream sync. Left
// alone, a count above the buffer rows would read past K/V, a count of 0
// would become the -1 that fused prefill and the decomposed path read as a
// fresh prefill over all query rows, and a count above INT32_MAX would
// overflow the int seqlens_k + 1 the attention kernels compute.

#include <hip/hip_runtime.h>
#include <cstdint>

#include "hip_custom_kernels.h"

namespace {

__global__ void lengths_to_seqlens_k_kernel(const int64_t *__restrict__ lengths,
                                            int32_t *__restrict__ seqlens_k,
                                            int64_t n, int64_t min_len,
                                            int64_t max_len,
                                            int *device_error_flag) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int64_t len = lengths[i];
  if (len < min_len || len > max_len) {
    if (device_error_flag)
      *device_error_flag = -1;
    len = len < min_len ? min_len : max_len;
  }
  seqlens_k[i] = static_cast<int32_t>(len - 1);
}

} // namespace

extern "C" int hip_lengths_to_seqlens_k(void *stream, const int64_t *lengths,
                                        int32_t *seqlens_k, int64_t n,
                                        int64_t min_len, int64_t max_len,
                                        int *device_error_flag) {
  if (n <= 0)
    return 0;
  if (max_len > INT32_MAX)
    max_len = INT32_MAX;
  if (min_len < 1 || min_len > max_len)
    return -1;
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  const int block = 64;
  hipLaunchKernelGGL(lengths_to_seqlens_k_kernel,
                     dim3(static_cast<unsigned>((n + block - 1) / block)),
                     dim3(block), 0, s, lengths, seqlens_k, n, min_len,
                     max_len, device_error_flag);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}
