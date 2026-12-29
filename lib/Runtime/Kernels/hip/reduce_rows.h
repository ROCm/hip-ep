/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * The summation order of the contiguous-row float reduction, shared by
 * reduce_sum_kernel.hip and the round_steps body of rms_norm_kernel.hip. The
 * latter must add in the same order as hip.reduce_mean to return its bits.
 */
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

// Block-wide sum via warp shuffles; the result is valid in thread 0. `lds`
// must hold one accumulator per warp (at most 32 for a 1024-thread block).
template <typename Acc>
__device__ __forceinline__ Acc reduce_block_sum(Acc v, Acc* lds) {
  for (int off = warpSize / 2; off > 0; off >>= 1)
    v += __shfl_down(v, off);
  const int lane = threadIdx.x % warpSize;
  const int wid = threadIdx.x / warpSize;
  if (lane == 0)
    lds[wid] = v;
  __syncthreads();
  const int nw = (blockDim.x + warpSize - 1) / warpSize;
  v = (threadIdx.x < nw) ? lds[threadIdx.x] : Acc(0);
  if (wid == 0) {
    for (int off = warpSize / 2; off > 0; off >>= 1)
      v += __shfl_down(v, off);
  }
  return v;
}

// Threads of the block that reduces one unsplit row of R elements, each thread
// reading `vec` consecutive elements per step. The shuffle reductions use
// warpSize (32 or 64 depending on the device), so a block must span at least
// one full 64-lane wave; fewer threads would make the offset-32 step read lanes
// that do not exist on wave64 devices.
inline int reduce_row_block_size(int64_t R, int vec) {
  const int64_t lanes = std::min<int64_t>((R + vec - 1) / vec, 256);
  int block = 64;
  while (block < lanes)
    block <<= 1;
  return block;
}
