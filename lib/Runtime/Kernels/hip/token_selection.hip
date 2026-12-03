// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
#include "hip_custom_kernels.h"
#include <cmath>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#ifndef __HIP_DEVICE_COMPILE__
#include "../../../../morphizen/ort-bridge/src/roctx-range.hpp"
#endif

#include "token_selection.h"
#include <algorithm>
#include <climits>

namespace {
using namespace token_selection;

// Represent a (score, lowest original ID) pair with unsigned integer ordering.
// Reserve zero for masked lanes and the largest key for a required CPU
// fallback.
__device__ uint64_t argmax_key(float value, unsigned id) {
  if (isnan(value))
    return UINT64_MAX;
  unsigned bits = __float_as_uint(value == 0.f ? 0.f : value);
  unsigned ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
  return (static_cast<uint64_t>(ordered) << 32) | ~id;
}

__device__ uint64_t block_max(uint64_t best) {
  __shared__ uint64_t waves[8];
  const unsigned lane = threadIdx.x % warpSize;
  const unsigned wave = threadIdx.x / warpSize;
  for (unsigned step = warpSize / 2; step; step /= 2) {
    auto other = __shfl_down(best, step);
    if (other > best)
      best = other;
  }
  if (lane == 0)
    waves[wave] = best;
  __syncthreads();
  if (wave == 0) {
    best = lane < blockDim.x / warpSize ? waves[lane] : 0;
    for (unsigned step = warpSize / 2; step; step /= 2) {
      auto other = __shfl_down(best, step);
      if (other > best)
        best = other;
    }
  }
  return best;
}

__global__ void MaskedArgmax(const __half *logits, int vocab, Exclusions eos,
                             uint64_t *partials) {
  uint64_t best = 0;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab;
       i += gridDim.x * blockDim.x) {
    bool excluded = false;
    for (int j = 0; j < eos.count; ++j)
      excluded |= i == eos.ids[j];
    if (!excluded) {
      auto key = argmax_key(__half2float(logits[i]), static_cast<unsigned>(i));
      if (key > best)
        best = key;
    }
  }
  best = block_max(best);
  if (threadIdx.x == 0)
    partials[blockIdx.x] = best;
}

__global__ void CommitArgmax(const uint64_t *partials, unsigned count,
                             int32_t *out) {
  auto best = block_max(threadIdx.x < count ? partials[threadIdx.x] : 0);
  if (threadIdx.x == 0) {
    const uint32_t score = static_cast<uint32_t>(best >> 32);
    const bool nonfinite = score <= 0x007fffffu || score >= 0xff800000u;
    *out = nonfinite ? -1 : static_cast<int32_t>(~best);
  }
}

__global__ void PickToken(const __half *values, const int64_t *ids,
                          int candidates, int k, Exclusions eos, float p,
                          float temperature, double uniform, int32_t *out) {
  pick_sorted(values, ids, candidates, k, eos, p, temperature, uniform, out);
}

int candidate_count(int64_t vocab, int k, int excluded) {
  if (vocab <= 0 || vocab >= INT_MAX || k < 1 || k > max_k || excluded < 0 ||
      excluded > max_eos || k + excluded >= vocab)
    return 0;
  return k + excluded + (k > 1);
}
} // namespace

extern "C" HIP_KERNEL_API size_t hip_token_selection_scratch_v1(int64_t vocab,
                                                                int k,
                                                                int excluded) {
  const int count = candidate_count(vocab, k, excluded);
  if (!count)
    return 0;
  return sizeof(Scratch) + hip_top_k_workspace_bytes(0, 1, &vocab, count);
}

extern "C" HIP_KERNEL_API int hip_token_selection_supported_v1() {
  int device;
  hipDeviceProp_t props{};
  if (hipGetDevice(&device) != hipSuccess ||
      hipGetDeviceProperties(&props, device) != hipSuccess)
    return 0;
  const char *arch = props.gcnArchName;
  return strncmp(arch, "gfx1151", 7) == 0 && (arch[7] == 0 || arch[7] == ':');
}

extern "C" HIP_KERNEL_API int
hip_token_selection_pick_v1(const void *logits, int64_t vocab, int k, float p,
                            float temperature, double uniform,
                            const int32_t *masked, int nmask, void *storage,
                            size_t capacity, int32_t *host_id) {
  const int count = candidate_count(vocab, k, nmask);
  if (!count || !logits || !host_id || !storage || (nmask && !masked) ||
      (k > 1 &&
       (!(temperature > 0.f) || !std::isfinite(temperature) ||
        !(p >= 0.f && p <= 1.f) || !(uniform >= 0. && uniform < 1.))) ||
      capacity < hip_token_selection_scratch_v1(vocab, k, nmask))
    return -1;
#ifndef __HIP_DEVICE_COMPILE__
  static const std::string label =
      morphizen::roctx::enabled() ? "hip_ep.op.TokenSelection" : "";
  morphizen::roctx::Range scope(label);
#endif
  auto *s = static_cast<Scratch *>(storage);
  Exclusions eos{};
  eos.count = nmask;
  for (int i = 0; i < nmask; ++i)
    eos.ids[i] = masked[i];
  // OGA invokes this after the synchronous ORT decoder Run has completed.
  if (k == 1) {
    const unsigned blocks =
        static_cast<unsigned>(std::min<int64_t>(128, (vocab + 255) / 256));
    MaskedArgmax<<<blocks, 256>>>(static_cast<const __half *>(logits),
                                  static_cast<int>(vocab), eos, s->partials);
    CommitArgmax<<<1, 256>>>(s->partials, blocks, &s->result);
  } else if (token_selection::launch_fused(static_cast<const __half *>(logits),
                                           vocab, count, k, eos, p, temperature,
                                           uniform, s) != 0) {
    if (hip_top_k(nullptr, logits, s->values, s->ids, 0, 1, 1, 1, &vocab, count,
                  HIP_DTYPE_FLOAT16, s + 1, capacity - sizeof(Scratch)))
      return -1;
    PickToken<<<1, 1>>>(s->values, s->ids, count, k, eos, p, temperature,
                        uniform, &s->result);
  }
  if (hipGetLastError() != hipSuccess)
    return -1;
  return hipMemcpy(host_id, &s->result, sizeof(*host_id),
                   hipMemcpyDeviceToHost) == hipSuccess
             ? 0
             : -1;
}
