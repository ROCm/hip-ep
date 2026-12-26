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
                             int32_t *out, int32_t *reason) {
  auto best = block_max(threadIdx.x < count ? partials[threadIdx.x] : 0);
  if (threadIdx.x == 0) {
    const uint32_t score = static_cast<uint32_t>(best >> 32);
    const bool nonfinite = score <= 0x007fffffu || score >= 0xff800000u;
    *out = nonfinite ? -1 : static_cast<int32_t>(~best);
    *reason = nonfinite ? fallback_nonfinite : fallback_none;
  }
}

__global__ void PickToken(const __half *values, const int64_t *ids,
                          int candidates, int k, Exclusions eos, float p,
                          float temperature, double uniform, int32_t *out,
                          int32_t *reason) {
  int local_reason = fallback_none;
  pick_sorted(values, ids, candidates, k, eos, p, temperature, uniform, out,
              &local_reason);
  *reason = *out < 0 ? (local_reason ? local_reason : fallback_invalid)
                     : fallback_none;
}

// Sampler-specific FP16 radix selection.  The generic ONNX TopK kernels are
// deliberately left untouched; this path only needs the top k+excluded+1
// scores for one row and never materializes a full sorted vocabulary.
constexpr int kRadixBlocks = 128;
constexpr int kRadixThreads = 256;
constexpr int kRadixSortThreads = 128;

struct RadixWorkspace {
  uint32_t hist[kRadixBlocks * 256];
  uint32_t flags;
  uint32_t valid;
  uint32_t total;
  uint32_t threshold_high;
  uint32_t count_above_high;
  uint32_t threshold_low;
  uint32_t count_above_low;
  uint32_t count_equal;
  uint32_t threshold_key;
  uint32_t count_above;
  uint32_t need_threshold;
  uint32_t candidate_count;
  uint32_t tie_taken;
  uint16_t cand_keys[max_candidates];
  int64_t cand_ids[max_candidates];
};

__device__ __forceinline__ uint16_t fp16_order_bits(uint16_t bits) {
  if ((bits & 0x7fffu) == 0)
    bits = 0; // canonicalize signed zero
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                          : static_cast<uint16_t>(bits ^ 0x8000u);
}

__device__ __forceinline__ bool fp16_nonfinite_bits(uint16_t bits) {
  return (bits & 0x7c00u) == 0x7c00u;
}

__device__ __forceinline__ __half fp16_order_to_half(uint16_t key) {
  const uint16_t bits = (key & 0x8000u) ? static_cast<uint16_t>(key ^ 0x8000u)
                                        : static_cast<uint16_t>(~key);
  return __ushort_as_half(bits);
}

template <int Pass>
__global__ void RadixHistogram(const __half *logits, int vocab,
                               RadixWorkspace *w) {
  __shared__ uint32_t s_hist[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x)
    s_hist[i] = 0;
  __syncthreads();
  const uint16_t high = Pass ? static_cast<uint16_t>(w->threshold_high) : 0;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab;
       i += gridDim.x * blockDim.x) {
    const uint16_t bits = __half_as_ushort(logits[i]);
    if (fp16_nonfinite_bits(bits)) {
      atomicOr(&w->flags, 1u);
      continue;
    }
    const uint16_t key = fp16_order_bits(bits);
    if (Pass == 0)
      atomicAdd(&s_hist[key >> 8], 1u);
    else if ((key >> 8) == high)
      atomicAdd(&s_hist[key & 0xffu], 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += blockDim.x)
    w->hist[blockIdx.x * 256 + i] = s_hist[i];
}

__global__ void RadixReduceHigh(RadixWorkspace *w, uint32_t blocks,
                                uint32_t rank) {
  __shared__ uint32_t s_hist[256];
  const int t = threadIdx.x;
  uint32_t sum = 0;
  for (uint32_t b = 0; b < blocks; ++b)
    sum += w->hist[b * 256 + t];
  s_hist[t] = sum;
  __syncthreads();
  if (t == 0) {
    uint32_t total = 0;
    for (int i = 0; i < 256; ++i)
      total += s_hist[i];
    w->total = total;
    if (w->flags || total < rank) {
      w->valid = 0;
      w->threshold_high = 0;
      w->count_above_high = 0;
      return;
    }
    w->valid = 1;
    uint32_t cum = 0;
    for (int i = 255; i >= 0; --i) {
      const uint32_t c = s_hist[i];
      if (cum + c >= rank) {
        w->threshold_high = static_cast<uint32_t>(i);
        w->count_above_high = cum;
        break;
      }
      cum += c;
    }
  }
}

__global__ void RadixReduceLow(RadixWorkspace *w, uint32_t blocks,
                               uint32_t rank) {
  __shared__ uint32_t s_hist[256];
  const int t = threadIdx.x;
  uint32_t sum = 0;
  for (uint32_t b = 0; b < blocks; ++b)
    sum += w->hist[b * 256 + t];
  s_hist[t] = sum;
  __syncthreads();
  if (t == 0) {
    if (!w->valid) {
      w->threshold_low = 0;
      w->count_above_low = 0;
      w->count_equal = 0;
      w->threshold_key = 0;
      w->count_above = 0;
      w->need_threshold = 0;
      return;
    }
    const uint32_t high = w->threshold_high;
    const uint32_t above = w->count_above_high;
    const uint32_t need = rank - above;
    uint32_t cum = 0;
    for (int i = 255; i >= 0; --i) {
      const uint32_t c = s_hist[i];
      if (cum + c >= need) {
        w->threshold_low = static_cast<uint32_t>(i);
        w->count_above_low = cum;
        w->count_equal = c;
        w->threshold_key = (high << 8) | static_cast<uint32_t>(i);
        w->count_above = above + cum;
        w->need_threshold = rank - w->count_above;
        break;
      }
      cum += c;
    }
  }
}

__global__ void RadixCompact(const __half *logits, int vocab,
                             RadixWorkspace *w, uint32_t rank) {
  if (!w->valid)
    return;
  const uint32_t threshold = w->threshold_key;
  const uint32_t need = w->need_threshold;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab;
       i += gridDim.x * blockDim.x) {
    const uint16_t bits = __half_as_ushort(logits[i]);
    if (fp16_nonfinite_bits(bits))
      continue;
    const uint16_t key = fp16_order_bits(bits);
    if (key > threshold) {
      const uint32_t pos = atomicAdd(&w->candidate_count, 1u);
      if (pos < rank) {
        w->cand_keys[pos] = key;
        w->cand_ids[pos] = i;
      }
    } else if (key == threshold) {
      const uint32_t tie = atomicAdd(&w->tie_taken, 1u);
      if (tie < need) {
        const uint32_t pos = atomicAdd(&w->candidate_count, 1u);
        if (pos < rank) {
          w->cand_keys[pos] = key;
          w->cand_ids[pos] = i;
        }
      }
    }
  }
}

__device__ __forceinline__ bool radix_better(uint16_t ka, int64_t ia,
                                             uint16_t kb, int64_t ib) {
  return ka > kb || (ka == kb && ia < ib);
}

__global__ void RadixSortAndPick(RadixWorkspace *w, uint32_t rank, int k,
                                 Exclusions eos, float p, float temperature,
                                 double uniform, int32_t *out,
                                 int32_t *reason) {
  __shared__ uint16_t keys[kRadixSortThreads];
  __shared__ int64_t ids[kRadixSortThreads];
  __shared__ __half values[kRadixSortThreads];
  const int t = threadIdx.x;
  if (t < kRadixSortThreads) {
    if (t < rank) {
      keys[t] = w->cand_keys[t];
      ids[t] = w->cand_ids[t];
      values[t] = fp16_order_to_half(keys[t]);
    } else {
      keys[t] = 0;
      ids[t] = INT64_MAX;
      values[t] = __ushort_as_half(0);
    }
  }
  __syncthreads();
  for (int size = 2; size <= kRadixSortThreads; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      if (t < kRadixSortThreads) {
        const int j = t ^ stride;
        if (j > t) {
          const bool swap =
              (t & size) == 0
                  ? radix_better(keys[j], ids[j], keys[t], ids[t])
                  : radix_better(keys[t], ids[t], keys[j], ids[j]);
          if (swap) {
            const uint16_t tk = keys[t];
            keys[t] = keys[j];
            keys[j] = tk;
            const int64_t ti = ids[t];
            ids[t] = ids[j];
            ids[j] = ti;
            const __half tv = values[t];
            values[t] = values[j];
            values[j] = tv;
          }
        }
      }
      __syncthreads();
    }
  }
  if (t == 0) {
    if (!w->valid || w->flags || w->total < rank ||
        w->candidate_count != rank) {
      *out = -1;
      *reason = w->flags ? fallback_nonfinite : fallback_invalid;
      return;
    }
    int local_reason = fallback_none;
    pick_sorted(values, ids, static_cast<int>(rank), k, eos, p, temperature,
                uniform, out, &local_reason);
    *reason = *out < 0 ? (local_reason ? local_reason : fallback_invalid)
                       : fallback_none;
  }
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
  const size_t legacy = hip_top_k_workspace_bytes(0, 1, &vocab, count);
  const size_t radix = k > 1 ? sizeof(RadixWorkspace) : 0;
  return sizeof(Scratch) + std::max(legacy, radix);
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
    CommitArgmax<<<1, 256>>>(s->partials, blocks, &s->result, &s->reason);
  } else if (token_selection::launch_fused(static_cast<const __half *>(logits),
                                           vocab, count, k, eos, p, temperature,
                                           uniform, s, nullptr, &s->result,
                                           &s->reason) != 0) {
    if (hip_top_k(nullptr, logits, s->values, s->ids, 0, 1, 1, 1, &vocab, count,
                  HIP_DTYPE_FLOAT16, s + 1, capacity - sizeof(Scratch)))
      return -1;
    PickToken<<<1, 1>>>(s->values, s->ids, count, k, eos, p, temperature,
                        uniform, &s->result, &s->reason);
  }
  if (hipGetLastError() != hipSuccess)
    return -1;
  return hipMemcpy(host_id, &s->result, sizeof(*host_id),
                   hipMemcpyDeviceToHost) == hipSuccess
             ? 0
             : -1;
}

extern "C" HIP_KERNEL_API int
hip_token_selection_pick_v2(const void *logits, int64_t vocab, int k, float p,
                            float temperature, double uniform,
                            const int32_t *masked, int nmask, void *storage,
                            size_t capacity, int32_t *host_id, int32_t *reason,
                            int mapped, int radix) {
  const int count = candidate_count(vocab, k, nmask);
  if (!count || !logits || !host_id || !reason || !storage ||
      (nmask && !masked) || (mapped != 0 && mapped != 1) ||
      (radix != 0 && radix != 1) ||
      (k > 1 &&
       (!(temperature > 0.f) || !std::isfinite(temperature) ||
        !(p >= 0.f && p <= 1.f) || !(uniform >= 0. && uniform < 1.))) ||
      capacity < hip_token_selection_scratch_v1(vocab, k, nmask) ||
      (reinterpret_cast<uintptr_t>(host_id) % alignof(int32_t)) != 0 ||
      (reinterpret_cast<uintptr_t>(reason) % alignof(int32_t)) != 0)
    return -1;
  int device;
  if (hipGetDevice(&device) != hipSuccess)
    return -1;
  hipPointerAttribute_t out_attr{};
  hipPointerAttribute_t reason_attr{};
  hipPointerAttribute_t in_attr{};
  const hipError_t out_error = hipPointerGetAttributes(&out_attr, host_id);
  const hipError_t reason_error = hipPointerGetAttributes(&reason_attr, reason);
  const hipError_t in_error = hipPointerGetAttributes(&in_attr, logits);
  if (out_error != hipSuccess || reason_error != hipSuccess ||
      in_error != hipSuccess ||
      out_attr.type != hipMemoryTypeHost || out_attr.devicePointer == nullptr ||
      out_attr.device != device ||
      reason_attr.type != hipMemoryTypeHost ||
      reason_attr.devicePointer == nullptr ||
      reason_attr.device != device ||
      in_attr.device != device ||
      (in_attr.type != hipMemoryTypeDevice &&
       in_attr.type != hipMemoryTypeUnified))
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
  const hipStream_t stream = hipStreamPerThread;
  int32_t *out = mapped ? host_id : &s->result;
  int32_t *reason_dst = mapped ? reason : &s->reason;
  (void)hipGetLastError();
  if (k == 1) {
    const unsigned blocks =
        static_cast<unsigned>(std::min<int64_t>(128, (vocab + 255) / 256));
    MaskedArgmax<<<blocks, 256, 0, stream>>>(
        static_cast<const __half *>(logits), static_cast<int>(vocab), eos,
        s->partials);
    CommitArgmax<<<1, 256, 0, stream>>>(s->partials, blocks, out, reason_dst);
  } else if (radix) {
    auto *w = reinterpret_cast<RadixWorkspace *>(s + 1);
    const unsigned blocks = static_cast<unsigned>(std::min<int64_t>(
        kRadixBlocks, (vocab + kRadixThreads - 1) / kRadixThreads));
    if (hipMemsetAsync(&w->flags, 0, sizeof(w->flags), stream) != hipSuccess ||
        hipMemsetAsync(&w->candidate_count, 0, 2 * sizeof(uint32_t), stream) !=
            hipSuccess) {
      hipStreamSynchronize(stream);
      return -1;
    }
    RadixHistogram<0><<<blocks, kRadixThreads, 0, stream>>>(
        static_cast<const __half *>(logits), static_cast<int>(vocab), w);
    RadixReduceHigh<<<1, 256, 0, stream>>>(w, blocks, count);
    RadixHistogram<1><<<blocks, kRadixThreads, 0, stream>>>(
        static_cast<const __half *>(logits), static_cast<int>(vocab), w);
    RadixReduceLow<<<1, 256, 0, stream>>>(w, blocks, count);
    RadixCompact<<<blocks, kRadixThreads, 0, stream>>>(
        static_cast<const __half *>(logits), static_cast<int>(vocab), w, count);
    RadixSortAndPick<<<1, kRadixSortThreads, 0, stream>>>(
        w, count, k, eos, p, temperature, uniform, out, reason_dst);
  } else if (token_selection::launch_fused(
                 static_cast<const __half *>(logits), vocab, count, k, eos, p,
                 temperature, uniform, s, stream, out, reason_dst) != 0) {
    if (hip_top_k(stream, logits, s->values, s->ids, 0, 1, 1, 1, &vocab, count,
                  HIP_DTYPE_FLOAT16, s + 1, capacity - sizeof(Scratch))) {
      hipStreamSynchronize(stream);
      return -1;
    }
    PickToken<<<1, 1, 0, stream>>>(s->values, s->ids, count, k, eos, p,
                                   temperature, uniform, out, reason_dst);
  }
  if (hipGetLastError() != hipSuccess) {
    hipStreamSynchronize(stream);
    return -1;
  }
  if (!mapped) {
    if (hipMemcpyAsync(host_id, &s->result, sizeof(*host_id),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(reason, &s->reason, sizeof(*reason),
                       hipMemcpyDeviceToHost, stream) != hipSuccess) {
      hipStreamSynchronize(stream);
      return -1;
    }
  }
  return hipStreamSynchronize(stream) == hipSuccess ? 0 : -1;
}
