// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
#include "hip_custom_kernels.h"
#include "hip/native_sampling_abi.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {
constexpr int max_k = 64;
constexpr int max_candidates = max_k + HIP_EP_NATIVE_SAMPLING_MAX_EOS + 1;

struct Exclusions {
  int count;
  int32_t ids[HIP_EP_NATIVE_SAMPLING_MAX_EOS];
};

__device__ int pick_sorted(const __half *values, const int64_t *ids,
                           int candidates, int k, Exclusions eos, float p,
                           float temperature, double draw) {
  int kept[max_k + 1];
  int count = 0;
  for (int i = 0; i < candidates && count <= k; ++i) {
    bool excluded = false;
    for (int j = 0; j < eos.count; ++j)
      excluded |= ids[i] == eos.ids[j];
    if (!excluded)
      kept[count++] = i;
  }
  if (count <= k)
    return -1;

  // Match GenAI's FP32 softmax and nucleus normalization, followed by double
  // precision categorical selection. Leave draws near a numeric boundary or
  // within a tied score group to the reference CPU implementation.
  constexpr double boundary_guard = 1e-5;
  const float best = __half2float(values[kept[0]]);
  const float inv_temp = 1.f / temperature;
  float weights[max_k], total = 0;
  for (int i = 0; i < k; ++i) {
    weights[i] = expf((__half2float(values[kept[i]]) - best) * inv_temp);
    total += weights[i];
  }
  if (!(total > 0) || !isfinite(total))
    return -1;
  for (int i = 0; i < k; ++i)
    weights[i] /= total;
  int keep = k;
  float mass = 0;
  for (int i = 0; i < k; ++i) {
    mass += weights[i];
    if (p > 0 && p < 1) {
      if (fabsf(mass - p) < boundary_guard)
        return -1;
      if (mass >= p) {
        keep = i + 1;
        break;
      }
    }
  }

  const float inv_mass = 1.f / mass;
  double normalized_total = 0;
  for (int i = 0; i < keep; ++i) {
    weights[i] *= inv_mass;
    normalized_total += weights[i];
  }
  double cdf = 0;
  int picked = 0;
  for (; picked < keep - 1; ++picked) {
    cdf += weights[picked] / normalized_total;
    if (fabs(cdf - draw) < boundary_guard)
      return -1;
    if (draw < cdf)
      break;
  }
  if ((picked > 0 && __heq(values[kept[picked - 1]], values[kept[picked]])) ||
      __heq(values[kept[picked]], values[kept[picked + 1]]))
    return -1;
  return static_cast<int>(ids[kept[picked]]);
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

// The high bits order finite FP16 scores. Inverting the ID breaks ties in
// favor of the first token, including ties between positive and negative zero.
// Zero and UINT64_MAX are reserved for empty lanes and CPU fallback.
__device__ __forceinline__ uint64_t block_max(uint64_t key) {
  __shared__ uint64_t wave_max[kRadixThreads / 32];
  const unsigned lane = threadIdx.x % warpSize;
  const unsigned wave = threadIdx.x / warpSize;
  for (unsigned d = warpSize / 2; d; d >>= 1) {
    const auto other = __shfl_down(key, d);
    key = key > other ? key : other;
  }
  if (lane == 0)
    wave_max[wave] = key;
  __syncthreads();
  if (wave == 0) {
    key = lane < blockDim.x / warpSize ? wave_max[lane] : 0;
    for (unsigned d = blockDim.x / warpSize / 2; d; d >>= 1) {
      const auto other = __shfl_down(key, d);
      key = key > other ? key : other;
    }
  }
  return key;
}

__global__ void MaskedArgmax(const __half *logits, int vocab, Exclusions eos,
                             uint64_t *partials) {
  uint64_t best = 0;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < static_cast<uint32_t>(vocab); i += gridDim.x * blockDim.x) {
    const uint16_t bits = __half_as_ushort(logits[i]);
    bool masked = false;
    for (int j = 0; j < eos.count; ++j)
      masked |= i == static_cast<uint32_t>(eos.ids[j]);
    if (masked)
      continue;
    const uint64_t key = fp16_nonfinite_bits(bits)
                             ? UINT64_MAX
                             : (uint64_t{fp16_order_bits(bits)} << 32) | ~i;
    best = key > best ? key : best;
  }
  best = block_max(best);
  if (threadIdx.x == 0)
    partials[blockIdx.x] = best;
}

__global__ void CommitArgmax(const uint64_t *partials, unsigned count,
                             int64_t *device_token, int32_t *host_token) {
  const uint64_t best =
      block_max(threadIdx.x < count ? partials[threadIdx.x] : 0);
  if (threadIdx.x == 0) {
    const int32_t token = best == 0 || best == UINT64_MAX
                              ? -1
                              : static_cast<int32_t>(~static_cast<uint32_t>(best));
    *device_token = token;
    *host_token = token;
  }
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
                                 double uniform, int64_t *device_token,
                                 int32_t *host_token) {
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
    int token = -1;
    if (w->valid && !w->flags && w->total >= rank && w->candidate_count == rank)
      token = pick_sorted(values, ids, rank, k, eos, p, temperature, uniform);
    *device_token = token;
    *host_token = token;
  }
}
} // namespace

extern "C" HIP_KERNEL_API int
hip_ep_launch_native_sample_v1(const HipEpNativeSamplingV1 *request,
                               void *decoder_stream) {
  if (!request)
    return -1;
  const auto &r = *request;
  const int count = r.top_k + r.mask_count + 1;
  if (r.top_k < 2 || r.top_k > max_k || r.mask_count < 0 ||
      r.mask_count > HIP_EP_NATIVE_SAMPLING_MAX_EOS || count > r.vocab ||
      r.scratch_bytes < sizeof(RadixWorkspace) || !r.logits || !r.scratch ||
      !r.device_token || !r.host_token || !decoder_stream)
    return -1;
  const auto *logits = static_cast<const __half *>(r.logits);
  auto *w = static_cast<RadixWorkspace *>(r.scratch);
  const auto stream = static_cast<hipStream_t>(decoder_stream);
  Exclusions eos{};
  eos.count = r.mask_count;
  for (int i = 0; i < r.mask_count; ++i)
    eos.ids[i] = r.masked[i];
  const unsigned blocks = static_cast<unsigned>(
      (r.vocab - 1) / kRadixThreads + 1 < kRadixBlocks
          ? (r.vocab - 1) / kRadixThreads + 1
          : kRadixBlocks);
  if (hipMemsetAsync(&w->flags, 0, sizeof(w->flags), stream) != hipSuccess ||
      hipMemsetAsync(&w->candidate_count, 0, 2 * sizeof(uint32_t), stream) != hipSuccess)
    return -1;
  RadixHistogram<0><<<blocks, kRadixThreads, 0, stream>>>(logits, r.vocab, w);
  RadixReduceHigh<<<1, 256, 0, stream>>>(w, blocks, count);
  RadixHistogram<1><<<blocks, kRadixThreads, 0, stream>>>(logits, r.vocab, w);
  RadixReduceLow<<<1, 256, 0, stream>>>(w, blocks, count);
  RadixCompact<<<blocks, kRadixThreads, 0, stream>>>(logits, r.vocab, w, count);
  RadixSortAndPick<<<1, kRadixSortThreads, 0, stream>>>(
      w, count, r.top_k, eos, r.top_p, r.temperature, r.draw,
      r.device_token, r.host_token);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" HIP_KERNEL_API int
hip_ep_launch_native_greedy_v1(const HipEpNativeSamplingV1 *request,
                               void *decoder_stream) {
  if (!request || request->top_k != 1 || request->vocab <= 0 ||
      request->mask_count < 0 || request->mask_count > HIP_EP_NATIVE_SAMPLING_MAX_EOS ||
      !request->logits || !request->scratch || !request->device_token ||
      !request->host_token || !decoder_stream)
    return -1;
  const auto &r = *request;
  static_assert(kRadixBlocks <= kRadixThreads);
  const int tiles = (r.vocab - 1) / kRadixThreads + 1;
  const unsigned blocks = tiles < kRadixBlocks ? tiles : kRadixBlocks;
  if (r.scratch_bytes < blocks * sizeof(uint64_t))
    return -1;
  Exclusions eos{};
  eos.count = r.mask_count;
  for (int i = 0; i < r.mask_count; ++i)
    eos.ids[i] = r.masked[i];
  auto *partials = static_cast<uint64_t *>(r.scratch);
  const auto stream = static_cast<hipStream_t>(decoder_stream);
  MaskedArgmax<<<blocks, kRadixThreads, 0, stream>>>(
      static_cast<const __half *>(r.logits), r.vocab, eos, partials);
  if (hipGetLastError() != hipSuccess)
    return -1;
  CommitArgmax<<<1, kRadixThreads, 0, stream>>>(partials, blocks,
                                               r.device_token, r.host_token);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}
