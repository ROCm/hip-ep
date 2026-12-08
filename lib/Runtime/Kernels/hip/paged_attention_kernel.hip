/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

extern "C" int hip_paged_attention_wmma(
    void *stream, const void *query, const void *key_cache,
    const void *value_cache, const int32_t *past, const int32_t *table,
    void *output, int tokens, int heads, int kv_heads, int page_size,
    float scale, const int *error, int heads_per_block, float *decode_scratch);

namespace {

constexpr int kHeadSize = 64;
constexpr int kMaximumContext = 4096;
constexpr int kMaximumSeparateContext = 32768;
constexpr int kThreads = 128;

template <int MaximumContext = kMaximumContext>
__global__ void Validate(const int32_t *cumulative, const int32_t *past,
                         const int32_t *table, int tokens, int batch,
                         int columns, int blocks, int page_size,
                         int rotary_length, int *error) {
  const int request = blockIdx.x;
  const int start = cumulative[request];
  const int end = cumulative[request + 1];
  const int prefix = past[request];
  if (cumulative[0] != 0 || cumulative[batch] != tokens || start < 0 ||
      end <= start || end > tokens || prefix < 0 ||
      prefix > MaximumContext || end - start > MaximumContext - prefix) {
    if (threadIdx.x == 0)
      atomicExch(error, -1);
    return;
  }
  const int length = prefix + end - start;
  if (length > rotary_length ||
      static_cast<int64_t>(length) > static_cast<int64_t>(columns) * page_size) {
    if (threadIdx.x == 0)
      atomicExch(error, -1);
    return;
  }
  const int pages = (length - 1) / page_size + 1;
  for (int page = blockIdx.y * blockDim.x + threadIdx.x; page < pages;
       page += blockDim.x * gridDim.y) {
    const int physical = table[static_cast<int64_t>(request) * columns + page];
    if (physical < 0 || physical >= blocks)
      atomicExch(error, -1);
    for (int previous = 0; previous < page; ++previous) {
      if (physical == table[static_cast<int64_t>(request) * columns + previous])
        atomicExch(error, -1);
    }
    const int write_begin = max(0, prefix - page * page_size);
    const int write_end = min(page_size, length - page * page_size);
    if (write_begin >= write_end)
      continue;
    for (int other = 0; other < batch; ++other) {
      if (other == request)
        continue;
      const int other_start = cumulative[other];
      const int other_end = cumulative[other + 1];
      const int other_prefix = past[other];
      if (other_start < 0 || other_end <= other_start || other_end > tokens ||
          other_prefix < 0 || other_prefix > MaximumContext ||
          other_end - other_start > MaximumContext - other_prefix)
        continue;
      const int other_length = other_prefix + other_end - other_start;
      const int other_pages = (other_length - 1) / page_size + 1;
      if (other_pages > columns)
        continue;
      for (int other_page = 0; other_page < other_pages; ++other_page) {
        if (physical == table[static_cast<int64_t>(other) * columns + other_page] &&
            write_begin < min(page_size, other_length - other_page * page_size))
          atomicExch(error, -1);
      }
    }
  }
}

__global__ void ValidateSingleInt8(
    const int32_t *cumulative, const int32_t *past, const int32_t *table,
    int tokens, int columns, int blocks, int page_size, int *error) {
  const int start = cumulative[0];
  const int end = cumulative[1];
  const int prefix = past[0];
  if (start != 0 || end != tokens || end <= start || prefix < 0 ||
      prefix > 262144 || end - start > 262144 - prefix) {
    if (threadIdx.x == 0)
      atomicExch(error, -1);
    return;
  }
  const int length = prefix + end - start;
  if (static_cast<int64_t>(length) >
      static_cast<int64_t>(columns) * page_size) {
    if (threadIdx.x == 0)
      atomicExch(error, -1);
    return;
  }
  __shared__ unsigned seen[32];
  if (threadIdx.x < 32)
    seen[threadIdx.x] = 0;
  __syncthreads();
  const int pages = (length - 1) / page_size + 1;
  for (int page = threadIdx.x; page < pages; page += blockDim.x) {
    const int physical = table[page];
    if (physical < 0 || physical >= blocks) {
      atomicExch(error, -1);
      continue;
    }
    const unsigned bit = 1u << (physical & 31);
    if (atomicOr(&seen[physical / 32], bit) & bit)
      atomicExch(error, -1);
  }
}

__global__ void ValidateScales(const float *key, const float *value,
                               int channels, int *error, int residual_bits) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel < channels &&
      (!isfinite(key[channel]) || key[channel] <= 0 ||
       !isfinite(value[channel]) || value[channel] <= 0 ||
       (residual_bits &&
        (key[channel] / 256.0f <= 0 || value[channel] / 256.0f <= 0))))
    atomicExch(error, -1);
}

__device__ void StoreInt8Cache(float value, float scale, int8_t *cache,
                               int residual_bits) {
  if (!residual_bits) {
    cache[0] = static_cast<int8_t>(
        __float2int_rn(fminf(127.0f, fmaxf(-128.0f, value / scale))));
    return;
  }
  const int code = __float2int_rn(
      fminf(32767.0f, fmaxf(-32768.0f, value / (scale / 256.0f))));
  const int high = (code + 32768) / 256 - 128;
  cache[0] = static_cast<int8_t>(high);
  cache[256] = static_cast<int8_t>(code - 256 * high - 128);
}

__device__ float DecodeInt8Cache(int high, int low, float scale,
                                 int residual_bits) {
  if (!residual_bits)
    return static_cast<float>(high) * scale;
  const int code = 256 * high + low + 128;
  return static_cast<float>(code) * (scale / 256.0f);
}

__device__ float ReadInt8Cache(const int8_t *cache, float scale,
                               int residual_bits) {
  return DecodeInt8Cache(cache[0], residual_bits ? cache[256] : 0, scale,
                          residual_bits);
}

__device__ int RequestForToken(const int32_t *cumulative, int token, int batch) {
  int request = 0;
  while (request + 1 < batch && token >= cumulative[request + 1])
    ++request;
  return request;
}

__global__ void ValidateWindowed(
    const int32_t *cumulative, const int32_t *past, const int32_t *table,
    int tokens, int batch, int columns, int blocks, int page_size,
    int rotary_length, int window, int *error) {
  const int request = blockIdx.x;
  const int start = cumulative[request];
  const int end = cumulative[request + 1];
  const int prefix = past[request];
  if (cumulative[0] != 0 || cumulative[batch] != tokens || start < 0 ||
      end <= start || end > tokens || prefix < 0 ||
      end - start > INT_MAX - prefix) {
    if (threadIdx.x == 0)
      atomicExch(error, -1);
    return;
  }
  const int total = prefix + end - start;
  if (total > rotary_length ||
      total > static_cast<int64_t>(columns) * page_size) {
    if (threadIdx.x == 0)
      atomicExch(error, -1);
    return;
  }
  const int first = max(0, prefix - (window - 1));
  const int last_page = (total - 1) / page_size;
  for (int page = first / page_size + threadIdx.x; page <= last_page;
       page += blockDim.x) {
    const int physical = table[static_cast<int64_t>(request) * columns + page];
    if (physical < 0 || physical >= blocks) {
      atomicExch(error, -1);
      continue;
    }
    const int write_begin = max(0, prefix - page * page_size);
    const int write_end = min(page_size, total - page * page_size);
    if (write_begin >= write_end)
      continue;
    // Read-only aliases and disjoint ring offsets are valid, but writes must
    // not overwrite another logical page's live history, even in this request.
    for (int other = 0; other < batch; ++other) {
      const int other_start = cumulative[other];
      const int other_end = cumulative[other + 1];
      const int other_prefix = past[other];
      if (other_start < 0 || other_end <= other_start || other_end > tokens ||
          other_prefix < 0 || other_end - other_start > INT_MAX - other_prefix)
        continue;
      const int other_total = other_prefix + other_end - other_start;
      if (other_total > static_cast<int64_t>(columns) * page_size)
        continue;
      const int other_first = max(0, other_prefix - (window - 1));
      for (int other_page = other_first / page_size;
           other_page <= (other_total - 1) / page_size; ++other_page) {
        if (other == request && other_page == page)
          continue;
        const int read_begin = max(0, other_first - other_page * page_size);
        const int read_end = min(page_size, other_total - other_page * page_size);
        if (physical == table[static_cast<int64_t>(other) * columns + other_page] &&
            write_begin < read_end && read_begin < write_end)
          atomicExch(error, -1);
      }
    }
  }
}

__global__ void PrepareBf16(
    const __hip_bfloat16 *input_query, const __hip_bfloat16 *input_key,
    const __hip_bfloat16 *input_value, __hip_bfloat16 *key_cache,
    __hip_bfloat16 *value_cache, const int32_t *cumulative,
    const int32_t *past, const int32_t *table,
    const __hip_bfloat16 *cos_cache, const __hip_bfloat16 *sin_cache,
    const __hip_bfloat16 *q_norm_weight, const __hip_bfloat16 *k_norm_weight,
    __hip_bfloat16 *query, int batch, int columns, int page_size, int heads,
    int kv_heads, int query_stride, int kv_stride, float epsilon,
    const int *error) {
  if (*error)
    return;
  // Stabilize BF16 rounding before RoPE combines potentially cancelling lanes.
  __shared__ double reduction[128];
  __shared__ __hip_bfloat16 normalized[128];
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int dimension = threadIdx.x;
  const bool is_query = head < heads;
  const int request = RequestForToken(cumulative, token, batch);
  const int position = past[request] + (token - cumulative[request]);
  const int source_head = is_query ? head : head - heads;
  const auto *source = is_query ? input_query : input_key;
  const int64_t row = static_cast<int64_t>(token) *
                      (is_query ? query_stride : kv_stride);
  const double value = static_cast<float>(source[row + source_head * 128 + dimension]);
  reduction[dimension] = value * value;
  __syncthreads();
  for (int width = 64; width; width /= 2) {
    if (dimension < width)
      reduction[dimension] += reduction[dimension + width];
    __syncthreads();
  }
  const auto *weight = is_query ? q_norm_weight : k_norm_weight;
  normalized[dimension] = __hip_bfloat16(static_cast<float>(
      value / sqrt(reduction[0] / 128.0 + static_cast<double>(epsilon)) *
      static_cast<double>(static_cast<float>(weight[dimension]))));
  __syncthreads();
  const int64_t rotary = static_cast<int64_t>(position) * 64 + dimension % 64;
  const float first = static_cast<float>(__hip_bfloat16(
      static_cast<float>(normalized[dimension]) * static_cast<float>(cos_cache[rotary])));
  const float second = static_cast<float>(__hip_bfloat16(
      static_cast<float>(normalized[(dimension + 64) % 128]) *
      static_cast<float>(sin_cache[rotary])));
  const __hip_bfloat16 rotated(first + (dimension < 64 ? -second : second));
  if (is_query) {
    query[(static_cast<int64_t>(token) * heads + head) * 128 + dimension] = rotated;
  } else {
    const int kv_head = head - heads;
    const int physical = table[static_cast<int64_t>(request) * columns + position / page_size];
    const int64_t slot =
        ((static_cast<int64_t>(physical) * page_size + position % page_size) *
         kv_heads + kv_head) * 128 + dimension;
    key_cache[slot] = rotated;
    value_cache[slot] = input_value[
        static_cast<int64_t>(token) * kv_stride + kv_head * 128 + dimension];
  }
}

__global__ void AttendBf16(
    const __hip_bfloat16 *query, const __hip_bfloat16 *key_cache,
    const __hip_bfloat16 *value_cache, const int32_t *cumulative,
    const int32_t *past, const int32_t *table, __hip_bfloat16 *output,
    int batch, int columns, int page_size, int heads, int kv_heads, int window,
    float scale, const int *error) {
  if (*error)
    return;
  __shared__ float q[128];
  __shared__ float weights[128];
  __shared__ float reduction[128];
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int dimension = threadIdx.x;
  const int request = RequestForToken(cumulative, token, batch);
  const int position = past[request] + (token - cumulative[request]);
  const int first = max(0, position - (window - 1));
  const int end = past[request] + (cumulative[request + 1] - cumulative[request]);
  const int kv_head = head / (heads / kv_heads);
  q[dimension] =
      static_cast<float>(query[(static_cast<int64_t>(token) * heads + head) * 128 + dimension]);
  __syncthreads();
  float maximum = -INFINITY;
  float sum = 0;
  float accumulator = 0;
  for (int begin = first; begin < end;) {
    const int count = min(128, end - begin);
    float score = -INFINITY;
    if (dimension < count) {
      const int key_position = begin + dimension;
      const int physical = table[static_cast<int64_t>(request) * columns + key_position / page_size];
      const int64_t slot =
          ((static_cast<int64_t>(physical) * page_size + key_position % page_size) *
           kv_heads + kv_head) * 128;
      float dot = 0;
      for (int d = 0; d < 128; ++d)
        dot = fmaf(q[d], static_cast<float>(key_cache[slot + d]), dot);
      score = dot * scale;
    }
    reduction[dimension] = score;
    __syncthreads();
    for (int width = 64; width; width /= 2) {
      if (dimension < width)
        reduction[dimension] = fmaxf(reduction[dimension], reduction[dimension + width]);
      __syncthreads();
    }
    const float next_maximum = fmaxf(maximum, reduction[0]);
    const float correction = expf(maximum - next_maximum);
    const float probability = dimension < count ? expf(score - next_maximum) : 0;
    __syncthreads();
    weights[dimension] = probability;
    reduction[dimension] = probability;
    __syncthreads();
    for (int width = 64; width; width /= 2) {
      if (dimension < width)
        reduction[dimension] += reduction[dimension + width];
      __syncthreads();
    }
    sum = sum * correction + reduction[0];
    accumulator *= correction;
    for (int key = 0; key < count; ++key) {
      const int offset = begin + key;
      const int physical = table[static_cast<int64_t>(request) * columns + offset / page_size];
      const int64_t slot =
          ((static_cast<int64_t>(physical) * page_size + offset % page_size) *
           kv_heads + kv_head) * 128 + dimension;
      accumulator = fmaf(weights[key], static_cast<float>(value_cache[slot]), accumulator);
    }
    maximum = next_maximum;
    begin += count;
    __syncthreads();
  }
  output[(static_cast<int64_t>(token) * heads + head) * 128 + dimension] =
      __hip_bfloat16(accumulator / sum);
}

// Matrix-core form of AttendBf16 for batch 1: same window/non-causal bounds.
// One workgroup owns 16 queries and the Group query heads that share a KV
// head; each wave computes one head. Scores are S^T = K * Q^T, so each lane
// owns one query (lane % 16) and keys 2e + lane / 16 of a 16-key subtile.
// Probabilities feed PV as a BF16 hi/lo pair to keep near-FP32 precision.
namespace bf16_wmma {
using V16 = short __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
constexpr int kKeys = 32;
constexpr int kKeyStride = 128 + 16;
constexpr int kValueStride = kKeys + 16;

__device__ __forceinline__ F8 Mma(V16 a, V16 b, F8 c) {
#if defined(__GFX11__)
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
  (void)a;
  (void)b;
  __builtin_trap();
  return c;
#endif
}

__device__ __forceinline__ short ToBf16Bits(float value) {
  return static_cast<short>(__bfloat16_as_ushort(__float2bfloat16(value)));
}

__device__ __forceinline__ float FromBf16Bits(short bits) {
  return __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(bits)) << 16);
}
} // namespace bf16_wmma

template <int Group>
__global__ __launch_bounds__(32 * Group) void AttendBf16Wmma(
    const __hip_bfloat16 *query, const __hip_bfloat16 *key_cache,
    const __hip_bfloat16 *value_cache, const int32_t *past,
    const int32_t *table, __hip_bfloat16 *output, int tokens, int page_size,
    int heads, int kv_heads, int window, float scale, const int *error) {
  using namespace bf16_wmma;
  if (*error)
    return;
  __shared__ __align__(32) short keys[kKeys * kKeyStride];
  __shared__ __align__(32) short values[128 * kValueStride];
  const int thread = threadIdx.x;
  const int wave = thread / 32;
  const int lane = thread % 16;
  const int half = (thread % 32) / 16;
  const int kv_head = blockIdx.y;
  const int head = kv_head * Group + wave;
  const int q0 = blockIdx.x * 16;
  const int query_index = q0 + lane;
  const bool query_valid = query_index < tokens;
  const int prefix = past[0];
  const int end = prefix + tokens;
  const int position = prefix + query_index;
  const int query_first = max(0, position - (window - 1));
  const int tile_first = max(0, prefix + q0 - (window - 1));

  V16 q[8];
  F8 out[8];
  const auto *query_bits = reinterpret_cast<const short *>(query);
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    out[t] = F8{};
    q[t] = V16{};
    if (query_valid)
      q[t] = *reinterpret_cast<const V16 *>(
          query_bits + (static_cast<int64_t>(query_index) * heads + head) * 128 + t * 16);
  }

  const auto *key_bits = reinterpret_cast<const uint4 *>(key_cache);
  const auto *value_bits = reinterpret_cast<const uint4 *>(value_cache);
  float maximum = -INFINITY;
  float sum = 0;
  for (int k0 = tile_first; k0 < end; k0 += kKeys) {
    for (int chunk = thread; chunk < kKeys * 16; chunk += 32 * Group) {
      const int row = chunk / 16;
      const int column = chunk % 16;
      const int position_k = k0 + row;
      uint4 key_chunk = {0, 0, 0, 0};
      uint4 value_chunk = {0, 0, 0, 0};
      if (position_k < end) {
        const int physical = table[position_k / page_size];
        const int64_t slot =
            ((static_cast<int64_t>(physical) * page_size + position_k % page_size) *
                 kv_heads + kv_head) * 16 + column;
        key_chunk = key_bits[slot];
        value_chunk = value_bits[slot];
      }
      *reinterpret_cast<uint4 *>(&keys[row * kKeyStride + column * 8]) = key_chunk;
      const auto *value_shorts = reinterpret_cast<const short *>(&value_chunk);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        values[(column * 8 + j) * kValueStride + row] = value_shorts[j];
    }
    __syncthreads();

    F8 scores[2];
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      scores[sub] = F8{};
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const V16 key_fragment = *reinterpret_cast<const V16 *>(
            &keys[(sub * 16 + lane) * kKeyStride + t * 16]);
        scores[sub] = Mma(key_fragment, q[t], scores[sub]);
      }
    }
    float tile_maximum = -INFINITY;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int position_k = k0 + sub * 16 + 2 * e + half;
        float score = scores[sub][e] * scale;
        if (!query_valid || position_k >= end || position_k < query_first)
          score = -INFINITY;
        scores[sub][e] = score;
        tile_maximum = fmaxf(tile_maximum, score);
      }
    }
    tile_maximum = fmaxf(tile_maximum, __shfl_xor(tile_maximum, 16, 32));
    const float next_maximum = fmaxf(maximum, tile_maximum);
    // Branch-free so every lane reaches the WMMAs and shuffles; a query whose
    // keys are all masked so far keeps zero probabilities.
    const float reference = next_maximum == -INFINITY ? 0.0f : next_maximum;
    {
      const float correction =
          maximum == -INFINITY ? 0.0f : expf(maximum - reference);
      sum *= correction;
#pragma unroll
      for (int t = 0; t < 8; ++t)
        out[t] *= correction;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        V16 high;
        V16 low;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float probability = expf(scores[sub][e] - reference);
          sum += probability;
          const short mine_high = ToBf16Bits(probability);
          const short mine_low = ToBf16Bits(probability - FromBf16Bits(mine_high));
          const short other_high = static_cast<short>(__shfl_xor(static_cast<int>(mine_high), 16, 32));
          const short other_low = static_cast<short>(__shfl_xor(static_cast<int>(mine_low), 16, 32));
          high[2 * e + half] = mine_high;
          high[2 * e + 1 - half] = other_high;
          low[2 * e + half] = mine_low;
          low[2 * e + 1 - half] = other_low;
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          const V16 value_fragment = *reinterpret_cast<const V16 *>(
              &values[(t * 16 + lane) * kValueStride + sub * 16]);
          out[t] = Mma(value_fragment, high, out[t]);
          out[t] = Mma(value_fragment, low, out[t]);
        }
      }
      maximum = next_maximum;
    }
    __syncthreads();
  }
  sum += __shfl_xor(sum, 16, 32);
  if (!query_valid)
    return;
  auto *output_row = output + (static_cast<int64_t>(query_index) * heads + head) * 128;
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      output_row[t * 16 + 2 * e + half] = __float2bfloat16(out[t][e] / sum);
}

__global__ void AppendInt8(
    const float *key, const float *value, int8_t *key_cache,
    int8_t *value_cache, const int32_t *cumulative, const int32_t *past,
    const int32_t *table, const float *key_scale, const float *value_scale,
    int batch, int columns, int page_size, int kv_heads, const int *error,
    int residual_bits) {
  if (*error)
    return;
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int channel = head * 256 + threadIdx.x;
  const int request = RequestForToken(cumulative, token, batch);
  const int position = past[request] + (token - cumulative[request]);
  const int page = table[static_cast<int64_t>(request) * columns + position / page_size];
  const int64_t source = static_cast<int64_t>(token) * kv_heads * 256 + channel;
  const int width = residual_bits ? 512 : 256;
  const int64_t destination =
      ((static_cast<int64_t>(page) * page_size + position % page_size) * kv_heads + head) *
          width + threadIdx.x;
  StoreInt8Cache(key[source], key_scale[channel], key_cache + destination,
                  residual_bits);
  StoreInt8Cache(value[source], value_scale[channel], value_cache + destination,
                  residual_bits);
}

__global__ void PackQuery(const float *query, float *packed, int queries,
                           int heads, int kv_heads, const int *error) {
  if (*error)
    return;
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int groups = heads / kv_heads;
  const int row = (head / groups) * queries * groups + token * groups + head % groups;
  packed[static_cast<int64_t>(row) * 256 + threadIdx.x] =
      query[(static_cast<int64_t>(token) * heads + head) * 256 + threadIdx.x];
}

template <bool Maximum>
__device__ float ReduceAttentionTile(float value, float *shared) {
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  for (int offset = warpSize / 2; offset; offset /= 2) {
    const float other = __shfl_xor(value, offset);
    value = Maximum ? fmaxf(value, other) : value + other;
  }
  if (lane == 0)
    shared[wave] = value;
  __syncthreads();
  if (threadIdx.x == 0) {
    value = shared[0];
    for (int index = 1; index < blockDim.x / warpSize; ++index)
      value = Maximum ? fmaxf(value, shared[index]) : value + shared[index];
    shared[0] = value;
  }
  __syncthreads();
  return shared[0];
}

__global__ void PackInt8Cache(
    const int8_t *key_cache, const int8_t *value_cache, const int32_t *table,
    const float *key_scale, const float *value_scale, float *key, float *value,
    int begin, int count, int page_size, int kv_heads, const int *error,
    int residual_bits) {
  if (*error)
    return;
  const int position = begin + blockIdx.x;
  const int head = blockIdx.y;
  const int dimension = threadIdx.x;
  const int channel = head * 256 + dimension;
  const int page = table[position / page_size];
  const int width = residual_bits ? 512 : 256;
  const int64_t source =
      ((static_cast<int64_t>(page) * page_size + position % page_size) * kv_heads + head) *
          width + dimension;
  const int64_t destination = (static_cast<int64_t>(head) * count + blockIdx.x) * 256 + dimension;
  key[destination] = ReadInt8Cache(key_cache + source, key_scale[channel],
                                    residual_bits);
  value[destination] = ReadInt8Cache(value_cache + source, value_scale[channel],
                                      residual_bits);
}

__global__ void PackInt8CacheVector(
    const int8_t *key_cache, const int8_t *value_cache, const int32_t *table,
    const float *key_scale, const float *value_scale, float *key, float *value,
    int begin, int count, int page_size, int kv_heads, const int *error,
    int residual_bits) {
  const int position = blockIdx.x * 2 + threadIdx.x / 64;
  if (*error || position >= count)
    return;
  const int head = blockIdx.y;
  const int dimension = (threadIdx.x % 64) * 4;
  const int channel = head * 256 + dimension;
  const int absolute_position = begin + position;
  const int page = table[absolute_position / page_size];
  const int width = residual_bits ? 512 : 256;
  const int64_t source =
      ((static_cast<int64_t>(page) * page_size + absolute_position % page_size) *
           kv_heads + head) * width + dimension;
  const uint32_t key_high =
      *reinterpret_cast<const uint32_t *>(key_cache + source);
  const uint32_t value_high =
      *reinterpret_cast<const uint32_t *>(value_cache + source);
  const uint32_t key_low = residual_bits
      ? *reinterpret_cast<const uint32_t *>(key_cache + source + 256) : 0;
  const uint32_t value_low = residual_bits
      ? *reinterpret_cast<const uint32_t *>(value_cache + source + 256) : 0;
  const float4 ks = *reinterpret_cast<const float4 *>(key_scale + channel);
  const float4 vs = *reinterpret_cast<const float4 *>(value_scale + channel);
  const float key_scales[4] = {ks.x, ks.y, ks.z, ks.w};
  const float value_scales[4] = {vs.x, vs.y, vs.z, vs.w};
  float decoded_key[4], decoded_value[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    decoded_key[i] = DecodeInt8Cache(
        static_cast<int8_t>(key_high >> (i * 8)),
        static_cast<int8_t>(key_low >> (i * 8)), key_scales[i], residual_bits);
    decoded_value[i] = DecodeInt8Cache(
        static_cast<int8_t>(value_high >> (i * 8)),
        static_cast<int8_t>(value_low >> (i * 8)), value_scales[i], residual_bits);
  }
  const int64_t destination =
      (static_cast<int64_t>(head) * count + position) * 256 + dimension;
  *reinterpret_cast<float4 *>(key + destination) = make_float4(
      decoded_key[0], decoded_key[1], decoded_key[2], decoded_key[3]);
  *reinterpret_cast<float4 *>(value + destination) = make_float4(
      decoded_value[0], decoded_value[1], decoded_value[2], decoded_value[3]);
}

__global__ void OnlineSoftmax(
    float *scores, float *statistics, int queries, int keys, int heads,
    int kv_heads, int query_position, int key_position, float scale,
    const int *error) {
  if (*error)
    return;
  __shared__ float maximum_reduction[16];
  __shared__ float sum_reduction[16];
  const int row = blockIdx.x;
  const int thread = threadIdx.x;
  const int rows = queries * heads;
  const int query = (row % (queries * (heads / kv_heads))) / (heads / kv_heads);
  float *values = scores + static_cast<int64_t>(row) * keys;
  float maximum = -INFINITY;
  for (int column = thread; column < keys; column += blockDim.x) {
    const float score = key_position + column <= query_position + query
                            ? values[column] * scale
                            : -INFINITY;
    values[column] = score;
    maximum = fmaxf(maximum, score);
  }
  maximum = ReduceAttentionTile<true>(maximum, maximum_reduction);
  const float previous_maximum = key_position == 0 ? -INFINITY : statistics[row];
  const float previous_sum = key_position == 0 ? 0 : statistics[rows + row];
  maximum = fmaxf(maximum, previous_maximum);
  const float correction = expf(previous_maximum - maximum);
  float sum = 0;
  for (int column = thread; column < keys; column += blockDim.x) {
    values[column] = expf(values[column] - maximum);
    sum += values[column];
  }
  sum = ReduceAttentionTile<false>(sum, sum_reduction);
  if (thread == 0) {
    statistics[row] = maximum;
    statistics[rows + row] = correction * previous_sum + sum;
    statistics[2 * rows + row] = correction;
  }
}

__global__ void MergeAttention(
    const float *partial, float *accumulator, const float *statistics,
    float *output, int queries, int heads, int kv_heads, int first, int last,
    const int *error) {
  if (*error)
    return;
  const int row = blockIdx.x;
  const int dimension = threadIdx.x;
  const int rows = queries * heads;
  const int64_t index = static_cast<int64_t>(row) * 256 + dimension;
  const float result = partial[index] +
      (first ? 0.0f : accumulator[index] * statistics[2 * rows + row]);
  if (last) {
    const int groups = heads / kv_heads;
    const int query = (row % (queries * groups)) / groups;
    const int head = (row / (queries * groups)) * groups + row % groups;
    output[(static_cast<int64_t>(query) * heads + head) * 256 + dimension] =
        result / statistics[rows + row];
  } else {
    accumulator[index] = result;
  }
}

__device__ float Rotate(const __half *input, const __half *cos_cache,
                        const __half *sin_cache, int position, int dimension) {
  const int partner = dimension < 32 ? dimension + 32 : dimension - 32;
  const int cache_offset = position * 32 + dimension % 32;
  const float first = __half2float(input[dimension]) * __half2float(cos_cache[cache_offset]);
  const float second = __half2float(input[partner]) * __half2float(sin_cache[cache_offset]);
  return __half2float(__float2half(first + (dimension < 32 ? -second : second)));
}

template <int HeadSize, bool Separate, typename T = __half>
__global__ void Append(const T *query, const T *key_input,
                       const T *value_input, __half *key_cache,
                       __half *value_cache, const int32_t *cumulative,
                       const int32_t *past, const int32_t *table,
                       const __half *cos_cache, const __half *sin_cache,
                       int tokens, int batch, int columns, int page_size,
                       int heads, int kv_heads, const int *error) {
  if (*error)
    return;
  const int token = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int dimension = threadIdx.x;
  const int request = RequestForToken(cumulative, token, batch);
  const int position = past[request] + token - cumulative[request];
  const int physical = table[static_cast<int64_t>(request) * columns + position / page_size];
  const int64_t slot = (static_cast<int64_t>(physical) * page_size + position % page_size) * kv_heads;
  const int64_t row =
      static_cast<int64_t>(token) * (heads + 2 * kv_heads) * HeadSize;
  const T *key = Separate
      ? key_input + (static_cast<int64_t>(token) * kv_heads + kv_head) * HeadSize
      : query + row + (heads + kv_head) * HeadSize;
  const T *value = Separate
      ? value_input + (static_cast<int64_t>(token) * kv_heads + kv_head) * HeadSize
      : query + row + (heads + kv_heads + kv_head) * HeadSize;
  if constexpr (Separate)
    key_cache[(slot + kv_head) * HeadSize + dimension] = static_cast<__half>(key[dimension]);
  else
    key_cache[(slot + kv_head) * HeadSize + dimension] =
        __float2half(Rotate(key, cos_cache, sin_cache, position, dimension));
  value_cache[(slot + kv_head) * HeadSize + dimension] = static_cast<__half>(value[dimension]);
}

template <int HeadSize, bool Separate, typename T = __half>
__global__ void Attend(
    const T *query, const __half *key_cache, const __half *value_cache,
    const int32_t *cumulative, const int32_t *past, const int32_t *table,
    const __half *cos_cache, const __half *sin_cache, T *output,
    int batch, int columns, int page_size, int heads, int kv_heads,
    float scale, const int *error) {
  if (*error)
    return;
  __shared__ float scores[kMaximumContext];
  __shared__ float q[HeadSize];
  __shared__ float reduction[kThreads];
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int thread = threadIdx.x;
  const int request = RequestForToken(cumulative, token, batch);
  const int position = past[request] + token - cumulative[request];
  const int length = position + 1;
  const int kv_head = head / (heads / kv_heads);
  const int64_t row =
      static_cast<int64_t>(token) *
      (Separate ? heads : heads + 2 * kv_heads) * HeadSize;
  for (int d = thread; d < HeadSize; d += kThreads) {
    if constexpr (Separate)
      q[d] = static_cast<float>(query[row + head * HeadSize + d]);
    else
      q[d] = Rotate(query + row + head * HeadSize, cos_cache, sin_cache,
                     position, d);
  }
  __syncthreads();

  float maximum = -INFINITY;
  float sum = 0;
  float accumulated[(HeadSize + kThreads - 1) / kThreads] = {};
  for (int begin = 0; begin < length; begin += kMaximumContext) {
    const int count = min(kMaximumContext, length - begin);
    float tile_maximum = -INFINITY;
    for (int key = thread; key < count; key += kThreads) {
      const int position = begin + key;
      const int physical = table[static_cast<int64_t>(request) * columns + position / page_size];
      const int64_t slot = (static_cast<int64_t>(physical) * page_size + position % page_size) * kv_heads + kv_head;
      float dot = 0;
      for (int dimension = 0; dimension < HeadSize; ++dimension)
        dot += q[dimension] * __half2float(key_cache[slot * HeadSize + dimension]);
      scores[key] = dot * scale;
      tile_maximum = fmaxf(tile_maximum, scores[key]);
    }
    reduction[thread] = tile_maximum;
    __syncthreads();
    for (int width = kThreads / 2; width > 0; width /= 2) {
      if (thread < width)
        reduction[thread] = fmaxf(reduction[thread], reduction[thread + width]);
      __syncthreads();
    }
    const float next_maximum = fmaxf(maximum, reduction[0]);
    const float correction = expf(maximum - next_maximum);
    __syncthreads();
    float tile_sum = 0;
    for (int key = thread; key < count; key += kThreads) {
      scores[key] = expf(scores[key] - next_maximum);
      tile_sum += scores[key];
    }
    reduction[thread] = tile_sum;
    __syncthreads();
    for (int width = kThreads / 2; width > 0; width /= 2) {
      if (thread < width)
        reduction[thread] += reduction[thread + width];
      __syncthreads();
    }
    sum = sum * correction + reduction[0];
    for (int d = thread; d < HeadSize; d += kThreads) {
      float value = 0;
      for (int key = 0; key < count; ++key) {
        const int position = begin + key;
        const int physical = table[static_cast<int64_t>(request) * columns + position / page_size];
        const int64_t slot = (static_cast<int64_t>(physical) * page_size + position % page_size) * kv_heads + kv_head;
        value += scores[key] * __half2float(value_cache[slot * HeadSize + d]);
      }
      accumulated[d / kThreads] = accumulated[d / kThreads] * correction + value;
    }
    maximum = next_maximum;
    __syncthreads();
  }
  for (int d = thread; d < HeadSize; d += kThreads)
    output[(static_cast<int64_t>(token) * heads + head) * HeadSize + d] =
        static_cast<T>(accumulated[d / kThreads] / sum);
}

} // namespace

// Opt-in matrix-core drafter attention: HIPDNN_EP_EXPERIMENTAL_PAGED_BF16_WMMA=1
// on gfx11 devices (BF16 WMMA, wave32).
static bool Bf16WmmaEnabled() {
  static const bool requested = [] {
    const char *flag = std::getenv("HIPDNN_EP_EXPERIMENTAL_PAGED_BF16_WMMA");
    return flag && std::strcmp(flag, "1") == 0;
  }();
  if (!requested)
    return false;
  static thread_local int cached_device = -1;
  static thread_local bool supported = false;
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess)
    return false;
  if (device != cached_device) {
    hipDeviceProp_t properties;
    if (hipGetDeviceProperties(&properties, device) != hipSuccess)
      return false;
    supported = std::strncmp(properties.gcnArchName, "gfx11", 5) == 0;
    cached_device = device;
  }
  return supported;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_bf16_strided(
    void *stream, const void *query, const void *key, const void *value,
    void *key_cache, void *value_cache,
    const int32_t *cumulative, const int32_t *past_lengths,
    const int32_t *table, const void *cos_cache, const void *sin_cache,
    const void *q_norm_weight, const void *k_norm_weight, void *query_scratch,
    void *output, int tokens, int batch, int columns, int blocks, int page_size,
    int heads, int kv_heads, int query_stride, int kv_stride,
    int rotary_length, int window, float scale,
    float epsilon, void *error_flag) {
  if (!stream || !query || !key || !value || !key_cache || !value_cache || !cumulative ||
      !past_lengths || !table || !cos_cache || !sin_cache || !q_norm_weight ||
      !k_norm_weight || !query_scratch || !output || !error_flag ||
      tokens <= 0 || batch <= 0 || batch > tokens || batch > 65535 ||
      columns <= 0 || blocks <= 0 || page_size < 16 || page_size > 4096 ||
      (page_size & (page_size - 1)) != 0 || heads <= 0 || heads > 65535 ||
      kv_heads <= 0 || kv_heads > heads || heads + kv_heads > 65535 ||
      heads % kv_heads != 0 || query_stride < heads * 128 ||
      kv_stride < kv_heads * 128 ||
      rotary_length <= 0 || window <= 0 || window > 4096 ||
      !std::isfinite(scale) || scale < 0 || !std::isfinite(epsilon) ||
      epsilon <= 0)
    return hipErrorInvalidValue;
  const auto hip_stream = static_cast<hipStream_t>(stream);
  auto *error = static_cast<int *>(error_flag);
  (void)hipGetLastError();
  hipLaunchKernelGGL(ValidateWindowed, dim3(batch), dim3(128), 0, hip_stream,
                     cumulative, past_lengths, table, tokens, batch, columns,
                     blocks, page_size, rotary_length, window, error);
  auto status = hipGetLastError();
  if (status != hipSuccess)
    return hipdnn_device_execution_status(status);
  hipLaunchKernelGGL(
      PrepareBf16, dim3(tokens, heads + kv_heads), dim3(128), 0, hip_stream,
      static_cast<const __hip_bfloat16 *>(query),
      static_cast<const __hip_bfloat16 *>(key),
      static_cast<const __hip_bfloat16 *>(value),
      static_cast<__hip_bfloat16 *>(key_cache),
      static_cast<__hip_bfloat16 *>(value_cache), cumulative, past_lengths, table,
      static_cast<const __hip_bfloat16 *>(cos_cache),
      static_cast<const __hip_bfloat16 *>(sin_cache),
      static_cast<const __hip_bfloat16 *>(q_norm_weight),
      static_cast<const __hip_bfloat16 *>(k_norm_weight),
      static_cast<__hip_bfloat16 *>(query_scratch), batch, columns, page_size,
      heads, kv_heads, query_stride, kv_stride, epsilon, error);
  status = hipGetLastError();
  if (status != hipSuccess)
    return hipdnn_device_execution_status(status);
  const int group = heads / kv_heads;
  if (batch == 1 && tokens > 1 && Bf16WmmaEnabled() &&
      ((reinterpret_cast<uintptr_t>(key_cache) |
        reinterpret_cast<uintptr_t>(value_cache) |
        reinterpret_cast<uintptr_t>(query_scratch)) & 31) == 0 &&
      (group == 1 || group == 2 || group == 4 || group == 8)) {
    const dim3 grid((tokens + 15) / 16, kv_heads);
    const float attention_scale = scale == 0 ? 0.08838834765f : scale;
#define LAUNCH_BF16_WMMA(G)                                                     \
  hipLaunchKernelGGL(                                                           \
      AttendBf16Wmma<G>, grid, dim3(32 * G), 0, hip_stream,                     \
      static_cast<const __hip_bfloat16 *>(query_scratch),                       \
      static_cast<const __hip_bfloat16 *>(key_cache),                           \
      static_cast<const __hip_bfloat16 *>(value_cache), past_lengths, table,    \
      static_cast<__hip_bfloat16 *>(output), tokens, page_size, heads,          \
      kv_heads, window, attention_scale, error)
    switch (group) {
    case 1: LAUNCH_BF16_WMMA(1); break;
    case 2: LAUNCH_BF16_WMMA(2); break;
    case 4: LAUNCH_BF16_WMMA(4); break;
    default: LAUNCH_BF16_WMMA(8); break;
    }
#undef LAUNCH_BF16_WMMA
    return hipdnn_device_execution_status(hipGetLastError());
  }
  hipLaunchKernelGGL(
      AttendBf16, dim3(tokens, heads), dim3(128), 0, hip_stream,
      static_cast<const __hip_bfloat16 *>(query_scratch),
      static_cast<const __hip_bfloat16 *>(key_cache),
      static_cast<const __hip_bfloat16 *>(value_cache), cumulative, past_lengths,
      table, static_cast<__hip_bfloat16 *>(output), batch, columns, page_size,
      heads, kv_heads, window, scale == 0 ? 0.08838834765f : scale, error);
  return hipdnn_device_execution_status(hipGetLastError());
}

extern "C" HIP_KERNEL_API int hip_paged_attention_bf16(
    void *stream, const void *query, void *key_cache, void *value_cache,
    const int32_t *cumulative, const int32_t *past_lengths,
    const int32_t *table, const void *cos_cache, const void *sin_cache,
    const void *q_norm_weight, const void *k_norm_weight, void *query_scratch,
    void *output, int tokens, int batch, int columns, int blocks, int page_size,
    int heads, int kv_heads, int rotary_length, int window, float scale,
    float epsilon, void *error_flag) {
  if (!query || heads <= 0 || heads > 65535 || kv_heads <= 0 ||
      kv_heads > heads || heads + kv_heads > 65535)
    return hipErrorInvalidValue;
  const auto *packed = static_cast<const __hip_bfloat16 *>(query);
  const int stride = (heads + 2 * kv_heads) * 128;
  return hip_paged_attention_bf16_strided(
      stream, query, packed + heads * 128,
      packed + (heads + kv_heads) * 128, key_cache, value_cache, cumulative,
      past_lengths, table, cos_cache, sin_cache, q_norm_weight, k_norm_weight,
      query_scratch, output, tokens, batch, columns, blocks, page_size, heads,
      kv_heads, stride, stride, rotary_length, window, scale, epsilon, error_flag);
}

extern "C" HIP_KERNEL_API int hip_paged_attention_fp16(
    void *stream, const void *query, void *key_cache, void *value_cache,
    const int32_t *cumulative_lengths, const int32_t *past_lengths,
    const int32_t *block_table, const void *cos_cache, const void *sin_cache,
    void *output, int64_t tokens, int64_t batch, int64_t table_columns,
    int64_t num_blocks, int64_t block_size, int64_t num_heads,
    int64_t kv_num_heads, int64_t rotary_length, float scale, void *error_flag) {
  if (!stream || !query || !key_cache || !value_cache || !cumulative_lengths ||
      !past_lengths || !block_table || !cos_cache || !sin_cache || !output ||
      !error_flag || tokens <= 0 || tokens > INT_MAX || batch <= 0 ||
      batch > tokens || table_columns <= 0 || table_columns > INT_MAX ||
      num_blocks <= 0 || num_blocks > INT_MAX || block_size < 16 ||
      block_size > kMaximumContext || (block_size & (block_size - 1)) != 0 ||
      num_heads <= 0 || num_heads > 65535 || kv_num_heads <= 0 ||
      kv_num_heads > num_heads || num_heads % kv_num_heads != 0 ||
      num_blocks > INT64_MAX / (block_size * kv_num_heads * kHeadSize * 2) ||
      rotary_length <= 0 || rotary_length > INT_MAX / 32 ||
      !std::isfinite(scale) || scale < 0)
    return hipErrorInvalidValue;
  auto hip_stream = static_cast<hipStream_t>(stream);
  auto error = static_cast<int *>(error_flag);
  (void)hipGetLastError();
  hipLaunchKernelGGL((Validate<>), dim3(batch), dim3(kThreads), 0, hip_stream,
                     cumulative_lengths, past_lengths, block_table,
                     static_cast<int>(tokens), static_cast<int>(batch),
                     static_cast<int>(table_columns), static_cast<int>(num_blocks),
                     static_cast<int>(block_size), static_cast<int>(rotary_length), error);
  auto status = hipGetLastError();
  if (status != hipSuccess)
    return hipdnn_device_execution_status(status);
  hipLaunchKernelGGL((Append<64, false, __half>), dim3(tokens, kv_num_heads), dim3(kHeadSize), 0, hip_stream,
                     static_cast<const __half *>(query), nullptr, nullptr,
                     static_cast<__half *>(key_cache), static_cast<__half *>(value_cache),
                     cumulative_lengths, past_lengths, block_table,
                     static_cast<const __half *>(cos_cache), static_cast<const __half *>(sin_cache),
                     static_cast<int>(tokens), static_cast<int>(batch),
                     static_cast<int>(table_columns), static_cast<int>(block_size),
                     static_cast<int>(num_heads), static_cast<int>(kv_num_heads), error);
  status = hipGetLastError();
  if (status != hipSuccess)
    return hipdnn_device_execution_status(status);
  hipLaunchKernelGGL((Attend<64, false, __half>), dim3(tokens, num_heads), dim3(kThreads), 0, hip_stream,
                     static_cast<const __half *>(query),
                     static_cast<const __half *>(key_cache), static_cast<const __half *>(value_cache),
                     cumulative_lengths, past_lengths, block_table,
                     static_cast<const __half *>(cos_cache), static_cast<const __half *>(sin_cache),
                     static_cast<__half *>(output),
                     static_cast<int>(batch), static_cast<int>(table_columns),
                     static_cast<int>(block_size), static_cast<int>(num_heads),
                     static_cast<int>(kv_num_heads), scale == 0 ? 0.125f : scale, error);
  return hipdnn_device_execution_status(hipGetLastError());
}

extern "C" HIP_KERNEL_API int hip_paged_attention_separate(
    void *stream, const void *query, const void *key, const void *value,
    void *key_cache, void *value_cache, const int32_t *cumulative,
    const int32_t *past_lengths, const int32_t *table, void *output,
    int64_t tokens, int64_t batch, int64_t table_columns, int64_t blocks,
    int64_t page_size, int64_t heads, int64_t kv_heads, float scale,
    void *error_flag, int64_t input_dtype, void *decode_scratch) {
  if (!stream || !query || !key || !value || !key_cache || !value_cache ||
      !cumulative || !past_lengths || !table || !output || !error_flag ||
      tokens <= 0 || tokens > INT_MAX || batch <= 0 || batch > tokens ||
      table_columns <= 0 || table_columns > INT_MAX ||
      blocks <= 0 || blocks > INT_MAX || page_size < 16 ||
      page_size > kMaximumContext || (page_size & (page_size - 1)) != 0 ||
      heads <= 0 || heads > 65535 || kv_heads <= 0 || kv_heads > heads ||
      heads % kv_heads != 0 ||
      blocks > INT64_MAX / (page_size * kv_heads * 256 * 2) ||
      !std::isfinite(scale) || scale < 0 ||
      (input_dtype != HIP_DTYPE_FLOAT16 && input_dtype != HIP_DTYPE_FLOAT32))
    return hipErrorInvalidValue;
  const char *wmma = std::getenv("HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA");
  const bool try_prefill = wmma && std::strcmp(wmma, "1") == 0 &&
      input_dtype == HIP_DTYPE_FLOAT16 && batch == 1 && tokens >= 16 &&
      tokens <= kMaximumSeparateContext;
  const char *decode_wmma = std::getenv("HIPDNN_EP_EXPERIMENTAL_PAGED_DECODE_WMMA");
  const bool try_decode = decode_wmma && std::strcmp(decode_wmma, "1") == 0 &&
      input_dtype == HIP_DTYPE_FLOAT16 && batch == 1 && tokens <= 8;
  if (try_decode && !decode_scratch)
    return hipErrorInvalidValue;
  const bool try_wmma = try_prefill || try_decode;
  int heads_per_block = 1;
  if (try_wmma) {
    const char *layout = std::getenv("HIPDNN_EP_PAGED_WMMA_LAYOUT");
    if (layout && std::strcmp(layout, "16x2") == 0)
      heads_per_block = 2;
    else if (layout && std::strcmp(layout, "16x1") != 0) {
      std::fprintf(stderr, "Unsupported HIPDNN_EP_PAGED_WMMA_LAYOUT: %s\n", layout);
      return hipErrorInvalidValue;
    }
  }
  auto hip_stream = static_cast<hipStream_t>(stream);
  auto error = static_cast<int *>(error_flag);
  (void)hipGetLastError();
  hipLaunchKernelGGL((Validate<kMaximumSeparateContext>), dim3(batch), dim3(kThreads), 0, hip_stream,
                     cumulative, past_lengths, table, static_cast<int>(tokens),
                     static_cast<int>(batch), static_cast<int>(table_columns),
                     static_cast<int>(blocks), static_cast<int>(page_size),
                     kMaximumSeparateContext, error);
  auto status = hipGetLastError();
  if (status != hipSuccess) {
    std::fprintf(stderr, "HIP separate PagedAttention validation launch: %s\n",
                 hipGetErrorString(status));
    return hipdnn_device_execution_status(status);
  }
  const auto launch = [&](auto *type) {
    using T = std::remove_pointer_t<decltype(type)>;
    hipLaunchKernelGGL(
      (Append<256, true, T>), dim3(tokens, kv_heads), dim3(256), 0, hip_stream,
      static_cast<const T *>(query), static_cast<const T *>(key),
      static_cast<const T *>(value), static_cast<__half *>(key_cache),
      static_cast<__half *>(value_cache), cumulative, past_lengths, table,
      nullptr, nullptr, static_cast<int>(tokens), static_cast<int>(batch),
      static_cast<int>(table_columns), static_cast<int>(page_size),
      static_cast<int>(heads), static_cast<int>(kv_heads), error);
    auto launch_status = hipGetLastError();
    if (launch_status != hipSuccess) {
      std::fprintf(stderr, "HIP separate PagedAttention append launch: %s\n",
                   hipGetErrorString(launch_status));
      return hipdnn_device_execution_status(launch_status);
    }
    if constexpr (std::is_same<T, __half>::value) {
      if (try_wmma) {
        const auto wmma_status = static_cast<hipError_t>(hip_paged_attention_wmma(
            hip_stream, query, key_cache, value_cache, past_lengths, table,
            output, static_cast<int>(tokens), static_cast<int>(heads),
            static_cast<int>(kv_heads), static_cast<int>(page_size),
            scale == 0 ? 0.0625f : scale, error, heads_per_block,
            try_decode ? static_cast<float *>(decode_scratch) : nullptr));
        if (wmma_status != hipErrorNotSupported) {
          if (wmma_status != hipSuccess)
            std::fprintf(stderr, "HIP separate PagedAttention WMMA launch: %s\n",
                         hipGetErrorString(wmma_status));
          return hipdnn_device_execution_status(wmma_status);
        }
      }
    }
    hipLaunchKernelGGL(
      (Attend<256, true, T>), dim3(tokens, heads), dim3(kThreads), 0, hip_stream,
      static_cast<const T *>(query), static_cast<const __half *>(key_cache),
      static_cast<const __half *>(value_cache), cumulative, past_lengths, table,
      nullptr, nullptr, static_cast<T *>(output), static_cast<int>(batch),
      static_cast<int>(table_columns), static_cast<int>(page_size),
      static_cast<int>(heads), static_cast<int>(kv_heads),
      scale == 0 ? 0.0625f : scale, error);
    launch_status = hipGetLastError();
    if (launch_status != hipSuccess)
      std::fprintf(stderr, "HIP separate PagedAttention attention launch: %s\n",
                   hipGetErrorString(launch_status));
    return hipdnn_device_execution_status(launch_status);
  };
  if (input_dtype == HIP_DTYPE_FLOAT32)
    return launch(static_cast<float *>(nullptr));
  return launch(static_cast<__half *>(nullptr));
}

extern "C" HIP_KERNEL_API int hip_paged_int8_append(
    void *stream, const float *key, const float *value, int8_t *key_cache,
    int8_t *value_cache, const int32_t *cumulative, const int32_t *past,
    const int32_t *table, const float *key_scale, const float *value_scale,
    int tokens, int batch, int columns, int blocks, int page_size, int kv_heads,
    int *error, int residual_bits) {
  if (residual_bits != 0 && residual_bits != 8)
    return hipErrorInvalidValue;
  const auto hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  if (batch == 1 && blocks <= 1024) {
    hipLaunchKernelGGL(ValidateSingleInt8, dim3(1), dim3(kThreads), 0,
                      hip_stream, cumulative, past, table, tokens, columns,
                      blocks, page_size, error);
  } else {
    const int validation_blocks =
        (std::min(columns, 262144 / page_size) + kThreads - 1) / kThreads;
    hipLaunchKernelGGL((Validate<262144>), dim3(batch, validation_blocks),
                      dim3(kThreads), 0,
                      hip_stream, cumulative, past, table, tokens, batch,
                      columns, blocks, page_size, 262144, error);
  }
  auto status = hipGetLastError();
  if (status != hipSuccess)
    return hipdnn_device_execution_status(status);
  hipLaunchKernelGGL(ValidateScales, dim3(kv_heads), dim3(256), 0, hip_stream,
                    key_scale, value_scale, kv_heads * 256, error,
                    residual_bits);
  status = hipGetLastError();
  if (status != hipSuccess)
    return hipdnn_device_execution_status(status);
  hipLaunchKernelGGL(AppendInt8, dim3(tokens, kv_heads), dim3(256), 0,
                    hip_stream, key, value, key_cache, value_cache,
                    cumulative, past, table, key_scale, value_scale, batch,
                    columns, page_size, kv_heads, error, residual_bits);
  return hipdnn_device_execution_status(hipGetLastError());
}

extern "C" HIP_KERNEL_API int hip_paged_int8_pack_query(
    void *stream, const float *query, float *packed, int queries, int heads,
    int kv_heads, int *error) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(PackQuery, dim3(queries, heads), dim3(256), 0,
                    static_cast<hipStream_t>(stream), query, packed,
                    queries, heads, kv_heads, error);
  return hipdnn_device_execution_status(hipGetLastError());
}

extern "C" HIP_KERNEL_API int hip_paged_int8_pack_cache(
    void *stream, const int8_t *key_cache, const int8_t *value_cache,
    const int32_t *table, const float *key_scale, const float *value_scale,
    float *key, float *value, int begin, int count, int page_size, int kv_heads,
    int *error, int residual_bits) {
  if (residual_bits != 0 && residual_bits != 8)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  const uintptr_t addresses =
      reinterpret_cast<uintptr_t>(key_cache) |
      reinterpret_cast<uintptr_t>(value_cache) |
      reinterpret_cast<uintptr_t>(key_scale) |
      reinterpret_cast<uintptr_t>(value_scale) |
      reinterpret_cast<uintptr_t>(key) | reinterpret_cast<uintptr_t>(value);
  if ((addresses & (alignof(float4) - 1)) == 0) {
    hipLaunchKernelGGL(
        PackInt8CacheVector, dim3((static_cast<int64_t>(count) + 1) / 2, kv_heads),
        dim3(128), 0, static_cast<hipStream_t>(stream), key_cache, value_cache,
        table, key_scale, value_scale, key, value, begin, count, page_size,
        kv_heads, error, residual_bits);
  } else {
    hipLaunchKernelGGL(PackInt8Cache, dim3(count, kv_heads), dim3(256), 0,
                      static_cast<hipStream_t>(stream), key_cache, value_cache,
                      table, key_scale, value_scale, key, value, begin, count,
                      page_size, kv_heads, error, residual_bits);
  }
  return hipdnn_device_execution_status(hipGetLastError());
}

extern "C" HIP_KERNEL_API int hip_paged_int8_softmax(
    void *stream, float *scores, float *statistics, int queries, int keys,
    int heads, int kv_heads, int query_position, int key_position, float scale,
    int *error) {
  (void)hipGetLastError();
  const int threads = queries * heads <= 256 && keys >= 2048 ? 512 : kThreads;
  hipLaunchKernelGGL(OnlineSoftmax, dim3(queries * heads), dim3(threads), 0,
                    static_cast<hipStream_t>(stream), scores, statistics,
                    queries, keys, heads, kv_heads, query_position,
                    key_position, scale, error);
  return hipdnn_device_execution_status(hipGetLastError());
}

extern "C" HIP_KERNEL_API int hip_paged_int8_merge(
    void *stream, const float *partial, float *accumulator,
    const float *statistics, float *output, int queries, int heads,
    int kv_heads, int first, int last, int *error) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(MergeAttention, dim3(queries * heads), dim3(256), 0,
                    static_cast<hipStream_t>(stream), partial, accumulator,
                    statistics, output, queries, heads, kv_heads, first,
                    last, error);
  return hipdnn_device_execution_status(hipGetLastError());
}
