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

// gfx117x is part of gfx11 but only provides the gfx12-style WMMA encoding.
__device__ __forceinline__ F8 Mma(V16 a, V16 b, F8 c) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32)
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
// on gfx11 devices with the original WMMA encoding (BF16 WMMA, wave32).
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
    supported = std::strncmp(properties.gcnArchName, "gfx11", 5) == 0 &&
                std::strncmp(properties.gcnArchName, "gfx117", 6) != 0;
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

#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {

struct DeviceMeta {
  const int32_t *cumulative;
  const int32_t *past;
  const int32_t *block_table;
};

__device__ int find_batch(const int32_t *cumulative, int batch, int token) {
  for (int b = 0; b < batch; ++b) {
    if (token >= cumulative[b] && token < cumulative[b + 1])
      return b;
  }
  return -1;
}

__device__ int physical_slot(const int32_t *block_table, int max_blocks,
                             int block_size, int batch_index, int position) {
  if (position < 0)
    return -1;
  const int column = position / block_size;
  if (column >= max_blocks)
    return -1;
  const int block_id = block_table[batch_index * max_blocks + column];
  if (block_id < 0)
    return -1;
  return block_id * block_size + (position % block_size);
}

__global__ void write_paged_kv(const __half *key, const __half *value,
                               __half *key_cache, __half *value_cache,
                               DeviceMeta meta, int num_tokens, int batch,
                               int kv_heads, int head_size, int block_size,
                               int max_blocks, int cache_slots) {
  const int token = blockIdx.x;
  if (token >= num_tokens)
    return;
  const int batch_index = find_batch(meta.cumulative, batch, token);
  if (batch_index < 0)
    return;
  const int position =
      meta.past[batch_index] + (token - meta.cumulative[batch_index]);
  const int slot =
      physical_slot(meta.block_table, max_blocks, block_size, batch_index, position);
  if (slot < 0 || slot >= cache_slots)
    return;

  const int width = kv_heads * head_size;
  const __half *key_row = key + static_cast<int64_t>(token) * width;
  const __half *value_row = value + static_cast<int64_t>(token) * width;
  __half *key_dst = key_cache + static_cast<int64_t>(slot) * width;
  __half *value_dst = value_cache + static_cast<int64_t>(slot) * width;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    key_dst[i] = key_row[i];
    value_dst[i] = value_row[i];
  }
}

constexpr int kAttentionThreads = 256;
constexpr int kMaxHeadSize = 512;
// Elements of a head a single lane owns when a wave is at least 32 lanes wide.
constexpr int kMaxDimsPerLane = kMaxHeadSize / 32;

__device__ float wave_sum(float value) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    value += __shfl_xor(value, offset, warpSize);
  return value;
}

// Floats of one split partial: running max, denominator, then head_size
// unnormalized accumulators.
__host__ __device__ inline int64_t partial_stride(int head_size) {
  return head_size + 2;
}

// One block per (query token, head). Each wave walks a strided subset of the
// causal context with an online softmax; the per-wave partials are merged
// through shared memory. A lane owns dims lane, lane + warpSize, ...
// With `partials` set, blockIdx.z selects a `chunk`-position slice of the
// context and the block writes its unnormalized result for
// paged_attention_reduce instead of the output row.
__global__ void __launch_bounds__(kAttentionThreads)
    paged_attention_fp16(const __half *query, const __half *key_cache,
                         const __half *value_cache, __half *output,
                         float *partials, DeviceMeta meta, int num_tokens,
                         int batch, int num_heads, int kv_heads, int head_size,
                         int block_size, int max_blocks, int cache_slots,
                         float scale, int chunk, int splits) {
  extern __shared__ float shared[];
  const int num_waves = blockDim.x / warpSize;
  float *wave_max = shared;
  float *wave_denom = shared + num_waves;
  float *wave_acc = shared + 2 * num_waves;

  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid % warpSize;
  const int wave = tid / warpSize;
  __half *out =
      output + (static_cast<int64_t>(token) * num_heads + head) * head_size;

  const int batch_index = find_batch(meta.cumulative, batch, token);
  if (batch_index < 0) {
    for (int d = tid; d < head_size; d += blockDim.x)
      out[d] = __float2half(0.f);
    return;
  }
  const int position =
      meta.past[batch_index] + (token - meta.cumulative[batch_index]);
  int first = 0;
  int last = position;
  if (partials) {
    first = static_cast<int>(blockIdx.z) * chunk;
    if (first > position)
      return;
    last = min(position, first + chunk - 1);
  }
  const int kv_head = head / (num_heads / kv_heads);
  const int kv_width = kv_heads * head_size;
  const __half *q =
      query + (static_cast<int64_t>(token) * num_heads + head) * head_size;

  float q_reg[kMaxDimsPerLane];
  float acc[kMaxDimsPerLane];
  for (int i = 0; i < kMaxDimsPerLane; ++i) {
    const int d = lane + i * warpSize;
    q_reg[i] = d < head_size ? __half2float(q[d]) : 0.f;
    acc[i] = 0.f;
  }

  float running_max = -INFINITY;
  float running_denom = 0.f;
  for (int past_pos = first + wave; past_pos <= last; past_pos += num_waves) {
    const int slot = physical_slot(meta.block_table, max_blocks, block_size,
                                   batch_index, past_pos);
    if (slot < 0 || slot >= cache_slots)
      continue;
    const int64_t row = static_cast<int64_t>(slot) * kv_width + kv_head * head_size;
    const __half *k = key_cache + row;
    const __half *v = value_cache + row;

    float partial = 0.f;
    for (int i = 0; i < kMaxDimsPerLane; ++i) {
      const int d = lane + i * warpSize;
      if (d < head_size)
        partial += q_reg[i] * __half2float(k[d]);
    }
    const float score = wave_sum(partial) * scale;

    const float new_max = fmaxf(running_max, score);
    const float correction =
        running_max == -INFINITY ? 0.f : expf(running_max - new_max);
    const float weight = expf(score - new_max);
    running_denom = running_denom * correction + weight;
    for (int i = 0; i < kMaxDimsPerLane; ++i) {
      const int d = lane + i * warpSize;
      if (d < head_size)
        acc[i] = acc[i] * correction + weight * __half2float(v[d]);
    }
    running_max = new_max;
  }

  if (lane == 0) {
    wave_max[wave] = running_max;
    wave_denom[wave] = running_denom;
  }
  for (int i = 0; i < kMaxDimsPerLane; ++i) {
    const int d = lane + i * warpSize;
    if (d < head_size)
      wave_acc[wave * head_size + d] = acc[i];
  }
  __syncthreads();

  float global_max = -INFINITY;
  for (int w = 0; w < num_waves; ++w)
    global_max = fmaxf(global_max, wave_max[w]);
  float denom = 0.f;
  if (global_max != -INFINITY) {
    for (int w = 0; w < num_waves; ++w) {
      if (wave_max[w] != -INFINITY)
        denom += wave_denom[w] * expf(wave_max[w] - global_max);
    }
  }
  float *partial = nullptr;
  if (partials) {
    partial = partials +
              ((static_cast<int64_t>(token) * num_heads + head) * splits +
               blockIdx.z) * partial_stride(head_size);
    if (tid == 0) {
      partial[0] = global_max;
      partial[1] = denom;
    }
  }
  for (int d = tid; d < head_size; d += blockDim.x) {
    float sum = 0.f;
    if (denom > 0.f) {
      for (int w = 0; w < num_waves; ++w) {
        if (wave_max[w] != -INFINITY)
          sum += wave_acc[w * head_size + d] * expf(wave_max[w] - global_max);
      }
      if (!partials)
        sum /= denom;
    }
    if (partials)
      partial[2 + d] = sum;
    else
      out[d] = __float2half(sum);
  }
}

// Merges the split partials of one (token, head) into the output row. Splits
// past the end of the context were never written, so only the first
// ceil((position + 1) / chunk) are read.
__global__ void __launch_bounds__(kAttentionThreads)
    paged_attention_reduce(const float *partials, __half *output,
                           DeviceMeta meta, int batch, int num_heads,
                           int head_size, int chunk, int splits) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  __half *out =
      output + (static_cast<int64_t>(token) * num_heads + head) * head_size;
  const int batch_index = find_batch(meta.cumulative, batch, token);
  if (batch_index < 0) {
    for (int d = threadIdx.x; d < head_size; d += blockDim.x)
      out[d] = __float2half(0.f);
    return;
  }
  const int position =
      meta.past[batch_index] + (token - meta.cumulative[batch_index]);
  const int used = min(splits, position / chunk + 1);
  const int64_t stride = partial_stride(head_size);
  const float *base =
      partials + (static_cast<int64_t>(token) * num_heads + head) * splits *
                     stride;
  float global_max = -INFINITY;
  for (int s = 0; s < used; ++s)
    global_max = fmaxf(global_max, base[s * stride]);
  float denom = 0.f;
  if (global_max != -INFINITY) {
    for (int s = 0; s < used; ++s) {
      const float *p = base + s * stride;
      if (p[0] != -INFINITY)
        denom += p[1] * expf(p[0] - global_max);
    }
  }
  for (int d = threadIdx.x; d < head_size; d += blockDim.x) {
    float sum = 0.f;
    if (denom > 0.f) {
      for (int s = 0; s < used; ++s) {
        const float *p = base + s * stride;
        if (p[0] != -INFINITY)
          sum += p[2 + d] * expf(p[0] - global_max);
      }
      sum /= denom;
    }
    out[d] = __float2half(sum);
  }
}

// ---------------------------------------------------------------------------
// Tiled WMMA prefill for head_size 256 (FlashAttention-2 style).
//
// A block owns 16 consecutive query rows of one sequence and HB query heads of
// one KV group. ND waves per head split the head dimension, sum their partial
// scores through shared memory and each keep the online softmax state of the
// same 16 queries. Every K/V tile is staged once in shared memory for the
// whole block, so history is read once per 16 * HB query rows instead of once
// per (query, head). Scores are computed transposed (S^T = K Q^T) so that a
// lane owns one query and P^T feeds the value GEMM straight from registers.
// A K/V tile never crosses a cache block (block_size is a multiple of BKV), so
// each tile is a run of rows at a fixed stride of kv_heads * head_size.
// ---------------------------------------------------------------------------
typedef _Float16 half16_t __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS)));
typedef _Float16 half16_raw_t __attribute__((ext_vector_type(16)));
typedef float float8_t __attribute__((ext_vector_type(8)));

constexpr int kFlashHeadSize = 256;
constexpr int kFlashQueryRows = 16;

#define PA_HALF16_LOAD(ptr, pair)                                              \
  (*reinterpret_cast<const half16_t *>((ptr) + hipdnn_wmma_k_off(pair)))
#define PA_HALF16_RAW_LOAD(ptr) (*reinterpret_cast<const half16_raw_t *>(ptr))

// Exchanges a value with lane ^ 16 on the VALU. The inline-asm copy keeps the
// compiler from dual-issuing the move with an unrelated one, which can read a
// stale source on gfx11.
__device__ __forceinline__ int swap_halves(int x) {
#if HIPDNN_HAS_WMMA && HIPDNN_WMMA_FRAG_ELEMS != 8
  int old;
  asm("v_mov_b32 %0, %1" : "=v"(old) : "v"(x));
  return __builtin_amdgcn_permlanex16(old, x, 0x76543210u, 0xfedcba98u, false,
                                      false);
#elif HIPDNN_HAS_WMMA
  return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false,
                                      false);
#else
  return __shfl_xor(x, 16);
#endif
}
__device__ __forceinline__ float swap_halves(float x) {
  return __builtin_bit_cast(float, swap_halves(__builtin_bit_cast(int, x)));
}
__device__ __forceinline__ bool wave_any(bool p) {
#if HIPDNN_HAS_WMMA
  return __builtin_amdgcn_ballot_w32(p) != 0;
#else
  return __any(p);
#endif
}

// With 16-half fragments the K and V tiles are prefetched one after the other
// to stay inside the register budget; with 8-half fragments both fit.
#if HIPDNN_WMMA_FRAG_ELEMS == 8
constexpr bool kSplitKv = false;
constexpr int kFragRing = 3;
#else
constexpr bool kSplitKv = true;
constexpr int kFragRing = 2;
#endif

// Feeds NF operand fragments to use(f, frag) in order with at most RING reads
// issued ahead of the WMMA that consumes them.
template <int NF, typename Frag, int RING, typename Load, typename Use>
__device__ __forceinline__ void frag_stream(Load &&load, Use &&use) {
  constexpr int R = RING < NF ? RING : NF;
  typedef int dw_t __attribute__((ext_vector_type(sizeof(Frag) / 4)));
  dw_t ring[R];
#pragma unroll
  for (int f = 0; f < R; ++f)
    ring[f] = __builtin_bit_cast(dw_t, load(f));
#pragma unroll
  for (int f = 0; f < NF; ++f) {
    dw_t x = ring[f % R];
    if (f + R < NF)
      ring[f % R] = __builtin_bit_cast(dw_t, load(f + R));
    asm("" : "+v"(x));
    use(f, __builtin_bit_cast(Frag, x));
#if HIPDNN_HAS_WMMA
    __builtin_amdgcn_sched_barrier(0);
#endif
  }
}

// Stages a BKV-key K tile (row-major in LDS) and V tile (transposed in LDS)
// with a row stride in global memory. Each tile is BKV * D / 16 chunks of 16
// halves spread over the NT threads of the block; K chunk i is column i % 16
// of row i / 16, V chunk j is key j % BKV of head-dim chunk j / BKV.
template <int BKV, int D, int NT, int VT_STR, int K_STR>
struct PagedKvStage {
  static constexpr int D_TILES = D / 16;
  static constexpr int kChunks = BKV * D_TILES;
  static constexpr int kPerThr = (kChunks + NT - 1) / NT;
  static constexpr int kKRowsPerStep = NT / D_TILES;
  static_assert(kChunks % 32 == 0 && NT % 32 == 0 && NT % BKV == 0 &&
                    NT % D_TILES == 0,
                "chunk ownership must be wave-uniform");
  static_assert(NT < 2 * kChunks, "every thread stages both K and V");

  int tid;
  int wave_lo;
  int k_row0;
  int k_col;
  int v_key;
  int v_col;
  int vt0, vt1;

  __device__ PagedKvStage(int tid_, int wave_id)
      : tid(tid_), wave_lo(32 * wave_id) {
    k_row0 = tid / D_TILES;
    k_col = (tid % D_TILES) * 16;
    v_key = tid % BKV;
    v_col = (tid / BKV) * 16;
    const int row0 = (tid / BKV) * 16 * VT_STR;
#if HIPDNN_WMMA_FRAG_ELEMS != 8
    // On the 16-half encoding a 16-key block of a V^T row stores the 8 keys of
    // parity (row & 1) first, which is the K order the P^T operand uses.
    const int kb = (v_key & ~15) | ((v_key & 15) >> 1);
    vt0 = row0 + kb + ((v_key & 1) << 3);
    vt1 = row0 + kb + (((v_key & 1) ^ 1) << 3);
#else
    vt0 = vt1 = row0 + v_key;
#endif
  }

  __device__ bool has(int r) const {
    if ((r + 1) * NT <= kChunks)
      return true;
    return r * NT + wave_lo < kChunks;
  }

  // A tail tile (one reaching past the sequence end) reads its rows past the
  // end from the last valid key: K is masked afterwards, V is zeroed.
  template <bool TAIL>
  __device__ half16_raw_t loadK(const _Float16 *tile, int stride, int r,
                                int last_row) const {
    if (!has(r))
      return half16_raw_t{};
    int row = k_row0 + r * kKRowsPerStep;
    if constexpr (TAIL)
      row = min(row, last_row);
    return PA_HALF16_RAW_LOAD(tile + row * stride + k_col);
  }
  template <bool TAIL>
  __device__ half16_raw_t loadV(const _Float16 *tile, int stride, int r,
                                int last_row) const {
    if (!has(r))
      return half16_raw_t{};
    const int key = TAIL ? min(v_key, last_row) : v_key;
    const half16_raw_t v = PA_HALF16_RAW_LOAD(
        tile + key * stride + r * (NT / BKV) * 16 + v_col);
    if constexpr (TAIL)
      return v_key <= last_row ? v : half16_raw_t{};
    return v;
  }

  __device__ void storeK(_Float16 *K_lds, int r, const half16_raw_t &v) const {
    if (!has(r))
      return;
    const int off = tid * 16 + (tid / D_TILES) * 8 + r * NT * 16 +
                    r * (NT / D_TILES) * 8;
    *reinterpret_cast<half16_raw_t *>(&K_lds[off]) = v;
  }
  __device__ void storeV(_Float16 *V_lds, int r, const half16_raw_t &v) const {
    if (!has(r))
      return;
    const int o = r * (NT / BKV) * 16 * VT_STR;
#pragma unroll
    for (int c = 0; c < 16; ++c)
      V_lds[((c & 1) ? vt1 : vt0) + o + c * VT_STR] = v[c];
  }
};

constexpr size_t flash_smem_bytes(int bkv, int nd, int hb) {
  return static_cast<size_t>(kFlashHeadSize) * (bkv + 8) * sizeof(_Float16) +
         static_cast<size_t>(bkv) * (kFlashHeadSize + 8) * sizeof(_Float16) +
         (nd > 1 ? static_cast<size_t>(hb) * nd * bkv * 16 * sizeof(float) : 0);
}

template <int BKV, int ND, int HB>
__global__ void __launch_bounds__(32 * ND * HB)
    paged_flash_prefill(const _Float16 *__restrict__ Q,
                        const _Float16 *__restrict__ key_cache,
                        const _Float16 *__restrict__ value_cache,
                        _Float16 *__restrict__ O, DeviceMeta meta, int batch,
                        int Hq, int G, int max_blocks, int block_size,
                        int cache_slots, int nqb, float scale,
                        float *__restrict__ partials, int split_tiles) {
#if HIPDNN_HAS_WMMA
  constexpr int D = kFlashHeadSize;
  constexpr int NW = ND * HB;
  constexpr int kWmmaTile = 16;
  constexpr int S_TILES_J = BKV / kWmmaTile;
  constexpr int D_TILES = D / kWmmaTile;
  constexpr int DT = D_TILES / ND;
  static_assert(DT * ND == D_TILES, "ND must divide the head dim tiles");
  constexpr int VT_STR = BKV + 8;
  constexpr int K_STR = D + 8;
  constexpr int kAcc = 8;
  constexpr float kLog2e = 1.4426950408889634f;

  // Query heads of one KV group are adjacent so they stream the same K/V
  // through L2 together; query tiles run last-first because under the causal
  // mask they walk the most keys.
  const int cpg = (Hq / G) / HB;
  // With `partials` set the grid is replicated once per slice of the key
  // range; the slice index is the slowest-varying part of the block id.
  const int base_grid = (Hq / HB) * nqb;
  const int split = static_cast<int>(blockIdx.x) / base_grid;
  const int bid = static_cast<int>(blockIdx.x) - split * base_grid;
  const int qb = (bid / cpg) % nqb;
  const int chunk = (bid / (cpg * nqb)) * cpg + bid % cpg;

  int total_tiles = 0;
  for (int b = 0; b < batch; ++b)
    total_tiles +=
        (meta.cumulative[b + 1] - meta.cumulative[b] + kFlashQueryRows - 1) /
        kFlashQueryRows;
  if (qb >= total_tiles)
    return;
  int tile = total_tiles - 1 - qb;
  int batch_index = 0;
  for (int b = 0; b < batch; ++b) {
    const int n = (meta.cumulative[b + 1] - meta.cumulative[b] +
                   kFlashQueryRows - 1) / kFlashQueryRows;
    if (tile < n) {
      batch_index = b;
      break;
    }
    tile -= n;
  }
  const int seq_begin = meta.cumulative[batch_index];
  const int sq = meta.cumulative[batch_index + 1] - seq_begin;
  const int past_len = meta.past[batch_index];
  const int skv = past_len + sq;

  const int wave_id = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int g = wave_id % ND;
  const int hb = wave_id / ND;
  const int head_q = __builtin_amdgcn_readfirstlane(chunk * HB + hb);
  const int head_kv = __builtin_amdgcn_readfirstlane(chunk / cpg);
  const int q_start = tile * kFlashQueryRows;
  const int dt0 = g * DT;
  const int kv_width = G * D;

  const int tid = threadIdx.x;
  const int lane_id = tid % 32;
  const int wmma_lane = lane_id % kWmmaTile;
  const int pair = lane_id / kWmmaTile;

  extern __shared__ char smem_flash[];
  _Float16 *V_lds = reinterpret_cast<_Float16 *>(smem_flash);
  _Float16 *K_lds = V_lds + D * VT_STR;
  float *Sp = reinterpret_cast<float *>(K_lds + BKV * K_STR);

  half16_t Q_reg[DT];
  {
    const int q_pos = q_start + wmma_lane;
    const bool valid = q_pos < sq;
    const size_t q_row = (static_cast<size_t>(seq_begin + (valid ? q_pos : 0)) *
                              Hq + head_q) * D;
#pragma unroll
    for (int tk = 0; tk < DT; ++tk)
      Q_reg[tk] = valid ? PA_HALF16_LOAD(&Q[q_row + (dt0 + tk) * 16], pair)
                        : half16_t{};
  }

  float8_t O_frag[DT] = {};
  float m_reg = -INFINITY, l_reg = 0.0f;
  const int abs_q = past_len + q_start + wmma_lane;

  const int kv_max = (skv - 1 < past_len + q_start + kFlashQueryRows - 1)
                         ? (skv - 1)
                         : (past_len + q_start + kFlashQueryRows - 1);
  const int num_tiles = kv_max / BKV + 1;
  const int t_begin = split * split_tiles;
  if (t_begin >= num_tiles)
    return;
  const int t_end = min(num_tiles, t_begin + split_tiles);

  using Stage = PagedKvStage<BKV, D, 32 * NW, VT_STR, K_STR>;
  constexpr int kPerThr = Stage::kPerThr;
  constexpr int kPf = kPerThr > 4 ? 4 : kPerThr;
  const Stage st(tid, wave_id);
  typedef half16_raw_t Chunks[kPf];
  auto tile_ptr = [&](const _Float16 *cache, int kv0) {
    int slot = physical_slot(meta.block_table, max_blocks, block_size,
                             batch_index, kv0);
    if (slot < 0 || slot + BKV > cache_slots)
      slot = 0;
    return cache + static_cast<size_t>(slot) * kv_width + head_kv * D;
  };
  auto load_k = [&](Chunks &dst, int kv0) {
    const _Float16 *t = tile_ptr(key_cache, kv0);
    if (kv0 + BKV <= skv) {
#pragma unroll
      for (int r = 0; r < kPf; ++r)
        dst[r] = st.template loadK<false>(t, kv_width, r, 0);
    } else {
#pragma unroll
      for (int r = 0; r < kPf; ++r)
        dst[r] = st.template loadK<true>(t, kv_width, r, skv - kv0 - 1);
    }
  };
  auto load_v = [&](Chunks &dst, int kv0) {
    const _Float16 *t = tile_ptr(value_cache, kv0);
    if (kv0 + BKV <= skv) {
#pragma unroll
      for (int r = 0; r < kPf; ++r)
        dst[r] = st.template loadV<false>(t, kv_width, r, 0);
    } else {
#pragma unroll
      for (int r = 0; r < kPf; ++r)
        dst[r] = st.template loadV<true>(t, kv_width, r, skv - kv0 - 1);
    }
  };
  // At most kPf chunks per thread are prefetched; the rest load at commit.
  auto commit_k = [&](const Chunks &src, int kv0) {
#pragma unroll
    for (int r = 0; r < kPf; ++r)
      st.storeK(K_lds, r, src[r]);
    if constexpr (kPerThr > kPf) {
      const bool tail = kv0 + BKV > skv;
      const _Float16 *t = tile_ptr(key_cache, kv0);
#pragma unroll
      for (int r = kPf; r < kPerThr; ++r)
        st.storeK(K_lds, r,
                  tail ? st.template loadK<true>(t, kv_width, r, skv - kv0 - 1)
                       : st.template loadK<false>(t, kv_width, r, 0));
    }
  };
  auto commit_v = [&](const Chunks &src, int kv0) {
#pragma unroll
    for (int r = 0; r < kPf; ++r)
      st.storeV(V_lds, r, src[r]);
    if constexpr (kPerThr > kPf) {
      const bool tail = kv0 + BKV > skv;
      const _Float16 *t = tile_ptr(value_cache, kv0);
#pragma unroll
      for (int r = kPf; r < kPerThr; ++r)
        st.storeV(V_lds, r,
                  tail ? st.template loadV<true>(t, kv_width, r, skv - kv0 - 1)
                       : st.template loadV<false>(t, kv_width, r, 0));
    }
  };
  const _Float16 *K_frag_base = &K_lds[wmma_lane * K_STR + dt0 * 16];
  const _Float16 *V_frag_base = &V_lds[(dt0 * 16 + wmma_lane) * VT_STR];
  Chunks pf, pv;
  const int kv_begin = t_begin * BKV;
  load_k(pf, kv_begin);
  load_v(pv, kv_begin);
  commit_k(pf, kv_begin);
  commit_v(pv, kv_begin);
  __syncthreads();
  if (t_end - t_begin > 1) {
    load_k(pf, kv_begin + BKV);
    if constexpr (!kSplitKv)
      load_v(pv, kv_begin + BKV);
  }

  for (int t = t_begin; t < t_end; ++t) {
    const int kv0 = t * BKV;

    float8_t S_reg[S_TILES_J];
#pragma unroll
    for (int sj = 0; sj < S_TILES_J; ++sj)
      S_reg[sj] = float8_t{};
    frag_stream<S_TILES_J * DT, half16_t, kFragRing>(
        [&](int f) {
          return PA_HALF16_LOAD(
              &K_frag_base[(f % S_TILES_J) * 16 * K_STR + (f / S_TILES_J) * 16],
              pair);
        },
        [&](int f, const half16_t &k_frag) {
          S_reg[f % S_TILES_J] = HIPDNN_WMMA_F32_16X16X16_F16(
              k_frag, Q_reg[f / S_TILES_J], S_reg[f % S_TILES_J]);
        });

    // The barrier that publishes the partial scores also means every wave is
    // past this tile's K, so the next K goes in and the next V is fetched
    // while this tile finishes.
    if constexpr (ND > 1) {
#pragma unroll
      for (int sj = 0; sj < S_TILES_J; ++sj)
        *reinterpret_cast<float8_t *>(
            &Sp[(((hb * ND + g) * S_TILES_J + sj) * 32 + lane_id) * kAcc]) =
            S_reg[sj];
    }
    __syncthreads();
    if constexpr (kSplitKv) {
      if (t + 1 < t_end) {
        commit_k(pf, kv0 + BKV);
        load_v(pf, kv0 + BKV);
      }
    }
    if constexpr (ND > 1) {
#pragma unroll
      for (int g2 = 0; g2 < ND; ++g2) {
        if (g2 == g)
          continue;
#pragma unroll
        for (int sj = 0; sj < S_TILES_J; ++sj) {
          const float8_t o = *reinterpret_cast<const float8_t *>(
              &Sp[(((hb * ND + g2) * S_TILES_J + sj) * 32 + lane_id) * kAcc]);
          S_reg[sj] += o;
        }
      }
    }

    // Only tiles crossing the causal diagonal or the sequence end need a mask.
    const bool need_mask =
        (kv0 + BKV > skv) || (kv0 + BKV - 1 > past_len + q_start);
    if (need_mask) {
#pragma unroll
      for (int sj = 0; sj < S_TILES_J; ++sj)
#pragma unroll
        for (int e = 0; e < kAcc; ++e) {
          const int kv_pos = kv0 + sj * 16 + hipdnn_wmma_acc_row(pair, e);
          if (kv_pos >= skv || kv_pos > abs_q)
            S_reg[sj][e] = -INFINITY;
        }
    }

    // Scores are unscaled; m_reg is kept in scaled log2 units.
    const float c = scale * kLog2e;
    half16_t Pb[S_TILES_J];
    float rmax = -INFINITY;
#pragma unroll
    for (int sj = 0; sj < S_TILES_J; ++sj)
#pragma unroll
      for (int e = 0; e < kAcc; ++e)
        rmax = fmaxf(rmax, S_reg[sj][e]);
    rmax = fmaxf(rmax, swap_halves(rmax));
    const float m_new = fmaxf(m_reg, rmax * c);
    // A slice that starts past a row's last visible key sees only masked
    // scores for that row; keep the subtraction finite so it contributes zero.
    const float m_sub = (m_new == -INFINITY) ? 0.0f : m_new;
    const float corr = __builtin_amdgcn_exp2f(m_reg - m_sub);
    float rsum = 0.0f;
#pragma unroll
    for (int sj = 0; sj < S_TILES_J; ++sj) {
      _Float16 own[kAcc];
#pragma unroll
      for (int e = 0; e < kAcc; ++e) {
        const float p = __builtin_amdgcn_exp2f(fmaf(S_reg[sj][e], c, -m_sub));
        rsum += p;
        own[e] = static_cast<_Float16>(p);
      }
#if HIPDNN_WMMA_GFX12
#pragma unroll
      for (int e = 0; e < kAcc; ++e)
        Pb[sj][e] = own[e];
#else
      // A lane holds keys 2e + pair; the B operand needs all 16 keys of the
      // block, so the other parity comes from lane ^ 16.
      typedef _Float16 half2v_t __attribute__((ext_vector_type(2)));
      typedef int int8v_t __attribute__((ext_vector_type(8)));
      int8v_t pk;
#pragma unroll
      for (int j = 0; j < kAcc / 2; ++j)
        pk[j] = __builtin_bit_cast(int, half2v_t{own[2 * j], own[2 * j + 1]});
#pragma unroll
      for (int j = 0; j < kAcc / 2; ++j)
        pk[kAcc / 2 + j] = swap_halves(pk[j]);
      Pb[sj] = __builtin_bit_cast(half16_t, pk);
#endif
    }
    rsum += swap_halves(rsum);
    m_reg = m_new;
    l_reg = corr * l_reg + rsum;

    if (wave_any(corr != 1.0f)) {
#pragma unroll
      for (int tj = 0; tj < DT; ++tj)
#pragma unroll
        for (int e = 0; e < kAcc; ++e)
          O_frag[tj][e] *= corr;
    }

    frag_stream<DT * S_TILES_J, half16_t, kFragRing>(
        [&](int f) {
          return PA_HALF16_LOAD(
              &V_frag_base[(f % DT) * 16 * VT_STR + (f / DT) * 16], pair);
        },
        [&](int f, const half16_t &v_frag) {
          O_frag[f % DT] = HIPDNN_WMMA_F32_16X16X16_F16(v_frag, Pb[f / DT],
                                                        O_frag[f % DT]);
        });
    __syncthreads();  // V_lds and Sp are reused by the next tile
    if constexpr (kSplitKv) {
      if (t + 1 < t_end) {
        commit_v(pf, kv0 + BKV);
        if (t + 2 < t_end)
          load_k(pf, kv0 + 2 * BKV);
      }
    } else {
      if (t + 1 < t_end) {
        commit_k(pf, kv0 + BKV);
        commit_v(pv, kv0 + BKV);
        __syncthreads();
        if (t + 2 < t_end) {
          load_k(pf, kv0 + 2 * BKV);
          load_v(pv, kv0 + 2 * BKV);
        }
      }
    }
  }

  const int q_pos = q_start + wmma_lane;
  if (partials) {
    if (q_pos < sq) {
      const size_t splits = gridDim.x / base_grid;
      float *part =
          partials +
          ((static_cast<size_t>(seq_begin + q_pos) * Hq + head_q) * splits +
           split) *
              partial_stride(D);
#pragma unroll
      for (int tj = 0; tj < DT; ++tj)
#pragma unroll
        for (int e = 0; e < kAcc; ++e)
          part[2 + (dt0 + tj) * 16 + hipdnn_wmma_acc_row(pair, e)] =
              O_frag[tj][e];
      if (g == 0 && pair == 0) {
        part[0] = m_reg;
        part[1] = l_reg;
      }
    }
    return;
  }
  const float inv_l = 1.0f / fmaxf(l_reg, 1e-6f);
  if (q_pos < sq) {
    _Float16 *o_row =
        &O[(static_cast<size_t>(seq_begin + q_pos) * Hq + head_q) * D];
#pragma unroll
    for (int tj = 0; tj < DT; ++tj)
#pragma unroll
      for (int e = 0; e < kAcc; ++e)
        o_row[(dt0 + tj) * 16 + hipdnn_wmma_acc_row(pair, e)] =
            static_cast<_Float16>(O_frag[tj][e] * inv_l);
  }
#else
  __builtin_trap();
#endif
}

// Merges the key-range slices written by paged_flash_prefill. Partial maxima
// are in scaled log2 units. A slice is only read when it can hold a visible
// key of the row.
__global__ void __launch_bounds__(kAttentionThreads)
    paged_flash_reduce(const float *partials, __half *output, DeviceMeta meta,
                       int batch, int num_heads, int splits, int split_keys) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  __half *out = output + (static_cast<int64_t>(token) * num_heads + head) *
                             kFlashHeadSize;
  const int batch_index = find_batch(meta.cumulative, batch, token);
  if (batch_index < 0) {
    for (int d = threadIdx.x; d < kFlashHeadSize; d += blockDim.x)
      out[d] = __float2half(0.f);
    return;
  }
  const int position =
      meta.past[batch_index] + (token - meta.cumulative[batch_index]);
  const int used = min(splits, position / split_keys + 1);
  const int64_t stride = partial_stride(kFlashHeadSize);
  const float *base =
      partials + (static_cast<int64_t>(token) * num_heads + head) * splits *
                     stride;
  float global_max = -INFINITY;
  for (int s = 0; s < used; ++s)
    global_max = fmaxf(global_max, base[s * stride]);
  float denom = 0.f;
  if (global_max != -INFINITY) {
    for (int s = 0; s < used; ++s) {
      const float *p = base + s * stride;
      if (p[0] != -INFINITY)
        denom += p[1] * __builtin_amdgcn_exp2f(p[0] - global_max);
    }
  }
  for (int d = threadIdx.x; d < kFlashHeadSize; d += blockDim.x) {
    float sum = 0.f;
    if (denom > 0.f) {
      for (int s = 0; s < used; ++s) {
        const float *p = base + s * stride;
        if (p[0] != -INFINITY)
          sum += p[2 + d] * __builtin_amdgcn_exp2f(p[0] - global_max);
      }
      sum /= denom;
    }
    out[d] = __float2half(sum);
  }
}

struct FlashConfig {
  int nd;
  int hb;
  int bkv;
};

// The history a block walks is cut into slices of at most this many keys so
// that the K/V working set live at once stays within the last-level cache; the
// slices are merged by paged_flash_reduce. The slice count follows the cache
// capacity, so a history that fits one slice takes the unsplit path.
constexpr int kFlashSplitKeys = 8192;
constexpr size_t kMaxFlashPartialBytes = 512u << 20;
constexpr int kNoSplitTiles = 1 << 28;

struct FlashSplitPlan {
  int splits;
  int split_tiles;
  size_t partial_bytes;
};

FlashSplitPlan plan_flash_splits(int64_t num_tokens, int num_heads, int bkv,
                                 int block_size, int max_blocks) {
  int keys = kFlashSplitKeys;
  const int64_t capacity = static_cast<int64_t>(max_blocks) * block_size;
  const size_t per_split = static_cast<size_t>(num_tokens) * num_heads *
                           partial_stride(kFlashHeadSize) * sizeof(float);
  int64_t splits = (capacity + keys - 1) / keys;
  const int64_t budget =
      static_cast<int64_t>(kMaxFlashPartialBytes / per_split);
  if (splits > budget && budget >= 1) {
    splits = budget;
    keys = static_cast<int>((capacity + splits - 1) / splits);
  }
  keys = (keys + bkv - 1) / bkv * bkv;
  splits = (capacity + keys - 1) / keys;
  if (splits <= 1 || splits > budget || keys <= 0)
    return {1, kNoSplitTiles, 0};
  return {static_cast<int>(splits), keys / bkv, per_split * splits};
}

// Picks the head grouping and the number of waves per head. Three heads with
// four waves per head keeps the accumulators and query fragments of each wave
// small enough to stay in registers; wider groupings spill. Returns false when
// the shape has no tiled path (the caller falls back to the per-token kernel).
bool pick_flash_config(int num_heads, int kv_heads, int head_size,
                       int block_size, FlashConfig *cfg) {
  if (head_size != kFlashHeadSize)
    return false;
  const int group = num_heads / kv_heads;
  const int bkv = 32;
  if (block_size % bkv != 0)
    return false;
  FlashConfig c{2, 1, bkv};
  if (group % 3 == 0)
    c = FlashConfig{4, 3, bkv};
  else if (group % 2 == 0)
    c = FlashConfig{2, 2, bkv};
  *cfg = c;
  return true;
}

// The tiled kernels use WMMA, which gfx11 and gfx12 provide.
bool device_has_wmma() {
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess)
    return false;
  static std::mutex mutex;
  static std::unordered_map<int, bool> cache;
  std::lock_guard<std::mutex> lock(mutex);
  const auto it = cache.find(device);
  if (it != cache.end())
    return it->second;
  hipDeviceProp_t prop;
  bool ok = false;
  if (hipGetDeviceProperties(&prop, device) == hipSuccess)
    ok = std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
         std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
  cache[device] = ok;
  return ok;
}

template <int BKV, int ND, int HB>
hipError_t launch_flash(hipStream_t stream, const FlashConfig &cfg,
                        const void *query, const void *key_cache,
                        const void *value_cache, void *output,
                        const DeviceMeta &meta, int64_t num_tokens, int batch,
                        int num_heads, int kv_heads, int block_size,
                        int max_blocks, int cache_slots, float scale,
                        float *partials_scratch,
                        size_t partials_scratch_bytes) {
  const int nqb = static_cast<int>(
      (num_tokens + kFlashQueryRows - 1) / kFlashQueryRows + batch);
  FlashSplitPlan plan =
      plan_flash_splits(num_tokens, num_heads, BKV, block_size, max_blocks);
  float *partials = nullptr;
  if (plan.splits > 1 && plan.partial_bytes <= partials_scratch_bytes)
    partials = partials_scratch;
  else
    plan = {1, kNoSplitTiles, 0};
  const int64_t grid =
      static_cast<int64_t>(num_heads / HB) * nqb * plan.splits;
  if (grid > 2147483647)
    return hipErrorInvalidValue;
  paged_flash_prefill<BKV, ND, HB>
      <<<dim3(static_cast<unsigned>(grid)), dim3(32 * ND * HB),
         flash_smem_bytes(BKV, ND, HB), stream>>>(
          static_cast<const _Float16 *>(query),
          static_cast<const _Float16 *>(key_cache),
          static_cast<const _Float16 *>(value_cache),
          static_cast<_Float16 *>(output), meta, batch, num_heads, kv_heads,
          max_blocks, block_size, cache_slots, nqb, scale, partials,
          plan.split_tiles);
  hipError_t err = hipGetLastError();
  if (partials && err == hipSuccess) {
    paged_flash_reduce<<<dim3(static_cast<unsigned>(num_tokens),
                              static_cast<unsigned>(num_heads)),
                         dim3(kAttentionThreads), 0, stream>>>(
        partials, static_cast<__half *>(output), meta, batch, num_heads,
        plan.splits, plan.split_tiles * BKV);
    err = hipGetLastError();
  }
  return err;
}

hipError_t dispatch_flash(hipStream_t stream, const FlashConfig &cfg,
                          const void *query, const void *key_cache,
                          const void *value_cache, void *output,
                          const DeviceMeta &meta, int64_t num_tokens,
                          int batch, int num_heads, int kv_heads,
                          int block_size, int max_blocks, int cache_slots,
                          float scale, float *partials_scratch,
                          size_t partials_scratch_bytes) {
#define PA_LAUNCH(ND_, HB_)                                                    \
  launch_flash<32, ND_, HB_>(stream, cfg, query, key_cache, value_cache,      \
                             output, meta, num_tokens, batch, num_heads,       \
                             kv_heads, block_size, max_blocks, cache_slots,    \
                             scale, partials_scratch, partials_scratch_bytes)
  if (cfg.nd == 4 && cfg.hb == 3)
    return PA_LAUNCH(4, 3);
  if (cfg.hb == 2)
    return PA_LAUNCH(2, 2);
  return PA_LAUNCH(2, 1);
#undef PA_LAUNCH
}

// Decode-sized attention for head_size 256 on wave32 devices. A block owns HB
// query heads of one KV group, so each K/V row is read once for all of them.
// 16 lanes cover one position (16 contiguous dims each, two 16-byte loads per
// row), which makes a wave work on two positions at once and keeps the score
// reduction to four shuffle steps. Every 16-lane group runs its own online
// softmax over the positions it visits and the groups are merged through
// shared memory. As in paged_attention_fp16, `partials` selects a slice of
// the context by blockIdx.z and defers the normalization to the reduce kernel.
constexpr int kGroupedLanes = 16;
constexpr int kGroupedDims = kFlashHeadSize / kGroupedLanes;
constexpr int kGroupedThreads = 256;
constexpr int kGroupedGroups = kGroupedThreads / kGroupedLanes;
constexpr int kMaxGroupedHeads = 3;

constexpr size_t grouped_smem_bytes(int hb) {
  return (static_cast<size_t>(hb) * kGroupedGroups * kFlashHeadSize +
          2 * static_cast<size_t>(hb) * kGroupedGroups) *
         sizeof(float);
}

__device__ __forceinline__ void load_dims(const __half *src,
                                          float (&out)[kGroupedDims]) {
  const uint4 lo = reinterpret_cast<const uint4 *>(src)[0];
  const uint4 hi = reinterpret_cast<const uint4 *>(src)[1];
  const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 f = __half22float2(__builtin_bit_cast(__half2, words[i]));
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

template <int HB>
__global__ void __launch_bounds__(kGroupedThreads)
    paged_decode_grouped(const __half *query, const __half *key_cache,
                         const __half *value_cache, __half *output,
                         float *partials, DeviceMeta meta, int batch,
                         int num_heads, int kv_heads, int block_size,
                         int max_blocks, int cache_slots, float scale,
                         int chunk, int splits) {
  constexpr int D = kFlashHeadSize;
  extern __shared__ float grouped_smem[];
  float *s_acc = grouped_smem;
  float *s_max = s_acc + HB * kGroupedGroups * D;
  float *s_denom = s_max + HB * kGroupedGroups;

  const int token = blockIdx.x;
  const int heads_per_kv = num_heads / kv_heads;
  const int blocks_per_kv = heads_per_kv / HB;
  const int kv_head = blockIdx.y / blocks_per_kv;
  const int head0 = kv_head * heads_per_kv + (blockIdx.y % blocks_per_kv) * HB;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int sub = lane / kGroupedLanes;
  const int dim0 = (lane % kGroupedLanes) * kGroupedDims;
  const int group = (tid / 32) * 2 + sub;

  const int batch_index = find_batch(meta.cumulative, batch, token);
  if (batch_index < 0) {
    if (!partials) {
#pragma unroll
      for (int j = 0; j < HB; ++j)
        output[(static_cast<int64_t>(token) * num_heads + head0 + j) * D + tid] =
            __float2half(0.f);
    }
    return;
  }
  const int position =
      meta.past[batch_index] + (token - meta.cumulative[batch_index]);
  int first = 0;
  int last = position;
  if (partials) {
    first = static_cast<int>(blockIdx.z) * chunk;
    if (first > position)
      return;
    last = min(position, first + chunk - 1);
  }

  const int kv_width = kv_heads * D;
  float q[HB][kGroupedDims];
  float acc[HB][kGroupedDims];
  float running_max[HB];
  float running_denom[HB];
#pragma unroll
  for (int j = 0; j < HB; ++j) {
    load_dims(query + (static_cast<int64_t>(token) * num_heads + head0 + j) * D +
                  dim0,
              q[j]);
#pragma unroll
    for (int i = 0; i < kGroupedDims; ++i) {
      q[j][i] *= scale;
      acc[j][i] = 0.f;
    }
    running_max[j] = -INFINITY;
    running_denom[j] = 0.f;
  }

  for (int pos = first + group; pos <= last; pos += kGroupedGroups) {
    const int slot = physical_slot(meta.block_table, max_blocks, block_size,
                                   batch_index, pos);
    if (slot < 0 || slot >= cache_slots)
      continue;
    const int64_t row = static_cast<int64_t>(slot) * kv_width + kv_head * D + dim0;
    float k[kGroupedDims];
    float v[kGroupedDims];
    load_dims(key_cache + row, k);
    load_dims(value_cache + row, v);
#pragma unroll
    for (int j = 0; j < HB; ++j) {
      float score = 0.f;
#pragma unroll
      for (int i = 0; i < kGroupedDims; ++i)
        score += q[j][i] * k[i];
#pragma unroll
      for (int offset = kGroupedLanes / 2; offset > 0; offset /= 2)
        score += __shfl_xor(score, offset, kGroupedLanes);
      const float new_max = fmaxf(running_max[j], score);
      const float correction =
          running_max[j] == -INFINITY ? 0.f : expf(running_max[j] - new_max);
      const float weight = expf(score - new_max);
      running_denom[j] = running_denom[j] * correction + weight;
#pragma unroll
      for (int i = 0; i < kGroupedDims; ++i)
        acc[j][i] = acc[j][i] * correction + weight * v[i];
      running_max[j] = new_max;
    }
  }

#pragma unroll
  for (int j = 0; j < HB; ++j) {
    float *dst = s_acc + (j * kGroupedGroups + group) * D + dim0;
#pragma unroll
    for (int i = 0; i < kGroupedDims; ++i)
      dst[i] = acc[j][i];
    if (lane % kGroupedLanes == 0) {
      s_max[j * kGroupedGroups + group] = running_max[j];
      s_denom[j * kGroupedGroups + group] = running_denom[j];
    }
  }
  __syncthreads();

#pragma unroll
  for (int j = 0; j < HB; ++j) {
    float global_max = -INFINITY;
    for (int g = 0; g < kGroupedGroups; ++g)
      global_max = fmaxf(global_max, s_max[j * kGroupedGroups + g]);
    float denom = 0.f;
    float sum = 0.f;
    if (global_max != -INFINITY) {
      for (int g = 0; g < kGroupedGroups; ++g) {
        const float m = s_max[j * kGroupedGroups + g];
        if (m == -INFINITY)
          continue;
        const float f = expf(m - global_max);
        denom += s_denom[j * kGroupedGroups + g] * f;
        sum += s_acc[(j * kGroupedGroups + g) * D + tid] * f;
      }
    }
    const int head = head0 + j;
    if (partials) {
      float *partial = partials +
                       ((static_cast<int64_t>(token) * num_heads + head) * splits +
                        blockIdx.z) * partial_stride(D);
      if (tid == 0) {
        partial[0] = global_max;
        partial[1] = denom;
      }
      partial[2 + tid] = sum;
    } else {
      output[(static_cast<int64_t>(token) * num_heads + head) * D + tid] =
          __float2half(denom > 0.f ? sum / denom : 0.f);
    }
  }
}

// A context is split across blocks in slices of at least this many positions.
constexpr int kMinSplitChunk = 512;
constexpr int kMaxSplits = 256;
constexpr size_t kMaxPartialBytes = 256u << 20;
constexpr size_t kScratchAlign = 256;

struct SplitPlan {
  int chunk;
  int splits;
  size_t partial_bytes;
};

SplitPlan plan_splits(int num_tokens, int num_heads, int head_size,
                      int block_size, int max_blocks) {
  const int capacity = max_blocks * block_size;
  int chunk = kMinSplitChunk;
  while ((capacity + chunk - 1) / chunk > kMaxSplits)
    chunk *= 2;
  const int splits = (capacity + chunk - 1) / chunk;
  const size_t partial_bytes = static_cast<size_t>(num_tokens) * num_heads *
                               splits * partial_stride(head_size) *
                               sizeof(float);
  return {chunk, splits, partial_bytes};
}

// Bytes of the int32 metadata staging area at the start of the caller scratch.
size_t meta_stage_bytes(int64_t batch, int64_t max_blocks) {
  const size_t count = static_cast<size_t>(batch + 1) +
                       static_cast<size_t>(batch) +
                       static_cast<size_t>(batch) *
                           static_cast<size_t>(max_blocks);
  const size_t bytes = count * sizeof(int32_t);
  return (bytes + kScratchAlign - 1) / kScratchAlign * kScratchAlign;
}

// Per-token attention. A decode-sized batch has only tokens * heads blocks,
// each walking the whole context serially, so a long context is cut into
// slices that run in parallel and are merged by paged_attention_reduce. The
// slice partials live in caller scratch; when it is too small the context is
// not split.
hipError_t launch_per_token(hipStream_t stream, const void *query,
                            void *key_cache, void *value_cache, void *output,
                            const DeviceMeta &meta, int num_tokens, int batch,
                            int num_heads, int kv_heads, int head_size,
                            int block_size, int max_blocks, int cache_slots,
                            float scale, float *partials_scratch,
                            size_t partials_scratch_bytes) {
  int wave_size = 32;
  (void)hipDeviceGetAttribute(&wave_size, hipDeviceAttributeWarpSize, 0);
  const int num_waves = kAttentionThreads / wave_size;
  const size_t shared_bytes =
      (2 * static_cast<size_t>(num_waves) +
       static_cast<size_t>(num_waves) * static_cast<size_t>(head_size)) *
      sizeof(float);
  const SplitPlan plan =
      plan_splits(num_tokens, num_heads, head_size, block_size, max_blocks);
  const int chunk = plan.chunk;
  const int splits = plan.splits;
  float *partials = nullptr;
  if (splits > 1 && plan.partial_bytes <= kMaxPartialBytes &&
      plan.partial_bytes <= partials_scratch_bytes)
    partials = partials_scratch;
  const unsigned z = partials ? static_cast<unsigned>(splits) : 1u;
  const int heads_per_kv = num_heads / kv_heads;
  int grouped_heads = 0;
  if (head_size == kFlashHeadSize && device_has_wmma()) {
    for (int hb = kMaxGroupedHeads; hb >= 1 && grouped_heads == 0; --hb)
      if (heads_per_kv % hb == 0)
        grouped_heads = hb;
  }
  if (grouped_heads > 0) {
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>(kv_heads * (heads_per_kv / grouped_heads)),
                    z);
#define PA_LAUNCH_GROUPED(HB_)                                                 \
  hipLaunchKernelGGL(                                                          \
      paged_decode_grouped<HB_>, grid, dim3(kGroupedThreads),                  \
      grouped_smem_bytes(HB_), stream, static_cast<const __half *>(query),     \
      static_cast<const __half *>(key_cache),                                  \
      static_cast<const __half *>(value_cache), static_cast<__half *>(output), \
      partials, meta, batch, num_heads, kv_heads, block_size, max_blocks,      \
      cache_slots, scale, chunk, splits)
    if (grouped_heads == 3)
      PA_LAUNCH_GROUPED(3);
    else if (grouped_heads == 2)
      PA_LAUNCH_GROUPED(2);
    else
      PA_LAUNCH_GROUPED(1);
#undef PA_LAUNCH_GROUPED
  } else {
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>(num_heads), z);
    hipLaunchKernelGGL(
        paged_attention_fp16, grid, dim3(kAttentionThreads), shared_bytes,
        stream, static_cast<const __half *>(query),
        static_cast<const __half *>(key_cache),
        static_cast<const __half *>(value_cache), static_cast<__half *>(output),
        partials, meta, num_tokens, batch, num_heads, kv_heads, head_size,
        block_size, max_blocks, cache_slots, scale, chunk, splits);
  }
  hipError_t err = hipGetLastError();
  if (partials) {
    if (err == hipSuccess) {
      hipLaunchKernelGGL(
          paged_attention_reduce,
          dim3(static_cast<unsigned>(num_tokens),
               static_cast<unsigned>(num_heads)),
          dim3(kAttentionThreads), 0, stream, partials,
          static_cast<__half *>(output), meta, batch, num_heads, head_size,
          chunk, splits);
      err = hipGetLastError();
    }
  }
  return err;
}

int copy_i32(hipStream_t stream, const void *src, int count, int32_t *dst) {
  const size_t bytes = static_cast<size_t>(count) * sizeof(int32_t);
  return static_cast<int>(
      hipMemcpyAsync(dst, src, bytes, hipMemcpyDefault, stream));
}

// Fewer than two query tiles of tokens is decode-sized work, where the
// per-token kernel is the better fit.
bool select_flash(int64_t num_tokens, int64_t num_heads, int64_t kv_num_heads,
                  int64_t head_size, int64_t block_size, FlashConfig *cfg) {
  return num_tokens >= kFlashQueryRows * 2 &&
         pick_flash_config(static_cast<int>(num_heads),
                           static_cast<int>(kv_num_heads),
                           static_cast<int>(head_size),
                           static_cast<int>(block_size), cfg) &&
         device_has_wmma();
}

}  // namespace

// Scratch layout: int32 metadata staging first, then the key-range slice
// partials of whichever path (tiled or per-token) the shape selects.
extern "C" size_t hip_paged_attention_scratch_bytes(
    int64_t num_heads, int64_t kv_num_heads, int64_t num_tokens,
    int64_t head_size, int64_t batch, int64_t block_size, int64_t max_blocks) {
  const int64_t kIntMax = 2147483647;
  if (num_tokens <= 0 || num_heads <= 0 || kv_num_heads <= 0 ||
      head_size <= 0 || batch <= 0 || block_size < 16 || max_blocks <= 0 ||
      num_tokens > kIntMax || num_heads > kIntMax || head_size > kIntMax ||
      block_size > kIntMax || max_blocks > kIntMax ||
      batch > kIntMax / max_blocks || max_blocks > kIntMax / block_size)
    return 0;
  size_t bytes = meta_stage_bytes(batch, max_blocks);
  FlashConfig flash_cfg{};
  if (select_flash(num_tokens, num_heads, kv_num_heads, head_size, block_size,
                   &flash_cfg)) {
    bytes += plan_flash_splits(num_tokens, static_cast<int>(num_heads),
                               flash_cfg.bkv, static_cast<int>(block_size),
                               static_cast<int>(max_blocks))
                 .partial_bytes;
  } else {
    const SplitPlan plan =
        plan_splits(static_cast<int>(num_tokens), static_cast<int>(num_heads),
                    static_cast<int>(head_size), static_cast<int>(block_size),
                    static_cast<int>(max_blocks));
    if (plan.splits > 1 && plan.partial_bytes <= kMaxPartialBytes)
      bytes += plan.partial_bytes;
  }
  return bytes;
}

extern "C" int hip_paged_attention(
    void *stream_ptr, const void *query, const void *key, const void *value,
    void *key_cache, void *value_cache, const void *cumulative_sequence_length,
    const void *past_seqlens, const void *block_table, void *output,
    int64_t num_heads, int64_t kv_num_heads, int64_t num_tokens,
    int64_t head_size, int64_t batch, int64_t num_blocks, int64_t block_size,
    int64_t max_blocks, float scale, void *scratch, size_t scratch_bytes) {
  if (num_tokens == 0)
    return 0;
  if (!query || !key || !value || !key_cache || !value_cache || !output ||
      !cumulative_sequence_length || !past_seqlens || !block_table)
    return -1;
  if (num_heads <= 0 || kv_num_heads <= 0 || head_size <= 0 || batch <= 0 ||
      num_blocks <= 0 || max_blocks <= 0 || block_size < 16 ||
      (block_size & (block_size - 1)) != 0 || num_heads % kv_num_heads != 0)
    return -1;
  const int64_t kIntMax = 2147483647;
  if (num_tokens > kIntMax || num_heads > kIntMax || kv_num_heads > kIntMax ||
      head_size > kIntMax || batch > kIntMax || num_blocks > kIntMax ||
      block_size > kIntMax || max_blocks > kIntMax ||
      num_blocks > kIntMax / block_size || batch > kIntMax / max_blocks)
    return -1;
  if (head_size > kMaxHeadSize || num_heads > 65535)
    return -1;

  const size_t meta_bytes = meta_stage_bytes(batch, max_blocks);
  if (!scratch || scratch_bytes < meta_bytes)
    return -1;

  auto stream = static_cast<hipStream_t>(stream_ptr);
  int32_t *cumulative = static_cast<int32_t *>(scratch);
  int32_t *past = cumulative + (batch + 1);
  int32_t *table = past + batch;
  int status = copy_i32(stream, cumulative_sequence_length,
                        static_cast<int>(batch + 1), cumulative);
  if (status == 0)
    status = copy_i32(stream, past_seqlens, static_cast<int>(batch), past);
  if (status == 0)
    status = copy_i32(stream, block_table,
                      static_cast<int>(batch * max_blocks), table);
  if (status != 0)
    return status;

  DeviceMeta meta{cumulative, past, table};
  const int cache_slots = static_cast<int>(num_blocks * block_size);
  (void)hipGetLastError();
  hipLaunchKernelGGL(write_paged_kv, dim3(static_cast<unsigned>(num_tokens)),
                     dim3(128), 0, stream, static_cast<const __half *>(key),
                     static_cast<const __half *>(value),
                     static_cast<__half *>(key_cache),
                     static_cast<__half *>(value_cache), meta,
                     static_cast<int>(num_tokens), static_cast<int>(batch),
                     static_cast<int>(kv_num_heads), static_cast<int>(head_size),
                     static_cast<int>(block_size), static_cast<int>(max_blocks),
                     cache_slots);
  hipError_t err = hipGetLastError();
  FlashConfig flash_cfg{};
  const bool use_flash =
      err == hipSuccess &&
      select_flash(num_tokens, num_heads, kv_num_heads, head_size, block_size,
                   &flash_cfg);
  if (use_flash) {
    err = dispatch_flash(stream, flash_cfg, query, key_cache, value_cache,
                         output, meta, num_tokens, static_cast<int>(batch),
                         static_cast<int>(num_heads),
                         static_cast<int>(kv_num_heads),
                         static_cast<int>(block_size),
                         static_cast<int>(max_blocks), cache_slots, scale,
                         reinterpret_cast<float *>(
                             static_cast<char *>(scratch) + meta_bytes),
                         scratch_bytes - meta_bytes);
  } else if (err == hipSuccess) {
    err = launch_per_token(stream, query, key_cache, value_cache, output, meta,
                           static_cast<int>(num_tokens),
                           static_cast<int>(batch), static_cast<int>(num_heads),
                           static_cast<int>(kv_num_heads),
                           static_cast<int>(head_size),
                           static_cast<int>(block_size),
                           static_cast<int>(max_blocks), cache_slots, scale,
                           reinterpret_cast<float *>(
                               static_cast<char *>(scratch) + meta_bytes),
                           scratch_bytes - meta_bytes);
  }
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_paged_attention launch failed: %s\n",
            hipGetErrorString(err));
  }
  return err == hipSuccess ? 0 : static_cast<int>(err);
}
