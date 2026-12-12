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
    int64_t kv_num_heads, int64_t rotary_length, float scale, void *error_flag,
    const void *key_source, const void *value_source) {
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
  if (key_source != key_cache || value_source != value_cache) {
    const size_t bytes = size_t(num_blocks) * block_size * kv_num_heads *
                         kHeadSize * sizeof(__half);
    const int result = hip_paged_attention_copy_cache_checked(
        stream, key_source, value_source, key_cache, value_cache, bytes, error);
    if (result)
      return result == HIP_PAGED_ATTENTION_HIP_ERROR
                 ? HIPDNN_EP_ERR_DEVICE_EXECUTION_FAILED
                 : result;
  }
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
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include "gqa_paged_attention.h"
#include "paged_attention_generic.h"
#include "autotune/paged_attention/paged_attention_autotune.h"
#include "autotune/paged_attention/paged_attention_runtime_key.h"

namespace {
constexpr size_t kAlignment = 256;
thread_local GqaPagedConfig last_config{};
thread_local bool last_config_valid=false;
struct Layout {
  size_t bytes = 0, post = 0, query = 0, partial = 0;
  size_t query_bytes = 0, new_bytes = 0, pool_bytes = 0, table_bytes = 0, append_pairs = 0;
};
bool mul(size_t a, size_t b, size_t &v) {
  if (b && a > SIZE_MAX / b) return false;
  v = a * b; return true;
}
bool region(size_t bytes, size_t &cursor, size_t &offset) {
  if (cursor > SIZE_MAX - (kAlignment - 1)) return false;
  cursor = (cursor + kAlignment - 1) & ~(kAlignment - 1);
  offset = cursor;
  if (bytes > SIZE_MAX - cursor) return false;
  cursor += bytes; return true;
}
int layout(const hip_paged_attention_f16_desc &d, Layout &l, bool prepare_query = false) {
  if (d.batch <= 0 || d.tokens < 0 || d.num_heads <= 0 || d.kv_num_heads <= 0 ||
      d.num_heads % d.kv_num_heads || d.num_pages <= 0 || d.page_size <= 0 ||
      d.table_columns <= 0 || (d.do_rotary != 0 && d.do_rotary != 1) ||
      (d.phase != HIP_PAGED_ATTENTION_PREFILL && d.phase != HIP_PAGED_ATTENTION_DECODE))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!std::isfinite(d.scale) || !std::isfinite(d.softcap))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (d.head_dim < 1 || d.head_dim > 512)
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  const bool fast=gqa_paged_fast_geometry(d);
  // The compatibility route retains the upstream ordinary Page contract.
  if (!fast && (d.num_heads>65535 || int64_t(d.num_pages)*d.page_size>INT32_MAX ||
      int64_t(d.batch)*d.table_columns>INT32_MAX))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!fast && (d.do_rotary || d.local_window_size>0 || d.page_size<16 ||
      (d.page_size&(d.page_size-1))))
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  if (d.scale < 0 || d.softcap != 0 ||
      (d.phase == HIP_PAGED_ATTENTION_PREFILL && d.head_dim == 256 && d.local_window_size > 0))
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  if (d.do_rotary) {
    if (d.rotary_interleaved || d.rotary_dim != d.head_dim)
      return HIP_PAGED_ATTENTION_UNSUPPORTED;
    if (d.max_position <= 0) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  }
  size_t n;
  if (!mul(size_t(d.tokens), size_t(d.num_heads)+size_t(d.kv_num_heads), n) ||
      !mul(n, size_t(d.head_dim/2), l.append_pairs) || l.append_pairs > SIZE_MAX-255)
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!mul(size_t(d.tokens), size_t(d.num_heads), n) || !mul(n, size_t(d.head_dim)*2, l.query_bytes) ||
      !mul(size_t(d.tokens), size_t(d.kv_num_heads), n) || !mul(n, size_t(d.head_dim)*2, l.new_bytes) ||
      !mul(size_t(d.num_pages), size_t(d.page_size), n) || !mul(n, size_t(d.kv_num_heads), n) ||
      !mul(n, size_t(d.head_dim)*2, l.pool_bytes) ||
      !mul(size_t(d.batch), size_t(d.table_columns)*sizeof(int32_t), l.table_bytes))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!d.tokens) return HIP_PAGED_ATTENTION_SUCCESS;
  size_t cursor = sizeof(int32_t), ignored;
  if (!region(size_t(d.batch)*sizeof(int32_t), cursor, l.post) ||
      !region(d.do_rotary || prepare_query ? l.query_bytes : 0, cursor, l.query))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  size_t partial_bytes = 0;
  if (fast && d.phase == HIP_PAGED_ATTENTION_DECODE &&
      !mul(size_t(d.batch)*d.num_heads*kPagedDecodeSplits, size_t(d.head_dim+2)*sizeof(float), partial_bytes))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  // Long-table prefill may select key-range slicing; reserve its partials.
  const int prefill_slices = fast ? gqa_paged_prefill_slices(d, nullptr) : 1;
  if (prefill_slices > 1 &&
      !mul(size_t(d.tokens)*d.num_heads*size_t(prefill_slices), size_t(d.head_dim+2)*sizeof(float), partial_bytes))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!region(partial_bytes, cursor, l.partial) || !region(0, cursor, ignored))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  l.bytes = cursor;
  return HIP_PAGED_ATTENTION_SUCCESS;
}

struct Range { uintptr_t begin, end; };
bool range(const void *p, size_t bytes, Range &r) {
  r.begin = reinterpret_cast<uintptr_t>(p);
  if (!p || bytes > UINTPTR_MAX-r.begin) return false;
  r.end = r.begin+bytes; return true;
}
bool overlaps(const Range &a, const Range &b) {
  return a.begin < b.end && b.begin < a.end;
}
int storage(const hip_paged_attention_f16_desc &d, const Layout &l, void *workspace, size_t bytes) {
  if (!workspace || bytes < l.bytes) return HIP_PAGED_ATTENTION_WORKSPACE_TOO_SMALL;
  if (reinterpret_cast<uintptr_t>(workspace) % kAlignment) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Range writes[4], reads[8];
  if (!range(d.k_pool,l.pool_bytes,writes[0]) || !range(d.v_pool,l.pool_bytes,writes[1]) ||
      !range(d.o,l.query_bytes,writes[2]) || !range(workspace,l.bytes,writes[3]))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const void *ptrs[] = {d.q,d.k_new,d.v_new,d.block_table,d.cum,d.past_seqlens,d.cos_cache,d.sin_cache};
  size_t rope_bytes=0;
  if (d.do_rotary && !mul(size_t(d.max_position),size_t(d.head_dim),rope_bytes))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const size_t sizes[] = {l.query_bytes,l.new_bytes,l.new_bytes,l.table_bytes,
      (size_t(d.batch)+1)*sizeof(int32_t),size_t(d.batch)*sizeof(int32_t),rope_bytes,rope_bytes};
  const int count = d.do_rotary ? 8 : 6;
  for (int i=0;i<count;++i) {
    if (!range(ptrs[i],sizes[i],reads[i])) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    const size_t alignment = i<3 ? 16 : i<6 ? 4 : 2;
    if (reads[i].begin%alignment) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  }
  for (int i=0;i<4;++i) {
    if (i<3 && writes[i].begin%16) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    for (int j=0;j<i;++j) if (overlaps(writes[i],writes[j])) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    for (int j=0;j<count;++j) if (overlaps(writes[i],reads[j])) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  }
  return HIP_PAGED_ATTENTION_SUCCESS;
}

__device__ __forceinline__ void validate_metadata_body(hip_paged_attention_f16_desc d, int32_t *post, int32_t *status) {
  if (threadIdx.x || blockIdx.x) return;
  *status=0;
  if (d.cum[0]!=0 || d.cum[d.batch]!=d.tokens) { *status=HIP_PAGED_ATTENTION_BAD_CUM; return; }
  for (int b=0;b<d.batch;++b) {
    const int begin=d.cum[b], end=d.cum[b+1], past=d.past_seqlens[b];
    if (begin<0 || end<begin || end>d.tokens) { *status=HIP_PAGED_ATTENTION_BAD_CUM; return; }
    if (past<0) { *status=HIP_PAGED_ATTENTION_BAD_PAST; return; }
    const int q=end-begin;
    if (d.phase==HIP_PAGED_ATTENTION_DECODE && q>1) { *status=HIP_PAGED_ATTENTION_BAD_DECODE_LENGTH; return; }
    if (past>INT32_MAX-q) { *status=HIP_PAGED_ATTENTION_POST_OVERFLOW; return; }
    const int len=past+q; post[b]=len;
    const int pages=len ? (len-1)/d.page_size+1 : 0;
    if (pages>d.table_columns) { *status=HIP_PAGED_ATTENTION_TABLE_TOO_SMALL; return; }
    if (!q) continue;
    if (d.do_rotary && len>d.max_position) { *status=HIP_PAGED_ATTENTION_BAD_POSITION; return; }
    for (int j=0;j<pages;++j) {
      const int p=d.block_table[size_t(b)*d.table_columns+j];
      if (p<0 || p>=d.num_pages) { *status=HIP_PAGED_ATTENTION_BAD_PAGE; return; }
    }
  }
  // Detect overlapping new-write slots without scanning the physical pool.
  // Read sharing is legal; ownership/COW of historical readers is caller-owned.
  for (int b=0;b<d.batch;++b) {
    if (d.cum[b]==d.cum[b+1]) continue;
    for (int j=d.past_seqlens[b]/d.page_size;j<=(post[b]-1)/d.page_size;++j) {
      const int lo=max(0,d.past_seqlens[b]-j*d.page_size);
      const int hi=min(d.page_size,post[b]-j*d.page_size);
      const int page=d.block_table[size_t(b)*d.table_columns+j];
      for (int c=0;c<=b;++c) {
        if (d.cum[c]==d.cum[c+1]) continue;
        for (int k=d.past_seqlens[c]/d.page_size;k<=(post[c]-1)/d.page_size;++k) {
          if (c==b && k>=j) break;
          if (page==d.block_table[size_t(c)*d.table_columns+k] &&
              max(lo,max(0,d.past_seqlens[c]-k*d.page_size)) < min(hi,min(d.page_size,post[c]-k*d.page_size))) {
            *status=HIP_PAGED_ATTENTION_WRITE_CONFLICT; return;
          }
        }
      }
    }
  }
}

// Keep the public native status contract; the runtime variant preserves an
// earlier graph error before any append or attention kernel may write.
__global__ void validate_metadata(hip_paged_attention_f16_desc d, int32_t *post, int32_t *status) {
  validate_metadata_body(d, post, status);
}
__global__ void validate_metadata_checked(hip_paged_attention_f16_desc d, int32_t *post, int32_t *status) {
  if (threadIdx.x || blockIdx.x || *status) return;
  validate_metadata_body(d, post, status);
}

__device__ __forceinline__ hip_paged_attention_runtime_info runtime_summary(hip_paged_attention_f16_desc d, const int32_t *session_status) {
  hip_paged_attention_runtime_info info{};
  info.status = session_status ? *session_status : 0;
  info.min_kv = INT32_MAX;
  if (info.status) { return info; }
  if (d.cum[0] != 0 || d.cum[d.batch] != d.tokens) {
    info.status = HIP_PAGED_ATTENTION_BAD_CUM; return info;
  }
  for (int b = 0; b < d.batch; ++b) {
    const int begin = d.cum[b], end = d.cum[b + 1], past = d.past_seqlens[b];
    if (begin < 0 || end < begin || end > d.tokens) {
      info.status = HIP_PAGED_ATTENTION_BAD_CUM; break;
    }
    if (past < 0) { info.status = HIP_PAGED_ATTENTION_BAD_PAST; break; }
    const int queries = end - begin;
    if (past > INT32_MAX - queries) {
      info.status = HIP_PAGED_ATTENTION_POST_OVERFLOW; break;
    }
    info.max_queries = max(info.max_queries, queries);
    if (queries) {
      info.max_kv = max(info.max_kv, past + queries);
      info.min_kv = min(info.min_kv, past + queries);
    }
  }
  return info;
}

__global__ void validate_runtime_metadata(hip_paged_attention_f16_desc d,
    int32_t *post, int32_t *status, hip_paged_attention_runtime_info *info,
    bool sticky, hip_paged_attention_runtime_info *snapshot) {
  if (threadIdx.x || blockIdx.x) return;
  *info=runtime_summary(d,sticky?status:nullptr);
  if(info->status) *status=info->status;
  else {
    d.phase=info->max_queries<=1 ? HIP_PAGED_ATTENTION_DECODE : HIP_PAGED_ATTENTION_PREFILL;
    if(d.phase==HIP_PAGED_ATTENTION_PREFILL && d.head_dim==256 && d.local_window_size>0)
      *status=HIP_PAGED_ATTENTION_UNSUPPORTED;
    else validate_metadata_body(d,post,status);
  }
  info->status=*status;
  if(snapshot)*snapshot=*info;
}

__global__ void rotate_append(hip_paged_attention_f16_desc d, GqaPagedArgs pg, __half *q_rotated) {
  if (*pg.status) return;
  const int half=d.head_dim/2;
  const size_t heads=(d.do_rotary?size_t(d.num_heads):0)+d.kv_num_heads;
  const size_t n=size_t(d.tokens)*heads*half;
  for (size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x) {
    const int c=int(i%half), h=int((i/half)%heads), t=int(i/(heads*half));
    const bool is_q=d.do_rotary && h<d.num_heads;
    int b=0; while (d.cum[b+1]<=t) ++b;
    const int p=d.past_seqlens[b]+(t-d.cum[b]);
    const int head=is_q ? h : h-(d.do_rotary?d.num_heads:0);
    const size_t source=(size_t(t)*(is_q ? d.num_heads : d.kv_num_heads)+head)*d.head_dim;
    const __half *input=static_cast<const __half*>(is_q ? d.q : d.k_new);
    __half a=input[source+c], z=input[source+c+half];
    if (d.do_rotary) {
      const size_t angle=size_t(p)*half+c;
      const float co=__half2float(static_cast<const __half*>(d.cos_cache)[angle]);
      const float si=__half2float(static_cast<const __half*>(d.sin_cache)[angle]);
      const float x=__half2float(a), y=__half2float(z);
      float a32=__fmaf_rn(-y,si,__fmul_rn(x,co));
      float z32=__fmaf_rn(x,si,__fmul_rn(y,co));
      // Materialize the FP32 rounding boundary before FP16 storage. Without
      // this barrier the backend can fold fma + trunc into a mixed FP16 FMA.
      asm("" : "+v"(a32), "+v"(z32));
      a=__float2half(a32);
      z=__float2half(z32);
    }
    __half *output=is_q ? q_rotated : static_cast<__half*>(d.k_pool);
    const size_t dest=is_q ? source : pg.offset(b,p,head,d.head_dim);
    output[dest+c]=a; output[dest+c+half]=z;
    if (!is_q) {
      const __half *v=static_cast<const __half*>(d.v_new);
      static_cast<__half*>(d.v_pool)[dest+c]=v[source+c];
      static_cast<__half*>(d.v_pool)[dest+c+half]=v[source+c+half];
    }
  }
}

int mrope_layout(const hip_paged_attention_mrope_f16_desc &d, Layout &l) {
  if (d.page.do_rotary || d.page.rotary_interleaved)
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  if (d.rotary_dim <= 0 || (d.rotary_dim & 1) || d.rotary_dim > d.page.head_dim ||
      d.max_position <= 0 || d.section_t < 0 || d.section_h < 0 || d.section_w < 0 ||
      int64_t(d.section_t) + d.section_h + d.section_w != d.rotary_dim / 2 ||
      (d.mrope_layout != 0 && d.mrope_layout != 1) || !std::isfinite(d.rotary_scale))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const int rc=layout(d.page,l,true);
  return rc ? rc : gqa_paged_fast_geometry(d.page) ? 0 : HIP_PAGED_ATTENTION_UNSUPPORTED;
}

int mrope_storage(const hip_paged_attention_mrope_f16_desc &d, const Layout &l,
                  void *workspace, size_t bytes) {
  if (!workspace || bytes < l.bytes) return HIP_PAGED_ATTENTION_WORKSPACE_TOO_SMALL;
  if (reinterpret_cast<uintptr_t>(workspace) % kAlignment)
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  size_t q_bytes, k_bytes, table_bytes, position_bytes, count;
  if (!mul(l.query_bytes, 2, q_bytes) || !mul(l.new_bytes, 2, k_bytes) ||
      !mul(size_t(d.max_position), size_t(d.rotary_dim / 2), count) ||
      !mul(count, sizeof(float), table_bytes) ||
      !mul(size_t(d.page.tokens), 3 * sizeof(int64_t), position_bytes))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Range writes[4];
  if (!range(d.page.k_pool, l.pool_bytes, writes[0]) ||
      !range(d.page.v_pool, l.pool_bytes, writes[1]) ||
      !range(d.page.o, l.query_bytes, writes[2]) || !range(workspace, l.bytes, writes[3]))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  for (int i = 0; i < 4; ++i)
    if (writes[i].begin % (i == 3 ? kAlignment : 16))
      return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    else
      for (int j = 0; j < i; ++j)
        if (overlaps(writes[i], writes[j])) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const void *pointers[] = {d.q, d.k_new, d.page.v_new, d.page.block_table,
      d.page.cum, d.page.past_seqlens, d.position_ids, d.cos_cache, d.sin_cache};
  const size_t sizes[] = {q_bytes, k_bytes, l.new_bytes, l.table_bytes,
      (size_t(d.page.batch) + 1) * sizeof(int32_t), size_t(d.page.batch) * sizeof(int32_t),
      position_bytes, table_bytes, table_bytes};
  for (int i = 0; i < 9; ++i) {
    Range read;
    const size_t alignment = i < 3 ? 16 : i == 6 ? 8 : 4;
    if (!range(pointers[i], sizes[i], read) || read.begin % alignment)
      return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    for (const auto &write : writes)
      if (overlaps(read, write)) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  }
  return HIP_PAGED_ATTENTION_SUCCESS;
}

__device__ __forceinline__ int mrope_stream_index(int column,
    const hip_paged_attention_mrope_f16_desc &d) {
  if (d.mrope_layout == 0)
    return column < d.section_t ? 0 : column < d.section_t + d.section_h ? 1 : 2;
  if (column % 3 == 1 && column < 3LL * d.section_h) return 1;
  if (column % 3 == 2 && column < 3LL * d.section_w) return 2;
  return 0;
}

// D determines pair indexing, not attention tiling. Keep the shared GQA
// arguments and dense kernel instantiations untouched. Query work requires
// no request search: explicit MRoPE ids already name every packed token.
template <int D>
__global__ void mrope_cast_append(hip_paged_attention_mrope_f16_desc d,
                                 GqaPagedArgs pg, __half *query) {
  if (*pg.status) return;
  constexpr int pairs = D / 2;
  const size_t query_pairs = size_t(d.page.tokens) * d.page.num_heads * pairs;
  const size_t work = query_pairs + size_t(d.page.tokens) * d.page.kv_num_heads * pairs;
  const int rotary_pairs = d.rotary_dim / 2;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < work; i += size_t(gridDim.x) * blockDim.x) {
    const bool is_query = i < query_pairs;
    const size_t pair = is_query ? i : i - query_pairs;
    const int column = int(pair % pairs);
    const size_t token_head = pair / pairs;
    const int heads = is_query ? d.page.num_heads : d.page.kv_num_heads;
    const int token = int(token_head / heads);
    const size_t source = token_head * D;
    const float *input = (is_query ? d.q : d.k_new) + source;
    size_t destination = source;
    if (!is_query) {
      int b = 0;
      while (d.page.cum[b + 1] <= token) ++b;
      const int position = d.page.past_seqlens[b] + token - d.page.cum[b];
      destination = pg.offset(b, position, int(token_head % heads), D);
    }
    __half *output = (is_query ? query : static_cast<__half *>(d.page.k_pool)) + destination;
    if (column < rotary_pairs) {
      const float x = input[column], y = input[column + rotary_pairs];
      float first = x, second = y;
      const int stream = mrope_stream_index(column, d);
      const int64_t position = d.position_ids[size_t(stream) * d.page.tokens + token];
      if (position >= 0 && position < d.max_position) {
        const size_t angle = size_t(position) * rotary_pairs + column;
        const float co = d.cos_cache[angle] * d.rotary_scale;
        const float si = d.sin_cache[angle] * d.rotary_scale;
        // Match the standalone FP32 MRoPE contraction order. Merely writing
        // equivalent expressions lets instruction selection contract the other
        // product, which can cross an FP16 rounding midpoint after fusion.
        float y_sin = y * si, y_cos = y * co;
        asm("" : "+v"(y_sin), "+v"(y_cos));
        first = fmaf(x, co, -y_sin);
        second = fmaf(x, si, y_cos);
      }
      // The removed FP32 MRoPE tensor was a rounding boundary. Preserve it
      // before truncating to FP16, rather than contracting into a half FMA.
      asm("" : "+v"(first), "+v"(second));
      output[column] = __float2half_rn(first);
      output[column + rotary_pairs] = __float2half_rn(second);
    } else {
      const int channel = d.rotary_dim + 2 * (column - rotary_pairs);
      const float2 value = *reinterpret_cast<const float2 *>(input + channel);
      *reinterpret_cast<__half2 *>(output + channel) = __floats2half2_rn(value.x, value.y);
    }
    if (!is_query) {
      const size_t channel = size_t(column) * 2;
      *reinterpret_cast<__half2 *>(static_cast<__half *>(d.page.v_pool) + destination + channel) =
          *reinterpret_cast<const __half2 *>(static_cast<const __half *>(d.page.v_new) + source + channel);
    }
  }
}
} // namespace

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_workspace_size(
    const hip_paged_attention_f16_desc *desc, size_t *bytes) {
  if (!desc || !bytes) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  *bytes=0; Layout l; const int rc=layout(*desc,l);
  if (!rc) *bytes=l.bytes;
  return rc;
}

namespace {
__global__ void copy_cache_guarded(const uint4 *key, const uint4 *value,
    uint4 *key_out, uint4 *value_out, size_t count, const int32_t *status) {
  if (*status) return;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(gridDim.x) * blockDim.x) {
    if (key != key_out) key_out[i] = key[i];
    if (value != value_out) value_out[i] = value[i];
  }
}
} // namespace

extern "C" HIP_KERNEL_API int hip_paged_attention_copy_cache_checked(
    void *stream, const void *key, const void *value, void *key_out,
    void *value_out, size_t bytes, int32_t *status) {
  if (key == key_out && value == value_out) return 0;
  if (!status || !bytes || bytes % sizeof(uint4))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Range sources[2], targets[2];
  const void *src[] = {key, value};
  const void *dst[] = {key_out, value_out};
  for (int i = 0; i < 2; ++i)
    if (!range(src[i], bytes, sources[i]) || !range(dst[i], bytes, targets[i]) ||
        sources[i].begin % 16 || targets[i].begin % 16)
      return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (overlaps(targets[0], targets[1])) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      if (!(i == j && src[i] == dst[j]) && overlaps(sources[i], targets[j]))
        return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const size_t count = bytes / sizeof(uint4);
  const unsigned blocks = unsigned(std::min<size_t>(65535, (count + 255) / 256));
  copy_cache_guarded<<<blocks, 256, 0, static_cast<hipStream_t>(stream)>>>(
      static_cast<const uint4 *>(key), static_cast<const uint4 *>(value),
      static_cast<uint4 *>(key_out), static_cast<uint4 *>(value_out), count, status);
  return hipGetLastError() == hipSuccess ? 0 : HIP_PAGED_ATTENTION_HIP_ERROR;
}

static int configured_impl(void *stream_ptr,
    const hip_paged_attention_f16_desc *desc, void *workspace, size_t workspace_bytes, const GqaPagedConfig *config, size_t config_size, int32_t *session_status,
    const void *key_cache_source = nullptr, const void *value_cache_source = nullptr,
    hip_paged_attention_runtime_info *runtime_info = nullptr,
    const GqaPagedConfig *other_config = nullptr,
    hip_paged_attention_runtime_info *snapshot = nullptr,
    bool adaptive_decode = false, bool other_adaptive_decode = false) {
  if (!desc) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  auto sizing=*desc;
  if(runtime_info && sizing.head_dim==256 && sizing.local_window_size>0) sizing.local_window_size=-1;
  Layout l; int rc=layout(sizing,l); if(rc) return rc;
  if(config && config_size!=sizeof(GqaPagedConfig)) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const bool fast=gqa_paged_fast_geometry(*desc);
  const GqaPagedConfig selected=config ? *config : fast ? gqa_paged_default(*desc) : GqaPagedConfig{};
  if(fast ? !gqa_paged_config_valid(sizing,selected) :
     (selected.splits||selected.bkv||selected.hb||selected.qw||selected.mt||selected.nd))
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  last_config=selected;last_config_valid=true;
  if(!desc->tokens) return HIP_PAGED_ATTENTION_SUCCESS;
  rc=storage(*desc,l,workspace,workspace_bytes); if (rc) return rc;
  const auto stream=static_cast<hipStream_t>(stream_ptr);
  auto *base=static_cast<unsigned char*>(workspace);
  auto *post=reinterpret_cast<int32_t*>(base+l.post);
  auto *status=session_status ? session_status : reinterpret_cast<int32_t*>(base);
  auto *q_rotated=reinterpret_cast<__half*>(base+l.query);
  GqaPagedArgs pg={desc->block_table,desc->cum,desc->past_seqlens,post,status,
                        desc->page_size,desc->table_columns,desc->kv_num_heads,gqa_paged_page_shift(desc->page_size)};
  (void)hipGetLastError();
  pg.runtime_info=runtime_info; pg.runtime_adaptive_decode=adaptive_decode;
  if (runtime_info) validate_runtime_metadata<<<1,1,0,stream>>>(*desc,post,status,runtime_info,session_status!=nullptr,snapshot);
  else if (session_status) validate_metadata_checked<<<1,1,0,stream>>>(*desc,post,status);
  else validate_metadata<<<1,1,0,stream>>>(*desc,post,status);
  if (hipGetLastError()!=hipSuccess) return HIP_PAGED_ATTENTION_HIP_ERROR;
  if (key_cache_source) {
    rc = hip_paged_attention_copy_cache_checked(stream_ptr, key_cache_source, value_cache_source,
        desc->k_pool, desc->v_pool, l.pool_bytes, status);
    if (rc) return rc;
  }
  if (!fast) return paged_attention_generic::launch(stream_ptr,*desc,status);
  const size_t pairs=desc->do_rotary?l.append_pairs:size_t(desc->tokens)*desc->kv_num_heads*(desc->head_dim/2);
  const unsigned blocks=unsigned(std::min<size_t>(65535,(pairs+255)/256));
  rotate_append<<<blocks,256,0,stream>>>(*desc,pg,q_rotated);
  if (hipGetLastError()!=hipSuccess) return HIP_PAGED_ATTENTION_HIP_ERROR;
  rc=gqa_paged_attention_f16_launch(stream_ptr,*desc,desc->do_rotary ? q_rotated : desc->q,
                                  reinterpret_cast<float*>(base+l.partial),pg,selected);
  if(!rc && other_config) {
    auto other=*desc; other.phase=desc->phase==HIP_PAGED_ATTENTION_DECODE?HIP_PAGED_ATTENTION_PREFILL:HIP_PAGED_ATTENTION_DECODE;
    auto other_pg=pg;other_pg.runtime_adaptive_decode=other_adaptive_decode;
    rc=gqa_paged_attention_f16_launch(stream_ptr,other,desc->do_rotary?q_rotated:desc->q,
        reinterpret_cast<float*>(base+l.partial),other_pg,*other_config);
  }
  return rc ? HIP_PAGED_ATTENTION_HIP_ERROR : HIP_PAGED_ATTENTION_SUCCESS;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_configured_v2(void *stream_ptr,
    const hip_paged_attention_f16_desc *desc, void *workspace, size_t workspace_bytes,
    const GqaPagedConfig *config, size_t config_size) {
  return configured_impl(stream_ptr, desc, workspace, workspace_bytes, config, config_size, nullptr);
}

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_configured(void *stream_ptr,
    const hip_paged_attention_f16_desc *desc, void *workspace, size_t workspace_bytes,
    const hip_paged_attention_f16_config *config) {
  if(!desc) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if(!config) return hip_paged_attention_f16_configured_v2(stream_ptr,desc,workspace,workspace_bytes,nullptr,0);
  if(desc->phase==HIP_PAGED_ATTENTION_DECODE&&config->splits==0)return HIP_PAGED_ATTENTION_UNSUPPORTED;
  const auto converted=gqa_paged_legacy(*desc,*config);
  return hip_paged_attention_f16_configured_v2(stream_ptr,desc,workspace,workspace_bytes,&converted,sizeof(converted));
}
extern "C" HIP_KERNEL_API int hip_paged_attention_f16(void *stream_ptr,
    const hip_paged_attention_f16_desc *desc, void *workspace, size_t workspace_bytes) {
  return hip_paged_attention_f16_configured_v2(stream_ptr,desc,workspace,workspace_bytes,nullptr,0);
}

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_last_config_v2(GqaPagedConfig* config,size_t config_size) {
  if(!config||config_size!=sizeof(GqaPagedConfig)||!last_config_valid) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  *config=last_config;return HIP_PAGED_ATTENTION_SUCCESS;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_prepare_v2(void* stream_ptr,
    const hip_paged_attention_f16_desc* desc,void* workspace,size_t workspace_bytes,
    GqaPagedConfig* config,size_t config_size) {
  if(!desc||!config||config_size!=sizeof(GqaPagedConfig))return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Layout l;int rc=layout(*desc,l);if(rc)return rc;
  GqaPagedConfig selected=gqa_paged_fast_geometry(*desc)?gqa_paged_default(*desc):GqaPagedConfig{};
  rc=hip_paged_attention_f16_configured_v2(stream_ptr,desc,workspace,workspace_bytes,&selected,sizeof(selected));
  if(rc)return rc;
  if(!desc->tokens||!gqa_paged_fast_geometry(*desc)){*config=selected;return HIP_PAGED_ATTENTION_SUCCESS;}
  const auto stream=static_cast<hipStream_t>(stream_ptr);
  int32_t status=0;
  if(hipMemcpyAsync(&status,workspace,sizeof(status),hipMemcpyDeviceToHost,stream)!=hipSuccess||
     hipStreamSynchronize(stream)!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
  if(!status){
    auto* base=static_cast<unsigned char*>(workspace);
    const GqaPagedArgs pg={desc->block_table,desc->cum,desc->past_seqlens,
      reinterpret_cast<int32_t*>(base+l.post),reinterpret_cast<int32_t*>(base),
      desc->page_size,desc->table_columns,desc->kv_num_heads,gqa_paged_page_shift(desc->page_size)};
    rc=gqa_paged_attention_f16_tune(stream_ptr,*desc,desc->do_rotary?base+l.query:desc->q,
      reinterpret_cast<float*>(base+l.partial),pg,&selected);
    if(rc)return rc;
  }
  *config=selected;return HIP_PAGED_ATTENTION_SUCCESS;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_mrope_f16_workspace_size(
    const hip_paged_attention_mrope_f16_desc *desc, size_t *bytes) {
  if (!desc || !bytes) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  *bytes = 0;
  Layout l;
  const int rc = mrope_layout(*desc, l);
  if (!rc) *bytes = l.bytes;
  return rc;
}

static int mrope_configured_impl(
    void *stream_ptr, const hip_paged_attention_mrope_f16_desc *desc,
    void *workspace, size_t workspace_bytes, const GqaPagedConfig *config,
    size_t config_size, int32_t *session_status,
    const void *key_cache_source = nullptr, const void *value_cache_source = nullptr,
    hip_paged_attention_runtime_info *runtime_info = nullptr,
    const GqaPagedConfig *other_config = nullptr,
    hip_paged_attention_runtime_info *snapshot = nullptr,
    bool adaptive_decode = false, bool other_adaptive_decode = false) {
  if (!desc) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Layout l;
  auto sizing=*desc;
  if(runtime_info && sizing.page.head_dim==256 && sizing.page.local_window_size>0) sizing.page.local_window_size=-1;
  int rc = mrope_layout(sizing, l);
  if (rc) return rc;
  if (config && config_size != sizeof(GqaPagedConfig)) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const auto selected = config ? *config : gqa_paged_default(desc->page);
  if (!gqa_paged_config_valid(sizing.page, selected)) return HIP_PAGED_ATTENTION_UNSUPPORTED;
  last_config = selected; last_config_valid = true;
  if (!desc->page.tokens) return HIP_PAGED_ATTENTION_SUCCESS;
  rc = mrope_storage(*desc, l, workspace, workspace_bytes);
  if (rc) return rc;
  const auto stream = static_cast<hipStream_t>(stream_ptr);
  auto *base = static_cast<unsigned char *>(workspace);
  const auto &p = desc->page;
  auto *status = session_status ? session_status : reinterpret_cast<int32_t *>(base);
  auto *post = reinterpret_cast<int32_t *>(base + l.post);
  GqaPagedArgs pg = {p.block_table, p.cum, p.past_seqlens, post, status,
      p.page_size, p.table_columns, p.kv_num_heads, gqa_paged_page_shift(p.page_size)};
  (void)hipGetLastError();
  pg.runtime_info=runtime_info; pg.runtime_adaptive_decode=adaptive_decode;
  if (runtime_info) validate_runtime_metadata<<<1,1,0,stream>>>(p,post,status,runtime_info,session_status!=nullptr,snapshot);
  else if (session_status) validate_metadata_checked<<<1, 1, 0, stream>>>(p, post, status);
  else validate_metadata<<<1, 1, 0, stream>>>(p, post, status);
  if (hipGetLastError() != hipSuccess) return HIP_PAGED_ATTENTION_HIP_ERROR;
  if (key_cache_source) {
    rc = hip_paged_attention_copy_cache_checked(stream_ptr, key_cache_source, value_cache_source,
        p.k_pool, p.v_pool, l.pool_bytes, status);
    if (rc) return rc;
  }
  const unsigned blocks = unsigned(std::min<size_t>(65535, (l.append_pairs + 255) / 256));
  auto *query = reinterpret_cast<__half *>(base + l.query);
  switch (p.head_dim) {
#define MROPE_D(D_) case D_: mrope_cast_append<D_><<<blocks, 256, 0, stream>>>(*desc, pg, query); break
    MROPE_D(64); MROPE_D(96); MROPE_D(128); MROPE_D(256);
#undef MROPE_D
  }
  if (hipGetLastError() != hipSuccess) return HIP_PAGED_ATTENTION_HIP_ERROR;
  rc = gqa_paged_attention_f16_launch(stream_ptr, p, query,
      reinterpret_cast<float *>(base + l.partial), pg, selected);
  if(!rc && other_config) {
    auto other=p; other.phase=p.phase==HIP_PAGED_ATTENTION_DECODE?HIP_PAGED_ATTENTION_PREFILL:HIP_PAGED_ATTENTION_DECODE;
    auto other_pg=pg;other_pg.runtime_adaptive_decode=other_adaptive_decode;
    rc=gqa_paged_attention_f16_launch(stream_ptr,other,query,reinterpret_cast<float*>(base+l.partial),other_pg,*other_config);
  }
  return rc ? HIP_PAGED_ATTENTION_HIP_ERROR : HIP_PAGED_ATTENTION_SUCCESS;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_mrope_f16_configured_v1(
    void *stream_ptr, const hip_paged_attention_mrope_f16_desc *desc,
    void *workspace, size_t workspace_bytes, const GqaPagedConfig *config, size_t config_size) {
  return mrope_configured_impl(stream_ptr, desc, workspace, workspace_bytes,
                                config, config_size, nullptr);
}

extern "C" HIP_KERNEL_API int hip_paged_attention_mrope_f16_prepare_v1(
    void *stream_ptr, const hip_paged_attention_mrope_f16_desc *desc,
    void *workspace, size_t workspace_bytes, GqaPagedConfig *config, size_t config_size) {
  if (!desc || !config || config_size != sizeof(GqaPagedConfig))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  Layout l;
  int rc = mrope_layout(*desc, l);
  if (rc) return rc;
  auto selected = gqa_paged_default(desc->page);
  rc = hip_paged_attention_mrope_f16_configured_v1(stream_ptr, desc, workspace,
                                                 workspace_bytes, &selected, sizeof(selected));
  if (rc) return rc;
  if (desc->page.tokens) {
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    int32_t status = 0;
    if (hipMemcpyAsync(&status, workspace, sizeof(status), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) return HIP_PAGED_ATTENTION_HIP_ERROR;
    if (!status) {
      auto *base = static_cast<unsigned char *>(workspace);
      const auto &p = desc->page;
      const GqaPagedArgs pg = {p.block_table, p.cum, p.past_seqlens,
          reinterpret_cast<int32_t *>(base + l.post), reinterpret_cast<int32_t *>(base),
          p.page_size, p.table_columns, p.kv_num_heads, gqa_paged_page_shift(p.page_size)};
      rc = gqa_paged_attention_f16_tune(stream_ptr, p, base + l.query,
          reinterpret_cast<float *>(base + l.partial), pg, &selected);
      if (rc) return rc;
    }
  }
  *config = selected;
  return HIP_PAGED_ATTENTION_SUCCESS;
}

namespace {
// The native workspace remains unchanged. Compatibility metadata occupies a
// separate tail, so device-resident inputs need neither copies nor a gather.
struct RuntimeLayout {
  size_t native_bytes = 0, bytes = 0, info = 0, cum = 0, past = 0, table = 0;
};
static_assert(sizeof(hip_paged_attention_runtime_info) <= 64,
              "RuntimeState reserves one cache line for mapped Page information");
int runtime_layout(hip_paged_attention_f16_desc d, RuntimeLayout &r,
    const hip_paged_attention_mrope_f16_desc *mrope = nullptr) {
  if (d.tokens <= 0 || d.do_rotary || d.rotary_interleaved || d.softcap != 0)
    return HIP_PAGED_ATTENTION_UNSUPPORTED;
  d.phase = HIP_PAGED_ATTENTION_PREFILL;
  d.local_window_size = -1; // Size upper bound, not the requested mask.
  auto size_layout = [&](Layout &result) {
    if (!mrope) return layout(d, result);
    auto fused = *mrope;
    fused.page = d;
    return mrope_layout(fused, result);
  };
  Layout prefill, decode;
  int rc = size_layout(prefill);
  if (rc) return rc;
  d.phase = HIP_PAGED_ATTENTION_DECODE;
  const int decode_rc = size_layout(decode);
  r.native_bytes = std::max(prefill.bytes, decode_rc ? size_t(0) : decode.bytes);
  size_t cursor = r.native_bytes, ignored, table_bytes;
  if (!mul(size_t(d.batch), size_t(d.table_columns) * sizeof(int32_t), table_bytes) ||
      !region(sizeof(hip_paged_attention_runtime_info), cursor, r.info) ||
      !region((size_t(d.batch) + 1) * sizeof(int32_t), cursor, r.cum) ||
      !region(size_t(d.batch) * sizeof(int32_t), cursor, r.past) ||
      !region(table_bytes, cursor, r.table) || !region(0, cursor, ignored))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  r.bytes = cursor;
  return 0;
}

__global__ void collect_runtime_info(hip_paged_attention_f16_desc d,
    const int32_t *session_status, hip_paged_attention_runtime_info *out,
    hip_paged_attention_runtime_info *snapshot=nullptr) {
  if (threadIdx.x || blockIdx.x) return;
  const auto info=runtime_summary(d,session_status);
  *out=info;if(snapshot)*snapshot=info;
}

__global__ void latch_status(int32_t *status, int code) {
  if (!threadIdx.x && !blockIdx.x && !*status) *status = code;
}

int stage_runtime_metadata(hipStream_t stream, const int32_t *input, size_t bytes,
    int32_t *staging, const int32_t **effective) {
  if (!input || reinterpret_cast<uintptr_t>(input) % alignof(int32_t))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  // Preserve the upstream host/device metadata contract without three pointer
  // classification calls. Copies are asynchronous and ordered on this stream.
  if (hipMemcpyAsync(staging, input, bytes, hipMemcpyDefault, stream) != hipSuccess)
    return HIP_PAGED_ATTENTION_HIP_ERROR;
  *effective = staging;
  return 0;
}

// Stream-scoped scalar configuration families, with an independently owned
// completion snapshot. No request/workspace/cache pointers are retained.
struct RuntimeConfig : hipdnn_ep::PagedAttentionResult {
  bool adaptive_decode=false;
  RuntimeConfig()=default;
  RuntimeConfig(const hipdnn_ep::PagedAttentionResult &value) : hipdnn_ep::PagedAttentionResult(value) {}
};
struct RuntimeSelection {
  hip_paged_attention_runtime_info *host=nullptr,*device=nullptr;
  hipEvent_t event=nullptr;
  bool pending=false, observed=false;
  hip_paged_attention_runtime_info completed{};
  std::map<std::string,RuntimeConfig> classes;
  std::string key,source;
  ~RuntimeSelection() {
    if(pending && event) (void)hipEventSynchronize(event);
    if(event) (void)hipEventDestroy(event);
    if(host) (void)hipHostFree(host);
  }
  int init() {
    if(hipHostMalloc(&host,sizeof(*host),hipHostMallocMapped)!=hipSuccess ||
       hipHostGetDevicePointer(reinterpret_cast<void**>(&device),host,0)!=hipSuccess ||
       hipEventCreateWithFlags(&event,hipEventDisableTiming)!=hipSuccess)
      return HIP_PAGED_ATTENTION_HIP_ERROR;
    return 0;
  }
  int poll() {
    if(!pending)return 0;
    const auto rc=hipEventQuery(event);
    if(rc==hipErrorNotReady)return 0;
    if(rc!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
    completed=*host; observed=true; pending=false;
    return 0;
  }
};
thread_local std::map<std::string,std::unique_ptr<RuntimeSelection>> runtime_selections;
constexpr size_t kRuntimeConfigCapacity=256;
thread_local const char *runtime_last_key = nullptr;
thread_local const char *runtime_last_source = nullptr;
}

extern "C" HIP_KERNEL_API const char *hip_paged_attention_runtime_last_key() {
  return runtime_last_key;
}

extern "C" HIP_KERNEL_API const char *hip_paged_attention_runtime_last_source() {
  return runtime_last_source;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_latch_status(
    void *stream_ptr, int32_t *session_status, int code) {
  if (!code) return 0;
  if (!session_status) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  latch_status<<<1, 1, 0, static_cast<hipStream_t>(stream_ptr)>>>(session_status, code);
  return hipGetLastError() == hipSuccess ? 0 : HIP_PAGED_ATTENTION_HIP_ERROR;
}

static int runtime_impl(
    void *stream_ptr, const hip_paged_attention_f16_desc *input,
    void *workspace, size_t workspace_bytes,
    hip_paged_attention_runtime_info *host_info,
    hip_paged_attention_runtime_info *device_info, int32_t *session_status,
    bool stage_metadata_inputs,
    const hip_paged_attention_mrope_f16_desc *mrope_input = nullptr,
    const void *key_cache_source = nullptr, const void *value_cache_source = nullptr) {
  runtime_last_key = nullptr;
  runtime_last_source = nullptr;
  if (!input || (bool(host_info) != bool(device_info)))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  if (!input->tokens) return 0;
  hip_paged_attention_f16_desc d = *input;
  RuntimeLayout runtime;
  int rc = runtime_layout(d, runtime, mrope_input);
  if (rc) return rc;
  if (!workspace || workspace_bytes < runtime.bytes)
    return HIP_PAGED_ATTENTION_WORKSPACE_TOO_SMALL;
  if (reinterpret_cast<uintptr_t>(workspace) % kAlignment)
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  // Reject scratch aliasing before staging metadata or writing the summary.
  // The ordinary native storage check below covers the active compute region;
  // this additional check also protects the compatibility staging tail.
  hip_paged_attention_f16_desc sizing = d;
  sizing.phase = HIP_PAGED_ATTENTION_PREFILL;
  sizing.local_window_size = -1;
  Layout sizes;
  hip_paged_attention_mrope_f16_desc fused{};
  if (mrope_input) {
    fused = *mrope_input;
    fused.page = sizing;
    rc = mrope_layout(fused, sizes);
  } else {
    rc = layout(sizing, sizes);
  }
  if (rc) return rc;
  // Include the entire staging tail in the existing read/write alias checks.
  sizes.bytes = runtime.bytes;
  rc = mrope_input ? mrope_storage(fused, sizes, workspace, workspace_bytes)
                   : storage(sizing, sizes, workspace, workspace_bytes);
  if (rc) return rc;
  if (key_cache_source) {
    Range scratch, source, output_range;
    if (!range(workspace, runtime.bytes, scratch) ||
        !range(d.o, sizes.query_bytes, output_range))
      return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    for (const void *p : {key_cache_source, value_cache_source})
      if (!range(p, sizes.pool_bytes, source) || overlaps(scratch, source) ||
          overlaps(output_range, source))
        return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  }
  auto *base = static_cast<unsigned char *>(workspace);
  const auto stream = static_cast<hipStream_t>(stream_ptr);
  // Compiled HIP compute operands already satisfy the device-accessible
  // metadata contract. Only the legacy native entry accepts host metadata.
  if (stage_metadata_inputs) {
    rc = stage_runtime_metadata(stream, d.cum, (size_t(d.batch) + 1) * sizeof(int32_t),
        reinterpret_cast<int32_t *>(base + runtime.cum), &d.cum);
    if (!rc) rc = stage_runtime_metadata(stream, d.past_seqlens, size_t(d.batch) * sizeof(int32_t),
        reinterpret_cast<int32_t *>(base + runtime.past), &d.past_seqlens);
    if (!rc) rc = stage_runtime_metadata(stream, d.block_table,
        size_t(d.batch) * d.table_columns * sizeof(int32_t),
        reinterpret_cast<int32_t *>(base + runtime.table), &d.block_table);
    if (rc) return rc;
  }
  // The supplied mapped RuntimeState slots are retained by the ABI but are
  // never read as live GPU hints. Device phase control uses workspace storage;
  // host tuning snapshots use an event-owned allocation with no later writer.
  auto *current=reinterpret_cast<hip_paged_attention_runtime_info*>(base+runtime.info);
  const char *mode=std::getenv("HIPDNN_PAGED_ATTENTION_AUTOTUNE_MODE");
  const bool online=mode && std::strcmp(mode,"online")==0;
  if(mode && *mode && !online && std::strcmp(mode,"lookup") && std::strcmp(mode,"auto"))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  int device=0;
  if(hipGetDevice(&device)!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
  const bool ambiguous=d.tokens>1 && d.tokens<=d.batch;
  d.phase=d.tokens==1 ? HIP_PAGED_ATTENTION_DECODE : HIP_PAGED_ATTENTION_PREFILL;
  fused.page=d;
  char capacity_key[768];
  if(!hipdnn_ep::pagedRuntimeCapacityKey(capacity_key,sizeof(capacity_key),d,
      mrope_input?&fused:nullptr,online))return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  // The dispatch identity contains bounds, never current request maxima.
  const std::string private_key=std::to_string(device)+":"+std::to_string(reinterpret_cast<uintptr_t>(stream))+":"+capacity_key;
  auto entry=runtime_selections.find(private_key);
  if(entry==runtime_selections.end()) {
    if(runtime_selections.size()>=kRuntimeConfigCapacity)runtime_selections.erase(runtime_selections.begin());
    auto value=std::make_unique<RuntimeSelection>();
    rc=value->init();if(rc)return rc;
    value->key=capacity_key;
    entry=runtime_selections.emplace(private_key,std::move(value)).first;
  }
  auto &state=*entry->second;
  rc=state.poll();if(rc)return rc;
  auto class_key=[&](const hip_paged_attention_runtime_info &info) {
    return std::string(info.max_queries<=1?"decode:":"prefill:")+std::to_string(hipdnn_ep::pagedRuntimeKvClass(info.max_kv))+":q"+std::to_string(info.max_queries);
  };
  const std::string observed=state.observed?class_key(state.completed):"";
  auto cached=state.classes.find(observed);
  const bool warm=state.observed && cached!=state.classes.end();
  // Do not overwrite an in-flight snapshot. Query->copy->enqueue->record is
  // single-thread/stream ordered; event completion grants the sole host read.
  const bool snapshot=!state.pending;
  auto launch=[&](const GqaPagedConfig &config,const GqaPagedConfig *other=nullptr,bool adaptive=false,bool other_adaptive=false) {
    fused.page=d;
    return mrope_input
      ? mrope_configured_impl(stream_ptr,&fused,workspace,runtime.native_bytes,&config,sizeof(config),session_status,
          key_cache_source,value_cache_source,current,other,warm&&snapshot?state.device:nullptr,adaptive,other_adaptive)
      : configured_impl(stream_ptr,&d,workspace,runtime.native_bytes,&config,sizeof(config),session_status,
          key_cache_source,value_cache_source,current,other,warm&&snapshot?state.device:nullptr,adaptive,other_adaptive);
  };
  if(warm) {
    // Completed snapshots select a performance family only. The current GPU
    // summary selects writes, even after abrupt lengths or ragged phase changes.
    d.phase=ambiguous?(state.completed.max_queries<=1?HIP_PAGED_ATTENTION_DECODE:HIP_PAGED_ATTENTION_PREFILL):d.phase;
    auto sizing=d;
    if(sizing.head_dim==256 && sizing.local_window_size>0)sizing.local_window_size=-1;
    const bool fast=gqa_paged_fast_geometry(sizing);
    GqaPagedConfig config=cached->second.config;
    if(!fast)config={};
    else if(!gqa_paged_config_valid(sizing,config))config=gqa_paged_default(sizing);
    GqaPagedConfig other{};bool other_adaptive=false;
    if(ambiguous && fast) {
      auto other_desc=sizing;other_desc.phase=d.phase==HIP_PAGED_ATTENTION_DECODE?HIP_PAGED_ATTENTION_PREFILL:HIP_PAGED_ATTENTION_DECODE;
      other=gqa_paged_default(other_desc);
      const std::string prefix=other_desc.phase==HIP_PAGED_ATTENTION_DECODE?"decode:":"prefill:";
      const auto found=state.classes.find(prefix+std::to_string(hipdnn_ep::pagedRuntimeKvClass(state.completed.max_kv))+":q"+std::to_string(other_desc.phase==HIP_PAGED_ATTENTION_DECODE?1:d.tokens));
      if(found!=state.classes.end() && gqa_paged_config_valid(other_desc,found->second.config)){other=found->second.config;other_adaptive=found->second.adaptive_decode;}
    }
    runtime_last_key=state.key.c_str();runtime_last_source=cached->second.source.c_str();
    rc=launch(config,ambiguous&&fast?&other:nullptr,cached->second.adaptive_decode,other_adaptive);
    if(rc) { (void)hipStreamSynchronize(stream);return rc; }
    // The validator publishes the current summary; completion grants its
    // sole host reader before the next GPU writer can reuse this slot.
    if(snapshot) {
      if(hipEventRecord(state.event,stream)!=hipSuccess) {
        (void)hipStreamSynchronize(stream);return HIP_PAGED_ATTENTION_HIP_ERROR;
      }
      state.pending=true;
    }
    return 0;
  }
  collect_runtime_info<<<1,1,0,stream>>>(d,session_status,current,snapshot?state.device:nullptr);
  if(hipGetLastError()!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
  if(snapshot) {
    if(hipEventRecord(state.event,stream)!=hipSuccess) {
      (void)hipStreamSynchronize(stream);return HIP_PAGED_ATTENTION_HIP_ERROR;
    }
    state.pending=true;
  }
  // First preparation or a newly observed length class may synchronize. This
  // is distinct from steady calls; previously measured classes are reused.
  hip_paged_attention_runtime_info info{};
  if(hipMemcpyAsync(&info,current,sizeof(info),hipMemcpyDeviceToHost,stream)!=hipSuccess ||
      hipStreamSynchronize(stream)!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
  rc=state.poll();if(rc)return rc;
  if(info.status)return info.status;
  d.phase=info.max_queries<=1?HIP_PAGED_ATTENTION_DECODE:HIP_PAGED_ATTENTION_PREFILL;
  fused.page=d;
  Layout native;
  rc=mrope_input?mrope_layout(fused,native):layout(d,native);if(rc)return rc;
  char exact_key[768];
  if(!hipdnn_ep::pagedRuntimeKey(exact_key,sizeof(exact_key),d,info,mrope_input?&fused:nullptr,online))
    return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  const auto identity=class_key(info);
  auto previous=state.classes.find(identity);
  if(previous!=state.classes.end()) {
    // Reuse the immutable class record without growing diagnostic strings
    // after errors or a completed-snapshot class change.
    state.source=previous->second.source;
    runtime_last_key=state.key.c_str();runtime_last_source=state.source.c_str();
    return launch(previous->second.config,nullptr,previous->second.adaptive_decode);
  }
  hipdnn_ep::PagedAttentionResult selected;
  if(!mrope_input && !gqa_paged_fast_geometry(d)) selected={{},"fallback:main-generic"};
  else {
    // Capacity aliases are explicitly different from legacy actual-length keys.
    char family_key[768];
    if(!hipdnn_ep::pagedRuntimeCapacityKey(family_key,sizeof(family_key),d,
        mrope_input?&fused:nullptr,online))return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
    selected=online?hipdnn_ep::PagedAttentionResult{gqa_paged_default(d),"online"}:hipdnn_ep::resolvePagedAttention(d,family_key);
    if(!online && selected.source.rfind("lookup:",0)!=0)selected=hipdnn_ep::resolvePagedAttention(d,exact_key);
    if(selected.source.rfind("lookup:",0)!=0) {
      selected.config=gqa_paged_default(d);
      rc=launch(selected.config);if(rc)return rc;
      auto *status=session_status?session_status:reinterpret_cast<int32_t*>(base);
      int32_t code=0;
      if(hipMemcpyAsync(&code,status,sizeof(code),hipMemcpyDeviceToHost,stream)!=hipSuccess ||
          hipStreamSynchronize(stream)!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
      if(code)return code;
      GqaPagedArgs pg={d.block_table,d.cum,d.past_seqlens,reinterpret_cast<int32_t*>(base+native.post),status,
          d.page_size,d.table_columns,d.kv_num_heads,gqa_paged_page_shift(d.page_size)};
      pg.runtime_adaptive_decode=true;
      rc=gqa_paged_attention_f16_tune(stream_ptr,d,mrope_input?base+native.query:d.q,
          reinterpret_cast<float*>(base+native.partial),pg,&selected.config);
      if(rc)return rc;
      selected.source+="->autotune:runtime-prepare";
      if(state.classes.size()>=kRuntimeConfigCapacity && !state.classes.count(identity))state.classes.erase(state.classes.begin());
      state.classes[identity]=selected;
      state.classes[identity].adaptive_decode=d.phase==HIP_PAGED_ATTENTION_DECODE;
      if(state.classes[identity].adaptive_decode)state.classes[identity].source+="->gpu-adaptive-cap";
      state.classes[identity].source+="->runtime-capacity-steady";
      state.source=selected.source;runtime_last_key=state.key.c_str();runtime_last_source=state.source.c_str();
      last_config=selected.config;last_config_valid=true;
      rc=gqa_paged_attention_f16_launch(stream_ptr,d,mrope_input?base+native.query:d.q,
          reinterpret_cast<float*>(base+native.partial),pg,selected.config);
      return rc?HIP_PAGED_ATTENTION_HIP_ERROR:0;
    }
  }
  if(state.classes.size()>=kRuntimeConfigCapacity && !state.classes.count(identity))state.classes.erase(state.classes.begin());
  state.classes[identity]=selected;
  state.classes[identity].adaptive_decode=false;
  state.classes[identity].source+="->runtime-capacity-steady";
  state.source=selected.source;runtime_last_key=state.key.c_str();runtime_last_source=state.source.c_str();
  return launch(selected.config);

}

extern "C" HIP_KERNEL_API int hip_paged_attention_f16_runtime(
    void *stream_ptr, const hip_paged_attention_f16_desc *input,
    void *workspace, size_t workspace_bytes,
    hip_paged_attention_runtime_info *host_info,
    hip_paged_attention_runtime_info *device_info, int32_t *session_status,
    const void *key_cache_source, const void *value_cache_source) {
  return runtime_impl(stream_ptr, input, workspace, workspace_bytes,
                      host_info, device_info, session_status, false, nullptr, key_cache_source, value_cache_source);
}

extern "C" HIP_KERNEL_API int hip_paged_attention_mrope_f16_runtime_workspace_size(
    const hip_paged_attention_mrope_f16_desc *desc, size_t *bytes) {
  if (!desc || !bytes) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  *bytes = 0;
  if (!desc->page.tokens) return 0;
  RuntimeLayout runtime;
  const int rc = runtime_layout(desc->page, runtime, desc);
  if (!rc) *bytes = runtime.bytes;
  return rc;
}

extern "C" HIP_KERNEL_API int hip_paged_attention_mrope_f16_runtime(
    void *stream, const hip_paged_attention_mrope_f16_desc *desc,
    void *workspace, size_t workspace_bytes,
    hip_paged_attention_runtime_info *host_info,
    hip_paged_attention_runtime_info *device_info, int32_t *session_status,
    const void *key_cache_source, const void *value_cache_source) {
  if (!desc) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  return runtime_impl(stream, &desc->page, workspace, workspace_bytes,
                      host_info, device_info, session_status, false, desc, key_cache_source, value_cache_source);
}

extern "C" HIP_KERNEL_API size_t hip_paged_attention_scratch_bytes(
    int64_t h, int64_t g, int64_t tokens, int64_t dim, int64_t batch,
    int64_t page_size, int64_t columns) {
  if (h < 1 || h > INT32_MAX || g < 1 || g > INT32_MAX || tokens < 1 || tokens > INT32_MAX ||
      dim < 1 || dim > INT32_MAX || batch < 1 || batch > INT32_MAX ||
      page_size < 1 || page_size > INT32_MAX || columns < 1 || columns > INT32_MAX) return 0;
  hip_paged_attention_f16_desc d{};
  d.batch = int(batch); d.tokens = int(tokens); d.num_heads = int(h); d.kv_num_heads = int(g);
  d.head_dim = int(dim); d.num_pages = 1; d.page_size = int(page_size); d.table_columns = int(columns);
  d.local_window_size = -1;
  RuntimeLayout runtime;
  return runtime_layout(d, runtime) ? 0 : runtime.bytes;
}

extern "C" HIP_KERNEL_API int hip_paged_attention(
    void *stream, const void *q, const void *k, const void *v, void *kp, void *vp,
    const void *cum, const void *past, const void *table, void *out,
    int64_t h, int64_t g, int64_t tokens, int64_t dim, int64_t batch,
    int64_t pages, int64_t page_size, int64_t columns, float scale,
    void *scratch, size_t scratch_bytes) {
  if (!tokens) return 0;
  if (!hip_paged_attention_scratch_bytes(h, g, tokens, dim, batch, page_size, columns) ||
      pages < 1 || pages > INT32_MAX) return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
  hip_paged_attention_f16_desc d{};
  d.q = q; d.k_new = k; d.v_new = v; d.k_pool = kp; d.v_pool = vp; d.o = out;
  d.cum = static_cast<const int32_t *>(cum); d.past_seqlens = static_cast<const int32_t *>(past);
  d.block_table = static_cast<const int32_t *>(table);
  d.batch = int(batch); d.tokens = int(tokens); d.num_heads = int(h); d.kv_num_heads = int(g);
  d.head_dim = int(dim); d.num_pages = int(pages); d.page_size = int(page_size);
  d.table_columns = int(columns); d.local_window_size = -1; d.scale = scale;
  return runtime_impl(stream, &d, scratch, scratch_bytes, nullptr, nullptr, nullptr, true);
}
