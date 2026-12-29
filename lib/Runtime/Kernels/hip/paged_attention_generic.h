/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include "paged_attention_wide.h"

// Scalar Page fallback retained from upstream main a983306d. Its online
// softmax math is unchanged; the session guard prevents writes after failure.
// The existing GQA path remains the fast route for its supported geometry.
namespace paged_attention_generic {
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
                               int max_blocks, int cache_slots, const int32_t *status) {
  if (*status) return;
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
                         float scale, int chunk, int splits, const int32_t *status) {
  if (*status) return;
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

inline int launch(void *stream_ptr, const hip_paged_attention_f16_desc &d,
                  const int32_t *status, float *wide_partials = nullptr) {
  const auto stream=static_cast<hipStream_t>(stream_ptr);
  const DeviceMeta meta{d.cum,d.past_seqlens,d.block_table};
  const int slots=int(int64_t(d.num_pages)*d.page_size);
  hipLaunchKernelGGL(write_paged_kv,dim3(unsigned(d.tokens)),dim3(128),0,stream,
      static_cast<const __half*>(d.k_new),static_cast<const __half*>(d.v_new),
      static_cast<__half*>(d.k_pool),static_cast<__half*>(d.v_pool),meta,
      d.tokens,d.batch,d.kv_num_heads,d.head_dim,d.page_size,d.table_columns,slots,status);
  if(hipGetLastError()!=hipSuccess)return HIP_PAGED_ATTENTION_HIP_ERROR;
  int wide_rc=0;
  if(paged_attention_wide::launch(stream,d,status,wide_partials,&wide_rc))return wide_rc;
  int device=0;
  int wave=32;
  if(hipGetDevice(&device)!=hipSuccess||
     hipDeviceGetAttribute(&wave,hipDeviceAttributeWarpSize,device)!=hipSuccess){
    return HIP_PAGED_ATTENTION_HIP_ERROR;
  }
  const int waves=kAttentionThreads/wave;
  const size_t shared=(2*size_t(waves)+size_t(waves)*d.head_dim)*sizeof(float);
  const float scale=d.scale==0?1.0f/std::sqrt(float(d.head_dim)):d.scale;
  hipLaunchKernelGGL(paged_attention_fp16,dim3(unsigned(d.tokens),unsigned(d.num_heads)),
      dim3(kAttentionThreads),shared,stream,static_cast<const __half*>(d.q),
      static_cast<const __half*>(d.k_pool),static_cast<const __half*>(d.v_pool),
      static_cast<__half*>(d.o),static_cast<float*>(nullptr),meta,d.tokens,d.batch,
      d.num_heads,d.kv_num_heads,d.head_dim,d.page_size,d.table_columns,slots,scale,0,1,status);
  return hipGetLastError()==hipSuccess?HIP_PAGED_ATTENTION_SUCCESS:HIP_PAGED_ATTENTION_HIP_ERROR;
}
} // namespace paged_attention_generic
