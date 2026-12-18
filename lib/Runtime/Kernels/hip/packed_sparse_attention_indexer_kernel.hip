/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * com.microsoft PackedSparseAttentionIndexer, policy_mode = qsa. The state
 * of a request is its prepared (pooled, normalized, rotated) block keys plus
 * the raw keys of the incomplete block, so a call only prepares the blocks
 * its new tokens complete. Numerics follow SparseAttentionIndexer: fp32
 * pooling, RMSNorm, RoPE and scores, with each prepared key rounded once to
 * the element type when it is stored; blocks are ranked by score descending,
 * then block index ascending.
 *
 * Every per-request length is read on the device; the host only sees shapes.
 * A call runs
 *   1. a copy of the valid state prefix, unless present aliases past,
 *   2. the block update (one wave per newly completed block),
 *   3. the pending-buffer and state-length update,
 * and then, in chunks of query rows that bound the score workspace,
 *   4. the query prologue (RMSNorm + RoPE of every head),
 *   5. the block scoring and
 *   6. the top-k selection of each row.
 * Step 2 records whether each request's metadata is valid, because step 3
 * rewrites the state lengths (which may alias the past ones) before steps 4-6
 * need that answer.
 */

#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"
#include "sparse_indexer_common.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <hip/hip_runtime.h>

namespace {

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;
constexpr int kSelectThreads = 1024;
constexpr int kMaxTopK = 512;
constexpr int kMaxRatio = 32;
constexpr int kScoreGrid = 128;
constexpr int kScoreUnroll = 4;
constexpr int kMaxUpdateGrid = 256;
constexpr int kCopyGrid = 256;
constexpr size_t kChunkBudgetBytes = size_t{64} << 20;

// One 16-byte copy unit.
typedef unsigned int vec16_t __attribute__((ext_vector_type(4)));

// Grid dims past x are limited to 65535.
constexpr int kMaxGridY = 65535;

__device__ __forceinline__ void storeRow4(_Float16 *p, const float (&x)[4]) {
  *reinterpret_cast<half4_t *>(p) = half4_t{
      static_cast<_Float16>(x[0]), static_cast<_Float16>(x[1]),
      static_cast<_Float16>(x[2]), static_cast<_Float16>(x[3])};
}

__device__ __forceinline__ void storeRow4(float *p, const float (&x)[4]) {
  store4(p, x);
}

// A request's slice of the packed rows and its state, or valid == false when
// the metadata is inconsistent: cumulative offsets that are not a partition
// of [0, tokens), state lengths that do not add up to the past length, or
// more blocks than the state holds.
struct Request {
  int begin;
  int count;
  int past;
  int blocks;
  int pending;
  bool valid;
};

__device__ __forceinline__ Request loadRequest(const int *cumulative,
                                               const int *past,
                                               const int *lengths, int tokens,
                                               int batch, int b, int ratio,
                                               int capacity) {
  Request r;
  const int first = cumulative[0];
  const int last = cumulative[batch];
  r.begin = cumulative[b];
  const int end = cumulative[b + 1];
  r.count = end - r.begin;
  r.past = past[b];
  r.blocks = lengths[2 * b];
  r.pending = lengths[2 * b + 1];
  r.valid = first == 0 && last == tokens && r.begin >= 0 && end >= r.begin &&
            end <= tokens && r.past >= 0 && r.blocks >= 0 &&
            r.pending >= 0 && r.pending < ratio &&
            static_cast<int64_t>(r.blocks) * ratio + r.pending == r.past &&
            static_cast<int64_t>(r.blocks) +
                    (static_cast<int64_t>(r.pending) + r.count) / ratio <=
                capacity;
  return r;
}

// The request that owns packed row t, or -1.
__device__ __forceinline__ int requestOfRow(const int *cumulative, int batch,
                                            int t) {
  int lo = 0;
  int hi = batch + 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (cumulative[mid] > t) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo >= 1 && lo <= batch ? lo - 1 : -1;
}

// Number of complete blocks a row sees (0 for a row of an invalid request) and
// the request-local position of the row.
struct Row {
  int request;
  int position;
  int blocks;
  int tail;
};

__device__ __forceinline__ Row rowOf(const int *cumulative, const int *past,
                                     const int *status, int batch, int t,
                                     int ratio) {
  Row row{-1, 0, 0, 0};
  const int b = requestOfRow(cumulative, batch, t);
  if (b < 0 || status[b] == 0) {
    return row;
  }
  row.request = b;
  row.position = past[b] + (t - cumulative[b]);
  row.blocks = (row.position + 1) / ratio;
  row.tail = row.position + 1 - row.blocks * ratio;
  return row;
}

// Order-preserving map of a float onto unsigned integers.
__device__ __forceinline__ unsigned orderedKey(float f) {
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The valid prefix of each request's block keys: the rows the update leaves
// alone, when present is not past.
template <typename T>
__global__ void __launch_bounds__(kThreads)
    pai_copy_kernel(const T *past, T *present, const int *lengths,
                    int capacity) {
  constexpr int kVec = 16 / sizeof(T);
  constexpr int kPerRow = kD / kVec;
  const int b = blockIdx.y;
  const int rows = min(max(lengths[2 * b], 0), capacity);
  const size_t base = static_cast<size_t>(b) * capacity * kD;
  const vec16_t *src = reinterpret_cast<const vec16_t *>(past + base);
  vec16_t *dst = reinterpret_cast<vec16_t *>(present + base);
  const size_t total = static_cast<size_t>(rows) * kPerRow;
  for (size_t i = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
       i < total; i += static_cast<size_t>(gridDim.x) * kThreads) {
    dst[i] = src[i];
  }
}

// One wave per newly completed block: mean of its r raw keys (the pending
// ones first, then the new tokens'), RMSNorm, RoPE at the block's first
// position, rounded into present_state. Blocks of one request are independent
// and read only keys and the pending buffer, which a later kernel rewrites.
template <typename T>
__global__ void __launch_bounds__(kThreads)
    pai_update_kernel(const T *keys, int key_stride, const T *key_norm_weight,
                      Rope<T> rope, const int *cumulative, const int *past,
                      const T *past_buffer, const int *lengths,
                      T *present_state, int *status, int tokens, int batch,
                      int ratio, int capacity, float eps) {
  const int b = blockIdx.y;
  const Request req = loadRequest(cumulative, past, lengths, tokens, batch, b,
                                  ratio, capacity);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    status[b] = req.valid ? 1 : 0;
  }
  if (!req.valid) {
    return;
  }
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  __shared__ float lds[kWaves][kD];
  const int completed = (req.pending + req.count) / ratio;
  const int pending_rows = 2 * ratio - 1;
  float w[4];
  normWeight(key_norm_weight, w);
  for (int i = blockIdx.x * kWaves + wave; i < completed;
       i += gridDim.x * kWaves) {
    float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < ratio; ++t) {
      const int c = i * ratio + t;
      const T *row =
          c < req.pending
              ? past_buffer + (static_cast<size_t>(b) * pending_rows + c) * kD
              : keys + static_cast<size_t>(req.begin + c - req.pending) *
                           key_stride;
      float v[4];
      load4(row + 4 * lane, v);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[k] += v[k];
      }
    }
    // Scaling by an exact power-of-two reciprocal rounds like the division.
    if ((ratio & (ratio - 1)) == 0) {
      const float inv = 1.0f / static_cast<float>(ratio);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[k] *= inv;
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[k] /= static_cast<float>(ratio);
      }
    }
    const int block = req.blocks + i;
    float c[4], s[4];
    ropeFetch(rope, b, block * ratio, c, s);
    normRope(x, w, c, s, rope.width, eps, lds[wave]);
    storeRow4(present_state + (static_cast<size_t>(b) * capacity + block) * kD +
                  4 * lane,
              x);
  }
}

// The trailing incomplete block of each request becomes its pending buffer and
// the state lengths advance. Each thread owns one channel of every row, so the
// buffer may alias past_buffer. The lengths are read by all threads before
// thread 0 rewrites them, which allows them to alias too.
template <typename T>
__global__ void __launch_bounds__(kD)
    pai_buffer_kernel(const T *keys, int key_stride, const int *cumulative,
                      const int *past, const int *lengths, const T *past_buffer,
                      T *present_buffer, int *present_lengths, int tokens,
                      int batch, int ratio, int capacity) {
  const int b = blockIdx.x;
  const int ch = threadIdx.x;
  const Request req = loadRequest(cumulative, past, lengths, tokens, batch, b,
                                  ratio, capacity);
  const int pending_rows = 2 * ratio - 1;
  const int total = req.pending + req.count;
  const int completed = total / ratio;
  const int kept = total - completed * ratio;
  T vals[kMaxRatio];
  if (req.valid) {
#pragma unroll
    for (int j = 0; j < kMaxRatio; ++j) {
      if (j < kept) {
        const int c = completed * ratio + j;
        vals[j] =
            c < req.pending
                ? past_buffer[(static_cast<size_t>(b) * pending_rows + c) * kD +
                              ch]
                : keys[static_cast<size_t>(req.begin + c - req.pending) *
                           key_stride +
                       ch];
      }
    }
  } else if (present_buffer != past_buffer) {
    for (int j = 0; j < pending_rows; ++j) {
      const size_t at = (static_cast<size_t>(b) * pending_rows + j) * kD + ch;
      present_buffer[at] = past_buffer[at];
    }
  }
  __syncthreads();
  if (req.valid) {
#pragma unroll
    for (int j = 0; j < kMaxRatio; ++j) {
      if (j < kept) {
        present_buffer[(static_cast<size_t>(b) * pending_rows + j) * kD + ch] =
            vals[j];
      }
    }
  }
  if (ch == 0) {
    if (req.valid) {
      present_lengths[2 * b] = req.blocks + completed;
      present_lengths[2 * b + 1] = kept;
    } else {
      present_lengths[2 * b] = min(max(req.blocks, 0), capacity);
      present_lengths[2 * b + 1] = min(max(req.pending, 0), ratio - 1);
    }
  }
}

// RMSNorm + RoPE of each head of each row of the chunk, one wave per head.
template <typename T>
__global__ void __launch_bounds__(kThreads)
    pai_query_kernel(const T *query, const T *query_norm_weight, Rope<T> rope,
                     const int *cumulative, const int *past, const int *status,
                     float *qprep, int row0, int rows, int batch, int num_heads,
                     int query_stride, int ratio, float eps) {
  const int lane = threadIdx.x % 32;
  const int item = blockIdx.x * kWaves + threadIdx.x / 32;
  if (item >= rows * num_heads) {
    return;
  }
  const int r = item / num_heads;
  const int h = item - r * num_heads;
  const int t = row0 + r;
  const Row row = rowOf(cumulative, past, status, batch, t, ratio);
  if (row.request < 0) {
    return;
  }
  __shared__ float lds[kWaves][kD];
  float x[4];
  load4(query + static_cast<size_t>(t) * query_stride + h * kD + 4 * lane, x);
  float w[4];
  normWeight(query_norm_weight, w);
  float c[4], s[4];
  ropeFetch(rope, row.request, row.position, c, s);
  normRope(x, w, c, s, rope.width, eps, lds[threadIdx.x / 32]);
  store4(qprep + (static_cast<size_t>(r) * num_heads + h) * kD + 4 * lane, x);
}

// scores[r][j] = scale * sum_h max(0, q_h . key_j) for every complete block
// j a row sees. One wave scores one block at a time: the lanes read its 128
// channels, and every head's partial dot product is reduced across the wave.
template <typename T>
__global__ void __launch_bounds__(kThreads)
    pai_score_kernel(const float *qprep, const T *key_state,
                     const int *cumulative, const int *past, const int *status,
                     float *scores, int row0, int batch, int num_heads,
                     int capacity, int ratio, float scale) {
  const int r = blockIdx.y;
  const Row row =
      rowOf(cumulative, past, status, batch, row0 + r, ratio);
  const int visible = row.request < 0 ? 0 : row.blocks;
  const int lane = threadIdx.x % 32;
  const int stride = gridDim.x * kWaves;
  const int first = blockIdx.x * kWaves + threadIdx.x / 32;
  if (first >= visible) {
    return;
  }
  float q[kMaxHeads][4];
#pragma unroll
  for (int h = 0; h < kMaxHeads; ++h) {
    if (h < num_heads) {
      load4(qprep + (static_cast<size_t>(r) * num_heads + h) * kD + 4 * lane,
            q[h]);
    }
  }
  const T *keys =
      key_state + static_cast<size_t>(row.request) * capacity * kD + 4 * lane;
  float *out = scores + static_cast<size_t>(r) * capacity;
  for (int j0 = first; j0 < visible; j0 += stride * kScoreUnroll) {
    float k[kScoreUnroll][4];
#pragma unroll
    for (int u = 0; u < kScoreUnroll; ++u) {
      const int j = j0 + u * stride;
      load4(keys + static_cast<size_t>(j < visible ? j : j0) * kD, k[u]);
    }
#pragma unroll
    for (int u = 0; u < kScoreUnroll; ++u) {
      float sum = 0.0f;
#pragma unroll
      for (int h = 0; h < kMaxHeads; ++h) {
        if (h < num_heads) {
          float dot = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            dot += q[h][i] * k[u][i];
          }
          dot = waveSum(dot);
          sum += dot > 0.0f ? dot : 0.0f;
        }
      }
      const int j = j0 + u * stride;
      if (lane == 0 && j < visible) {
        out[j] = sum * scale;
      }
    }
  }
}

// Top min(block_topk, blocks) blocks of each row, then the visible tail. A
// radix select over the order-preserving score keys finds the threshold; the
// blocks above it and the first tied ones by index are collected, sorted by
// (score descending, block index ascending) and expanded to token indices.
__global__ void __launch_bounds__(kSelectThreads)
    pai_select_kernel(const float *scores, const int *cumulative,
                      const int *past, const int *status, int *selected,
                      int *counts, int row0, int batch, int capacity,
                      int ratio, int block_topk, int out_width) {
  const int r = blockIdx.x;
  const int t = row0 + r;
  const int tid = threadIdx.x;
  __shared__ uint64_t sel[kMaxTopK];
  __shared__ unsigned hist[256];
  __shared__ int wave_sums[kSelectThreads / 32];
  __shared__ int count;
  __shared__ int carry;
  __shared__ unsigned chosen_bin;
  __shared__ int above_count;

  const Row row = rowOf(cumulative, past, status, batch, t, ratio);
  const int blocks = row.blocks;
  const int tail = row.tail;
  const int topk = min(block_topk, blocks);
  const bool all = topk == blocks;
  const float *scored = scores + static_cast<size_t>(r) * capacity;

  unsigned threshold = 0;
  int need_ties = 0;
  if (topk > 0 && !all) {
    unsigned prefix = 0;
    int above = 0;
    for (int pass = 0; pass < 4; ++pass) {
      const int shift = 24 - 8 * pass;
      for (int i = tid; i < 256; i += kSelectThreads) {
        hist[i] = 0;
      }
      __syncthreads();
      for (int j = tid; j < blocks; j += kSelectThreads) {
        const unsigned key = orderedKey(scored[j]);
        if (pass == 0 || (key >> (shift + 8)) == prefix) {
          atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
      }
      __syncthreads();
      if (tid == 0) {
        int acc = above;
        unsigned bin = 255;
        for (; bin > 0; --bin) {
          const int c = static_cast<int>(hist[bin]);
          if (acc + c >= topk) {
            break;
          }
          acc += c;
        }
        chosen_bin = bin;
        above_count = acc;
      }
      __syncthreads();
      prefix = (prefix << 8) | chosen_bin;
      above = above_count;
    }
    threshold = prefix;
    need_ties = topk - above;
  }

  if (tid == 0) {
    count = 0;
    carry = 0;
  }
  __syncthreads();
  for (int base = 0; base < blocks; base += kSelectThreads) {
    const int j = base + tid;
    const bool has = j < blocks;
    const unsigned key = has ? orderedKey(scored[j]) : 0u;
    const bool above = has && (all || key > threshold);
    const bool tied = has && !all && key == threshold;
    const int before = carry;
    const int inclusive = blockInclusiveScan(tied ? 1 : 0, wave_sums);
    const bool take = above || (tied && before + inclusive - 1 < need_ties);
    if (take) {
      const int at = atomicAdd(&count, 1);
      sel[at] = (static_cast<uint64_t>(key) << 32) |
                (0xFFFFFFFFu - static_cast<unsigned>(j));
    }
    if (tid == kSelectThreads - 1) {
      carry = before + inclusive;
    }
    __syncthreads();
  }

  // Bitonic sort of the selected keys, largest first. Ties in the score keep
  // the smaller block index first, since its low word is larger.
  int padded = 1;
  while (padded < topk) {
    padded <<= 1;
  }
  for (int i = count + tid; i < padded; i += kSelectThreads) {
    sel[i] = 0;
  }
  __syncthreads();
  for (int k = 2; k <= padded; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < padded; i += kSelectThreads) {
        const int partner = i ^ j;
        if (partner > i) {
          const uint64_t a = sel[i];
          const uint64_t c = sel[partner];
          if (((i & k) == 0) ? a < c : a > c) {
            sel[i] = c;
            sel[partner] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  const int body = topk * ratio;
  const int total = body + tail;
  int *out = selected + static_cast<size_t>(t) * out_width;
  for (int q = tid; q < out_width; q += kSelectThreads) {
    int value = -1;
    if (q < body) {
      const int i = q / ratio;
      const unsigned block =
          0xFFFFFFFFu - static_cast<unsigned>(sel[i] & 0xFFFFFFFFu);
      value = static_cast<int>(block) * ratio + (q - i * ratio);
    } else if (q < total) {
      value = blocks * ratio + (q - body);
    }
    out[q] = value;
  }
  if (tid == 0) {
    counts[t] = total;
  }
}

size_t alignUp(size_t v) { return (v + 255) & ~size_t{255}; }

struct Layout {
  size_t qprep;
  size_t scores;
  size_t bytes;
  int64_t chunk_rows;
};

Layout makeLayout(int64_t tokens, int64_t batch, int64_t num_heads,
                  int64_t capacity) {
  Layout l{};
  size_t off = alignUp(sizeof(int) * static_cast<size_t>(std::max<int64_t>(batch, 1)));
  if (tokens > 0) {
    const size_t row_bytes =
        sizeof(float) *
        (static_cast<size_t>(capacity) + static_cast<size_t>(num_heads) * kD);
    const int64_t rows = static_cast<int64_t>(
        std::max<size_t>(1, kChunkBudgetBytes / row_bytes));
    l.chunk_rows = std::min<int64_t>(std::min<int64_t>(rows, tokens), kMaxGridY);
    l.qprep = off;
    off += alignUp(sizeof(float) * l.chunk_rows * num_heads * kD);
    l.scores = off;
    off += alignUp(sizeof(float) * l.chunk_rows * capacity);
  }
  l.bytes = off;
  return l;
}

struct Args {
  const void *query;
  const void *key;
  const void *query_norm_weight;
  const void *key_norm_weight;
  const void *cos_cache;
  const void *sin_cache;
  const int32_t *cumulative;
  const int32_t *past;
  const void *past_state;
  const void *past_buffer;
  const int32_t *past_lengths;
  int32_t *selected;
  int32_t *counts;
  void *present_state;
  void *present_buffer;
  int32_t *present_lengths;
  char *workspace;
  int tokens;
  int batch;
  int num_heads;
  int rotary_width;
  int rotary_rows;
  int64_t rotary_batched;
  int capacity;
  int ratio;
  int block_topk;
  float epsilon;
  float scale;
};

unsigned gridFor(int64_t items, int64_t per_block, int64_t max_grid) {
  return static_cast<unsigned>(
      std::min<int64_t>(std::max<int64_t>((items + per_block - 1) / per_block, 1),
                        max_grid));
}

template <typename T> hipError_t launchAll(hipStream_t stream, const Args &a) {
  const Layout l = makeLayout(a.tokens, a.batch, a.num_heads, a.capacity);
  const bool packed = a.key == nullptr;
  const T *query = static_cast<const T *>(a.query);
  const int query_stride = (packed ? a.num_heads + 1 : a.num_heads) * kD;
  const T *keys = packed ? query + a.num_heads * kD : static_cast<const T *>(a.key);
  const int key_stride = packed ? query_stride : kD;
  const T *query_norm_weight = static_cast<const T *>(a.query_norm_weight);
  const T *key_norm_weight = static_cast<const T *>(a.key_norm_weight);
  const T *past_state = static_cast<const T *>(a.past_state);
  const T *past_buffer = static_cast<const T *>(a.past_buffer);
  T *present_state = static_cast<T *>(a.present_state);
  T *present_buffer = static_cast<T *>(a.present_buffer);

  Rope<T> rope{};
  rope.cos = static_cast<const T *>(a.cos_cache);
  rope.sin = static_cast<const T *>(a.sin_cache);
  rope.ids = nullptr;
  rope.width = a.rotary_width;
  rope.rows = a.rotary_rows;
  rope.batch_stride = a.rotary_batched
                          ? static_cast<int64_t>(a.rotary_rows) * a.rotary_width
                          : 0;

  int *status = reinterpret_cast<int *>(a.workspace);
  float *qprep = reinterpret_cast<float *>(a.workspace + l.qprep);
  float *scores = reinterpret_cast<float *>(a.workspace + l.scores);

  // The entry point guarantees batch >= 1, so every grid below is non-empty.
  if (present_state != past_state) {
    pai_copy_kernel<T><<<dim3(kCopyGrid, a.batch), kThreads, 0, stream>>>(
        past_state, present_state, a.past_lengths, a.capacity);
  }
  const int max_completed = (a.tokens + a.ratio - 1) / a.ratio;
  pai_update_kernel<T>
      <<<dim3(gridFor(max_completed, kWaves, kMaxUpdateGrid), a.batch),
         kThreads, 0, stream>>>(
          keys, key_stride, key_norm_weight, rope, a.cumulative, a.past,
          past_buffer, a.past_lengths, present_state, status, a.tokens,
          a.batch, a.ratio, a.capacity, a.epsilon);
  pai_buffer_kernel<T><<<a.batch, kD, 0, stream>>>(
      keys, key_stride, a.cumulative, a.past, a.past_lengths, past_buffer,
      present_buffer, a.present_lengths, a.tokens, a.batch, a.ratio,
      a.capacity);

  for (int row0 = 0; row0 < a.tokens; row0 += static_cast<int>(l.chunk_rows)) {
    const int rows = static_cast<int>(
        std::min<int64_t>(l.chunk_rows, a.tokens - row0));
    pai_query_kernel<T>
        <<<gridFor(static_cast<int64_t>(rows) * a.num_heads, kWaves,
                   INT32_MAX),
           kThreads, 0, stream>>>(
            query, query_norm_weight, rope, a.cumulative, a.past, status,
            qprep, row0, rows, a.batch, a.num_heads, query_stride, a.ratio,
            a.epsilon);
    pai_score_kernel<T><<<dim3(kScoreGrid, rows), kThreads, 0, stream>>>(
        qprep, present_state, a.cumulative, a.past, status, scores, row0,
        a.batch, a.num_heads, a.capacity, a.ratio, a.scale);
    pai_select_kernel<<<rows, kSelectThreads, 0, stream>>>(
        scores, a.cumulative, a.past, status, a.selected, a.counts, row0,
        a.batch, a.capacity, a.ratio, a.block_topk,
        a.block_topk * a.ratio + a.ratio - 1);
  }
  return hipGetLastError();
}

} // namespace

extern "C" size_t hip_packed_sparse_attention_indexer_workspace_size(
    int64_t tokens, int64_t batch, int64_t num_heads, int64_t state_capacity) {
  return makeLayout(tokens, batch, num_heads, state_capacity).bytes;
}

extern "C" int hip_packed_sparse_attention_indexer(
    void *stream, const void *query, const void *key,
    const void *query_norm_weight, const void *key_norm_weight,
    const void *cos_cache, const void *sin_cache,
    const int32_t *cumulative_sequence_lengths,
    const int32_t *past_sequence_lengths, const void *past_key_state,
    const void *past_kv_buffer, const int32_t *past_state_lengths,
    int32_t *selected_indices, int32_t *selected_counts,
    void *present_key_state, void *present_kv_buffer,
    int32_t *present_state_lengths, void *workspace, size_t workspace_bytes,
    int64_t tokens, int64_t batch, int64_t num_heads, int64_t head_size,
    int64_t rotary_width, int64_t rotary_rows, int64_t rotary_batched,
    int64_t state_capacity, int64_t compress_ratio, int64_t token_budget,
    int element_size_bytes, float epsilon, float scale) {
  // Token tensors are empty, hence possibly null, for a step without tokens.
  if ((tokens > 0 && (!query || !selected_indices || !selected_counts)) ||
      !query_norm_weight || !key_norm_weight || !cos_cache || !sin_cache ||
      !cumulative_sequence_lengths || !past_sequence_lengths ||
      !past_key_state || !past_kv_buffer || !past_state_lengths ||
      !present_key_state || !present_kv_buffer || !present_state_lengths) {
    fprintf(stderr, "[custom_kernels] hip_packed_sparse_attention_indexer: "
                    "null pointer\n");
    return -1;
  }
  // Like hip_sparse_paged_attention, a step needs at least one request; a step
  // without tokens still carries its requests (with zero-length ranges).
  if (tokens < 0 || batch <= 0 || tokens > INT32_MAX || batch > kMaxGridY ||
      head_size != kD || num_heads < 1 || num_heads > kMaxHeads ||
      rotary_width <= 0 || rotary_width % 2 != 0 || rotary_width > kD ||
      rotary_rows <= 0 || rotary_rows > INT32_MAX || state_capacity <= 0 ||
      compress_ratio <= 0 || compress_ratio > kMaxRatio ||
      state_capacity > INT32_MAX / compress_ratio || token_budget <= 0 ||
      token_budget % compress_ratio != 0 ||
      token_budget / compress_ratio > kMaxTopK ||
      (element_size_bytes != 2 && element_size_bytes != 4)) {
    fprintf(stderr,
            "[custom_kernels] hip_packed_sparse_attention_indexer: "
            "unsupported config T=%lld B=%lld N=%lld D=%lld R=%lld X=%lld "
            "C=%lld r=%lld budget=%lld elem=%d\n",
            (long long)tokens, (long long)batch, (long long)num_heads,
            (long long)head_size, (long long)rotary_width,
            (long long)rotary_rows, (long long)state_capacity,
            (long long)compress_ratio, (long long)token_budget,
            element_size_bytes);
    return -1;
  }
  const int64_t block_topk = token_budget / compress_ratio;
  const auto past_bytes = reinterpret_cast<uintptr_t>(past_key_state);
  const auto present_bytes = reinterpret_cast<uintptr_t>(present_key_state);
  const size_t state_bytes = static_cast<size_t>(batch) * state_capacity * kD *
                             static_cast<size_t>(element_size_bytes);
  if (past_bytes != present_bytes && past_bytes < present_bytes + state_bytes &&
      present_bytes < past_bytes + state_bytes) {
    fprintf(stderr, "[custom_kernels] hip_packed_sparse_attention_indexer: "
                    "past_key_state and present_key_state may alias exactly "
                    "but must not partially overlap\n");
    return -1;
  }
  const size_t ws_bytes = makeLayout(tokens, batch, num_heads, state_capacity).bytes;
  if (workspace_bytes < ws_bytes || (ws_bytes > 0 && !workspace)) {
    fprintf(stderr, "[custom_kernels] hip_packed_sparse_attention_indexer: "
                    "workspace of %zu bytes needed, %zu given\n",
            ws_bytes, workspace_bytes);
    return -1;
  }
  const uintptr_t align = 16;
  if (reinterpret_cast<uintptr_t>(query) % align != 0 ||
      (key && reinterpret_cast<uintptr_t>(key) % align != 0) ||
      reinterpret_cast<uintptr_t>(past_key_state) % align != 0 ||
      reinterpret_cast<uintptr_t>(present_key_state) % align != 0 ||
      reinterpret_cast<uintptr_t>(past_kv_buffer) % align != 0 ||
      reinterpret_cast<uintptr_t>(present_kv_buffer) % align != 0) {
    fprintf(stderr, "[custom_kernels] hip_packed_sparse_attention_indexer: "
                    "query, key and state pointers must be 16-byte aligned\n");
    return -1;
  }

  Args a{};
  a.query = query;
  a.key = key;
  a.query_norm_weight = query_norm_weight;
  a.key_norm_weight = key_norm_weight;
  a.cos_cache = cos_cache;
  a.sin_cache = sin_cache;
  a.cumulative = cumulative_sequence_lengths;
  a.past = past_sequence_lengths;
  a.past_state = past_key_state;
  a.past_buffer = past_kv_buffer;
  a.past_lengths = past_state_lengths;
  a.selected = selected_indices;
  a.counts = selected_counts;
  a.present_state = present_key_state;
  a.present_buffer = present_kv_buffer;
  a.present_lengths = present_state_lengths;
  a.workspace = static_cast<char *>(workspace);
  a.tokens = static_cast<int>(tokens);
  a.batch = static_cast<int>(batch);
  a.num_heads = static_cast<int>(num_heads);
  a.rotary_width = static_cast<int>(rotary_width);
  a.rotary_rows = static_cast<int>(rotary_rows);
  a.rotary_batched = rotary_batched;
  a.capacity = static_cast<int>(state_capacity);
  a.ratio = static_cast<int>(compress_ratio);
  a.block_topk = static_cast<int>(block_topk);
  a.epsilon = epsilon;
  a.scale = scale;

  auto s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  const hipError_t err = element_size_bytes == 2 ? launchAll<_Float16>(s, a)
                                                  : launchAll<float>(s, a);
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_packed_sparse_attention_indexer: launch "
            "failed: %s\n",
            hipGetErrorString(err));
    return -1;
  }
  return 0;
}
