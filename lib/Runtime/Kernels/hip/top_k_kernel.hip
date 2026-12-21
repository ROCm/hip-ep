/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip_custom_kernels.h"
#include "debug_log.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

constexpr int kMaxRank = 8;

struct TopKGeom {
  int64_t rank;
  int64_t axis;
  int64_t k;
  int64_t in_shape[kMaxRank];
  int64_t in_stride[kMaxRank];
  int64_t out_stride[kMaxRank];
  int64_t num_rows;
  int64_t axis_size;
};

__device__ float topk_elem_to_float(float v) { return v; }

__device__ float topk_elem_to_float(__half v) { return __half2float(v); }

__device__ void topk_store_value(float *values, int64_t offset, float v) {
  values[offset] = v;
}

__device__ void topk_store_value(__half *values, int64_t offset, float v) {
  values[offset] = __float2half(v);
}


// K == 1 over the contiguous last axis (argmax / argmin of LLM logits): one
// block per row, coalesced strided loads, shared-memory (value, index)
// reduction. Ties keep the lowest index, as the generic TopK does. A
// one-thread-per-row scan of a very wide row took tens of milliseconds per call.
constexpr int kTop1Block = 1024;

template <typename T>
__global__ void __launch_bounds__(kTop1Block)
    top1_last_axis_kernel(const T *__restrict__ data, T *__restrict__ values,
                          int64_t *__restrict__ indices, int64_t axis_size,
                          int largest) {
  __shared__ float s_val[kTop1Block];
  __shared__ int64_t s_idx[kTop1Block];
  const T *row = data + static_cast<int64_t>(blockIdx.x) * axis_size;
  const bool lg = largest != 0;
  float best = lg ? -INFINITY : INFINITY;
  int64_t best_i = axis_size;
  for (int64_t i = threadIdx.x; i < axis_size; i += kTop1Block) {
    float v = topk_elem_to_float(row[i]);
    if (best_i == axis_size || (lg ? v > best : v < best)) {
      best = v;
      best_i = i;
    }
  }
  s_val[threadIdx.x] = best;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();
  for (int s = kTop1Block / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      float ov = s_val[threadIdx.x + s];
      int64_t oi = s_idx[threadIdx.x + s];
      float mv = s_val[threadIdx.x];
      int64_t mi = s_idx[threadIdx.x];
      bool take = (mi == axis_size) ||
                  (oi != axis_size &&
                   ((lg ? ov > mv : ov < mv) || (ov == mv && oi < mi)));
      if (take) {
        s_val[threadIdx.x] = ov;
        s_idx[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    topk_store_value(values, blockIdx.x, s_val[0]);
    indices[blockIdx.x] = s_idx[0];
  }
}

// Keep valid entries ahead of padding, even when the entry is NaN.
__device__ __forceinline__ bool
topk_pair_before(float a_key, int32_t a_index, float b_key, int32_t b_index,
                 int largest) {
  if (a_index == INT32_MAX)
    return false;
  if (b_index == INT32_MAX)
    return true;
  const bool a_nan = isnan(a_key);
  const bool b_nan = isnan(b_key);
  if (a_nan != b_nan)
    return !a_nan;
  if (a_nan || a_key == b_key)
    return a_index < b_index;
  return largest ? a_key > b_key : a_key < b_key;
}

// Full sort of a short contiguous row. Keeping the bitonic network within one
// block avoids the many kernel launches and global-memory round trips of the
// general full-sort path.
constexpr int kTopKSmallFullSortBlock = 256;

template <typename T>
__global__ void __launch_bounds__(kTopKSmallFullSortBlock)
    topk_small_full_sort_kernel(const T *__restrict__ data,
                                T *__restrict__ values,
                                int64_t *__restrict__ indices,
                                int64_t axis_size, int padded_width,
                                int largest) {
  __shared__ float s_key[kTopKSmallFullSortBlock];
  __shared__ int32_t s_idx[kTopKSmallFullSortBlock];

  const int tid = threadIdx.x;
  const int64_t row_offset =
      static_cast<int64_t>(blockIdx.x) * axis_size;
  if (tid < padded_width) {
    if (tid < axis_size) {
      s_key[tid] = topk_elem_to_float(data[row_offset + tid]);
      s_idx[tid] = tid;
    } else {
      s_key[tid] = 0.0f;
      s_idx[tid] = INT32_MAX;
    }
  }
  __syncthreads();

  for (int stage = 2; stage <= padded_width; stage <<= 1) {
    for (int stride = stage >> 1; stride > 0; stride >>= 1) {
      if (tid < padded_width) {
        const int partner = tid ^ stride;
        if (partner > tid) {
          const bool ascending_half = (tid & stage) == 0;
          const bool before = topk_pair_before(
              s_key[tid], s_idx[tid], s_key[partner], s_idx[partner], largest);
          if ((ascending_half && !before) || (!ascending_half && before)) {
            const float key = s_key[tid];
            const int32_t index = s_idx[tid];
            s_key[tid] = s_key[partner];
            s_idx[tid] = s_idx[partner];
            s_key[partner] = key;
            s_idx[partner] = index;
          }
        }
      }
      __syncthreads();
    }
  }

  if (tid < axis_size) {
    values[row_offset + tid] = data[row_offset + s_idx[tid]];
    indices[row_offset + tid] = s_idx[tid];
  }
}

// 2 <= K <= 32 over the contiguous last axis (draft candidate lists over a
// vocab row): one block per row. Each thread keeps the sorted top-K of its
// strided slice in registers, then K rounds of a block-wide (key, index) max
// over the thread list heads emit the exact top-K in sorted order. Keys are
// negated for largest=0 so both directions select the max; ties keep the
// lowest index, as the generic TopK does.
constexpr int kTopKSmallBlock = 256;
constexpr int kTopKSmallMax = 32;

template <typename T>
__global__ void __launch_bounds__(kTopKSmallBlock)
    topk_small_last_axis_kernel(const T *__restrict__ data,
                                T *__restrict__ values,
                                int64_t *__restrict__ indices,
                                int64_t axis_size, int k, int largest) {
  __shared__ float s_key[kTopKSmallBlock];
  __shared__ int s_idx[kTopKSmallBlock];
  __shared__ int s_tid[kTopKSmallBlock];
  const T *row = data + static_cast<int64_t>(blockIdx.x) * axis_size;
  const bool lg = largest != 0;
  const int t = threadIdx.x;
  float lkey[kTopKSmallMax];
  int lidx[kTopKSmallMax];
  int cnt = 0;
  for (int64_t i = t; i < axis_size; i += kTopKSmallBlock) {
    float v = topk_elem_to_float(row[i]);
    float key = lg ? v : -v;
    const int idx = static_cast<int>(i);
    if (cnt == k &&
        !topk_pair_before(key, idx, lkey[k - 1], lidx[k - 1], 1))
      continue;
    int pos = cnt < k ? cnt : k - 1;
    while (pos > 0 &&
           topk_pair_before(key, idx, lkey[pos - 1], lidx[pos - 1], 1)) {
      lkey[pos] = lkey[pos - 1];
      lidx[pos] = lidx[pos - 1];
      --pos;
    }
    lkey[pos] = key;
    lidx[pos] = idx;
    if (cnt < k)
      ++cnt;
  }
  int head = 0;
  const int64_t out_base = static_cast<int64_t>(blockIdx.x) * k;
  for (int j = 0; j < k; ++j) {
    s_key[t] = head < cnt ? lkey[head] : -INFINITY;
    s_idx[t] = head < cnt ? lidx[head] : INT32_MAX;
    s_tid[t] = t;
    __syncthreads();
    for (int s = kTopKSmallBlock / 2; s > 0; s >>= 1) {
      if (t < s) {
        float ok = s_key[t + s];
        int oi = s_idx[t + s];
        float mk = s_key[t];
        int mi = s_idx[t];
        if (topk_pair_before(ok, oi, mk, mi, 1)) {
          s_key[t] = ok;
          s_idx[t] = oi;
          s_tid[t] = s_tid[t + s];
        }
      }
      __syncthreads();
    }
    const int win = s_tid[0];
    const float wk = s_key[0];
    const int wi = s_idx[0];
    __syncthreads();
    if (t == win)
      ++head;
    if (t == 0) {
      topk_store_value(values, out_base + j, lg ? wk : -wk);
      indices[out_base + j] = wi;
    }
  }
}

// Long rows (a full vocab) leave one block per row latency-bound, so they go
// through two passes instead: pass 1 splits each row into chunks of
// kTopKChunk elements and writes every chunk's sorted top-K (key, index) to a
// scratch buffer; pass 2 merges the chunks' lists, one block per row. Keys are
// compared as (key desc, index asc) throughout so ties resolve to the lowest
// index exactly as the one-pass kernel does.
constexpr int64_t kTopKChunk = 4096;

__device__ __forceinline__ bool topk_better(float ka, int ia, float kb,
                                            int ib) {
  return ka > kb || (ka == kb && ia < ib);
}

// Block-wide sorted top-K of n (key, index) pairs produced by load(j); the
// j-th result is handed to store(j, key, index).
template <typename Load, typename Store>
__device__ __forceinline__ void topk_block_select(int64_t n, int k, Load load,
                                                  Store store) {
  __shared__ float s_key[kTopKSmallBlock];
  __shared__ int s_idx[kTopKSmallBlock];
  __shared__ int s_tid[kTopKSmallBlock];
  const int t = threadIdx.x;
  float lkey[kTopKSmallMax];
  int lidx[kTopKSmallMax];
  int cnt = 0;
  for (int64_t j = t; j < n; j += kTopKSmallBlock) {
    float key;
    int idx;
    load(j, key, idx);
    if (cnt == k && !topk_better(key, idx, lkey[k - 1], lidx[k - 1]))
      continue;
    int pos = cnt < k ? cnt : k - 1;
    while (pos > 0 && topk_better(key, idx, lkey[pos - 1], lidx[pos - 1])) {
      lkey[pos] = lkey[pos - 1];
      lidx[pos] = lidx[pos - 1];
      --pos;
    }
    lkey[pos] = key;
    lidx[pos] = idx;
    if (cnt < k)
      ++cnt;
  }
  int head = 0;
  for (int j = 0; j < k; ++j) {
    s_key[t] = head < cnt ? lkey[head] : -INFINITY;
    s_idx[t] = head < cnt ? lidx[head] : INT32_MAX;
    s_tid[t] = t;
    __syncthreads();
    for (int s = kTopKSmallBlock / 2; s > 0; s >>= 1) {
      if (t < s && topk_better(s_key[t + s], s_idx[t + s], s_key[t], s_idx[t])) {
        s_key[t] = s_key[t + s];
        s_idx[t] = s_idx[t + s];
        s_tid[t] = s_tid[t + s];
      }
      __syncthreads();
    }
    const int win = s_tid[0];
    const float wk = s_key[0];
    const int wi = s_idx[0];
    __syncthreads();
    if (t == win)
      ++head;
    if (t == 0)
      store(j, wk, wi);
  }
}

template <typename T>
__global__ void __launch_bounds__(kTopKSmallBlock)
    topk_chunk_pass_kernel(const T *__restrict__ data, float *__restrict__ ckey,
                           int *__restrict__ cidx, int64_t axis_size, int k,
                           int largest) {
  const int64_t chunk = blockIdx.x, row = blockIdx.y;
  const int64_t lo = chunk * kTopKChunk;
  const int64_t n = min(kTopKChunk, axis_size - lo);
  const T *src = data + row * axis_size + lo;
  const bool lg = largest != 0;
  const int64_t out = (row * gridDim.x + chunk) * k;
  topk_block_select(
      n, k,
      [&](int64_t j, float &key, int &idx) {
        float v = topk_elem_to_float(src[j]);
        key = lg ? v : -v;
        idx = static_cast<int>(lo + j);
      },
      [&](int j, float key, int idx) {
        ckey[out + j] = key;
        cidx[out + j] = idx;
      });
}

template <typename T>
__global__ void __launch_bounds__(kTopKSmallBlock)
    topk_merge_pass_kernel(const float *__restrict__ ckey,
                           const int *__restrict__ cidx, T *__restrict__ values,
                           int64_t *__restrict__ indices, int n_per_row, int k,
                           int largest) {
  const int64_t row = blockIdx.x;
  const float *rk = ckey + row * n_per_row;
  const int *ri = cidx + row * n_per_row;
  const bool lg = largest != 0;
  topk_block_select(
      n_per_row, k,
      [&](int64_t j, float &key, int &idx) {
        key = rk[j];
        idx = ri[j];
      },
      [&](int j, float key, int idx) {
        topk_store_value(values, row * k + j, lg ? key : -key);
        indices[row * k + j] = idx;
      });
}

static bool topk_small_last_axis_ok(const TopKGeom &geom) {
  return geom.k >= 2 && geom.k <= kTopKSmallMax && geom.k <= geom.axis_size &&
         geom.axis == geom.rank - 1 && geom.axis_size < INT32_MAX;
}

static bool topk_small_full_sort_ok(const TopKGeom &geom) {
  return geom.k == geom.axis_size && geom.k > kTopKSmallMax &&
         geom.k <= kTopKSmallFullSortBlock &&
         geom.axis == geom.rank - 1;
}

// K above the per-thread list size kTopKSmallMax stays exact in the two-pass
// kernels as long as no thread is handed more than kTopKSmallMax candidates in
// either pass: then every thread list holds its whole share and is never
// truncated (chunk pass: kTopKChunk / block, merge pass: chunks * K / block).
// That covers the low-rank candidate head of EAGLE-4 drafts (K = 128 over a
// 248k vocab: 61 chunks, 31 candidates per thread in the merge).
constexpr int64_t kTopKTwoPassMaxK = 256;

static bool topk_two_pass_ok(const TopKGeom &geom) {
  if (geom.axis_size <= 2 * kTopKChunk || geom.num_rows > 65535)
    return false;
  if (topk_small_last_axis_ok(geom))
    return true;
  const int64_t chunks = (geom.axis_size + kTopKChunk - 1) / kTopKChunk;
  const int64_t per_thread = kTopKSmallBlock * kTopKSmallMax;
  return geom.k > kTopKSmallMax && geom.k <= kTopKTwoPassMaxK &&
         geom.axis == geom.rank - 1 && geom.axis_size < INT32_MAX &&
         kTopKChunk <= per_thread && chunks * geom.k <= per_thread;
}

static bool topk_full_sort_ok(const TopKGeom &geom) {
  return geom.k == geom.axis_size && geom.k > kTopKTwoPassMaxK &&
         geom.axis == geom.rank - 1 && geom.axis_size < INT32_MAX;
}

static int64_t topk_full_sort_width(int64_t axis_size) {
  int64_t width = 1;
  while (width < axis_size) {
    if (width > INT32_MAX / 2)
      return 0;
    width *= 2;
  }
  return width;
}

static bool topk_checked_product(int64_t lhs, int64_t rhs, int64_t &result) {
  if (lhs < 0 || rhs < 0)
    return false;
  if (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs)
    return false;
  result = lhs * rhs;
  return true;
}

static size_t topk_full_sort_bytes(const TopKGeom &geom) {
  const int64_t width = topk_full_sort_width(geom.axis_size);
  if (width == 0 || geom.num_rows <= 0)
    return 0;
  int64_t elements = 0;
  if (!topk_checked_product(geom.num_rows, width, elements))
    return 0;
  constexpr uint64_t bytes_per_element = sizeof(float) + sizeof(int32_t);
  if (static_cast<uint64_t>(elements) >
      std::numeric_limits<size_t>::max() / bytes_per_element)
    return 0;
  return static_cast<size_t>(elements) * bytes_per_element;
}

template <typename T>
__global__ void topk_full_sort_init_kernel(const T *__restrict__ data,
                                           float *__restrict__ keys,
                                           int32_t *__restrict__ indices,
                                           int64_t axis_size,
                                           int64_t padded_width,
                                           int64_t total) {
  int64_t linear =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= total)
    return;
  int64_t column = linear % padded_width;
  int64_t row = linear / padded_width;
  if (column < axis_size) {
    keys[linear] = topk_elem_to_float(data[row * axis_size + column]);
    indices[linear] = static_cast<int32_t>(column);
  } else {
    keys[linear] = 0.0f;
    indices[linear] = INT32_MAX;
  }
}

__global__ void topk_full_sort_step_kernel(float *__restrict__ keys,
                                           int32_t *__restrict__ indices,
                                           int64_t padded_width,
                                           int64_t total, int64_t stage,
                                           int64_t stride, int largest) {
  int64_t linear =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= total)
    return;
  int64_t column = linear % padded_width;
  int64_t partner_column = column ^ stride;
  if (partner_column <= column)
    return;
  int64_t partner = linear - column + partner_column;
  float a_key = keys[linear];
  float b_key = keys[partner];
  int32_t a_index = indices[linear];
  int32_t b_index = indices[partner];
  bool ascending_half = (column & stage) == 0;
  bool a_before_b =
      topk_pair_before(a_key, a_index, b_key, b_index, largest);
  if ((ascending_half && !a_before_b) || (!ascending_half && a_before_b)) {
    keys[linear] = b_key;
    keys[partner] = a_key;
    indices[linear] = b_index;
    indices[partner] = a_index;
  }
}

template <typename T>
__global__ void topk_full_sort_output_kernel(
    const T *__restrict__ data, T *__restrict__ values,
    int64_t *__restrict__ output_indices,
    const int32_t *__restrict__ indices,
    int64_t axis_size, int64_t padded_width, int64_t total) {
  int64_t linear =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= total)
    return;
  int64_t column = linear % axis_size;
  int64_t row = linear / axis_size;
  int32_t index = indices[row * padded_width + column];
  values[linear] = data[row * axis_size + index];
  output_indices[linear] = index;
}

template <typename T>
static int launch_top_k_full_sort(hipStream_t stream, const T *data, T *values,
                                  int64_t *indices, const TopKGeom &geom,
                                  int largest, void *workspace) {
  const int64_t width = topk_full_sort_width(geom.axis_size);
  int64_t workspace_elements = 0;
  int64_t output_elements = 0;
  if (!topk_checked_product(geom.num_rows, width, workspace_elements) ||
      !topk_checked_product(geom.num_rows, geom.axis_size, output_elements))
    return -1;
  float *keys = static_cast<float *>(workspace);
  int32_t *workspace_indices =
      reinterpret_cast<int32_t *>(keys + workspace_elements);
  constexpr int block_size = 256;
  const int64_t workspace_blocks =
      (workspace_elements - 1) / block_size + 1;
  const int64_t output_blocks = (output_elements - 1) / block_size + 1;
  if (workspace_blocks > std::numeric_limits<unsigned>::max() ||
      output_blocks > std::numeric_limits<unsigned>::max())
    return -1;
  const unsigned workspace_grid = static_cast<unsigned>(workspace_blocks);
  const unsigned output_grid = static_cast<unsigned>(output_blocks);

  (void)hipGetLastError();
  hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_full_sort_init_kernel<T>),
                     dim3(workspace_grid), dim3(block_size), 0, stream, data,
                     keys, workspace_indices, geom.axis_size, width,
                     workspace_elements);
  for (int64_t stage = 2; stage <= width; stage *= 2)
    for (int64_t stride = stage / 2; stride > 0; stride /= 2)
      hipLaunchKernelGGL(topk_full_sort_step_kernel, dim3(workspace_grid),
                         dim3(block_size), 0, stream, keys, workspace_indices,
                         width, workspace_elements, stage, stride, largest);
  hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_full_sort_output_kernel<T>),
                     dim3(output_grid), dim3(block_size), 0, stream, data,
                     values, indices, workspace_indices, geom.axis_size, width,
                     output_elements);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] full-sort top_k launch failed: %s\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  return 0;
}

// Per-chunk (key, index) lists of the two-pass path: float keys, then int
// indices.
static size_t topk_two_pass_bytes(const TopKGeom &geom) {
  const int64_t chunks = (geom.axis_size + kTopKChunk - 1) / kTopKChunk;
  return static_cast<size_t>(geom.num_rows * chunks * geom.k) *
         (sizeof(float) + sizeof(int));
}

static bool topk_trace_enabled() {
  static const bool enabled = [] {
#ifdef _WIN32
    char value[2] = {};
    return GetEnvironmentVariableA("HIPDNN_EP_TOPK_TRACE", value,
                                   sizeof(value)) == 1 &&
           value[0] == '1';
#else
    const char *value = std::getenv("HIPDNN_EP_TOPK_TRACE");
    return value && value[0] == '1' && value[1] == '\0';
#endif
  }();
  return enabled;
}

template <typename T>
static int launch_top_k_two_pass(hipStream_t stream, const T *data, T *values,
                                 int64_t *indices, const TopKGeom &geom,
                                 int largest, void *workspace) {
  const int64_t chunks = (geom.axis_size + kTopKChunk - 1) / kTopKChunk;
  const int k = static_cast<int>(geom.k);
  const int64_t pairs = geom.num_rows * chunks * k;
  float *ckey = static_cast<float *>(workspace);
  int *cidx = reinterpret_cast<int *>(ckey + pairs);
  (void)hipGetLastError();
  hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_chunk_pass_kernel<T>),
                     dim3(static_cast<unsigned>(chunks),
                          static_cast<unsigned>(geom.num_rows)),
                     dim3(kTopKSmallBlock), 0, stream, data, ckey, cidx,
                     geom.axis_size, k, largest);
  hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_merge_pass_kernel<T>),
                     dim3(static_cast<unsigned>(geom.num_rows)),
                     dim3(kTopKSmallBlock), 0, stream, ckey, cidx, values,
                     indices, static_cast<int>(chunks * k), k, largest);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] two-pass top_k launch failed: %s\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  return 0;
}

// Generic TopK for the rows that the one-pass, two-pass, full-sort and rank
// paths do not take. One block handles one row. Each round the block finds the best
// element that comes strictly after the previously emitted one in the order of
// topk_block_before, so no set of picked elements is kept and the result is
// exact. A row of N elements with K outputs costs K block reductions, instead
// of the N * K * K serial steps of a scan that remembers every picked element.
// Many narrow rows use top_k_thread_kernel below, which makes the same
// selection with one thread per row.
constexpr int kTopKBlockThreads = 256;

// The order used by the GPU full sort: finite values before NaN, then larger
// (or smaller) values first, and ties, including NaNs, by lower index.
template <typename Index>
__device__ __forceinline__ bool topk_block_before(float a, Index ia, float b,
                                                  Index ib, bool largest) {
  const bool a_nan = isnan(a);
  const bool b_nan = isnan(b);
  if (a_nan != b_nan)
    return !a_nan;
  if (!a_nan && a != b)
    return largest ? (a > b) : (a < b);
  return ia < ib;
}

// Offsets of the first element of row `row` (row-major over every dimension
// except the TopK axis) in the input and output tensors.
__device__ __forceinline__ void topk_row_bases(const TopKGeom &geom,
                                               int64_t row, int64_t &in_base,
                                               int64_t &out_base) {
  int64_t coords[kMaxRank] = {0};
  int64_t rem = row;
  for (int64_t d = geom.rank - 1; d >= 0; --d) {
    if (d == geom.axis)
      continue;
    const int64_t dim = geom.in_shape[d];
    coords[d] = dim > 0 ? rem % dim : 0;
    if (dim > 0)
      rem /= dim;
  }
  in_base = 0;
  out_base = 0;
  for (int64_t d = 0; d < geom.rank; ++d) {
    if (d == geom.axis)
      continue;
    in_base += coords[d] * geom.in_stride[d];
    out_base += coords[d] * geom.out_stride[d];
  }
}

template <typename T>
__global__ void __launch_bounds__(kTopKBlockThreads)
    top_k_block_kernel(const T *__restrict__ data, T *__restrict__ values,
                       int64_t *__restrict__ indices, TopKGeom geom,
                       int largest) {
  __shared__ float s_key[kTopKBlockThreads];
  __shared__ int64_t s_idx[kTopKBlockThreads];
  __shared__ bool s_has[kTopKBlockThreads];

  const int t = threadIdx.x;
  const bool want_largest = largest != 0;

  int64_t in_base = 0;
  int64_t out_base = 0;
  topk_row_bases(geom, static_cast<int64_t>(blockIdx.x), in_base, out_base);

  const int64_t n = geom.axis_size;
  const int64_t in_stride = geom.in_stride[geom.axis];
  const int64_t out_stride = geom.out_stride[geom.axis];
  const int64_t k_eff = geom.k < n ? geom.k : n;

  bool has_prev = false;
  float prev_key = 0.0f;
  int64_t prev_idx = 0;

  for (int64_t j = 0; j < k_eff; ++j) {
    bool have = false;
    float best_key = 0.0f;
    int64_t best_idx = 0;
    for (int64_t i = t; i < n; i += kTopKBlockThreads) {
      const float key = topk_elem_to_float(data[in_base + i * in_stride]);
      if (has_prev &&
          !topk_block_before(prev_key, prev_idx, key, i, want_largest))
        continue;
      if (!have ||
          topk_block_before(key, i, best_key, best_idx, want_largest)) {
        have = true;
        best_key = key;
        best_idx = i;
      }
    }
    s_key[t] = best_key;
    s_idx[t] = best_idx;
    s_has[t] = have;
    __syncthreads();
    for (int s = kTopKBlockThreads / 2; s > 0; s >>= 1) {
      if (t < s && s_has[t + s] &&
          (!s_has[t] || topk_block_before(s_key[t + s], s_idx[t + s],
                                          s_key[t], s_idx[t], want_largest))) {
        s_key[t] = s_key[t + s];
        s_idx[t] = s_idx[t + s];
        s_has[t] = true;
      }
      __syncthreads();
    }
    const bool found = s_has[0];
    const float win_key = s_key[0];
    const int64_t win_idx = s_idx[0];
    // Every thread reads the winner before the next round overwrites it.
    __syncthreads();
    if (!found)
      break;
    if (t == 0) {
      const int64_t out = out_base + j * out_stride;
      topk_store_value(values, out, win_key);
      indices[out] = win_idx;
    }
    has_prev = true;
    prev_key = win_key;
    prev_idx = win_idx;
  }
}

// Narrow axes: a block per row would leave all but a few of its threads idle
// and pay a full block reduction per output, which is slower than one thread
// per row when there are many short rows. The selection is the same as in
// top_k_block_kernel, so both kernels return identical results.
template <typename T>
__global__ void top_k_thread_kernel(const T *__restrict__ data,
                                    T *__restrict__ values,
                                    int64_t *__restrict__ indices,
                                    TopKGeom geom, int largest) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= geom.num_rows)
    return;
  const bool want_largest = largest != 0;

  int64_t in_base = 0;
  int64_t out_base = 0;
  topk_row_bases(geom, row, in_base, out_base);

  const int64_t n = geom.axis_size;
  const int64_t in_stride = geom.in_stride[geom.axis];
  const int64_t out_stride = geom.out_stride[geom.axis];
  const int64_t k_eff = geom.k < n ? geom.k : n;

  bool has_prev = false;
  float prev_key = 0.0f;
  int64_t prev_idx = 0;
  for (int64_t j = 0; j < k_eff; ++j) {
    bool have = false;
    float best_key = 0.0f;
    int64_t best_idx = 0;
    for (int64_t i = 0; i < n; ++i) {
      const float key = topk_elem_to_float(data[in_base + i * in_stride]);
      if (has_prev &&
          !topk_block_before(prev_key, prev_idx, key, i, want_largest))
        continue;
      if (!have ||
          topk_block_before(key, i, best_key, best_idx, want_largest)) {
        have = true;
        best_key = key;
        best_idx = i;
      }
    }
    if (!have)
      break;
    const int64_t out = out_base + j * out_stride;
    topk_store_value(values, out, best_key);
    indices[out] = best_idx;
    has_prev = true;
    prev_key = best_key;
    prev_idx = best_idx;
  }
}

// A thread scans its row serially (about K * N steps), while a block spends a
// reduction per output on every row. The block kernel's cost per row is about
// constant, so the thread kernel only wins once there are enough rows to keep
// the device busy: roughly rows >= kTopKThreadRowsPerAxis * N. Axes beyond
// kTopKThreadMaxAxis were not measured and stay on the block kernel.
constexpr int64_t kTopKThreadMaxAxis = 1024;
constexpr int64_t kTopKThreadRowsPerAxis = 24;

static bool topk_thread_per_row_ok(const TopKGeom &geom) {
  return geom.axis_size <= kTopKThreadMaxAxis &&
         geom.num_rows >= kTopKThreadRowsPerAxis * geom.axis_size;
}

// Rank selection for 32 < K <= 256, where the round-based kernels above need K
// dependent block reductions and leave most of the GPU idle on a single row.
// Every element counts how many elements precede it in the order of
// topk_rank_before; that count is its output slot, so the elements with rank
// below K are written straight to their sorted position. The order is total
// (ties by index), so the ranks are a permutation and the result is exact.
//
// Keys are kept in "larger is better" form (negated for largest=0, exact for
// every float, NaN stays NaN) so the comparison has no direction flag. A block
// ranks kTopKRankMine elements; its threads split the compared range into
// kTopKRankSlices slices and add the partial counts at the end. The compared
// keys are staged in LDS and read four at a time.
//
// The cost is N^2 comparisons per row, so these paths are used only while that
// stays small; larger work falls back to the round-based kernels, which
// parallelise over rows instead. The limits below were chosen where the rank
// paths stop beating those kernels.
constexpr int kTopKRankMine = 64;
constexpr int kTopKRankSlices = kTopKBlockThreads / kTopKRankMine;
constexpr int64_t kTopKRankMaxN = 12288;              // 48 KiB of LDS keys
constexpr int64_t kTopKRankBudget = int64_t(1) << 28; // rows * N^2
constexpr int64_t kTopKRankMaxRows = 65535;           // grid.y limit

static bool topk_rank_k_ok(const TopKGeom &geom) {
  return geom.k > kTopKSmallMax && geom.k <= kTopKTwoPassMaxK &&
         geom.k <= geom.axis_size && geom.num_rows <= kTopKRankMaxRows;
}

static bool topk_rank_ok(const TopKGeom &geom) {
  return topk_rank_k_ok(geom) && geom.axis_size <= kTopKRankMaxN &&
         geom.num_rows * geom.axis_size * geom.axis_size <= kTopKRankBudget;
}

// Finite values before NaN, larger first, and ties (NaNs included) by lower
// index: the order of topk_block_before on keys already made "larger first".
__device__ __forceinline__ int topk_rank_before(float a, int ia, float b,
                                                int ib) {
  const bool a_nan = a != a;
  const bool b_nan = b != b;
  return (b_nan && !a_nan) || a > b || ((a == b || (a_nan && b_nan)) && ia < ib);
}

// Number of staged entries that precede (my_key, my_idx) within this thread's
// slice of the staged range. The staged arrays are padded to a multiple of
// four with NaN keys whose index is above every real one, which never precede
// an entry. Without explicit indices the entry's position is its index.
template <bool kExplicit>
__device__ __forceinline__ int
topk_rank_count(const float *s_key, const int *s_idx, int n4, int slice,
                float my_key, int my_idx) {
  const int per_slice = (n4 + kTopKRankSlices - 1) / kTopKRankSlices;
  const int q0 = slice * per_slice;
  const int q1 = min(n4, q0 + per_slice);
  const float4 *k4 = reinterpret_cast<const float4 *>(s_key);
  const int4 *i4 = reinterpret_cast<const int4 *>(s_idx);
  int count = 0;
#pragma unroll 2
  for (int q = q0; q < q1; ++q) {
    const float4 k = k4[q];
    int i0 = 4 * q;
    int i1 = i0 + 1;
    int i2 = i0 + 2;
    int i3 = i0 + 3;
    if (kExplicit) {
      const int4 ix = i4[q];
      i0 = ix.x;
      i1 = ix.y;
      i2 = ix.z;
      i3 = ix.w;
    }
    count += topk_rank_before(k.x, i0, my_key, my_idx);
    count += topk_rank_before(k.y, i1, my_key, my_idx);
    count += topk_rank_before(k.z, i2, my_key, my_idx);
    count += topk_rank_before(k.w, i3, my_key, my_idx);
  }
  return count;
}

__device__ __forceinline__ float topk_rank_pad() { return __builtin_nanf(""); }

// Sums the per-slice partial counts of the kTopKRankMine ranked elements.
__device__ __forceinline__ int topk_rank_total(int (*s_part)[kTopKRankMine],
                                               int e) {
  int total = 0;
  for (int s = 0; s < kTopKRankSlices; ++s)
    total += s_part[s][e];
  return total;
}

// Dynamic LDS bytes of top_k_rank_kernel for a row of n elements.
static size_t topk_rank_shared_bytes(int64_t n) {
  return static_cast<size_t>((n + 3) / 4 * 4) * sizeof(float);
}

template <typename T>
__global__ void __launch_bounds__(kTopKBlockThreads)
    top_k_rank_kernel(const T *__restrict__ data, T *__restrict__ values,
                      int64_t *__restrict__ indices, TopKGeom geom,
                      int largest) {
  extern __shared__ float4 s_dyn[];
  float *s_key = reinterpret_cast<float *>(s_dyn);
  __shared__ int s_part[kTopKRankSlices][kTopKRankMine];
  const int t = threadIdx.x;
  const bool lg = largest != 0;

  int64_t in_base = 0;
  int64_t out_base = 0;
  topk_row_bases(geom, static_cast<int64_t>(blockIdx.y), in_base, out_base);

  const int n = static_cast<int>(geom.axis_size);
  const int n4 = (n + 3) / 4;
  const int64_t in_stride = geom.in_stride[geom.axis];
  const int64_t out_stride = geom.out_stride[geom.axis];
  const int64_t k_eff = geom.k < n ? geom.k : n;

  for (int j = t; j < 4 * n4; j += kTopKBlockThreads) {
    float key = topk_rank_pad();
    if (j < n) {
      const float v = topk_elem_to_float(data[in_base + j * in_stride]);
      key = lg ? v : -v;
    }
    s_key[j] = key;
  }
  __syncthreads();

  const int e = t % kTopKRankMine;
  const int slice = t / kTopKRankMine;
  const int my = static_cast<int>(blockIdx.x) * kTopKRankMine + e;
  const bool mine = my < n;
  const float my_key = mine ? s_key[my] : 0.0f;
  s_part[slice][e] =
      mine ? topk_rank_count<false>(s_key, nullptr, n4, slice, my_key, my) : 0;
  __syncthreads();

  if (slice == 0 && mine) {
    const int rank = topk_rank_total(s_part, e);
    if (rank < k_eff) {
      const int64_t out = out_base + rank * out_stride;
      topk_store_value(values, out, lg ? my_key : -my_key);
      indices[out] = my;
    }
  }
}

// Wider contiguous rows: pass 1 ranks the elements of every kTopKChunk chunk
// and writes the chunk's top-K (key, index) list; pass 2 ranks the surviving
// candidates of the whole row. The global top-K is contained in the union of
// the chunk top-K lists, and the ranks of the candidates agree with their
// global ranks, so the result stays exact.
constexpr int64_t kTopKRankMergeMax = 6144; // candidates per row: 48 KiB of LDS

static int64_t topk_rank_chunks(const TopKGeom &geom) {
  return (geom.axis_size + kTopKChunk - 1) / kTopKChunk;
}

// Rows narrower than the lower limit are ranked in one pass. The work limit
// (rows * N) bounds the pass-1 cost, which grows with the number of elements,
// so batches of long rows stay on the round-based path that parallelises over
// rows.
constexpr int64_t kTopKRankTwoPassMinN = 4096;
constexpr int64_t kTopKRankTwoPassMaxN = 32768;
constexpr int64_t kTopKRankTwoPassWork = 32768; // rows * N

static bool topk_rank_two_pass_ok(const TopKGeom &geom) {
  if (!topk_rank_k_ok(geom) || geom.axis != geom.rank - 1 ||
      geom.axis_size <= kTopKRankTwoPassMinN ||
      geom.axis_size > kTopKRankTwoPassMaxN)
    return false;
  const int64_t m = topk_rank_chunks(geom) * geom.k;
  return m <= kTopKRankMergeMax &&
         geom.num_rows * geom.axis_size <= kTopKRankTwoPassWork;
}

// Candidate lists: float keys, then int indices. Same layout and size as the
// round-based two-pass path.
static size_t topk_rank_two_pass_bytes(const TopKGeom &geom) {
  return static_cast<size_t>(geom.num_rows * topk_rank_chunks(geom) * geom.k) *
         (sizeof(float) + sizeof(int));
}

constexpr int kTopKRankTilesPerChunk = kTopKChunk / kTopKRankMine;

template <typename T>
__global__ void __launch_bounds__(kTopKBlockThreads)
    topk_rank_chunk_kernel(const T *__restrict__ data, float *__restrict__ ckey,
                           int *__restrict__ cidx, int64_t axis_size, int k,
                           int largest) {
  __shared__ float4 s_row[kTopKChunk / 4];
  float *s_key = reinterpret_cast<float *>(s_row);
  __shared__ int s_part[kTopKRankSlices][kTopKRankMine];
  const int t = threadIdx.x;
  const bool lg = largest != 0;
  const int64_t chunk = blockIdx.x / kTopKRankTilesPerChunk;
  const int tile = blockIdx.x % kTopKRankTilesPerChunk;
  const int64_t row = blockIdx.y;
  const int64_t lo = chunk * kTopKChunk;
  const int64_t left = axis_size - lo;
  const int n = left < kTopKChunk ? static_cast<int>(left)
                                  : static_cast<int>(kTopKChunk);
  const int n4 = (n + 3) / 4;
  const T *src = data + row * axis_size + lo;

  for (int j = t; j < 4 * n4; j += kTopKBlockThreads) {
    float key = topk_rank_pad();
    if (j < n) {
      const float v = topk_elem_to_float(src[j]);
      key = lg ? v : -v;
    }
    s_key[j] = key;
  }
  __syncthreads();

  const int e = t % kTopKRankMine;
  const int slice = t / kTopKRankMine;
  const int my = tile * kTopKRankMine + e;
  const bool mine = my < n;
  const float my_key = mine ? s_key[my] : 0.0f;
  s_part[slice][e] =
      mine ? topk_rank_count<false>(s_key, nullptr, n4, slice, my_key, my) : 0;
  __syncthreads();

  const int64_t out = (row * (gridDim.x / kTopKRankTilesPerChunk) + chunk) * k;
  if (slice == 0 && mine) {
    const int rank = topk_rank_total(s_part, e);
    if (rank < k) {
      ckey[out + rank] = my_key;
      cidx[out + rank] = static_cast<int>(lo + my);
    }
  }
  // A short last chunk leaves candidate slots empty; the merge pass skips them.
  if (tile == 0) {
    for (int r = n + t; r < k; r += kTopKBlockThreads) {
      ckey[out + r] = topk_rank_pad();
      cidx[out + r] = INT32_MAX;
    }
  }
}

// Dynamic LDS bytes of topk_rank_merge_kernel for m candidates.
static size_t topk_rank_merge_shared_bytes(int64_t m) {
  return static_cast<size_t>((m + 3) / 4 * 4) * (sizeof(float) + sizeof(int));
}

template <typename T>
__global__ void __launch_bounds__(kTopKBlockThreads)
    topk_rank_merge_kernel(const float *__restrict__ ckey,
                           const int *__restrict__ cidx, T *__restrict__ values,
                           int64_t *__restrict__ indices, int m, int k,
                           int largest) {
  extern __shared__ float4 s_dyn[];
  const int m4 = (m + 3) / 4;
  float *s_key = reinterpret_cast<float *>(s_dyn);
  int *s_idx = reinterpret_cast<int *>(s_key + 4 * m4);
  __shared__ int s_part[kTopKRankSlices][kTopKRankMine];
  const int t = threadIdx.x;
  const bool lg = largest != 0;
  const int64_t row = blockIdx.y;
  const float *rk = ckey + row * m;
  const int *ri = cidx + row * m;

  for (int j = t; j < 4 * m4; j += kTopKBlockThreads) {
    s_key[j] = j < m ? rk[j] : topk_rank_pad();
    s_idx[j] = j < m ? ri[j] : INT32_MAX;
  }
  __syncthreads();

  const int e = t % kTopKRankMine;
  const int slice = t / kTopKRankMine;
  const int my = static_cast<int>(blockIdx.x) * kTopKRankMine + e;
  const int my_idx = my < m ? s_idx[my] : INT32_MAX;
  const bool mine = my_idx != INT32_MAX;
  const float my_key = mine ? s_key[my] : 0.0f;
  s_part[slice][e] =
      mine ? topk_rank_count<true>(s_key, s_idx, m4, slice, my_key, my_idx)
           : 0;
  __syncthreads();

  if (slice == 0 && mine) {
    const int rank = topk_rank_total(s_part, e);
    if (rank < k) {
      const int64_t out = row * k + rank;
      topk_store_value(values, out, lg ? my_key : -my_key);
      indices[out] = my_idx;
    }
  }
}

template <typename T>
static int launch_top_k_rank_two_pass(hipStream_t stream, const T *data,
                                      T *values, int64_t *indices,
                                      const TopKGeom &geom, int largest,
                                      void *workspace) {
  const int64_t chunks = topk_rank_chunks(geom);
  const int k = static_cast<int>(geom.k);
  const int m = static_cast<int>(chunks * k);
  const int64_t pairs = geom.num_rows * m;
  float *ckey = static_cast<float *>(workspace);
  int *cidx = reinterpret_cast<int *>(ckey + pairs);
  const unsigned rows = static_cast<unsigned>(geom.num_rows);
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(topk_rank_chunk_kernel<T>),
      dim3(static_cast<unsigned>(chunks * kTopKRankTilesPerChunk), rows),
      dim3(kTopKBlockThreads), 0, stream, data, ckey, cidx, geom.axis_size, k,
      largest);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(topk_rank_merge_kernel<T>),
      dim3(static_cast<unsigned>((m + kTopKRankMine - 1) / kTopKRankMine),
           rows),
      dim3(kTopKBlockThreads), topk_rank_merge_shared_bytes(m), stream, ckey,
      cidx, values, indices, m, k, largest);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] rank two-pass top_k launch failed: %s\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  return 0;
}

template <typename T>
static int launch_top_k(void *stream, const void *data, void *values,
                        void *indices, const TopKGeom &geom, int largest,
                        int sorted, void *workspace, size_t workspace_bytes) {
  // The output is always sorted, so the flag is not needed here.
  (void)sorted;
  if (geom.num_rows <= 0)
    return 0;

  auto trace_path = [&](const char *path) {
    if (geom.rank == 3 && topk_trace_enabled())
      std::fprintf(stderr,
                   "[TOPK TRACE] path=%s rows=%lld axis=%lld width=%lld k=%lld\n",
                   path, (long long)geom.num_rows, (long long)geom.axis,
                   (long long)geom.axis_size, (long long)geom.k);
  };
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  if (topk_small_full_sort_ok(geom)) {
    trace_path("small_full_sort");
    (void)hipGetLastError();
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(topk_small_full_sort_kernel<T>),
        dim3(static_cast<unsigned>(geom.num_rows)),
        dim3(kTopKSmallFullSortBlock), 0, hip_stream,
        static_cast<const T *>(data), static_cast<T *>(values),
        static_cast<int64_t *>(indices), geom.axis_size,
        static_cast<int>(topk_full_sort_width(geom.axis_size)), largest);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] small full-sort top_k launch failed: %s\n",
              hipGetErrorString(err));
      return static_cast<int>(err);
    }
    return 0;
  }
  if (topk_full_sort_ok(geom)) {
    const size_t needed = topk_full_sort_bytes(geom);
    if (!workspace || needed == 0 || workspace_bytes < needed) {
      fprintf(stderr,
              "[custom_kernels] full-sort top_k needs %zu workspace bytes, "
              "got %zu\n",
              needed, workspace_bytes);
      return -1;
    }
    trace_path("full_sort");
    return launch_top_k_full_sort(
        hip_stream, static_cast<const T *>(data), static_cast<T *>(values),
        static_cast<int64_t *>(indices), geom, largest, workspace);
  }
  if (topk_rank_two_pass_ok(geom) && workspace &&
      workspace_bytes >= topk_rank_two_pass_bytes(geom))
    return launch_top_k_rank_two_pass(
        hip_stream, static_cast<const T *>(data), static_cast<T *>(values),
        static_cast<int64_t *>(indices), geom, largest, workspace);
  if (topk_rank_ok(geom)) {
    const unsigned tiles = static_cast<unsigned>(
        (geom.axis_size + kTopKRankMine - 1) / kTopKRankMine);
    (void)hipGetLastError();
    hipLaunchKernelGGL(HIP_KERNEL_NAME(top_k_rank_kernel<T>),
                       dim3(tiles, static_cast<unsigned>(geom.num_rows)),
                       dim3(kTopKBlockThreads),
                       topk_rank_shared_bytes(geom.axis_size), hip_stream,
                       static_cast<const T *>(data), static_cast<T *>(values),
                       static_cast<int64_t *>(indices), geom,
                       static_cast<int>(largest));
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "[custom_kernels] top_k_rank_kernel launch failed: %s\n",
              hipGetErrorString(err));
      return static_cast<int>(err);
    }
    return 0;
  }
  // Without enough workspace a long row still takes the one-pass kernel.
  if (topk_two_pass_ok(geom) && workspace &&
      workspace_bytes >= topk_two_pass_bytes(geom)) {
    trace_path("two_pass");
    return launch_top_k_two_pass(hip_stream, static_cast<const T *>(data),
                                 static_cast<T *>(values),
                                 static_cast<int64_t *>(indices), geom,
                                 largest, workspace);
  }
  if (topk_small_last_axis_ok(geom)) {
    trace_path("small_last_axis");
    (void)hipGetLastError();
    hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_small_last_axis_kernel<T>),
                       dim3(static_cast<unsigned>(geom.num_rows)),
                       dim3(kTopKSmallBlock), 0, hip_stream,
                       static_cast<const T *>(data), static_cast<T *>(values),
                       static_cast<int64_t *>(indices), geom.axis_size,
                       static_cast<int>(geom.k), largest);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] topk_small_last_axis_kernel launch failed: %s\n",
              hipGetErrorString(err));
      return static_cast<int>(err);
    }
    return 0;
  }
  if (geom.k == 1 && geom.axis == geom.rank - 1 && geom.axis_size > 0) {
    trace_path("top1_last_axis");
    (void)hipGetLastError();
    hipLaunchKernelGGL(HIP_KERNEL_NAME(top1_last_axis_kernel<T>),
                       dim3(static_cast<unsigned>(geom.num_rows)),
                       dim3(kTop1Block), 0, hip_stream,
                       static_cast<const T *>(data), static_cast<T *>(values),
                       static_cast<int64_t *>(indices), geom.axis_size,
                       largest);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "[custom_kernels] top1_last_axis_kernel launch failed: %s\n",
              hipGetErrorString(err));
      return static_cast<int>(err);
    }
    return 0;
  }
  if (topk_thread_per_row_ok(geom)) {
    trace_path("thread_per_row");
    (void)hipGetLastError();
    constexpr unsigned kThreadsPerBlock = 256;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(top_k_thread_kernel<T>),
        dim3(static_cast<unsigned>((geom.num_rows + kThreadsPerBlock - 1) /
                                   kThreadsPerBlock)),
        dim3(kThreadsPerBlock), 0, hip_stream, static_cast<const T *>(data),
        static_cast<T *>(values), static_cast<int64_t *>(indices), geom,
        static_cast<int>(largest));
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr, "[custom_kernels] top_k_thread_kernel launch failed: %s\n",
              hipGetErrorString(err));
      return static_cast<int>(err);
    }
    return 0;
  }
  trace_path("block");
  (void)hipGetLastError();
  hipLaunchKernelGGL(HIP_KERNEL_NAME(top_k_block_kernel<T>),
                     dim3(static_cast<unsigned>(geom.num_rows)),
                     dim3(kTopKBlockThreads), 0, hip_stream,
                     static_cast<const T *>(data), static_cast<T *>(values),
                     static_cast<int64_t *>(indices), geom,
                     static_cast<int>(largest));

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] top_k_block_kernel launch failed: %s\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  return 0;
}

static bool make_topk_geom(int64_t axis, int64_t rank, const int64_t *x_shape,
                           int64_t k, TopKGeom &geom) {
  geom = TopKGeom{};
  geom.rank = rank;
  geom.axis = axis;
  if (geom.axis < 0)
    geom.axis += rank;
  if (geom.axis < 0 || geom.axis >= rank)
    return false;

  geom.k = k;
  for (int64_t i = 0; i < rank; ++i) {
    if (x_shape[i] < 0)
      return false;
    geom.in_shape[i] = x_shape[i];
  }

  geom.in_stride[rank - 1] = 1;
  for (int64_t i = rank - 2; i >= 0; --i)
    if (!topk_checked_product(geom.in_stride[i + 1],
                              geom.in_shape[i + 1], geom.in_stride[i]))
      return false;

  geom.axis_size = geom.in_shape[geom.axis];
  int64_t k_eff = geom.k;
  if (k_eff > geom.axis_size)
    k_eff = geom.axis_size;

  int64_t out_shape[kMaxRank];
  for (int64_t i = 0; i < rank; ++i)
    out_shape[i] = geom.in_shape[i];
  out_shape[geom.axis] = k_eff;

  geom.out_stride[rank - 1] = 1;
  for (int64_t i = rank - 2; i >= 0; --i)
    if (!topk_checked_product(geom.out_stride[i + 1], out_shape[i + 1],
                              geom.out_stride[i]))
      return false;
  geom.num_rows = 1;
  for (int64_t i = 0; i < rank; ++i) {
    if (i == geom.axis)
      continue;
    if (!topk_checked_product(geom.num_rows, geom.in_shape[i],
                              geom.num_rows))
      return false;
  }
  return true;
}

} // namespace

extern "C" size_t hip_top_k_workspace_bytes(int64_t axis, int64_t rank,
                                            const int64_t *x_shape,
                                            int64_t k) {
  if (!x_shape || rank <= 0 || rank > kMaxRank || k <= 0)
    return 0;
  TopKGeom geom;
  if (!make_topk_geom(axis, rank, x_shape, k, geom))
    return 0;
  if (topk_full_sort_ok(geom))
    return topk_full_sort_bytes(geom);
  if (topk_rank_two_pass_ok(geom))
    return topk_rank_two_pass_bytes(geom);
  if (!topk_two_pass_ok(geom))
    return 0;
  return topk_two_pass_bytes(geom);
}

extern "C" int hip_top_k_device_supported(int64_t axis, int64_t rank,
                                          const int64_t *x_shape, int64_t k) {
  if (!x_shape || rank <= 0 || rank > kMaxRank)
    return 0;
  if (k <= kTopKTwoPassMaxK)
    return 1;
  TopKGeom geom;
  if (!make_topk_geom(axis, rank, x_shape, k, geom))
    return 0;
  return topk_full_sort_ok(geom) && topk_full_sort_bytes(geom) > 0;
}

extern "C" int hip_top_k(void *stream, const void *data, void *values,
                         void *indices, int64_t axis, int64_t largest,
                         int64_t sorted, int64_t rank,
                         const int64_t *x_shape, int64_t k,
                         int hip_dtype, void *workspace,
                         size_t workspace_bytes) {
  if (!data || !values || !indices || !x_shape)
    return -1;
  if (rank <= 0 || rank > kMaxRank)
    return -1;
  if (k <= 0)
    return 0;

  TopKGeom geom;
  if (!make_topk_geom(axis, rank, x_shape, k, geom))
    return -1;
  if (k > kTopKTwoPassMaxK && !topk_full_sort_ok(geom)) {
    fprintf(stderr,
            "[custom_kernels] hip_top_k: K=%lld exceeds max 256 and is not a "
            "contiguous full-axis sort\n",
            (long long)k);
    return -1;
  }

  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_top_k: axis=%lld, k=%lld, rank=%lld, "
      "rows=%lld, axis_size=%lld, dtype=%d\n",
      (long long)geom.axis, (long long)geom.k, (long long)rank,
      (long long)geom.num_rows, (long long)geom.axis_size, hip_dtype);

  switch (hip_dtype) {
  case HIP_DTYPE_FLOAT16:
    return launch_top_k<__half>(stream, data, values, indices, geom,
                                static_cast<int>(largest),
                                static_cast<int>(sorted), workspace,
                                workspace_bytes);
  case HIP_DTYPE_FLOAT32:
    return launch_top_k<float>(stream, data, values, indices, geom,
                               static_cast<int>(largest),
                               static_cast<int>(sorted), workspace,
                               workspace_bytes);
  default:
    fprintf(stderr, "[custom_kernels] hip_top_k: unsupported hip_dtype=%d\n",
            hip_dtype);
    return -1;
  }
}
