/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip.arg_max: one i64 index per slice along `axis`.
//
// Values are compared in their native type. A 4-byte element is not assumed
// to be float: the text-encoder ArgMax is i32. select_last_index == 0 keeps
// the first maximum; select_last_index != 0 keeps the last.
//
// NaN compares false against every value, so a plain > / >= walk would keep
// index 0 when a later element is NaN. ONNX follows numpy.argmax: NaN
// outranks every number. The first NaN wins unless select_last_index is set,
// in which case the last NaN wins.
//
// The output buffer is the contiguous product of every input dim except
// `axis` (keepdims only inserts a size-1 dim, which does not change that
// count). Dynamic sizes arrive in `data_shape`.

#include "hip_custom_kernels.h"
#include "debug_log.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>

namespace {

constexpr int kMaxRank = 8;
constexpr int kBlockSize = 256;
constexpr int kValuesPerTile = 2048;
constexpr int kMinParallelWidth = 8192;
constexpr int kMaxParallelWidth = 1 << 20;
constexpr int kMaxParallelRows = 4;

struct PartialMaximum {
  float value;
  int index;
};

struct ArgMaxGeom {
  int64_t rank;
  int64_t axis;
  int64_t in_shape[kMaxRank];
  int64_t in_stride[kMaxRank];
  int64_t num_rows;
  int64_t axis_size;
};

template <typename T>
__device__ bool argmax_take(T candidate, T best, int select_last) {
  return select_last ? (candidate >= best) : (candidate > best);
}

// Float compare used by f32, f64, and the half types after promotion.
// Integers stay on the template above so a 4-byte int is not read as float.
template <typename T>
__device__ bool argmax_take_float(T candidate, T best, int select_last) {
  bool candidate_nan = isnan(candidate);
  bool best_nan = isnan(best);
  if (candidate_nan || best_nan) {
    if (candidate_nan && best_nan)
      return select_last != 0;
    return candidate_nan;
  }
  return select_last ? (candidate >= best) : (candidate > best);
}

__device__ bool argmax_take(float candidate, float best, int select_last) {
  return argmax_take_float(candidate, best, select_last);
}

__device__ bool argmax_take(double candidate, double best, int select_last) {
  return argmax_take_float(candidate, best, select_last);
}

// Half types have no reliable integer-style compare. Order them as float.
__device__ bool argmax_take(__half candidate, __half best, int select_last) {
  return argmax_take_float(__half2float(candidate), __half2float(best),
                           select_last);
}

__device__ bool argmax_take(hip_bfloat16 candidate, hip_bfloat16 best,
                            int select_last) {
  return argmax_take_float(static_cast<float>(candidate),
                           static_cast<float>(best), select_last);
}

template <typename T>
__device__ void argmax_row(const T *__restrict__ data,
                           int64_t *__restrict__ indices, ArgMaxGeom geom,
                           int64_t row_id, int select_last) {
  int64_t coords[kMaxRank] = {0};
  int64_t rem = row_id;
  for (int64_t d = geom.rank - 1; d >= 0; --d) {
    if (d == geom.axis)
      continue;
    int64_t dim = geom.in_shape[d];
    coords[d] = (dim > 0) ? (rem % dim) : 0;
    if (dim > 0)
      rem /= dim;
  }

  int64_t base = 0;
  for (int64_t d = 0; d < geom.rank; ++d) {
    if (d == geom.axis)
      continue;
    base += coords[d] * geom.in_stride[d];
  }

  if (geom.axis_size <= 0)
    return;

  int64_t best_idx = 0;
  T best = data[base];
  int64_t axis_stride = geom.in_stride[geom.axis];
  for (int64_t i = 1; i < geom.axis_size; ++i) {
    T candidate = data[base + i * axis_stride];
    if (argmax_take(candidate, best, select_last)) {
      best = candidate;
      best_idx = i;
    }
  }
  indices[row_id] = best_idx;
}

template <typename T>
__global__ void arg_max_kernel(const T *__restrict__ data,
                               int64_t *__restrict__ indices, ArgMaxGeom geom,
                               int select_last) {
  int64_t row_id =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row_id >= geom.num_rows)
    return;
  argmax_row(data, indices, geom, row_id, select_last);
}

__device__ PartialMaximum choose_max(PartialMaximum a, PartialMaximum b,
                                     int select_last) {
  // An empty lane loses even when the input contains negative infinity.
  if (b.index < 0)
    return a;
  if (a.index < 0)
    return b;
  const bool b_wins_tie = select_last ? b.index > a.index : b.index < a.index;
  return argmax_take_float(b.value, a.value, b_wins_tie) ? b : a;
}

__device__ PartialMaximum reduce_block(PartialMaximum local, int select_last) {
  __shared__ PartialMaximum maxima[kBlockSize];
  const int lane = threadIdx.x;
  maxima[lane] = local;
  __syncthreads();
  for (int stride = kBlockSize / 2; stride > 0; stride /= 2) {
    if (lane < stride)
      maxima[lane] = choose_max(maxima[lane], maxima[lane + stride], select_last);
    __syncthreads();
  }
  return maxima[0];
}

template <typename T>
__global__ void arg_max_tiles(const T *__restrict__ data,
                              PartialMaximum *__restrict__ partials, int width,
                              int select_last) {
  const T *row = data + static_cast<int64_t>(blockIdx.y) * width;
  const int start = blockIdx.x * kValuesPerTile;
  const int end = min(start + kValuesPerTile, width);
  PartialMaximum best{0, -1};
  for (int i = start + threadIdx.x; i < end; i += kBlockSize)
    best = choose_max(best, {static_cast<float>(row[i]), i}, select_last);
  const auto winner = reduce_block(best, select_last);
  if (threadIdx.x == 0)
    partials[blockIdx.y * gridDim.x + blockIdx.x] = winner;
}

__global__ void arg_max_commit(const PartialMaximum *__restrict__ partials,
                               int64_t *__restrict__ indices, int tiles,
                               int select_last) {
  const auto *row = partials + blockIdx.x * tiles;
  PartialMaximum best{0, -1};
  for (int i = threadIdx.x; i < tiles; i += kBlockSize)
    best = choose_max(best, row[i], select_last);
  const auto winner = reduce_block(best, select_last);
  if (threadIdx.x == 0)
    indices[blockIdx.x] = winner.index;
}

int parallel_tiles(int64_t rows, int64_t width) {
  if (rows < 1 || rows > kMaxParallelRows || width < kMinParallelWidth ||
      width > kMaxParallelWidth)
    return 0;
  return (static_cast<int>(width) + kValuesPerTile - 1) / kValuesPerTile;
}

size_t parallel_workspace(const ArgMaxGeom &geom) {
  if (geom.axis != geom.rank - 1)
    return 0;
  return parallel_tiles(geom.num_rows, geom.axis_size) *
         static_cast<size_t>(geom.num_rows) * sizeof(PartialMaximum);
}

template <typename T>
static int launch_arg_max(void *stream, const void *data, void *indices,
                          const ArgMaxGeom &geom, int select_last,
                          void *workspace = nullptr, size_t workspace_bytes = 0) {
  if (geom.num_rows <= 0)
    return 0;

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, __half>) {
    const size_t bytes = parallel_workspace(geom);
    if (workspace && bytes && workspace_bytes >= bytes) {
      const int tiles = parallel_tiles(geom.num_rows, geom.axis_size);
      auto *partials = static_cast<PartialMaximum *>(workspace);
      (void)hipGetLastError();
      hipLaunchKernelGGL(HIP_KERNEL_NAME(arg_max_tiles<T>),
                         dim3(tiles, static_cast<unsigned>(geom.num_rows)),
                         dim3(kBlockSize), 0, hip_stream,
                         static_cast<const T *>(data), partials,
                         static_cast<int>(geom.axis_size), select_last);
      if (const auto error = hipGetLastError(); error != hipSuccess)
        return static_cast<int>(error);
      hipLaunchKernelGGL(arg_max_commit, dim3(static_cast<unsigned>(geom.num_rows)),
                         dim3(kBlockSize), 0, hip_stream, partials,
                         static_cast<int64_t *>(indices), tiles, select_last);
      return static_cast<int>(hipGetLastError());
    }
  }
  int grid_size =
      static_cast<int>((geom.num_rows + kBlockSize - 1) / kBlockSize);

  (void)hipGetLastError();
  hipLaunchKernelGGL(HIP_KERNEL_NAME(arg_max_kernel<T>), dim3(grid_size),
                     dim3(kBlockSize), 0, hip_stream,
                     static_cast<const T *>(data),
                     static_cast<int64_t *>(indices), geom, select_last);

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] arg_max_kernel launch failed: %s\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  return 0;
}

} // namespace

extern "C" size_t hip_arg_max_workspace_bytes(int64_t axis, int64_t rank,
                                               const int64_t *data_shape,
                                               int hip_dtype) {
  if (!data_shape || rank <= 0 || rank > kMaxRank ||
      (axis != -1 && axis != rank - 1) ||
      (hip_dtype != HIP_DTYPE_FLOAT16 && hip_dtype != HIP_DTYPE_FLOAT32))
    return 0;
  int64_t rows = 1;
  for (int64_t i = 0; i < rank - 1; ++i) {
    if (data_shape[i] <= 0 || data_shape[i] > kMaxParallelRows / rows)
      return 0;
    rows *= data_shape[i];
  }
  return parallel_tiles(rows, data_shape[rank - 1]) *
         static_cast<size_t>(rows) * sizeof(PartialMaximum);
}

extern "C" int hip_arg_max_with_workspace(
    void *stream, const void *data, void *indices, int64_t axis,
    int64_t select_last_index, int64_t rank, const int64_t *data_shape,
    int hip_dtype, void *workspace, size_t workspace_bytes) {
  if (!data || !indices || !data_shape)
    return -1;
  if (rank <= 0 || rank > kMaxRank)
    return -1;

  ArgMaxGeom geom{};
  geom.rank = rank;
  geom.axis = axis;
  if (geom.axis < 0)
    geom.axis += rank;
  if (geom.axis < 0 || geom.axis >= rank)
    return -1;

  for (int64_t i = 0; i < rank; ++i) {
    if (data_shape[i] < 0)
      return -1;
    geom.in_shape[i] = data_shape[i];
  }

  geom.in_stride[rank - 1] = 1;
  for (int64_t i = rank - 2; i >= 0; --i)
    geom.in_stride[i] = geom.in_stride[i + 1] * geom.in_shape[i + 1];

  geom.axis_size = geom.in_shape[geom.axis];
  // A zero-length axis still has one output index per other dimension.
  // Launching and returning without a store leaves that memory uninitialized
  // while hip_arg_max reports success. ONNX does not define ArgMax of an
  // empty axis; fail here so wrap_arg_max propagates the error.
  if (geom.axis_size <= 0) {
    fprintf(stderr, "[custom_kernels] hip_arg_max: empty reduction axis\n");
    return -1;
  }

  geom.num_rows = 1;
  for (int64_t i = 0; i < rank; ++i) {
    if (i == geom.axis)
      continue;
    geom.num_rows *= geom.in_shape[i];
  }
  if (geom.num_rows > static_cast<int64_t>(std::numeric_limits<int>::max())) {
    fprintf(stderr, "[custom_kernels] hip_arg_max: row count %lld exceeds int\n",
            (long long)geom.num_rows);
    return -1;
  }

  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_arg_max: axis=%lld, rank=%lld, rows=%lld, "
      "axis_size=%lld, select_last=%lld, dtype=%d\n",
      (long long)geom.axis, (long long)rank, (long long)geom.num_rows,
      (long long)geom.axis_size, (long long)select_last_index, hip_dtype);

  int select_last = select_last_index != 0 ? 1 : 0;
  switch (hip_dtype) {
  case HIP_DTYPE_FLOAT16:
    return launch_arg_max<__half>(stream, data, indices, geom, select_last,
                                  workspace, workspace_bytes);
  case HIP_DTYPE_BFLOAT16:
    return launch_arg_max<hip_bfloat16>(stream, data, indices, geom,
                                        select_last);
  case HIP_DTYPE_FLOAT32:
    return launch_arg_max<float>(stream, data, indices, geom, select_last,
                                 workspace, workspace_bytes);
  case HIP_DTYPE_FLOAT64:
    return launch_arg_max<double>(stream, data, indices, geom, select_last);
  case HIP_DTYPE_INT8:
    return launch_arg_max<int8_t>(stream, data, indices, geom, select_last);
  case HIP_DTYPE_UINT8:
    return launch_arg_max<uint8_t>(stream, data, indices, geom, select_last);
  case HIP_DTYPE_INT16:
    return launch_arg_max<int16_t>(stream, data, indices, geom, select_last);
  case HIP_DTYPE_UINT16:
    return launch_arg_max<uint16_t>(stream, data, indices, geom, select_last);
  case HIP_DTYPE_INT32:
    return launch_arg_max<int32_t>(stream, data, indices, geom, select_last);
  case HIP_DTYPE_INT64:
    return launch_arg_max<int64_t>(stream, data, indices, geom, select_last);
  default:
    fprintf(stderr, "[custom_kernels] hip_arg_max: unsupported hip_dtype=%d\n",
            hip_dtype);
    return -1;
  }
}

extern "C" int hip_arg_max(void *stream, const void *data, void *indices,
                            int64_t axis, int64_t select_last_index,
                            int64_t rank, const int64_t *data_shape,
                            int hip_dtype) {
  return hip_arg_max_with_workspace(stream, data, indices, axis,
                                    select_last_index, rank, data_shape,
                                    hip_dtype, nullptr, 0);
}
