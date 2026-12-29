/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Slice (non-constant-indices / negative-step fallback).
 *
 * Compile-time-constant slices are folded to `tensor.extract_slice` (plus
 * `hip.reverse` for a negative step) upstream of the runtime (see
 * lib/Conversion/OnnxToHip/SliceConversion.cpp::SliceDecompose), so this
 * kernel only services slices whose `starts` / `ends` / `axes` / `steps`
 * are NOT graph-constant, or that take a negative step on a dynamic axis.
 *
 * The host wrapper does the heavy lifting:
 *   - D2H of the index tensors (typically tiny: a few int64s).
 *   - Per-axis resolution of `start` / `step` per ONNX spec (negative
 *     indices, clamping, axes that default to [0..r-1] when absent,
 *     steps that default to 1).
 *   - Output shape is provided by the IR (the lowering requires static
 *     output shape).
 *
 * Each kernel thread:
 *   1. Computes its output coordinate `(out_coord[0], ..., out_coord[r-1])`
 *      from its linear thread id via the output strides.
 *   2. For each dim d, computes `in_coord[d] = start[d] + out_coord[d] * step[d]`.
 *   3. Linearises `in_coord` via the input strides and copies the element.
 *
 * No bounds checks — the host wrapper is responsible for producing valid
 * (start, step, output_size) triples per axis.
 *
 * Bounded to rank <= 8 (matches kPadMaxRank / kGatherNDMaxRank).
 */

#include "hip_custom_kernels.h"
#include "debug_log.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <limits>

static constexpr int kSliceMaxRank = 8;

struct SliceParams {
  int64_t input_strides[kSliceMaxRank];
  int64_t output_strides[kSliceMaxRank];
  // logical_extent[d] = the actual per-axis slice output extent. For
  // axes not touched by `axes`, equals the data dim. For touched axes,
  // equals `(end-start) / step` (positive step) clamped to >= 0. When
  // logical_extent[d] < the physical output dim (i.e. the IR-supplied
  // output_shape's d-th dim), the host has OVER-ALLOCATED the output
  // buffer because `SliceToHip` could not constant-fold the per-axis
  // extent at compile time (typical for slices whose starts/ends are
  // runtime Gather outputs inside an outlined loop body). The kernel
  // iterates physical positions and fills the over-allocated tail with
  // zeros so downstream consumers operating on the full physical extent
  // see clean deterministic data instead of pool garbage.
  int64_t logical_extent[kSliceMaxRank];
  // start[d] and step[d] are signed; step may be negative when slicing
  // with a reverse stride.
  int64_t start_per_axis[kSliceMaxRank];
  int64_t step_per_axis[kSliceMaxRank];
  int rank;
};

template <typename T>
static __device__ __forceinline__ void hip_slice_device(
    const T *__restrict__ input, T *__restrict__ output, const SliceParams &p,
    int64_t num_output_elements) {
  int64_t out_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_idx >= num_output_elements)
    return;

  // Decode physical coord, then check whether every axis is within its
  // logical extent. Any over-allocated tail position writes zero.
  int64_t remaining = out_idx;
  int64_t coord[kSliceMaxRank];
  for (int d = 0; d < p.rank; ++d) {
    int64_t out_stride = p.output_strides[d];
    coord[d] = remaining / out_stride;
    remaining -= coord[d] * out_stride;
  }

  bool in_logical = true;
  for (int d = 0; d < p.rank; ++d) {
    if (coord[d] >= p.logical_extent[d]) {
      in_logical = false;
      break;
    }
  }
  if (!in_logical) {
    output[out_idx] = T(0);
    return;
  }

  int64_t in_offset = 0;
  for (int d = 0; d < p.rank; ++d) {
    int64_t in_coord = p.start_per_axis[d] + coord[d] * p.step_per_axis[d];
    in_offset += in_coord * p.input_strides[d];
  }

  output[out_idx] = input[in_offset];
}

template <typename T>
__global__ void hip_slice_kernel(const T *__restrict__ input,
                                 T *__restrict__ output, SliceParams p,
                                 int64_t num_output_elements) {
  hip_slice_device<T>(input, output, p, num_output_elements);
}

#if defined(HIP_EP_DEVICE_ONLY)
#define HIPEP_NATIVE_SLICE_ENTRY(suffix, UIntT)                                \
  extern "C" __global__ __launch_bounds__(256) void                            \
      hipep_native_slice_##suffix(                                             \
          const UIntT *__restrict__ input, UIntT *__restrict__ output,         \
          int64_t rank, int64_t is0, int64_t is1, int64_t is2, int64_t is3,    \
          int64_t is4, int64_t is5, int64_t is6, int64_t is7, int64_t os0,     \
          int64_t os1, int64_t os2, int64_t os3, int64_t os4, int64_t os5,     \
          int64_t os6, int64_t os7, int64_t st0, int64_t st1, int64_t st2,     \
          int64_t st3, int64_t st4, int64_t st5, int64_t st6, int64_t st7,     \
          int64_t sp0, int64_t sp1, int64_t sp2, int64_t sp3, int64_t sp4,     \
          int64_t sp5, int64_t sp6, int64_t sp7,                               \
          int64_t num_output_elements) {                                       \
    SliceParams p;                                                             \
    p.rank              = static_cast<int>(rank);                              \
    p.input_strides[0]  = is0;                                                 \
    p.input_strides[1]  = is1;                                                 \
    p.input_strides[2]  = is2;                                                 \
    p.input_strides[3]  = is3;                                                 \
    p.input_strides[4]  = is4;                                                 \
    p.input_strides[5]  = is5;                                                 \
    p.input_strides[6]  = is6;                                                 \
    p.input_strides[7]  = is7;                                                 \
    p.output_strides[0] = os0;                                                 \
    p.output_strides[1] = os1;                                                 \
    p.output_strides[2] = os2;                                                 \
    p.output_strides[3] = os3;                                                 \
    p.output_strides[4] = os4;                                                 \
    p.output_strides[5] = os5;                                                 \
    p.output_strides[6] = os6;                                                 \
    p.output_strides[7] = os7;                                                 \
    p.start_per_axis[0] = st0;                                                 \
    p.start_per_axis[1] = st1;                                                 \
    p.start_per_axis[2] = st2;                                                 \
    p.start_per_axis[3] = st3;                                                 \
    p.start_per_axis[4] = st4;                                                 \
    p.start_per_axis[5] = st5;                                                 \
    p.start_per_axis[6] = st6;                                                 \
    p.start_per_axis[7] = st7;                                                 \
    p.step_per_axis[0]  = sp0;                                                 \
    p.step_per_axis[1]  = sp1;                                                 \
    p.step_per_axis[2]  = sp2;                                                 \
    p.step_per_axis[3]  = sp3;                                                 \
    p.step_per_axis[4]  = sp4;                                                 \
    p.step_per_axis[5]  = sp5;                                                 \
    p.step_per_axis[6]  = sp6;                                                 \
    p.step_per_axis[7]  = sp7;                                                 \
    for (int d = 0; d < kSliceMaxRank; ++d)                                    \
      p.logical_extent[d] = num_output_elements;                               \
    hip_slice_device<UIntT>(input, output, p, num_output_elements);            \
  }

HIPEP_NATIVE_SLICE_ENTRY(b1, uint8_t)
HIPEP_NATIVE_SLICE_ENTRY(b2, uint16_t)
HIPEP_NATIVE_SLICE_ENTRY(b4, uint32_t)
HIPEP_NATIVE_SLICE_ENTRY(b8, uint64_t)
HIPEP_NATIVE_SLICE_ENTRY(b16, uint4)
#undef HIPEP_NATIVE_SLICE_ENTRY
#else // !defined(HIP_EP_DEVICE_ONLY)

static void compute_row_major_strides(const int64_t *shape, int rank,
                                      int64_t *strides_out) {
  int64_t suffix = 1;
  for (int d = rank - 1; d >= 0; --d) {
    strides_out[d] = suffix;
    suffix *= shape[d];
  }
}

extern "C" int hip_slice(void *stream, const void *input, void *output,
                         const int64_t *input_shape_host,
                         const int64_t *output_shape_host,
                         const int64_t *logical_extent_host,
                         const int64_t *starts_per_axis_host,
                         const int64_t *steps_per_axis_host, int rank,
                         int hip_dtype) {
  if (rank <= 0 || rank > kSliceMaxRank) {
    fprintf(stderr,
            "[custom_kernels] hip_slice: rank=%d out of range [1, %d]\n", rank,
            kSliceMaxRank);
    return -1;
  }

  SliceParams p{};
  p.rank = rank;
  compute_row_major_strides(input_shape_host, rank, p.input_strides);
  compute_row_major_strides(output_shape_host, rank, p.output_strides);
  for (int d = 0; d < rank; ++d) {
    p.start_per_axis[d] = starts_per_axis_host[d];
    p.step_per_axis[d] = steps_per_axis_host[d];
    p.logical_extent[d] =
        logical_extent_host ? logical_extent_host[d] : output_shape_host[d];
  }

  int64_t num_output_elements = 1;
  for (int d = 0; d < rank; ++d)
    num_output_elements *= output_shape_host[d];
  if (num_output_elements == 0)
    return 0;

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  constexpr int kBlockSize = 256;
  int grid_size = static_cast<int>(
      (num_output_elements + kBlockSize - 1) / kBlockSize);

  CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_slice: dtype=%d, rank=%d, "
                           "num_out=%lld\n",
                           hip_dtype, rank, (long long)num_output_elements);

  switch (hip_dtype) {
  case HIP_DTYPE_FLOAT16:
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_slice_kernel<__half>),
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const __half *>(input),
                       static_cast<__half *>(output), p, num_output_elements);
    break;
  case HIP_DTYPE_FLOAT32:
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_slice_kernel<float>),
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const float *>(input),
                       static_cast<float *>(output), p, num_output_elements);
    break;
  case HIP_DTYPE_INT32:
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_slice_kernel<int32_t>),
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int32_t *>(input),
                       static_cast<int32_t *>(output), p, num_output_elements);
    break;
  case HIP_DTYPE_INT64:
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_slice_kernel<int64_t>),
                       dim3(grid_size), dim3(kBlockSize), 0, hip_stream,
                       static_cast<const int64_t *>(input),
                       static_cast<int64_t *>(output), p, num_output_elements);
    break;
  default:
    fprintf(stderr, "[custom_kernels] hip_slice: unsupported dtype=%d\n",
            hip_dtype);
    return -1;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_slice launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

namespace {

struct SliceDynamicK1Layout {
  int64_t input_shape[kSliceMaxRank];
  int64_t output_shape[kSliceMaxRank];
  int64_t input_strides[kSliceMaxRank];
  int64_t output_strides[kSliceMaxRank];
  int rank;
  int axes_count;
  int steps_count;
};

struct SliceDynamicK1Resolved {
  int64_t axis;
  int64_t start;
  int64_t step;
  int64_t logical_extent;
  int valid;
};

template <typename IndexT>
__device__ __forceinline__ int64_t slice_dynamic_k1_load(const IndexT *data) {
  return static_cast<int64_t>(data[0]);
}

template <typename T> __device__ __forceinline__ T slice_dynamic_zero() {
  return T(0);
}

template <>
__device__ __forceinline__ __half slice_dynamic_zero<__half>() {
  return __float2half(0.0f);
}

template <typename T, typename IndexT>
__global__ void hip_slice_dynamic_k1_kernel(
    const T *__restrict__ input, const IndexT *__restrict__ starts,
    const IndexT *__restrict__ ends, const IndexT *__restrict__ axes,
    const IndexT *__restrict__ steps, T *__restrict__ output,
    SliceDynamicK1Layout layout, int64_t num_output_elements) {
  __shared__ SliceDynamicK1Resolved resolved;

  if (threadIdx.x == 0) {
    resolved.valid = 0;
    resolved.axis = 0;
    resolved.start = 0;
    resolved.step = 1;
    resolved.logical_extent = 0;

    int64_t axis = layout.axes_count == 0 ? 0 : slice_dynamic_k1_load(axes);
    if (axis < 0)
      axis += layout.rank;
    if (axis >= 0 && axis < layout.rank) {
      const int64_t dim = layout.input_shape[axis];
      int64_t start = slice_dynamic_k1_load(starts);
      int64_t end = slice_dynamic_k1_load(ends);
      const int64_t step =
          layout.steps_count == 0 ? 1 : slice_dynamic_k1_load(steps);

      if (dim > 0 && step != 0) {
        if (start < 0)
          start += dim;
        if (end < 0)
          end += dim;

        if (step > 0) {
          start = start < 0 ? 0 : (start > dim ? dim : start);
          end = end < 0 ? 0 : (end > dim ? dim : end);
        } else {
          const int64_t last = dim - 1;
          start = start < 0 ? 0 : (start > last ? last : start);
          end = end < -1 ? -1 : (end > last ? last : end);
        }

        int64_t extent = 0;
        if (step > 0 && end > start) {
          extent = 1 + (end - start - 1) / step;
        } else if (step < 0 && start > end) {
          if (step == (-9223372036854775807LL - 1))
            extent = 1;
          else
            extent = 1 + (start - end - 1) / (-step);
        }

        if (extent <= layout.output_shape[axis]) {
          resolved.axis = axis;
          resolved.start = start;
          resolved.step = step;
          resolved.logical_extent = extent;
          resolved.valid = 1;
        }
      }
    }
  }
  __syncthreads();

  const int64_t linear =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= num_output_elements)
    return;
  if (!resolved.valid) {
    output[linear] = slice_dynamic_zero<T>();
    return;
  }

  int64_t remaining = linear;
  int64_t coordinates[kSliceMaxRank];
  for (int d = 0; d < layout.rank; ++d) {
    coordinates[d] = remaining / layout.output_strides[d];
    remaining -= coordinates[d] * layout.output_strides[d];
  }
  if (coordinates[resolved.axis] >= resolved.logical_extent) {
    output[linear] = slice_dynamic_zero<T>();
    return;
  }

  int64_t input_offset = 0;
  for (int d = 0; d < layout.rank; ++d) {
    int64_t coordinate = coordinates[d];
    if (d == resolved.axis)
      coordinate = resolved.start + coordinate * resolved.step;
    if (coordinate < 0 || coordinate >= layout.input_shape[d]) {
      output[linear] = slice_dynamic_zero<T>();
      return;
    }
    input_offset += coordinate * layout.input_strides[d];
  }
  output[linear] = input[input_offset];
}

bool fill_slice_dynamic_k1_layout(const int64_t *input_shape,
                                  const int64_t *output_shape,
                                  int rank,
                                  SliceDynamicK1Layout &layout,
                                  int64_t &num_output_elements) {
  if (rank <= 0 || rank > kSliceMaxRank)
    return false;
  layout.rank = rank;
  int64_t input_suffix = 1;
  int64_t output_suffix = 1;
  num_output_elements = 1;
  for (int d = rank - 1; d >= 0; --d) {
    if (input_shape[d] < 0 || output_shape[d] < 0)
      return false;
    layout.input_shape[d] = input_shape[d];
    layout.output_shape[d] = output_shape[d];
    layout.input_strides[d] = input_suffix;
    layout.output_strides[d] = output_suffix;
    if (input_shape[d] != 0 &&
        input_suffix >
            std::numeric_limits<int64_t>::max() / input_shape[d])
      return false;
    if (output_shape[d] != 0 &&
        output_suffix >
            std::numeric_limits<int64_t>::max() / output_shape[d])
      return false;
    input_suffix *= input_shape[d];
    output_suffix *= output_shape[d];
  }
  num_output_elements = output_suffix;
  return true;
}

template <typename T, typename IndexT>
static void launch_slice_dynamic_k1_typed(
    hipStream_t stream, const void *input, const void *starts,
    const void *ends, const void *axes, const void *steps, void *output,
    const SliceDynamicK1Layout &layout, int64_t num_output_elements,
    int grid_size) {
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(hip_slice_dynamic_k1_kernel<T, IndexT>),
      dim3(static_cast<unsigned>(grid_size)), dim3(256), 0, stream,
      static_cast<const T *>(input), static_cast<const IndexT *>(starts),
      static_cast<const IndexT *>(ends), static_cast<const IndexT *>(axes),
      static_cast<const IndexT *>(steps), static_cast<T *>(output), layout,
      num_output_elements);
}

} // namespace

extern "C" int hip_slice_dynamic_k1(
    void *stream, const void *input, const void *starts, const void *ends,
    const void *axes, const void *steps, void *output,
    const int64_t *input_shape_host, const int64_t *output_shape_host,
    int rank, int axes_num_elements, int steps_num_elements,
    int data_hip_dtype, int index_hip_dtype) {
  if (axes_num_elements < 0 || axes_num_elements > 1 ||
      steps_num_elements < 0 || steps_num_elements > 1 || !starts || !ends ||
      !input_shape_host || !output_shape_host ||
      (axes_num_elements != 0 && !axes) ||
      (steps_num_elements != 0 && !steps) ||
      (data_hip_dtype != HIP_DTYPE_FLOAT16 &&
       data_hip_dtype != HIP_DTYPE_FLOAT32 &&
       data_hip_dtype != HIP_DTYPE_INT32 &&
       data_hip_dtype != HIP_DTYPE_INT64) ||
      (index_hip_dtype != HIP_DTYPE_INT32 &&
       index_hip_dtype != HIP_DTYPE_INT64)) {
    fprintf(stderr, "[custom_kernels] hip_slice_dynamic_k1: invalid argument\n");
    return -1;
  }

  SliceDynamicK1Layout layout{};
  layout.axes_count = axes_num_elements;
  layout.steps_count = steps_num_elements;
  int64_t num_output_elements = 0;
  if (!fill_slice_dynamic_k1_layout(input_shape_host, output_shape_host, rank,
                                    layout, num_output_elements)) {
    fprintf(stderr,
            "[custom_kernels] hip_slice_dynamic_k1: invalid or overflowing "
            "shape\n");
    return -1;
  }
  if (num_output_elements == 0)
    return 0;
  if (!input || !output)
    return -1;

  const int64_t grid_size = (num_output_elements - 1) / 256 + 1;
  if (grid_size > std::numeric_limits<int>::max())
    return -1;
  const hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();

  const int grid = static_cast<int>(grid_size);
  if (data_hip_dtype == HIP_DTYPE_FLOAT16) {
    if (index_hip_dtype == HIP_DTYPE_INT32)
      launch_slice_dynamic_k1_typed<__half, int32_t>(
          hip_stream, input, starts, ends, axes, steps, output, layout,
          num_output_elements, grid);
    else
      launch_slice_dynamic_k1_typed<__half, int64_t>(
          hip_stream, input, starts, ends, axes, steps, output, layout,
          num_output_elements, grid);
  } else if (data_hip_dtype == HIP_DTYPE_FLOAT32) {
    if (index_hip_dtype == HIP_DTYPE_INT32)
      launch_slice_dynamic_k1_typed<float, int32_t>(
          hip_stream, input, starts, ends, axes, steps, output, layout,
          num_output_elements, grid);
    else
      launch_slice_dynamic_k1_typed<float, int64_t>(
          hip_stream, input, starts, ends, axes, steps, output, layout,
          num_output_elements, grid);
  } else if (data_hip_dtype == HIP_DTYPE_INT32) {
    if (index_hip_dtype == HIP_DTYPE_INT32)
      launch_slice_dynamic_k1_typed<int32_t, int32_t>(
          hip_stream, input, starts, ends, axes, steps, output, layout,
          num_output_elements, grid);
    else
      launch_slice_dynamic_k1_typed<int32_t, int64_t>(
          hip_stream, input, starts, ends, axes, steps, output, layout,
          num_output_elements, grid);
  } else if (index_hip_dtype == HIP_DTYPE_INT32) {
    launch_slice_dynamic_k1_typed<int64_t, int32_t>(
        hip_stream, input, starts, ends, axes, steps, output, layout,
        num_output_elements, grid);
  } else {
    launch_slice_dynamic_k1_typed<int64_t, int64_t>(
        hip_stream, input, starts, ends, axes, steps, output, layout,
        num_output_elements, grid);
  }

  const hipError_t error = hipGetLastError();
  if (error != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_slice_dynamic_k1 launch failed: %s\n",
            hipGetErrorString(error));
    return static_cast<int>(error);
  }
  return 0;
}
#endif // !defined(HIP_EP_DEVICE_ONLY)
