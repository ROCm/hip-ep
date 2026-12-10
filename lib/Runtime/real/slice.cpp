/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Slice (ONNX-13+) -- non-constant indices / negative-step fallback.
//
// Compile-time-constant slices are folded upstream to `tensor.extract_slice`,
// plus `hip.reverse` for a negative step (see
// lib/Conversion/OnnxToHip/SliceConversion.cpp::SliceDecompose), so this entry
// point only fires for slices whose `starts` / `ends` / `axes` / `steps` are
// not graph-constant, or that take a negative step on a dynamic axis.
//
// Per ONNX-13+ Slice spec:
//
//   * `starts` and `ends` are 1-D int64 (or int32) tensors with one entry
//     per axis listed in `axes`.
//   * `axes` defaults to [0, ..., rank-1] when absent.
//   * `steps` defaults to all-ones; non-zero negative steps are allowed.
//   * Per-axis negative indices: idx<0 -> idx += dim.
//   * Clamping:
//       step > 0: start in [0, dim], end in [0, dim].
//       step < 0: start in [0, dim-1], end in [-1, dim-1].
//
// Output shape is statically known (the SliceToHip lowering enforces
// this), so the only work we do at runtime is:
//
//   1. D2H of starts / ends / (optional) axes / (optional) steps.
//   2. Resolve to per-input-axis (start, step) per ONNX rules.
//   3. Launch `hip_slice` -- one thread per output element.
//
// starts, ends, axes and steps share one element type, INT32 or INT64,
// passed as `index_type`. INT32 values are sign-extended after the copy.

#include "../debug_log.h"
#include "../execution_status.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <vector>

static constexpr int kSliceRuntimeMaxRank = 8;

static int slice_hipdnn_to_hip_dtype(int64_t hipdnn_type) {
  switch (hipdnn_type) {
  case HIPDNN_EP_DATATYPE_HALF:
    return HIP_DTYPE_FLOAT16;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return HIP_DTYPE_BFLOAT16;
  case HIPDNN_EP_DATATYPE_FLOAT:
    return HIP_DTYPE_FLOAT32;
  case HIPDNN_EP_DATATYPE_INT32:
    return HIP_DTYPE_INT32;
  case HIPDNN_EP_DATATYPE_INT64:
    return HIP_DTYPE_INT64;
  default:
    return -1;
  }
}

static int RunSlice(RuntimeState *state, void *data, void *starts, void *ends,
                    void *axes, void *steps, void *output,
                    const int64_t *data_shape, int64_t data_rank,
                    const int64_t *output_shape, int64_t output_rank,
                    int64_t starts_num_elements, int64_t axes_num_elements,
                    int64_t steps_num_elements, int64_t data_type,
                    int64_t index_type, bool host_indices = false) {
  // (Slice runtime entry trace removed; was used for the slice-empty-buffer
  // root-cause investigation. Re-add with a HIPDNN_EP_DEBUG gate if needed.)
  OP_PROFILE(
      "slice",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "r%lld:K%lld:%s", (long long)data_rank,
                 (long long)starts_num_elements,
                 hipdnn_ep_datatype_name(data_type));
        return std::string(b);
      },
      state);

  if (!state || !starts || !ends || !data_shape || !output_shape) {
    fprintf(stderr, "error: [REAL] wrap_slice: null required argument\n");
    return -1;
  }
  if (data_rank <= 0 || data_rank != output_rank) {
    fprintf(stderr,
            "error: [REAL] wrap_slice: invalid ranks (data_rank=%lld, "
            "output_rank=%lld)\n",
            (long long)data_rank, (long long)output_rank);
    return -1;
  }
  // Empty tensors can have a null data pointer. Check the output shape before
  // requiring storage. Keep the bounds checks below for nonempty inputs.
  bool empty_output = false;
  for (int64_t d = 0; d < output_rank; ++d) {
    if (output_shape[d] < 0) {
      fprintf(stderr, "error: [REAL] wrap_slice: negative output extent\n");
      return -1;
    }
    empty_output |= output_shape[d] == 0;
  }
  if (!output && !empty_output) {
    fprintf(stderr, "error: [REAL] wrap_slice: null nonempty output\n");
    return -1;
  }
  // Empty input fast path: ORT passes a null `data` pointer for a tensor
  // with zero elements (e.g. `image_features` with shape[0]==0 in the VLM
  // embedding sub-model on a text-only call). Slicing an empty input
  // necessarily produces an empty logical output; the physical output buffer
  // is over-allocated by SliceToHip to the IR static dim and must be
  // zero-filled so downstream consumers (e.g. ScatterND's updates buffer)
  // see the zero tail the existing logical-extent==0 kernel path would have
  // written. Returning -1 here would leave the buffer at its pool-init
  // value and silently feed downstream ops garbage / zero, masking the
  // missing-write as "EP produced zero output".
  int64_t data_num_elements = 1;
  for (int d = 0; d < data_rank; ++d)
    data_num_elements *= data_shape[d];
  if (!data || data_num_elements == 0) {
    int64_t out_num_elements = 1;
    for (int d = 0; d < output_rank; ++d)
      out_num_elements *= output_shape[d];
    int64_t elem_size = hipdnn_ep_datatype_size(data_type);
    if (elem_size <= 0) {
      fprintf(stderr,
              "error: [REAL] wrap_slice: empty-input path -- unsupported "
              "data_type=%s(%lld)\n",
              hipdnn_ep_datatype_name(data_type), (long long)data_type);
      return -1;
    }
    if (output && out_num_elements > 0) {
      hipStream_t s =
          static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
      hipError_t err = hipMemsetAsync(output, 0,
                                      static_cast<size_t>(out_num_elements) *
                                          static_cast<size_t>(elem_size),
                                      s);
      if (err != hipSuccess) {
        fprintf(
            stderr,
            "error: [REAL] wrap_slice: empty-input hipMemsetAsync failed: %s\n",
            hipGetErrorString(err));
        return -1;
      }
    }
    RUNTIME_DEBUG_LOG(
        "[REAL] wrap_slice: empty input (data=%p data_num_elements=%lld) "
        "-- zeroed output and returning success\n",
        data, (long long)data_num_elements);
    return 0;
  }
  if (data_rank > kSliceRuntimeMaxRank) {
    fprintf(stderr, "error: [REAL] wrap_slice: data_rank=%lld exceeds max %d\n",
            (long long)data_rank, kSliceRuntimeMaxRank);
    return -1;
  }
  if (starts_num_elements <= 0) {
    fprintf(stderr,
            "error: [REAL] wrap_slice: starts_num_elements=%lld must be > 0\n",
            (long long)starts_num_elements);
    return -1;
  }

  int hip_dtype = slice_hipdnn_to_hip_dtype(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr,
            "error: [REAL] wrap_slice: unsupported data_type=%s(%lld) "
            "(supported: f16, bf16, f32, i32, i64)\n",
            hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return -1;
  }

  if (index_type != HIPDNN_EP_DATATYPE_INT32 &&
      index_type != HIPDNN_EP_DATATYPE_INT64) {
    fprintf(
        stderr,
        "error: [REAL] wrap_slice: index_type=%s(%lld) must be i32 or i64\n",
        hipdnn_ep_datatype_name(index_type), (long long)index_type);
    return -1;
  }
  const bool narrow = index_type == HIPDNN_EP_DATATYPE_INT32;
  const size_t indexBytes = narrow ? sizeof(int32_t) : sizeof(int64_t);

  hipStream_t hip_stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));

  // D2H the (typically tiny) index tensors. INT32 is copied into a side
  // buffer and sign-extended once the stream has finished.
  const int64_t K = starts_num_elements;
  std::vector<int64_t> starts_host(K);
  std::vector<int64_t> ends_host(K);
  std::vector<int64_t> axes_host;
  std::vector<int64_t> steps_host;
  std::vector<int32_t> starts32, ends32, axes32, steps32;

  auto copyIndices = [&](void *dst, const void *src, int64_t count,
                         const char *what) -> bool {
    if (host_indices) {
      std::memcpy(dst, src, static_cast<size_t>(count) * indexBytes);
      return true;
    }
    hipError_t copyErr =
        hipMemcpyAsync(dst, src, static_cast<size_t>(count) * indexBytes,
                       hipMemcpyDeviceToHost, hip_stream);
    if (copyErr != hipSuccess) {
      fprintf(stderr, "error: [REAL] wrap_slice: %s D2H failed: %s\n", what,
              hipGetErrorString(copyErr));
      return false;
    }
    return true;
  };
  auto indexDest = [&](std::vector<int64_t> &wide, std::vector<int32_t> &raw,
                       int64_t count) -> void * {
    if (narrow) {
      raw.resize(static_cast<size_t>(count));
      return raw.data();
    }
    wide.resize(static_cast<size_t>(count));
    return wide.data();
  };

  if (!copyIndices(indexDest(starts_host, starts32, K), starts, K, "starts") ||
      !copyIndices(indexDest(ends_host, ends32, K), ends, K, "ends"))
    return -1;

  if (axes && axes_num_elements > 0) {
    if (axes_num_elements != K) {
      fprintf(stderr,
              "error: [REAL] wrap_slice: axes_num_elements(%lld) != "
              "starts_num_elements(%lld)\n",
              (long long)axes_num_elements, (long long)K);
      return -1;
    }
    if (!copyIndices(indexDest(axes_host, axes32, K), axes, K, "axes"))
      return -1;
  }

  if (steps && steps_num_elements > 0) {
    if (steps_num_elements != K) {
      fprintf(stderr,
              "error: [REAL] wrap_slice: steps_num_elements(%lld) != "
              "starts_num_elements(%lld)\n",
              (long long)steps_num_elements, (long long)K);
      return -1;
    }
    if (!copyIndices(indexDest(steps_host, steps32, K), steps, K, "steps"))
      return -1;
  }

  hipError_t err = host_indices ? hipSuccess : hipStreamSynchronize(hip_stream);
  if (err != hipSuccess) {
    fprintf(stderr,
            "error: [REAL] wrap_slice: stream sync after D2H failed: %s\n",
            hipGetErrorString(err));
    return -1;
  }
  if (narrow) {
    auto widen = [](std::vector<int64_t> &dst,
                    const std::vector<int32_t> &src) {
      dst.resize(src.size());
      for (size_t i = 0; i < src.size(); ++i)
        dst[i] = src[i];
    };
    widen(starts_host, starts32);
    widen(ends_host, ends32);
    if (!axes32.empty())
      widen(axes_host, axes32);
    if (!steps32.empty())
      widen(steps_host, steps32);
  }

  // Build per-input-axis (start, step) arrays. Axes not listed in `axes`
  // default to full-range, unit-stride: start=0, step=1.
  int64_t start_per_axis[kSliceRuntimeMaxRank] = {};
  int64_t step_per_axis[kSliceRuntimeMaxRank];
  for (int d = 0; d < data_rank; ++d) {
    step_per_axis[d] = 1;
  }

  // Validation: axes must not repeat and must be in range.
  bool axis_set[kSliceRuntimeMaxRank] = {};
  for (int64_t k = 0; k < K; ++k) {
    int64_t axis = axes_host.empty() ? k : axes_host[k];
    if (axis < 0)
      axis += data_rank;
    if (axis < 0 || axis >= data_rank) {
      fprintf(stderr,
              "error: [REAL] wrap_slice: axis=%lld out of range [0, %lld)\n",
              (long long)axis, (long long)data_rank);
      return -1;
    }
    if (axis_set[axis]) {
      fprintf(stderr, "error: [REAL] wrap_slice: duplicate axis %lld\n",
              (long long)axis);
      return -1;
    }
    axis_set[axis] = true;

    int64_t dim = data_shape[axis];
    int64_t start = starts_host[k];
    int64_t end = ends_host[k];
    int64_t step = steps_host.empty() ? 1 : steps_host[k];

    if (step == 0) {
      fprintf(stderr, "error: [REAL] wrap_slice: zero step on axis %lld\n",
              (long long)axis);
      return -1;
    }

    // Per ONNX-13+ Slice negative-index + clamping rules.
    if (start < 0)
      start += dim;
    if (end < 0)
      end += dim;
    if (step > 0) {
      start = std::clamp<int64_t>(start, 0, dim);
      end = std::clamp<int64_t>(end, 0, dim);
    } else {
      start = std::clamp<int64_t>(start, 0, dim - 1);
      end = std::clamp<int64_t>(end, -1, dim - 1);
    }

    start_per_axis[axis] = start;
    step_per_axis[axis] = step;
  }

  // Per-axis logical output extent (= actual ONNX-Slice output size,
  // possibly < the physically allocated buffer dim when SliceToHip
  // over-allocated due to runtime-only starts/ends). Initialised to
  // output_shape; only sliced axes are recomputed in the loop below.
  int64_t logical_extent[kSliceRuntimeMaxRank];
  for (int d = 0; d < data_rank; ++d)
    logical_extent[d] = output_shape[d];

  for (int d = 0; d < data_rank; ++d) {
    if (!axis_set[d])
      continue; // unmodified axis: output extent must == data extent.
    int64_t dim = data_shape[d];
    int64_t start = start_per_axis[d];
    int64_t step = step_per_axis[d];
    // The actual `end` was already clamp-resolved; we recompute the
    // expected output size from start/step against ends_host[k]. Walk
    // the K array to find the matching k for this axis.
    int64_t end = 0;
    for (int64_t k = 0; k < K; ++k) {
      int64_t ax = axes_host.empty() ? k : axes_host[k];
      if (ax < 0)
        ax += data_rank;
      if (ax == d) {
        end = ends_host[k];
        break;
      }
    }
    if (end < 0)
      end += dim;
    if (step > 0)
      end = std::clamp<int64_t>(end, 0, dim);
    else
      end = std::clamp<int64_t>(end, -1, dim - 1);
    int64_t expected;
    if (step > 0)
      expected = (end - start + step - 1) / step;
    else
      expected = (end - start + step + 1) / step;
    if (expected < 0)
      expected = 0;
    // Three cases:
    //   (a) expected == output_shape[d]: normal, logical_extent[d] =
    //       output_shape[d] (already initialised below).
    //   (b) expected == 0 (empty slice). Set logical_extent[d] = 0 so the
    //       kernel fills the entire physical extent with zeros — no
    //       separate memset, single kernel call.
    //   (c) expected > 0 && expected < output_shape[d]: compile-time
    //       OVER-ALLOCATION. SliceToHip uses `tensor.dim(data, i)` as an
    //       upper bound for dynamic output dims since the actual extent
    //       depends on runtime starts/ends. Pass logical_extent[d] =
    //       expected so the kernel slices the valid prefix and zeros the
    //       over-allocated tail.
    //   (d) expected > output_shape[d] is impossible (slice cannot widen
    //       any axis) and remains a hard error.
    if (expected > output_shape[d]) {
      fprintf(stderr,
              "error: [REAL] wrap_slice: derived output extent on axis %d "
              "(%lld) > IR output_shape (%lld) -- aborting "
              "(start=%lld end=%lld step=%lld dim=%lld data_rank=%lld "
              "K=%lld)\n",
              d, (long long)expected, (long long)output_shape[d],
              (long long)start, (long long)end, (long long)step, (long long)dim,
              (long long)data_rank, (long long)K);
      return -1;
    }
    // The other direction of the same disagreement. A zero-capacity output on
    // an axis whose input is non-empty is legal ONNX but is, in every graph
    // seen so far, the `Slice(x, k, k, axis)` accumulator seed having been
    // sized at its exact (zero) extent instead of the data dim. Nothing here
    // can fail: the damage lands later, when the loop appends into the empty
    // buffer and the strided copy gets a zero pitch. So warn once per axis
    // rather than abort, and name the shape that has to be fixed upstream in
    // SliceToHip. See lib/Conversion/OnnxToHip/SliceConversion.cpp.
    if (output_shape[d] == 0 && dim > 0) {
      static std::atomic<bool> warned{false};
      if (!warned.exchange(true)) {
        fprintf(stderr,
                "[REAL] wrap_slice: zero-capacity output on sliced axis %d "
                "with a non-empty input dim (%lld) -- the compile-time extent "
                "collapsed to 0; a consumer that appends into this buffer "
                "(e.g. a hip.loop Concat accumulator) will fail\n",
                d, (long long)dim);
      }
    }
    logical_extent[d] = expected;
  }

  for (int d = 0; d < data_rank; ++d) {
    if (!axis_set[d]) {
      start_per_axis[d] = 0;
      step_per_axis[d] = 1;
    }
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_slice: rank=%lld, K=%lld, data_type=%s "
                    "-> hip_slice\n",
                    (long long)data_rank, (long long)K,
                    hipdnn_ep_datatype_name(data_type));

  return hip_slice(hipdnn_ep_state_get_stream(state), data, output, data_shape,
                   output_shape, logical_extent, start_per_axis, step_per_axis,
                   static_cast<int>(data_rank), hip_dtype);
}

int wrap_slice_typed(RuntimeState *state, void *data, void *starts, void *ends,
                     void *axes, void *steps, void *output,
                     const int64_t *data_shape, int64_t data_rank,
                     const int64_t *output_shape, int64_t output_rank,
                     int64_t starts_num_elements, int64_t axes_num_elements,
                     int64_t steps_num_elements, int64_t data_type,
                     int64_t index_type) {
  ExecutionStatusGuard execution_status(state);
  return execution_status.Finish(
      RunSlice(state, data, starts, ends, axes, steps, output, data_shape,
               data_rank, output_shape, output_rank, starts_num_elements,
               axes_num_elements, steps_num_elements, data_type, index_type));
}

int wrap_slice_static(RuntimeState *state, void *data, void *output,
                      const int64_t *data_shape, const int64_t *output_shape,
                      const int64_t *starts, const int64_t *steps, int64_t rank,
                      int64_t data_type) {
  ExecutionStatusGuard execution_status(state);
  OP_PROFILE(
      "slice",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "r%lld:%s:static", (long long)rank,
                 hipdnn_ep_datatype_name(data_type));
        return std::string(b);
      },
      state);

  if (!state || !data_shape || !output_shape || !starts || !steps ||
      rank <= 0 || rank > kSliceRuntimeMaxRank) {
    fprintf(stderr, "error: [REAL] wrap_slice_static: invalid arguments\n");
    return -1;
  }
  int64_t out_num_elements = 1;
  for (int64_t d = 0; d < rank; ++d)
    out_num_elements *= output_shape[d];
  if (out_num_elements == 0)
    return execution_status.Finish(0);
  if (!data || !output) {
    fprintf(stderr,
            "error: [REAL] wrap_slice_static: null data/output pointer\n");
    return -1;
  }
  int hip_dtype = slice_hipdnn_to_hip_dtype(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr,
            "error: [REAL] wrap_slice_static: unsupported data_type=%s(%lld) "
            "(supported: f16, bf16, f32, i32, i64)\n",
            hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return -1;
  }
  return execution_status.Finish(hip_slice(
                   hipdnn_ep_state_get_stream(state), data, output, data_shape,
                   output_shape, output_shape, starts, steps,
                   static_cast<int>(rank), hip_dtype));
}

int wrap_slice(RuntimeState *state, void *data, void *starts, void *ends,
               void *axes, void *steps, void *output, const int64_t *data_shape,
               int64_t data_rank, const int64_t *output_shape,
               int64_t output_rank, int64_t starts_num_elements,
               int64_t axes_num_elements, int64_t steps_num_elements,
               int64_t data_type) {
  return wrap_slice_typed(
      state, data, starts, ends, axes, steps, output, data_shape, data_rank,
      output_shape, output_rank, starts_num_elements, axes_num_elements,
      steps_num_elements, data_type, HIPDNN_EP_DATATYPE_INT64);
}

int wrap_slice_host(RuntimeState *state, void *data, void *starts, void *ends,
                    void *axes, void *steps, void *output,
                    const int64_t *data_shape, int64_t data_rank,
                    const int64_t *output_shape, int64_t output_rank,
                    int64_t starts_num_elements, int64_t axes_num_elements,
                    int64_t steps_num_elements, int64_t data_type,
                    int64_t index_type) {
  ExecutionStatusGuard execution_status(state);
  return execution_status.Finish(RunSlice(
      state, data, starts, ends, axes, steps, output, data_shape, data_rank,
      output_shape, output_rank, starts_num_elements, axes_num_elements,
      steps_num_elements, data_type, index_type, true));
}
