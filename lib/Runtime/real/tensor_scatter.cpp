/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip.tensor_scatter: row writes along one axis at per-batch offsets. When
// the caller binds data and output to the same buffer the two pointers are
// equal and only the updates rows are written; otherwise data is copied into
// output first. The offsets stay on the device.

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <cstdio>
#include <hip/hip_runtime.h>

static bool overlaps(const void *a, size_t a_bytes, const void *b,
                     size_t b_bytes) {
  const uintptr_t a_begin = reinterpret_cast<uintptr_t>(a);
  const uintptr_t b_begin = reinterpret_cast<uintptr_t>(b);
  return a_bytes > 0 && b_bytes > 0 && a_begin < b_begin + b_bytes &&
         b_begin < a_begin + a_bytes;
}

int wrap_tensor_scatter(RuntimeState *state, void *data, void *updates,
                        void *offsets, void *output, int64_t elem_bytes,
                        int64_t batch, int64_t outer, int64_t axis_size,
                        int64_t update_len, int64_t inner, int64_t circular,
                        int64_t shape_mismatch) {
  OP_PROFILE(
      "tensor_scatter",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "b%lld:o%lld:a%lld:u%lld:i%lld:%s",
                 (long long)batch, (long long)outer, (long long)axis_size,
                 (long long)update_len, (long long)inner,
                 data == output ? "inplace" : "copy");
        return std::string(b);
      },
      state);
  // main_graph drops this return value; inference_compute reports the device
  // error flag after the stream sync instead.
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };

  if (!state || elem_bytes <= 0 || batch < 0 || outer < 0 || axis_size < 0 ||
      update_len < 0 || inner < 0) {
    fprintf(stderr, "[REAL] wrap_tensor_scatter: invalid arguments\n");
    return finish(-1);
  }
  if (shape_mismatch) {
    fprintf(stderr,
            "[REAL] wrap_tensor_scatter: output, updates or offsets does not "
            "match data [%lld, %lld, %lld, %lld]\n",
            (long long)batch, (long long)outer, (long long)axis_size,
            (long long)inner);
    return finish(-1);
  }
  // Also in circular mode: more rows than the axis holds would write some
  // rows twice, in no defined order. An empty axis takes no rows at all.
  if (update_len > axis_size) {
    fprintf(stderr,
            "[REAL] wrap_tensor_scatter: %lld updates rows exceed the %lld "
            "rows along the axis\n",
            (long long)update_len, (long long)axis_size);
    return finish(-1);
  }
  const size_t total_bytes = static_cast<size_t>(batch) * outer * axis_size *
                             inner * static_cast<size_t>(elem_bytes);
  if (total_bytes == 0)
    return 0;
  if (!data || !output) {
    fprintf(stderr, "[REAL] wrap_tensor_scatter: null data or output\n");
    return finish(-1);
  }
  if (update_len > 0 && !updates) {
    fprintf(stderr, "[REAL] wrap_tensor_scatter: null updates for %lld rows\n",
            (long long)update_len);
    return finish(-1);
  }
  // Output is written while data (by the copy), updates and offsets (by the
  // kernel) are still being read, so none of them may share a byte with it.
  // The one exception is data bound as output itself, which skips the copy.
  // Only a caller binding views of one allocation gets here.
  const size_t updates_bytes = static_cast<size_t>(batch) * outer * update_len *
                               inner * static_cast<size_t>(elem_bytes);
  const size_t offsets_bytes =
      offsets ? static_cast<size_t>(batch) * sizeof(int64_t) : 0;
  if ((data != output && overlaps(data, total_bytes, output, total_bytes)) ||
      (update_len > 0 &&
       (overlaps(updates, updates_bytes, output, total_bytes) ||
        overlaps(offsets, offsets_bytes, output, total_bytes)))) {
    fprintf(stderr, "[REAL] wrap_tensor_scatter: data, updates or offsets "
                    "overlaps the output\n");
    return finish(-1);
  }

  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  if (data != output &&
      hipMemcpyAsync(output, data, total_bytes, hipMemcpyDeviceToDevice,
                     stream) != hipSuccess) {
    fprintf(stderr, "[REAL] wrap_tensor_scatter: data copy failed\n");
    return finish(-1);
  }
  if (update_len == 0)
    return 0;

  RUNTIME_DEBUG_LOG("[REAL] wrap_tensor_scatter: b=%lld outer=%lld "
                    "axis_size=%lld update_len=%lld inner=%lld in_place=%d\n",
                    (long long)batch, (long long)outer, (long long)axis_size,
                    (long long)update_len, (long long)inner, data == output);
  return finish(hip_tensor_scatter(
      stream, output, updates, static_cast<const int64_t *>(offsets), batch,
      outer, axis_size, update_len, inner * elem_bytes,
      static_cast<int>(circular),
      static_cast<int *>(hipdnn_ep_state_get_error_flag_device_ptr(state))));
}
