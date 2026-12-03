/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// TensorScatter (ONNX opset 24): row writes along one axis. When the caller
// binds past and output to the same buffer the two pointers are equal and
// only the update rows are written; otherwise past is copied into output
// first. Write positions stay on the device.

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

int wrap_tensor_scatter(RuntimeState *state, void *past, void *update,
                        void *write_indices, void *output, int64_t elem_bytes,
                        int64_t batch, int64_t outer, int64_t max_seq,
                        int64_t seq, int64_t inner, int64_t circular,
                        int64_t shape_mismatch) {
  OP_PROFILE(
      "tensor_scatter",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "b%lld:o%lld:m%lld:s%lld:i%lld:%s",
                 (long long)batch, (long long)outer, (long long)max_seq,
                 (long long)seq, (long long)inner,
                 past == output ? "inplace" : "copy");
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

  if (!state || elem_bytes <= 0 || batch < 0 || outer < 0 || max_seq < 0 ||
      seq < 0 || inner < 0) {
    fprintf(stderr, "[REAL] wrap_tensor_scatter: invalid arguments\n");
    return finish(-1);
  }
  if (shape_mismatch) {
    fprintf(stderr,
            "[REAL] wrap_tensor_scatter: output, update or write_indices does "
            "not match past [%lld, %lld, %lld, %lld]\n",
            (long long)batch, (long long)outer, (long long)max_seq,
            (long long)inner);
    return finish(-1);
  }
  // Also in circular mode: more rows than the cache would write some cache
  // rows twice, in no defined order. An empty cache takes no rows at all.
  if (seq > max_seq) {
    fprintf(stderr,
            "[REAL] wrap_tensor_scatter: %lld update rows exceed the %lld-row "
            "cache\n",
            (long long)seq, (long long)max_seq);
    return finish(-1);
  }
  const size_t total_bytes = static_cast<size_t>(batch) * outer * max_seq *
                             inner * static_cast<size_t>(elem_bytes);
  if (total_bytes == 0)
    return 0;
  if (!past || !output) {
    fprintf(stderr, "[REAL] wrap_tensor_scatter: null past or output\n");
    return finish(-1);
  }
  if (seq > 0 && !update) {
    fprintf(stderr, "[REAL] wrap_tensor_scatter: null update for %lld rows\n",
            (long long)seq);
    return finish(-1);
  }
  // Output is written while past (by the copy), update and write_indices
  // (by the kernel) are still being read, so none of them may share a byte
  // with it. The one exception is past bound as output itself, which skips
  // the copy. Only a caller binding views of one allocation gets here.
  const size_t update_bytes = static_cast<size_t>(batch) * outer * seq * inner *
                              static_cast<size_t>(elem_bytes);
  const size_t indices_bytes =
      write_indices ? static_cast<size_t>(batch) * sizeof(int64_t) : 0;
  if ((past != output && overlaps(past, total_bytes, output, total_bytes)) ||
      (seq > 0 &&
       (overlaps(update, update_bytes, output, total_bytes) ||
        overlaps(write_indices, indices_bytes, output, total_bytes)))) {
    fprintf(stderr, "[REAL] wrap_tensor_scatter: past, update or "
                    "write_indices overlaps the output\n");
    return finish(-1);
  }

  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  if (past != output &&
      hipMemcpyAsync(output, past, total_bytes, hipMemcpyDeviceToDevice,
                     stream) != hipSuccess) {
    fprintf(stderr, "[REAL] wrap_tensor_scatter: past copy failed\n");
    return finish(-1);
  }
  if (seq == 0)
    return 0;

  RUNTIME_DEBUG_LOG("[REAL] wrap_tensor_scatter: b=%lld outer=%lld "
                    "max_seq=%lld seq=%lld inner=%lld in_place=%d\n",
                    (long long)batch, (long long)outer, (long long)max_seq,
                    (long long)seq, (long long)inner, past == output);
  return finish(hip_tensor_scatter(
      stream, output, update, static_cast<const int64_t *>(write_indices),
      batch, outer, max_seq, seq, inner * elem_bytes,
      static_cast<int>(circular),
      static_cast<int *>(hipdnn_ep_state_get_error_flag_device_ptr(state))));
}
