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

int wrap_tensor_scatter(RuntimeState *state, void *past, void *update,
                        void *write_indices, void *output, int64_t elem_bytes,
                        int64_t batch, int64_t outer, int64_t max_seq,
                        int64_t seq, int64_t inner, int64_t circular,
                        int64_t write_indices_len, int64_t update_batch,
                        int64_t update_outer, int64_t update_inner) {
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
  // The verifier checks these only when both sides are static.
  if (update_batch != batch || update_outer != outer || update_inner != inner ||
      (write_indices_len >= 0 && write_indices_len != batch)) {
    fprintf(stderr,
            "[REAL] wrap_tensor_scatter: update [%lld, %lld, -, %lld] or "
            "write_indices [%lld] does not match past [%lld, %lld, -, %lld]\n",
            (long long)update_batch, (long long)update_outer,
            (long long)update_inner, (long long)write_indices_len,
            (long long)batch, (long long)outer, (long long)inner);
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
  // Also in circular mode: more rows than the cache would write some cache
  // rows twice, in no defined order.
  if (seq > max_seq) {
    fprintf(stderr,
            "[REAL] wrap_tensor_scatter: %lld update rows exceed the %lld-row "
            "cache\n",
            (long long)seq, (long long)max_seq);
    return finish(-1);
  }
  if (seq > 0) {
    if (!update) {
      fprintf(stderr, "[REAL] wrap_tensor_scatter: null update for %lld rows\n",
              (long long)seq);
      return finish(-1);
    }
    // Blocks would overwrite update rows that other blocks have not read
    // yet. Only a caller binding past (or a view of it) as both update and
    // output gets here.
    const uintptr_t out_begin = reinterpret_cast<uintptr_t>(output);
    const uintptr_t update_begin = reinterpret_cast<uintptr_t>(update);
    const size_t update_bytes = static_cast<size_t>(batch) * outer * seq *
                                inner * static_cast<size_t>(elem_bytes);
    if (update_begin < out_begin + total_bytes &&
        out_begin < update_begin + update_bytes) {
      fprintf(stderr,
              "[REAL] wrap_tensor_scatter: update overlaps the output\n");
      return finish(-1);
    }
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
