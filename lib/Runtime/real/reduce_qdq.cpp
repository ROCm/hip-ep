/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// ReduceSum / ReduceMean with quantized I/O (hip.reduce_sum and
// hip.reduce_mean with the qdq_* attributes): a per-tensor dequantize, a sum
// or mean along axes, and a per-tensor quantize in one kernel that reads and
// writes the 8- or 16-bit codes.
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <cstdio>
#include <hip/hip_runtime.h>

static int reduce_qdq_hip_dtype(int64_t hipdnn_type) {
  switch (hipdnn_type) {
  case HIPDNN_EP_DATATYPE_INT8:
    return HIP_DTYPE_INT8;
  case HIPDNN_EP_DATATYPE_UINT8:
    return HIP_DTYPE_UINT8;
  case HIPDNN_EP_DATATYPE_INT16:
    return HIP_DTYPE_INT16;
  case HIPDNN_EP_DATATYPE_UINT16:
    return HIP_DTYPE_UINT16;
  default:
    return -1;
  }
}

int wrap_reduce_qdq(RuntimeState *state, void *data, void *axes, void *output,
                    int64_t data_num_elements, int64_t output_num_elements,
                    int64_t axes_num_elements, int64_t data_type,
                    int64_t keepdims, int64_t noop_with_empty_axes,
                    int64_t inner_size, int64_t reduce_mode, float input_scale,
                    int64_t input_zp, float output_scale, int64_t output_zp) {
  OP_PROFILE(
      "reduce_qdq",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "%s:%lld->%lld", reduce_mode ? "mean" : "sum",
                 (long long)data_num_elements, (long long)output_num_elements);
        return std::string(b);
      },
      state);
  (void)axes;
  (void)keepdims;
  if (!state || !data || !output) {
    fprintf(stderr, "error: [REAL] wrap_reduce_qdq: null argument\n");
    return -1;
  }
  // Empty axes with noop_with_empty_axes is an identity in ONNX, which a
  // requantization is not; the fusion never builds that form.
  if (axes_num_elements == 0 && noop_with_empty_axes == 1) {
    fprintf(stderr,
            "error: [REAL] wrap_reduce_qdq: empty axes as a no-op is not "
            "supported\n");
    return -1;
  }
  if (reduce_mode != 0 && reduce_mode != 1) {
    fprintf(stderr,
            "error: [REAL] wrap_reduce_qdq: unsupported reduce_mode=%lld\n",
            (long long)reduce_mode);
    return -1;
  }
  int hip_dtype = reduce_qdq_hip_dtype(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr,
            "error: [REAL] wrap_reduce_qdq: unsupported data_type=%s(%lld) "
            "(supported: i8, ui8, i16, ui16)\n",
            hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  RUNTIME_DEBUG_LOG("[REAL] wrap_reduce_qdq: data_num=%lld, output_num=%lld, "
                    "data_type=%s, mode=%lld -> hip_reduce_qdq\n",
                    (long long)data_num_elements,
                    (long long)output_num_elements,
                    hipdnn_ep_datatype_name(data_type), (long long)reduce_mode);

  return hip_reduce_qdq(stream, data, output, data_num_elements,
                        output_num_elements, inner_size, hip_dtype,
                        static_cast<int>(reduce_mode), input_scale, input_zp,
                        output_scale, output_zp);
}
