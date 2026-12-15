/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Floor: y = floor(x) (element-wise). For an integer type the value is already
// whole, so floor is a copy (this is what integer floor division lowers to).
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cstdio>

static bool floor_is_integer(int64_t hipdnn_type) {
  switch (hipdnn_type) {
  case HIPDNN_EP_DATATYPE_INT8:
  case HIPDNN_EP_DATATYPE_UINT8:
  case HIPDNN_EP_DATATYPE_INT16:
  case HIPDNN_EP_DATATYPE_UINT16:
  case HIPDNN_EP_DATATYPE_INT32:
  case HIPDNN_EP_DATATYPE_INT64:
    return true;
  default:
    return false;
  }
}

static int floor_hipdnn_to_hip_dtype(int64_t hipdnn_type) {
  switch (hipdnn_type) {
  case HIPDNN_EP_DATATYPE_HALF:
    return HIP_DTYPE_FLOAT16;
  case HIPDNN_EP_DATATYPE_FLOAT:
    return HIP_DTYPE_FLOAT32;
  default:
    return -1;
  }
}

int wrap_floor(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type) {
  OP_PROFILE(
      "floor",
      [&] {
        char b[48];
        snprintf(b, sizeof(b), "%lld:%s", (long long)num_elements,
                 hipdnn_ep_datatype_name(data_type));
        return std::string(b);
      },
      state);

  if (!state || !input || !output) {
    fprintf(stderr, "error: [REAL] wrap_floor: null argument\n");
    return -1;
  }
  if (num_elements <= 0) {
    return 0;
  }

  if (floor_is_integer(data_type)) {
    if (input == output) {
      return 0;
    }
    size_t bytes = static_cast<size_t>(num_elements) *
                   static_cast<size_t>(hipdnn_ep_datatype_size(data_type));
    hipError_t err = hipMemcpyAsync(output, input, bytes,
                                    hipMemcpyDeviceToDevice,
                                    static_cast<hipStream_t>(
                                        hipdnn_ep_state_get_stream(state)));
    if (err != hipSuccess) {
      fprintf(stderr,
              "error: [REAL] wrap_floor integer copy failed: %s (n=%lld)\n",
              hipGetErrorString(err), (long long)num_elements);
      return -1;
    }
    return 0;
  }

  int hip_dtype = floor_hipdnn_to_hip_dtype(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr,
            "error: [REAL] wrap_floor: unsupported data_type=%s(%lld) "
            "(supported: f16, f32, integer types)\n",
            hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_floor: num=%lld, data_type=%s -> hip_elementwise_floor\n",
      (long long)num_elements, hipdnn_ep_datatype_name(data_type));
  return hip_elementwise_floor(stream, input, output, num_elements, hip_dtype);
}
