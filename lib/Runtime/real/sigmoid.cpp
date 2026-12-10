/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Sigmoid: y = 1 / (1 + exp(-x)) (element-wise).
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <cstdio>

static int sigmoid_hipdnn_to_hip_dtype(int64_t hipdnn_type) {
  switch (hipdnn_type) {
  case HIPDNN_EP_DATATYPE_HALF:
    return HIP_DTYPE_FLOAT16;
  case HIPDNN_EP_DATATYPE_FLOAT:
    return HIP_DTYPE_FLOAT32;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return HIP_DTYPE_BFLOAT16;
  default:
    return -1;
  }
}

int wrap_sigmoid(RuntimeState *state, void *input, void *output,
                 int64_t num_elements, int64_t data_type) {
  OP_PROFILE(
      "sigmoid",
      [&] {
        char b[48];
        snprintf(b, sizeof(b), "%lld:%s", (long long)num_elements,
                 hipdnn_ep_datatype_name(data_type));
        return std::string(b);
      },
      state);

  if (!state || !input || !output) {
    fprintf(stderr, "error: [REAL] wrap_sigmoid: null argument\n");
    return -1;
  }
  if (num_elements <= 0) {
    return 0;
  }

  int hip_dtype = sigmoid_hipdnn_to_hip_dtype(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr,
            "error: [REAL] wrap_sigmoid: unsupported data_type=%s(%lld) "
            "(supported: f16, f32, bf16)\n",
            hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  RUNTIME_DEBUG_LOG("[REAL] wrap_sigmoid: num=%lld, data_type=%s -> "
                    "hip_elementwise_sigmoid\n",
                    (long long)num_elements,
                    hipdnn_ep_datatype_name(data_type));
  return hip_elementwise_sigmoid(stream, input, output, num_elements,
                                 hip_dtype);
}
