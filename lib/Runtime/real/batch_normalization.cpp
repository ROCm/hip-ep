/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// BatchNormalization (inference):
//   y = scale * (x - mean) / sqrt(var + epsilon) + B
// Mean and variance are the supplied per-channel vectors.

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"
#include "runtime_types.h"

#include <cstdio>
#include <string>

static int hipdnn_ep_to_hip_dtype_batch_norm(int64_t data_type) {
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_FLOAT:
    return HIP_DTYPE_FLOAT32;
  case HIPDNN_EP_DATATYPE_HALF:
    return HIP_DTYPE_FLOAT16;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return HIP_DTYPE_BFLOAT16;
  case HIPDNN_EP_DATATYPE_DOUBLE:
    return HIP_DTYPE_FLOAT64;
  default:
    return -1;
  }
}

HIPDNN_EP_RT_EXPORT int
wrap_batch_normalization(RuntimeState *state, void *input, void *scale,
                         void *bias, void *mean, void *variance, void *output,
                         int64_t n, int64_t c, int64_t spatial,
                         int64_t data_type, float epsilon) {
  OP_PROFILE(
      "batchnorm",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "%lldx%lldx%lld", (long long)n, (long long)c,
                 (long long)spatial);
        return std::string(b);
      },
      state);

  if (!state || !input || !scale || !bias || !mean || !variance || !output) {
    fprintf(stderr,
            "error: [REAL] wrap_batch_normalization: null required arg\n");
    return -1;
  }
  if (n <= 0 || c <= 0 || spatial <= 0) {
    RUNTIME_DEBUG_LOG(
        "[REAL] wrap_batch_normalization: empty shape n=%lld c=%lld "
        "spatial=%lld\n",
        (long long)n, (long long)c, (long long)spatial);
    return 0;
  }

  int hip_dtype = hipdnn_ep_to_hip_dtype_batch_norm(data_type);
  if (hip_dtype < 0) {
    fprintf(
        stderr,
        "error: [REAL] wrap_batch_normalization: unsupported data_type=%lld\n",
        (long long)data_type);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_batch_normalization: n=%lld c=%lld spatial=%lld "
      "dtype=%lld eps=%e\n",
      (long long)n, (long long)c, (long long)spatial, (long long)data_type,
      (double)epsilon);

  return hip_batch_norm(stream, input, scale, bias, mean, variance, output, n,
                        c, spatial, epsilon, hip_dtype);
}

HIPDNN_EP_RT_EXPORT int wrap_batch_normalization_qdq(
    RuntimeState *state, void *input, void *scale, void *bias, void *mean,
    void *variance, void *output, int64_t n, int64_t c, int64_t spatial,
    int64_t data_type, float epsilon, float input_scale, int64_t input_zp,
    float output_scale, int64_t output_zp) {
  OP_PROFILE(
      "batchnorm",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "%lldx%lldx%lld qdq:%s", (long long)n,
                 (long long)c, (long long)spatial,
                 hipdnn_ep_datatype_name(data_type));
        return std::string(b);
      },
      state);

  // The buffers of an empty tensor may be null, so the arguments that do not
  // depend on the data are checked first and an empty tensor returns before
  // the data pointers are looked at.
  if (!state) {
    fprintf(stderr, "error: [REAL] wrap_batch_normalization_qdq: null state\n");
    return -1;
  }

  int hip_dtype = -1;
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_INT8:
    hip_dtype = HIP_DTYPE_INT8;
    break;
  case HIPDNN_EP_DATATYPE_UINT8:
    hip_dtype = HIP_DTYPE_UINT8;
    break;
  case HIPDNN_EP_DATATYPE_INT16:
    hip_dtype = HIP_DTYPE_INT16;
    break;
  case HIPDNN_EP_DATATYPE_UINT16:
    hip_dtype = HIP_DTYPE_UINT16;
    break;
  default:
    fprintf(stderr,
            "error: [REAL] wrap_batch_normalization_qdq: unsupported "
            "data_type=%lld (%s)\n",
            (long long)data_type, hipdnn_ep_datatype_name(data_type));
    return -1;
  }
  if (c > 0 && (!scale || !bias || !mean || !variance)) {
    fprintf(stderr, "error: [REAL] wrap_batch_normalization_qdq: null scale, "
                    "bias, mean or variance\n");
    return -1;
  }
  if (n <= 0 || c <= 0 || spatial <= 0)
    return 0;
  if (!input || !output) {
    fprintf(
        stderr,
        "error: [REAL] wrap_batch_normalization_qdq: null input or output\n");
    return -1;
  }
  hip_qdq_io_t io = {input_scale, static_cast<int32_t>(input_zp), output_scale,
                     static_cast<int32_t>(output_zp)};
  return hip_batch_norm_qdq(hipdnn_ep_state_get_stream(state), input, scale,
                            bias, mean, variance, output, n, c, spatial,
                            epsilon, hip_dtype, &io);
}
