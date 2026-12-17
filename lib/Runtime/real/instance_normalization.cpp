/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// InstanceNormalization: y = scale * (x - mean) / sqrt(var + epsilon) + B
// Mean/var are computed per (N, C) over the spatial axes.

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"
#include "runtime_types.h"

#include <cstdio>
#include <string>

static int hipdnn_ep_to_hip_dtype_instance_norm(int64_t data_type) {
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
wrap_instance_normalization(RuntimeState *state, void *input, void *scale,
                            void *bias, void *output, int64_t n, int64_t c,
                            int64_t spatial, int64_t data_type, float epsilon) {
  OP_PROFILE(
      "instancenorm",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "%lldx%lldx%lld", (long long)n, (long long)c,
                 (long long)spatial);
        return std::string(b);
      },
      state);

  if (!state || !input || !scale || !bias || !output) {
    fprintf(stderr,
            "error: [REAL] wrap_instance_normalization: null required arg\n");
    return -1;
  }
  if (n <= 0 || c <= 0 || spatial <= 0) {
    RUNTIME_DEBUG_LOG(
        "[REAL] wrap_instance_normalization: empty shape n=%lld c=%lld "
        "spatial=%lld\n",
        (long long)n, (long long)c, (long long)spatial);
    return 0;
  }

  int hip_dtype = hipdnn_ep_to_hip_dtype_instance_norm(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr,
            "error: [REAL] wrap_instance_normalization: unsupported "
            "data_type=%lld\n",
            (long long)data_type);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_instance_normalization: n=%lld c=%lld spatial=%lld "
      "dtype=%lld eps=%e\n",
      (long long)n, (long long)c, (long long)spatial, (long long)data_type,
      (double)epsilon);

  // InstanceNorm is GroupNorm with one channel per group. Rows large enough
  // for GroupNorm's split reduction take it, so a small N * C still fills the
  // device; the others keep the one-block-per-row kernel.
  size_t workspace_bytes = hip_group_norm_workspace_bytes(
      n, c, spatial, /*groups=*/c, /*channels_last=*/0, hip_dtype);
  if (workspace_bytes > 0 &&
      hipdnn_ep_state_ensure_workspace(state, workspace_bytes) == 0) {
    return hip_group_norm(stream, input, scale, bias, output, n, c, spatial,
                          /*groups=*/c, /*channels_last=*/0, /*activation=*/0,
                          epsilon, hipdnn_ep_state_get_workspace(state),
                          workspace_bytes, hip_dtype);
  }
  return hip_instance_norm(stream, input, scale, bias, output, n, c, spatial,
                           epsilon, hip_dtype);
}

HIPDNN_EP_RT_EXPORT int wrap_instance_normalization_qdq(
    RuntimeState *state, void *input, void *scale, void *bias, void *output,
    int64_t n, int64_t c, int64_t spatial, int64_t data_type, float epsilon,
    float input_scale, int64_t input_zp, float output_scale,
    int64_t output_zp) {
  OP_PROFILE(
      "instancenorm",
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
    fprintf(stderr,
            "error: [REAL] wrap_instance_normalization_qdq: null state\n");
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
            "error: [REAL] wrap_instance_normalization_qdq: unsupported "
            "data_type=%lld (%s)\n",
            (long long)data_type, hipdnn_ep_datatype_name(data_type));
    return -1;
  }
  if (c > 0 && (!scale || !bias)) {
    fprintf(
        stderr,
        "error: [REAL] wrap_instance_normalization_qdq: null scale or bias\n");
    return -1;
  }
  if (n <= 0 || c <= 0 || spatial <= 0)
    return 0;
  if (!input || !output) {
    fprintf(stderr, "error: [REAL] wrap_instance_normalization_qdq: null input "
                    "or output\n");
    return -1;
  }

  hip_qdq_io_t io = {input_scale, static_cast<int32_t>(input_zp), output_scale,
                     static_cast<int32_t>(output_zp)};
  void *stream = hipdnn_ep_state_get_stream(state);
  // As in wrap_instance_normalization: rows large enough for GroupNorm's
  // split reduction take it with one channel per group.
  size_t workspace_bytes = hip_group_norm_workspace_bytes(
      n, c, spatial, /*groups=*/c, /*channels_last=*/0, hip_dtype);
  if (workspace_bytes > 0 &&
      hipdnn_ep_state_ensure_workspace(state, workspace_bytes) == 0) {
    return hip_group_norm_qdq(stream, input, scale, bias, output, n, c, spatial,
                              /*groups=*/c, /*channels_last=*/0,
                              /*activation=*/0, epsilon,
                              hipdnn_ep_state_get_workspace(state),
                              workspace_bytes, hip_dtype, &io);
  }
  return hip_instance_norm_qdq(stream, input, scale, bias, output, n, c,
                               spatial, epsilon, hip_dtype, &io);
}
