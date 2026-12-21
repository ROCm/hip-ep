/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GroupNorm with a fused epilogue:
//   y = act(gamma * (x - mean) / sqrt(var + epsilon) + beta + residual)
// Mean/var are per (N, group). act is none, SiLU, ReLU or LeakyReLU(alpha).

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"
#include "runtime_types.h"

#include <cstdio>
#include <string>

static int hipdnn_ep_to_hip_dtype_group_norm(int64_t data_type) {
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

HIPDNN_EP_RT_EXPORT int wrap_group_norm(RuntimeState *state, void *input,
                                        void *scale, void *bias, void *residual,
                                        void *output, int64_t n, int64_t c,
                                        int64_t spatial, int64_t groups,
                                        int64_t channels_last,
                                        int64_t activation, int64_t data_type,
                                        float alpha, float epsilon) {
  OP_PROFILE(
      "groupnorm",
      [&] {
        char b[128];
        snprintf(b, sizeof(b), "%lldx%lldx%lld g=%lld act=%lld%s", (long long)n,
                 (long long)c, (long long)spatial, (long long)groups,
                 (long long)activation, residual ? " +res" : "");
        return std::string(b);
      },
      state);

  if (!state || !input || !scale || !bias || !output) {
    fprintf(stderr, "error: [REAL] wrap_group_norm: null required arg\n");
    return -1;
  }
  if (n <= 0 || c <= 0 || spatial <= 0) {
    RUNTIME_DEBUG_LOG(
        "[REAL] wrap_group_norm: empty shape n=%lld c=%lld spatial=%lld\n",
        (long long)n, (long long)c, (long long)spatial);
    return 0;
  }
  if (groups <= 0 || c % groups != 0 ||
      (channels_last != 0 && channels_last != 1) ||
      activation < HIP_GROUP_NORM_ACT_NONE ||
      activation > HIP_GROUP_NORM_ACT_LEAKY_RELU) {
    fprintf(
        stderr,
        "error: [REAL] wrap_group_norm: invalid groups=%lld channels_last=%lld "
        "activation=%lld c=%lld\n",
        (long long)groups, (long long)channels_last, (long long)activation,
        (long long)c);
    return -1;
  }

  int hip_dtype = hipdnn_ep_to_hip_dtype_group_norm(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr,
            "error: [REAL] wrap_group_norm: unsupported data_type=%lld\n",
            (long long)data_type);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_group_norm: n=%lld c=%lld spatial=%lld groups=%lld "
      "channels_last=%lld activation=%lld alpha=%f residual=%d dtype=%lld "
      "eps=%e\n",
      (long long)n, (long long)c, (long long)spatial, (long long)groups,
      (long long)channels_last, (long long)activation, (double)alpha,
      residual ? 1 : 0, (long long)data_type, (double)epsilon);

  // A failed workspace grow is not fatal: the kernel falls back to its
  // one-block-per-group path.
  void *workspace = nullptr;
  size_t workspace_bytes = hip_group_norm_workspace_bytes(
      n, c, spatial, groups, static_cast<int>(channels_last), hip_dtype);
  if (workspace_bytes > 0 &&
      hipdnn_ep_state_ensure_workspace(state, workspace_bytes) == 0)
    workspace = hipdnn_ep_state_get_workspace(state);
  else
    workspace_bytes = 0;

  return hip_group_norm_ex(stream, input, scale, bias, residual, output, n, c,
                           spatial, groups, static_cast<int>(channels_last),
                           static_cast<int>(activation), alpha, epsilon,
                           workspace, workspace_bytes, hip_dtype);
}

static int qdq_storage_dtype_group_norm(int64_t data_type) {
  switch (data_type) {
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

HIPDNN_EP_RT_EXPORT int
wrap_group_norm_qdq(RuntimeState *state, void *input, void *scale, void *bias,
                    void *output, int64_t n, int64_t c, int64_t spatial,
                    int64_t groups, int64_t channels_last, int64_t activation,
                    int64_t data_type, float epsilon, float input_scale,
                    int64_t input_zp, float output_scale, int64_t output_zp) {
  OP_PROFILE(
      "groupnorm",
      [&] {
        char b[112];
        snprintf(b, sizeof(b), "%lldx%lldx%lld g=%lld qdq:%s", (long long)n,
                 (long long)c, (long long)spatial, (long long)groups,
                 hipdnn_ep_datatype_name(data_type));
        return std::string(b);
      },
      state);

  // The buffers of an empty tensor may be null, so the arguments that do not
  // depend on the data are checked first and an empty tensor returns before
  // the data pointers are looked at.
  if (!state) {
    fprintf(stderr, "error: [REAL] wrap_group_norm_qdq: null state\n");
    return -1;
  }
  const bool empty = n <= 0 || c <= 0 || spatial <= 0;
  if (groups <= 0 || (c > 0 && c % groups != 0) ||
      (channels_last != 0 && channels_last != 1) ||
      (activation != 0 && activation != 1)) {
    fprintf(stderr,
            "error: [REAL] wrap_group_norm_qdq: invalid groups=%lld "
            "channels_last=%lld activation=%lld c=%lld\n",
            (long long)groups, (long long)channels_last, (long long)activation,
            (long long)c);
    return -1;
  }
  int hip_dtype = qdq_storage_dtype_group_norm(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr,
            "error: [REAL] wrap_group_norm_qdq: unsupported data_type=%lld "
            "(%s)\n",
            (long long)data_type, hipdnn_ep_datatype_name(data_type));
    return -1;
  }
  if (c > 0 && (!scale || !bias)) {
    fprintf(stderr, "error: [REAL] wrap_group_norm_qdq: null scale or bias\n");
    return -1;
  }
  if (empty)
    return 0;
  if (!input || !output) {
    fprintf(stderr,
            "error: [REAL] wrap_group_norm_qdq: null input or output\n");
    return -1;
  }

  // As in wrap_group_norm: without the workspace the kernel takes its
  // one-block-per-group path.
  void *workspace = nullptr;
  size_t workspace_bytes = hip_group_norm_workspace_bytes(
      n, c, spatial, groups, static_cast<int>(channels_last), hip_dtype);
  if (workspace_bytes > 0 &&
      hipdnn_ep_state_ensure_workspace(state, workspace_bytes) == 0)
    workspace = hipdnn_ep_state_get_workspace(state);
  else
    workspace_bytes = 0;

  hip_qdq_io_t io = {input_scale, static_cast<int32_t>(input_zp), output_scale,
                     static_cast<int32_t>(output_zp)};
  return hip_group_norm_qdq(hipdnn_ep_state_get_stream(state), input, scale,
                            bias, output, n, c, spatial, groups,
                            static_cast<int>(channels_last),
                            static_cast<int>(activation), epsilon, workspace,
                            workspace_bytes, hip_dtype, &io);
}
