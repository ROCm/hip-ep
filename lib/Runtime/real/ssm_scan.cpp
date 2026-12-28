/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runtime wrapper of hip.ssm_scan: the selective state-space scan kernel on
// the session's stream, an id out of range reported through the run's error
// flag.

#include "../hipdnn_ep_runtime.h"
#include "hip_custom_kernels.h"

#include <cstdint>
#include <cstdio>

int wrap_ssm_scan(RuntimeState *state, const float *states, const float *dt,
                  const float *a, const int32_t *ids, float *output,
                  int64_t state_rows, int64_t sequence_count,
                  int64_t token_count, int64_t head_count, int64_t head_width,
                  int64_t group_count, int64_t state_width, const float *x,
                  int64_t x_sequence_stride, int64_t x_token_stride,
                  const float *b, int64_t b_sequence_stride,
                  int64_t b_token_stride, const float *c,
                  int64_t c_sequence_stride, int64_t c_token_stride,
                  const float *skip, const float *dt_bias,
                  float *final_states) {
  // main_graph drops this return value, so a nonzero status must also land in
  // the device error flag that inference_compute reads after the stream sync.
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || sequence_count < 0 || token_count < 0) {
    std::fprintf(stderr, "wrap_ssm_scan: invalid dimensions\n");
    return finish(-1);
  }
  if (sequence_count == 0)
    return 0;
  void *stream = hipdnn_ep_state_get_stream(state);
  void *flag = hipdnn_ep_state_get_error_flag_device_ptr(state);
  if (!stream || !flag) {
    std::fprintf(stderr, "wrap_ssm_scan: no stream\n");
    return finish(-1);
  }
  const int64_t strides[6] = {x_sequence_stride, x_token_stride,
                              b_sequence_stride, b_token_stride,
                              c_sequence_stride, c_token_stride};
  return finish(hip_ssm_scan_strided_f32(
      stream, states, x, dt, a, b, c, ids, skip, dt_bias, output, final_states,
      strides, state_rows, sequence_count, token_count, head_count, head_width,
      group_count, state_width, flag));
}
