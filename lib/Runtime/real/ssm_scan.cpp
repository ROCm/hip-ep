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

int wrap_ssm_scan(RuntimeState *state, const float *states, const float *x,
                  const float *dt, const float *a, const float *b,
                  const float *c, const int32_t *ids, float *output,
                  int64_t state_rows, int64_t sequence_count,
                  int64_t token_count, int64_t head_count, int64_t head_width,
                  int64_t group_count, int64_t state_width) {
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
  return finish(hip_ssm_scan_f32(
      stream, states, x, dt, a, b, c, ids, output, state_rows, sequence_count,
      token_count, head_count, head_width, group_count, state_width, flag));
}
