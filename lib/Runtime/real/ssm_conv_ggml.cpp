/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runtime wrapper of hip.ssm_conv_ggml_cache: the extents checked, then the
// convolution kernel on the session's stream.

#include "../hipdnn_ep_runtime.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

int wrap_ssm_conv_ggml_cache(RuntimeState *state, const float *x,
                             const float *weights, const float *conv_state,
                             float *output, float *new_state,
                             const int32_t *window, int64_t tokens,
                             int64_t channels, int64_t kernel,
                             int64_t activation, const float *bias,
                             int64_t state_rows) {
  // main_graph drops this return value, so a nonzero status must also land in
  // the device error flag that inference_compute reads after the stream sync.
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || tokens < 0 || channels <= 0 || kernel < 2 ||
      (activation != 0 && activation != 1)) {
    std::fprintf(stderr, "wrap_ssm_conv_ggml_cache: invalid dimensions\n");
    return finish(-1);
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!x || !weights || !conv_state || !output || !new_state || !stream) {
    std::fprintf(stderr, "wrap_ssm_conv_ggml_cache: null tensor or stream\n");
    return finish(-1);
  }
  // Rows of a cache the step does not write keep their values where the new
  // state is another buffer.
  if (window && new_state != conv_state &&
      hipMemcpyAsync(new_state, conv_state,
                     static_cast<size_t>(state_rows * channels) * sizeof(float),
                     hipMemcpyDeviceToDevice,
                     static_cast<hipStream_t>(stream)) != hipSuccess) {
    std::fprintf(stderr, "wrap_ssm_conv_ggml_cache: copy failed\n");
    return finish(-1);
  }
  return finish(hip_ssm_conv_ggml_cache_f32(
      stream, x, weights, conv_state, output, new_state, tokens, channels,
      kernel, static_cast<int>(activation), bias, window, state_rows));
}
