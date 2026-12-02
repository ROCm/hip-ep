/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runtime wrappers of hip.gated_delta_net_ggml and its cache form: the
// extents checked, then the gated delta rule kernel (GGML's form) on the
// session's stream.

#include "../hipdnn_ep_runtime.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

int wrap_gated_delta_net_ggml(RuntimeState *state, const float *query,
                              const float *key, const float *value,
                              const float *gate, const float *beta,
                              const float *initial_state, float *output,
                              int64_t batch, int64_t seq_len,
                              int64_t num_heads_qk, int64_t num_heads_v,
                              int64_t head_size, int64_t snapshots) {
  // main_graph drops this return value, so a nonzero status must also land in
  // the device error flag that inference_compute reads after the stream sync.
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || batch < 0 || seq_len < 0) {
    std::fprintf(stderr, "wrap_gated_delta_net_ggml: invalid dimensions\n");
    return finish(-1);
  }
  if (batch == 0 || seq_len == 0)
    return 0;
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!stream) {
    std::fprintf(stderr, "wrap_gated_delta_net_ggml: no stream\n");
    return finish(-1);
  }
  return finish(hip_gated_delta_net_ggml(
      stream, query, key, value, gate, beta, initial_state, output, nullptr, 0,
      batch, seq_len, num_heads_qk, num_heads_v, head_size, snapshots));
}

int wrap_gated_delta_net_ggml_cache(
    RuntimeState *state, const float *query, const float *key,
    const float *value, const float *gate, const float *beta,
    const float *initial_state, const float *cache, float *output,
    float *cache_out, int64_t batch, int64_t seq_len, int64_t num_heads_qk,
    int64_t num_heads_v, int64_t head_size, int64_t snapshots,
    int64_t first_element, int64_t slot_stride, int64_t cache_elements) {
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || !cache_out || batch < 0 || seq_len < 0 || first_element < 0 ||
      slot_stride < 0 || cache_elements <= 0) {
    std::fprintf(stderr,
                 "wrap_gated_delta_net_ggml_cache: invalid dimensions\n");
    return finish(-1);
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!stream) {
    std::fprintf(stderr, "wrap_gated_delta_net_ggml_cache: no stream\n");
    return finish(-1);
  }
  // The cache as it was, unless the update is written where it is.
  if (cache && cache != cache_out &&
      hipMemcpyAsync(cache_out, cache,
                     static_cast<size_t>(cache_elements) * sizeof(float),
                     hipMemcpyDeviceToDevice,
                     static_cast<hipStream_t>(stream)) != hipSuccess) {
    std::fprintf(stderr, "wrap_gated_delta_net_ggml_cache: copy failed\n");
    return finish(-1);
  }
  if (batch == 0 || seq_len == 0)
    return 0;
  return finish(hip_gated_delta_net_ggml(
      stream, query, key, value, gate, beta, initial_state, output,
      cache_out + first_element, slot_stride, batch, seq_len, num_heads_qk,
      num_heads_v, head_size, snapshots));
}
