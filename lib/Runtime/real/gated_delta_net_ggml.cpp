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

namespace {

/// The session workspace a prompt's chunked recurrence prepares its chunks
/// in, or null (the kernel then prepares nothing apart).
void *chunkWorkspace(RuntimeState *state, int64_t batch, int64_t seq_len,
                     int64_t num_heads_v, int64_t head_size) {
  const size_t bytes = hip_gated_delta_net_ggml_workspace_bytes(
      batch, seq_len, num_heads_v, head_size);
  if (bytes == 0 || hipdnn_ep_state_ensure_workspace(state, bytes) != 0)
    return nullptr;
  return hipdnn_ep_state_get_workspace(state);
}

/// A replay's pending tokens, when there are any (pending_counts given).
struct Replay {
  hip_gated_delta_net_ggml_replay_t replay{};
  bool given = false;
  Replay(const float *keys, const float *values, const float *gates,
         const int32_t *counts, int64_t pending, int64_t keep)
      : given(counts != nullptr) {
    replay.keys = keys;
    replay.values = values;
    replay.gates = gates;
    replay.counts = counts;
    replay.pending = pending;
    replay.keep = keep != 0;
  }
  const hip_gated_delta_net_ggml_replay_t *get() const {
    return given ? &replay : nullptr;
  }
};

} // namespace

int wrap_gated_delta_net_ggml(
    RuntimeState *state, const float *query, const float *key,
    const float *value, const float *gate, const float *beta,
    const float *initial_state, float *output, const float *pending_keys,
    const float *pending_values, const float *pending_gates,
    const int32_t *pending_counts, int64_t batch, int64_t seq_len,
    int64_t num_heads_qk, int64_t num_heads_v, int64_t head_size,
    int64_t snapshots, int64_t pending, int64_t keep) {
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
      batch, seq_len, num_heads_qk, num_heads_v, head_size, snapshots,
      chunkWorkspace(state, batch, seq_len, num_heads_v, head_size),
      Replay(pending_keys, pending_values, pending_gates, pending_counts,
             pending, keep)
          .get()));
}

int wrap_gated_delta_net_ggml_cache(
    RuntimeState *state, const float *query, const float *key,
    const float *value, const float *gate, const float *beta,
    const float *initial_state, const float *cache, float *output,
    float *cache_out, const float *pending_keys, const float *pending_values,
    const float *pending_gates, const int32_t *pending_counts, int64_t batch,
    int64_t seq_len, int64_t num_heads_qk, int64_t num_heads_v,
    int64_t head_size, int64_t snapshots, int64_t first_element,
    int64_t slot_stride, int64_t cache_elements, int64_t pending,
    int64_t keep) {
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
      num_heads_v, head_size, snapshots,
      chunkWorkspace(state, batch, seq_len, num_heads_v, head_size),
      Replay(pending_keys, pending_values, pending_gates, pending_counts,
             pending, keep)
          .get()));
}

int wrap_gated_delta_net_ggml_packed(
    RuntimeState *state, const float *qkv, const float *alpha,
    const float *beta, const float *dt_bias, const float *a,
    const float *rule_state, float *output, float *new_state,
    const float *pending_keys, const float *pending_values,
    const float *pending_gates, const int32_t *pending_counts, float *step_keys,
    float *step_values, float *step_gates, float *step_betas, int64_t tokens,
    int64_t heads_qk, int64_t heads_v, int64_t head_size, float norm_epsilon,
    int64_t pending, int64_t keep) {
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || tokens < 0 || heads_qk <= 0 || heads_v <= 0 || head_size <= 0) {
    std::fprintf(stderr, "wrap_gated_delta_net_ggml_packed: invalid "
                         "dimensions\n");
    return finish(-1);
  }
  if (tokens == 0)
    return 0;
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!qkv || !alpha || !beta || !dt_bias || !a || !rule_state || !output ||
      !new_state || !stream) {
    std::fprintf(stderr,
                 "wrap_gated_delta_net_ggml_packed: null tensor or stream\n");
    return finish(-1);
  }
  // The step's inputs, when they are asked for (all four or none).
  hip_gated_delta_net_ggml_inputs_t inputs{step_keys, step_values, step_gates,
                                           step_betas};
  return finish(hip_gated_delta_net_ggml_packed(
      stream, qkv, alpha, beta, dt_bias, a, rule_state, output, new_state,
      tokens, heads_qk, heads_v, head_size, norm_epsilon,
      chunkWorkspace(state, 1, tokens, heads_v, head_size),
      Replay(pending_keys, pending_values, pending_gates, pending_counts,
             pending, keep)
          .get(),
      step_keys ? &inputs : nullptr));
}
