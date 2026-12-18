/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <cmath>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <string>

namespace {

int captureStatus(hipStream_t stream, void *error, int status) {
  if (status != 0)
    (void)hipMemsetAsync(error, 0xff, sizeof(int), stream);
  return status;
}

} // namespace

extern "C" int wrap_varlen_causal_conv_updates(
    RuntimeState *state, const void *input, const void *weight,
    const int32_t *cu, const void *bias, const void *past,
    const int32_t *counts, void *output, void *present, void *updates,
    int64_t tokens, int64_t cuCount, int64_t batch, int64_t countBatch,
    int64_t outputTokens, int64_t presentBatch, int64_t updateBatch,
    int64_t channels, int64_t capacity) {
  auto stream =
      state ? static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state))
            : nullptr;
  auto *error =
      state ? hipdnn_ep_state_get_error_flag_device_ptr(state) : nullptr;
  if (!stream || !error)
    return -1;
  if (!input || !weight || !cu || !bias || !past || !counts || !output ||
      !present || !updates || tokens <= 0 || tokens > INT32_MAX || batch <= 0 ||
      batch > 65535 || cuCount != batch + 1 || countBatch != batch ||
      outputTokens != tokens || presentBatch != batch || updateBatch != batch ||
      channels <= 0 || channels > INT32_MAX / 4 || capacity <= 0 ||
      capacity > 7)
    return captureStatus(stream, error, -1);
  return captureStatus(stream, error,
                       hip_varlen_causal_conv_updates(
                           stream, input, weight, cu, bias, past, counts,
                           output, present, updates, static_cast<int>(tokens),
                           static_cast<int>(batch), static_cast<int>(channels),
                           static_cast<int>(capacity), error));
}

extern "C" int wrap_varlen_gated_delta_net_updates(
    RuntimeState *state, const void *qkv, const int32_t *cu, const float *decay,
    const float *beta, const float *past, const float *aLog,
    const float *dtBias, const int32_t *counts, const int32_t *activity,
    void *output, float *present, float *updates, int64_t tokens,
    int64_t cuCount, int64_t decayTokens, int64_t betaTokens, int64_t batch,
    int64_t countBatch, int64_t activityCount, int64_t outputTokens,
    int64_t presentBatch, int64_t updateBatch, int64_t keyHeads,
    int64_t valueHeads, int64_t capacity, float scale) {
  auto stream =
      state ? static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state))
            : nullptr;
  auto *error =
      state ? hipdnn_ep_state_get_error_flag_device_ptr(state) : nullptr;
  if (!stream || !error)
    return -1;
  if (!qkv || !cu || !decay || !beta || !past || !aLog || !dtBias || !counts ||
      !activity || !output || !present || !updates || tokens <= 0 ||
      tokens > INT32_MAX || batch <= 0 || batch > 65535 ||
      cuCount != batch + 1 || decayTokens != tokens || betaTokens != tokens ||
      outputTokens != tokens || countBatch != batch || presentBatch != batch ||
      updateBatch != batch || activityCount != 1 || keyHeads <= 0 ||
      valueHeads < keyHeads || valueHeads > 65535 ||
      valueHeads % keyHeads != 0 || capacity <= 0 || capacity > 7 ||
      !std::isfinite(scale) || scale <= 0)
    return captureStatus(stream, error, -1);
  return captureStatus(stream, error,
                       hip_varlen_gated_delta_net_updates(
                           stream, qkv, cu, decay, beta, past, aLog, dtBias,
                           counts, activity, output, present, updates,
                           static_cast<int>(tokens), static_cast<int>(batch),
                           static_cast<int>(keyHeads),
                           static_cast<int>(valueHeads),
                           static_cast<int>(capacity), scale, error));
}

extern "C" int wrap_gated_delta_net_state_replay(
    RuntimeState *state, const float *source, const float *capsule,
    const float *destination, const int64_t *metadata, float *output,
    int64_t source_count, int64_t capsule_count, int64_t destination_count,
    int64_t output_count) {
  auto *stream = state ? hipdnn_ep_state_get_stream(state) : nullptr;
  auto *error =
      state ? hipdnn_ep_state_get_error_flag_device_ptr(state) : nullptr;
  if (!stream || !error)
    return -1;
  if (destination_count == output_count &&
      hip_gated_delta_net_state_replay(stream, source, capsule, destination,
                                       output, metadata, source_count,
                                       capsule_count, output_count, error) == 0)
    return 0;
  (void)hipMemsetAsync(error, 0xff, sizeof(int),
                       static_cast<hipStream_t>(stream));
  return -1;
}

int wrap_gated_delta_net(
    RuntimeState *state, const void *qkv, const void *decay, const void *beta,
    const void *cumulative_sequence_length, const float *initial_state,
    const float *a_log, const float *dt_bias, void *output, float *final_state,
    int64_t total_tokens, int64_t batch, int64_t num_heads_qk,
    int64_t num_heads_v, int64_t head_size_qk, int64_t head_size_v, float scale,
    int64_t element_size_bytes, int64_t gate_f16, int64_t gate_stride) {
  if (!state || !qkv || !decay || !beta || !initial_state || !a_log ||
      !dt_bias || !output || !final_state) {
    fprintf(stderr, "error: wrap_gated_delta_net: null required argument\n");
    return -1;
  }
  if (element_size_bytes != 2 && element_size_bytes != 4) {
    fprintf(
        stderr,
        "error: wrap_gated_delta_net: unsupported element_size %lld (expect 2 "
        "for fp16 or 4 for fp32)\n",
        (long long)element_size_bytes);
    return -1;
  }
  if (batch < 1 || total_tokens < 1 || head_size_qk < 1) {
    fprintf(stderr,
            "error: wrap_gated_delta_net: invalid shape tokens=%lld batch=%lld "
            "dk=%lld\n",
            (long long)total_tokens, (long long)batch, (long long)head_size_qk);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  if (!stream) {
    fprintf(stderr, "error: wrap_gated_delta_net: null stream\n");
    return -1;
  }
  if (scale == 0.0f) {
    scale = 1.0f / std::sqrt(static_cast<float>(head_size_qk));
  }

  OP_PROFILE(
      "gated_delta_net",
      [&] {
        char b[80];
        snprintf(b, sizeof(b), "t=%lld,b=%lld,hqk=%lld,hv=%lld,dk=%lld,dv=%lld",
                 (long long)total_tokens, (long long)batch,
                 (long long)num_heads_qk, (long long)num_heads_v,
                 (long long)head_size_qk, (long long)head_size_v);
        return std::string(b);
      },
      state);

  RUNTIME_DEBUG_LOG("[REAL] wrap_gated_delta_net: T=%lld B=%lld Hqk=%lld "
                    "Hv=%lld dk=%lld dv=%lld scale=%f elem=%lld ragged=%d\n",
                    (long long)total_tokens, (long long)batch,
                    (long long)num_heads_qk, (long long)num_heads_v,
                    (long long)head_size_qk, (long long)head_size_v,
                    (double)scale, (long long)element_size_bytes,
                    cumulative_sequence_length != nullptr);

  // f16 gates: a prefill may need f32 copies for the chunked kernel, staged
  // in the shared workspace.
  void *gate_scratch = nullptr;
  if (gate_f16) {
    const size_t bytes =
        static_cast<size_t>(2 * total_tokens * num_heads_v) * sizeof(float);
    if (total_tokens > 1 &&
        hipdnn_ep_state_ensure_workspace(state, bytes) == 0) {
      gate_scratch = hipdnn_ep_state_get_workspace(state);
    }
  }
  int rc = hip_gated_delta_net(
      stream, qkv, decay, beta, cumulative_sequence_length, initial_state,
      a_log, dt_bias, output, final_state, total_tokens, batch, num_heads_qk,
      num_heads_v, head_size_qk, head_size_v, scale,
      static_cast<int>(element_size_bytes), gate_f16 ? 1 : 0, gate_stride,
      gate_scratch);
  if (rc != 0) {
    fprintf(stderr,
            "error: wrap_gated_delta_net: hip_gated_delta_net failed (%d)\n",
            rc);
    return -1;
  }
  return 0;
}
