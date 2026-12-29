/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../runtime_state_internal.h"
#include "hip_custom_kernels.h"

#include <cstdio>
#include <string>

int wrap_packed_sparse_attention_indexer(
    RuntimeState *state, const void *query, const void *key,
    const void *query_norm_weight, const void *key_norm_weight,
    const void *cos_cache, const void *sin_cache,
    const void *cumulative_sequence_lengths, const void *past_sequence_lengths,
    const void *past_key_state, const void *past_kv_buffer,
    const void *past_state_lengths, void *selected_indices,
    void *selected_counts, void *present_key_state, void *present_kv_buffer,
    void *present_state_lengths, int64_t tokens, int64_t batch,
    int64_t num_heads, int64_t head_size, int64_t packed_key,
    int64_t rotary_width, int64_t rotary_rows, int64_t rotary_batched,
    int64_t cos_batch, int64_t sin_batch, int64_t sin_rows, int64_t cu_len,
    int64_t past_lengths_len, int64_t state_capacity, int64_t present_batch,
    int64_t present_capacity, int64_t buffer_batch,
    int64_t present_buffer_batch, int64_t lengths_batch,
    int64_t present_lengths_batch, int64_t compress_ratio, int64_t token_budget,
    int64_t element_size_bytes, float epsilon, float scale) {
  // Per-request tensors are empty, hence null, without requests; report that
  // instead of a null argument.
  if (batch <= 0) {
    fprintf(stderr,
            "error: wrap_packed_sparse_attention_indexer: requires at "
            "least one request, got B=%lld\n",
            (long long)batch);
    return -1;
  }
  // A step without tokens has empty token tensors, which the pool represents
  // by null pointers; the state tensors are never empty.
  const bool missing_tokens =
      tokens > 0 && (!query || (!key && !packed_key) || !selected_indices ||
                     !selected_counts);
  if (!state || missing_tokens || !query_norm_weight || !key_norm_weight ||
      !cos_cache || !sin_cache || !cumulative_sequence_lengths ||
      !past_sequence_lengths || !past_key_state || !past_kv_buffer ||
      !past_state_lengths || !present_key_state || !present_kv_buffer ||
      !present_state_lengths) {
    fprintf(stderr, "error: wrap_packed_sparse_attention_indexer: null "
                    "required argument\n");
    return -1;
  }
  if (cu_len != batch + 1 || past_lengths_len != batch ||
      present_batch != batch || buffer_batch != batch ||
      present_buffer_batch != batch || lengths_batch != batch ||
      present_lengths_batch != batch || present_capacity != state_capacity) {
    fprintf(
        stderr,
        "error: wrap_packed_sparse_attention_indexer: per-request inputs "
        "and the state tensors must all have B=%lld requests (cumulative "
        "lengths B + 1) and present_key_state must have the capacity %lld "
        "of past_key_state; got cumulative=%lld past_lengths=%lld "
        "present_state=%lld/%lld buffer=%lld/%lld state_lengths=%lld/%lld\n",
        (long long)batch, (long long)state_capacity, (long long)cu_len,
        (long long)past_lengths_len, (long long)present_batch,
        (long long)present_capacity, (long long)buffer_batch,
        (long long)present_buffer_batch, (long long)lengths_batch,
        (long long)present_lengths_batch);
    return -1;
  }
  if (sin_rows != rotary_rows ||
      (rotary_batched && (cos_batch != batch || sin_batch != batch))) {
    fprintf(stderr,
            "error: wrap_packed_sparse_attention_indexer: cos_cache and "
            "sin_cache must match (rows %lld vs %lld) and, when rank 3, have "
            "B=%lld requests (got %lld, %lld)\n",
            (long long)rotary_rows, (long long)sin_rows, (long long)batch,
            (long long)cos_batch, (long long)sin_batch);
    return -1;
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!stream) {
    fprintf(stderr,
            "error: wrap_packed_sparse_attention_indexer: null stream\n");
    return -1;
  }

  OP_PROFILE(
      "packed_sparse_attention_indexer",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "t=%lld,b=%lld,h=%lld,cap=%lld",
                 (long long)tokens, (long long)batch, (long long)num_heads,
                 (long long)state_capacity);
        return std::string(b);
      },
      state);

  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_packed_sparse_attention_indexer: T=%lld B=%lld N=%lld "
      "D=%lld packed_key=%lld R=%lld X=%lld batched=%lld C=%lld r=%lld "
      "budget=%lld elem=%lld eps=%g scale=%f alias_state=%d\n",
      (long long)tokens, (long long)batch, (long long)num_heads,
      (long long)head_size, (long long)packed_key, (long long)rotary_width,
      (long long)rotary_rows, (long long)rotary_batched,
      (long long)state_capacity, (long long)compress_ratio,
      (long long)token_budget, (long long)element_size_bytes, (double)epsilon,
      (double)scale, past_key_state == present_key_state ? 1 : 0);

  const size_t ws_bytes = hip_packed_sparse_attention_indexer_workspace_size(
      tokens, batch, num_heads, state_capacity);
  void *workspace = nullptr;
  if (ws_bytes > 0) {
    if (int status = hipdnn_ep_state_ensure_workspace(state, ws_bytes)) {
      fprintf(stderr,
              "error: wrap_packed_sparse_attention_indexer: workspace of %zu "
              "bytes unavailable\n",
              ws_bytes);
      return status;
    }
    workspace = hipdnn_ep_state_get_workspace(state);
  }

  int rc = hip_packed_sparse_attention_indexer(
      stream, query, key, query_norm_weight, key_norm_weight, cos_cache,
      sin_cache, static_cast<const int32_t *>(cumulative_sequence_lengths),
      static_cast<const int32_t *>(past_sequence_lengths), past_key_state,
      past_kv_buffer, static_cast<const int32_t *>(past_state_lengths),
      static_cast<int32_t *>(selected_indices),
      static_cast<int32_t *>(selected_counts), present_key_state,
      present_kv_buffer, static_cast<int32_t *>(present_state_lengths),
      workspace, ws_bytes, tokens, batch, num_heads, head_size, rotary_width,
      rotary_rows, rotary_batched, state_capacity, compress_ratio, token_budget,
      static_cast<int>(element_size_bytes), epsilon, scale);
  if (rc != 0) {
    fprintf(stderr,
            "error: wrap_packed_sparse_attention_indexer: "
            "hip_packed_sparse_attention_indexer failed (%d)\n",
            rc);
    return -1;
  }
  return 0;
}
