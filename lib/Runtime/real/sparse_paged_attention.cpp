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

int wrap_sparse_paged_attention(
    RuntimeState *state, const void *query, const void *key, const void *value,
    const void *key_cache, const void *value_cache,
    const void *cumulative_sequence_length, const void *past_seqlens,
    const void *block_table, const void *selected_indices,
    const void *selected_counts, void *output, void *key_cache_out,
    void *value_cache_out, int64_t tokens, int64_t batch, int64_t num_heads,
    int64_t kv_num_heads, int64_t head_size, int64_t num_blocks,
    int64_t block_size, int64_t max_blocks, int64_t max_selected,
    int64_t element_size_bytes, float scale) {
  // Per-request tensors are empty, hence null, without requests; report that
  // instead of a null argument.
  if (batch <= 0) {
    fprintf(stderr,
            "error: wrap_sparse_paged_attention: requires at least one "
            "request, got B=%lld\n",
            (long long)batch);
    return -1;
  }
  // A step without tokens has empty token tensors, which the pool represents
  // by null pointers; the caches and the per-request metadata are never
  // empty.
  const bool missing_tokens =
      tokens > 0 && (!query || !key || !value || !selected_counts || !output ||
                     (max_selected > 0 && !selected_indices));
  if (!state || missing_tokens || !key_cache || !value_cache ||
      !cumulative_sequence_length || !past_seqlens || !block_table ||
      !key_cache_out || !value_cache_out) {
    fprintf(stderr,
            "error: wrap_sparse_paged_attention: null required argument\n");
    return -1;
  }
  if (element_size_bytes != 2) {
    fprintf(stderr,
            "error: wrap_sparse_paged_attention: only f16 is supported\n");
    return -1;
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!stream) {
    fprintf(stderr, "error: wrap_sparse_paged_attention: null stream\n");
    return -1;
  }

  OP_PROFILE(
      "sparse_paged_attention",
      [&] {
        char b[128];
        snprintf(b, sizeof(b), "t=%lld,b=%lld,h=%lld,g=%lld,d=%lld,sel=%lld",
                 (long long)tokens, (long long)batch, (long long)num_heads,
                 (long long)kv_num_heads, (long long)head_size,
                 (long long)max_selected);
        return std::string(b);
      },
      state);

  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_sparse_paged_attention: T=%lld B=%lld N=%lld kvN=%lld "
      "D=%lld blocks=%lld block_size=%lld max_blocks=%lld max_selected=%lld "
      "scale=%f in_place=%d\n",
      (long long)tokens, (long long)batch, (long long)num_heads,
      (long long)kv_num_heads, (long long)head_size, (long long)num_blocks,
      (long long)block_size, (long long)max_blocks, (long long)max_selected,
      (double)scale,
      (key_cache == key_cache_out && value_cache == value_cache_out) ? 1 : 0);

  const size_t ws_bytes = hip_sparse_paged_attention_workspace_size(
      tokens, num_heads, kv_num_heads, head_size, max_selected);
  void *workspace = nullptr;
  if (ws_bytes > 0) {
    if (int status = hipdnn_ep_state_ensure_workspace(state, ws_bytes)) {
      fprintf(stderr,
              "error: wrap_sparse_paged_attention: workspace of %zu bytes "
              "unavailable\n",
              ws_bytes);
      return status;
    }
    workspace = hipdnn_ep_state_get_workspace(state);
  }

  const int rc = hip_sparse_paged_attention(
      stream, query, key, value, key_cache, value_cache,
      static_cast<const int32_t *>(cumulative_sequence_length),
      static_cast<const int32_t *>(past_seqlens),
      static_cast<const int32_t *>(block_table),
      static_cast<const int32_t *>(selected_indices),
      static_cast<const int32_t *>(selected_counts), output, key_cache_out,
      value_cache_out, workspace, ws_bytes, tokens, batch, num_heads,
      kv_num_heads, head_size, num_blocks, block_size, max_blocks, max_selected,
      scale);
  if (rc != 0) {
    fprintf(stderr,
            "error: wrap_sparse_paged_attention: "
            "hip_sparse_paged_attention failed (%d)\n",
            rc);
    return -1;
  }
  return 0;
}
