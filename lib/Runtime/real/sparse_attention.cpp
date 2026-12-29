/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runtime wrappers of a sparse attention's GGML-only operations
// (hip.lightning_indexer, hip.select_top_k, hip.top_k_mask): the extents
// checked, then the kernels on the session's stream.

#include "../hipdnn_ep_runtime.h"
#include "hip_custom_kernels.h"

#include <cstdint>
#include <cstdio>
#include <hip/hip_runtime.h>

int wrap_lightning_indexer(RuntimeState *state, const float *q, const void *k,
                           const float *weights, const void *mask,
                           float *output, int64_t tokens, int64_t heads,
                           int64_t width, int64_t keys, int64_t mask_rows,
                           int64_t k_bytes, int64_t mask_bytes) {
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || tokens < 0 || keys < 0 || heads <= 0 || width <= 0 ||
      (mask_rows != 1 && mask_rows != tokens) ||
      (k_bytes != 2 && k_bytes != 4) || (mask_bytes != 2 && mask_bytes != 4)) {
    std::fprintf(stderr, "wrap_lightning_indexer: invalid dimensions\n");
    return finish(-1);
  }
  if (tokens == 0 || keys == 0)
    return 0;
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!q || !k || !weights || !mask || !output || !stream) {
    std::fprintf(stderr, "wrap_lightning_indexer: null tensor or stream\n");
    return finish(-1);
  }
  return finish(hip_lightning_indexer(
      stream, q, k, weights, mask, output, tokens, heads, width, keys,
      mask_rows, static_cast<int>(k_bytes), static_cast<int>(mask_bytes)));
}

int wrap_select_top_k(RuntimeState *state, const float *input, int32_t *output,
                      int64_t rows, int64_t n, int64_t k) {
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || rows < 0 || n < 0 || k < 0 || k > n) {
    std::fprintf(stderr, "wrap_select_top_k: invalid dimensions\n");
    return finish(-1);
  }
  if (rows == 0 || k == 0)
    return 0;
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!input || !output || !stream) {
    std::fprintf(stderr, "wrap_select_top_k: null tensor or stream\n");
    return finish(-1);
  }
  return finish(hip_select_top_k(stream, input, output, rows, n, k));
}

int wrap_top_k_mask(RuntimeState *state, const void *mask, const int32_t *top_k,
                    void *output, int64_t rows, int64_t cells,
                    int64_t mask_rows, int64_t picks, const float *score,
                    int64_t score_width, const int32_t *blocks,
                    int64_t block_count, int64_t members, const int32_t *extra,
                    int64_t extra_width, int64_t element_bytes) {
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || rows < 0 || cells < 0 || picks < 0 ||
      (mask_rows != 1 && mask_rows != rows) ||
      (element_bytes != 2 && element_bytes != 4)) {
    std::fprintf(stderr, "wrap_top_k_mask: invalid dimensions\n");
    return finish(-1);
  }
  if (rows == 0 || cells == 0)
    return 0;
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!mask || !top_k || !output || !stream) {
    std::fprintf(stderr, "wrap_top_k_mask: null tensor or stream\n");
    return finish(-1);
  }
  return finish(hip_top_k_mask(stream, mask, top_k, output, rows, cells,
                               mask_rows, picks, score, score_width, blocks,
                               block_count, members, extra, extra_width,
                               static_cast<int>(element_bytes)));
}
