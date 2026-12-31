/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runtime wrappers of the GGML-only operations that write attention rows
// (hip.set_rows, hip.head_norm_rope): the extents checked, then the kernels
// on the session's stream.

#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <cstdint>
#include <cstdio>
#include <hip/hip_runtime.h>

static int setRows(RuntimeState *state, const void *rows, const void *indices,
                   const void *destination, void *output, int64_t tokens,
                   int64_t width, int64_t capacity, int64_t state_bytes,
                   int64_t index_bytes, const float *cos, const float *sin,
                   const float *norm, int64_t norm_width, float epsilon,
                   int64_t interleaved, int64_t rope_heads, int64_t rotary_dim,
                   bool rows_f16) {
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || tokens < 0 || width <= 0 || capacity < 0 ||
      (state_bytes != 2 && state_bytes != 4) ||
      (index_bytes != 4 && index_bytes != 8) || (!cos) != (!sin)) {
    std::fprintf(stderr, "wrap_set_rows: invalid dimensions\n");
    return finish(-1);
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!destination || !output || !stream) {
    std::fprintf(stderr, "wrap_set_rows: null tensor or stream\n");
    return finish(-1);
  }
  // Diagnostic marker (HIPDNN_EP_PERF only): copy=1 means the whole state is
  // copied before the rows are written (no in-place donation).
  OP_PROFILE(
      "ggml_set_rows",
      [&] {
        char b[160];
        std::snprintf(b, sizeof(b),
                      "t=%lld,w=%lld,cap=%lld,sb=%lld,rope=%d,norm=%d,"
                      "copy=%d,f16=%d",
                      (long long)tokens, (long long)width, (long long)capacity,
                      (long long)state_bytes, cos ? 1 : 0, norm ? 1 : 0,
                      (output != destination && capacity > 0) ? 1 : 0,
                      rows_f16 ? 1 : 0);
        return std::string(b);
      },
      state);
  // The state as it was, unless bufferization gave it the destination's
  // buffer.
  if (output != destination && capacity > 0) {
    const hipError_t error = hipMemcpyAsync(
        output, destination,
        static_cast<size_t>(capacity * width * state_bytes),
        hipMemcpyDeviceToDevice, static_cast<hipStream_t>(stream));
    if (error != hipSuccess)
      return finish(static_cast<int>(error));
  }
  if (tokens == 0)
    return 0;
  if (!rows || !indices) {
    std::fprintf(stderr, "wrap_set_rows: null rows or indices\n");
    return finish(-1);
  }
  if (rows_f16)
    return finish(hip_ggml_set_rows_f16(
        stream, rows, indices, static_cast<int>(index_bytes), cos, sin, norm,
        norm_width, epsilon, output, static_cast<int>(state_bytes), tokens,
        width, capacity, static_cast<int>(interleaved), rope_heads,
        rotary_dim));
  return finish(hip_ggml_set_rows(
      stream, static_cast<const float *>(rows), indices,
      static_cast<int>(index_bytes), cos, sin, norm, norm_width, epsilon,
      output, static_cast<int>(state_bytes), tokens, width, capacity,
      static_cast<int>(interleaved), rope_heads, rotary_dim));
}

int wrap_set_rows(RuntimeState *state, const float *rows, const void *indices,
                  const void *destination, void *output, int64_t tokens,
                  int64_t width, int64_t capacity, int64_t state_bytes,
                  int64_t index_bytes, const float *cos, const float *sin,
                  const float *norm, int64_t norm_width, float epsilon,
                  int64_t interleaved, int64_t rope_heads, int64_t rotary_dim) {
  return setRows(state, rows, indices, destination, output, tokens, width,
                 capacity, state_bytes, index_bytes, cos, sin, norm, norm_width,
                 epsilon, interleaved, rope_heads, rotary_dim, false);
}

int wrap_set_rows_f16(RuntimeState *state, const void *rows,
                      const void *indices, const void *destination,
                      void *output, int64_t tokens, int64_t width,
                      int64_t capacity, int64_t state_bytes,
                      int64_t index_bytes, const float *cos, const float *sin,
                      const float *norm, int64_t norm_width, float epsilon,
                      int64_t interleaved, int64_t rope_heads,
                      int64_t rotary_dim) {
  return setRows(state, rows, indices, destination, output, tokens, width,
                 capacity, state_bytes, index_bytes, cos, sin, norm, norm_width,
                 epsilon, interleaved, rope_heads, rotary_dim, true);
}

int wrap_head_norm_rope(RuntimeState *state, const float *rows, float *output,
                        int64_t tokens, int64_t width, const float *cos,
                        const float *sin, const float *norm, int64_t norm_width,
                        float epsilon, float scale, int64_t interleaved,
                        int64_t rope_heads, int64_t rotary_dim) {
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || tokens < 0 || width <= 0) {
    std::fprintf(stderr, "wrap_head_norm_rope: invalid dimensions\n");
    return finish(-1);
  }
  if (tokens == 0)
    return 0;
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!rows || !output || !stream) {
    std::fprintf(stderr, "wrap_head_norm_rope: null tensor or stream\n");
    return finish(-1);
  }
  OP_PROFILE(
      "ggml_head_norm_rope",
      [&] {
        char b[128];
        std::snprintf(b, sizeof(b), "t=%lld,w=%lld,heads=%lld,rd=%lld,norm=%d",
                      (long long)tokens, (long long)width,
                      (long long)rope_heads, (long long)rotary_dim,
                      norm ? 1 : 0);
        return std::string(b);
      },
      state);
  return finish(hip_ggml_head_norm_rope(
      stream, rows, cos, sin, norm, norm_width, epsilon, scale, output, tokens,
      width, static_cast<int>(interleaved), rope_heads, rotary_dim));
}
