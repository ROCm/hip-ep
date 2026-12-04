/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runtime wrapper of hip.strided_gather: a strided read of a buffer made
// dense, on the session's stream.

#include "../hipdnn_ep_runtime.h"
#include "hip_custom_kernels.h"

#include <cstdint>
#include <cstdio>

int wrap_strided_gather(RuntimeState *state, const void *source, void *output,
                        int64_t element_bytes, int64_t n0, int64_t n1,
                        int64_t n2, int64_t n3, int64_t offset, int64_t s0,
                        int64_t s1, int64_t s2, int64_t s3) {
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state) {
    std::fprintf(stderr, "wrap_strided_gather: no state\n");
    return finish(-1);
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!stream) {
    std::fprintf(stderr, "wrap_strided_gather: no stream\n");
    return finish(-1);
  }
  const int64_t extents[4] = {n0, n1, n2, n3};
  const int64_t strides[4] = {s0, s1, s2, s3};
  return finish(hip_strided_gather(stream, output, source, element_bytes,
                                   extents, offset, strides));
}
