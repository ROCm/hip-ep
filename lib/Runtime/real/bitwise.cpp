/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <cstdio>
#include <string>

// C = A & B, A | B, or A ^ B; Y = ~X. The GPU indexes broadcast inputs
// directly, so no expanded buffers or workspace allocations are needed.
int wrap_bitwise(RuntimeState *state, const void *a, const void *b,
                 void *output, const int64_t *a_shape, const int64_t *b_shape,
                 const int64_t *out_shape, int64_t rank, int32_t element_bytes,
                 int32_t kind) {
  if (!state) {
    fprintf(stderr, "error: wrap_bitwise: null state\n");
    return -1;
  }
  OP_PROFILE(
      "bitwise",
      [&] {
        return "kind=" + std::to_string(kind) + ":rank=" + std::to_string(rank);
      },
      state);
  int status = hip_elementwise_bitwise(hipdnn_ep_state_get_stream(state), a, b,
                                       output, a_shape, b_shape, out_shape,
                                       rank, element_bytes, kind);
  if (status != 0)
    fprintf(stderr,
            "error: wrap_bitwise: launch or argument validation failed "
            "(kind=%d, rank=%lld, element_bytes=%d, status=%d)\n",
            kind, static_cast<long long>(rank), element_bytes, status);
  return status;
}
