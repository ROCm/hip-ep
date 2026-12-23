/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <cstdio>
#include <cstdint>
#include <limits>
#include <string>

int wrap_sinkhorn_norm(RuntimeState *state, void *input, void *output,
                       int64_t batch, int64_t sequence,
                       int64_t epsilon_bits,
                       int64_t iterations) {
  OP_PROFILE(
      "sinkhorn_norm",
      [&] {
        char shape[96];
        snprintf(shape, sizeof(shape), "%lldx%lldx4x4;iterations=%lld",
                 static_cast<long long>(batch),
                 static_cast<long long>(sequence),
                 static_cast<long long>(iterations));
        return std::string(shape);
      },
      state);

  if (!state || !input || !output || batch < 0 || sequence < 0 ||
      iterations <= 0 || epsilon_bits < 0 || epsilon_bits > 0xffff) {
    fprintf(stderr, "error: wrap_sinkhorn_norm: invalid argument\n");
    return -1;
  }
  const uint16_t epsilon = static_cast<uint16_t>(epsilon_bits);
  if ((epsilon & 0x8000u) != 0 || (epsilon & 0x7fffu) == 0 ||
      (epsilon & 0x7c00u) == 0x7c00u) {
    fprintf(stderr, "error: wrap_sinkhorn_norm: invalid FP16 epsilon\n");
    return -1;
  }
  if (batch == 0 || sequence == 0)
    return 0;
  if (batch > std::numeric_limits<int64_t>::max() / sequence) {
    fprintf(stderr, "error: wrap_sinkhorn_norm: matrix count overflow\n");
    return -1;
  }

  const int64_t matrixCount = batch * sequence;
  return hip_sinkhorn_norm(hipdnn_ep_state_get_stream(state), input, output,
                           matrixCount, iterations, epsilon);
}
