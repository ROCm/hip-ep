/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runtime wrapper of hip.moe_route: the extents checked, then the routing
// kernel on the session's stream.

#include "../hipdnn_ep_runtime.h"
#include "hip/moe_route_abi.h"
#include "hip_custom_kernels.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

int wrap_moe_route(RuntimeState *state, const float *logits, float *weights,
                   int32_t *expert_ids, int64_t row_count, int64_t expert_count,
                   int64_t selected_count, int64_t gate,
                   float denominator_floor, int64_t delayed_softmax,
                   float scale, int64_t additive_floor, const float *bias) {
  // main_graph drops this return value, so a nonzero status must also land in
  // the device error flag that inference_compute reads after the stream sync.
  const auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || row_count < 0 || expert_count <= 0 ||
      expert_count > HIP_MOE_ROUTE_MAX_EXPERTS || selected_count <= 0 ||
      selected_count > HIP_MOE_ROUTE_MAX_SELECTED ||
      selected_count > expert_count || !std::isfinite(denominator_floor) ||
      denominator_floor < 0.0F ||
      (gate != HIP_MOE_ROUTE_GATE_SOFTMAX && gate != HIP_MOE_ROUTE_GATE_NONE &&
       gate != HIP_MOE_ROUTE_GATE_SIGMOID) ||
      (gate == HIP_MOE_ROUTE_GATE_SIGMOID) != (bias != nullptr)) {
    std::fprintf(stderr, "wrap_moe_route: invalid dimensions, gate, bias or "
                         "denominator floor\n");
    return finish(-1);
  }
  if (row_count == 0)
    return 0;
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!logits || !weights || !expert_ids || !stream) {
    std::fprintf(stderr, "wrap_moe_route: null tensor or stream\n");
    return finish(-1);
  }
  return finish(hip_moe_route(stream, logits, weights, expert_ids, row_count,
                              expert_count, selected_count,
                              static_cast<int>(gate), denominator_floor,
                              static_cast<int>(delayed_softmax), scale,
                              static_cast<int>(additive_floor), bias));
}
