/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../op_state.h"
#include "../runtime_state_internal.h"
#include "hip_custom_kernels.h"

#include <cstdio>
#include <string>

#include <hip/hip_runtime.h>

//===----------------------------------------------------------------------===//
// Winograd F(2x2, 3x3) conv (hip.winograd_conv)
//===----------------------------------------------------------------------===//
//
// The conv kernels are compiled ahead of time into custom_kernels_<arch>
// (lib/Runtime/Kernels/hip/winograd) with the shape as kernel arguments; the
// compiler records which instance (configuration) each op uses. This entry
// prepares the filter and launches that instance.
//
// The kernel reads the filter as a [rows, 3, K, C] Winograd store, not as the
// [K, C, 3, 3] model weight. The weight is a model constant, so the store is
// built on the first call and kept in the op state for the session. The kernel
// reads up to 16 bytes around the input; the compiler only passes pooled
// inputs, and the runtime allocates every pool with slack at both ends
// (kPoolGuard in hipdnn_ep_runtime_state.cpp).

namespace {

struct WinogradConvState : OpStateT<WinogradConvState> {
  RuntimeState *owner = nullptr;
  void *store = nullptr;
  ~WinogradConvState() {
    if (store)
      (void)hipdnn_ep_state_device_free(owner, store);
  }
};

} // namespace

extern "C" int8_t
hipdnn_ep_op_state_construct_winograd_conv(RuntimeState *state, int32_t slot) {
  hipdnn_ep_op_state_set(state, slot, WinogradConvState::create().release());
  return 0;
}

namespace {

// wrap_winograd_conv_aot and, with a residual, wrap_winograd_conv_fused.
int runWinogradConv(RuntimeState *state, int32_t op_state_slot,
                    const void *input, const void *weights, const void *bias,
                    const void *residual, void *output, int64_t N, int64_t C,
                    int64_t H, int64_t W, int64_t K, int64_t waves,
                    int64_t out_blocks, int64_t channel_split,
                    int64_t fold_at_end, int64_t full_transform, int64_t act,
                    double alpha, double post_scale, int64_t post_act,
                    double post_alpha, int64_t variants) {
  // The generated code drops this status, so a failure must also land in the
  // device error flag that inference_compute reads after the stream sync.
  auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  OP_PROFILE(
      "winograd_conv",
      [&] {
        char b[128];
        snprintf(b, sizeof(b),
                 "nw=%lld kw=%lld sk=%lld fe=%lld ft=%lld variants=%lld,K=%lld,"
                 "C=%lld",
                 (long long)waves, (long long)out_blocks,
                 (long long)channel_split, (long long)fold_at_end,
                 (long long)full_transform, (long long)variants, (long long)K,
                 (long long)C);
        return std::string(b);
      },
      state);
  if (!state || !input || !weights || !output || K <= 0 || C <= 0) {
    fprintf(stderr, "[REAL] wrap_winograd_conv_aot: invalid argument\n");
    return finish(-1);
  }
  auto *ws = WinogradConvState::get_op_state(state, op_state_slot);
  if (!ws) {
    fprintf(stderr, "[REAL] wrap_winograd_conv_aot: no op state in slot %d\n",
            op_state_slot);
    return finish(-1);
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!ws->store) {
    const size_t bytes = static_cast<size_t>(full_transform ? 9 : 12) * K * C *
                             sizeof(uint16_t) +
                         HIP_WINOGRAD_FILTER_SLACK_BYTES;
    void *store = nullptr;
    if (hipdnn_ep_state_device_alloc(state, &store, bytes) != hipSuccess) {
      fprintf(stderr, "[REAL] wrap_winograd_conv_aot: filter store allocation "
                      "failed\n");
      return finish(-1);
    }
    int status = hip_winograd_f23_weight_transform_f16(
        stream, weights, store, K, C, full_transform ? 1 : 0);
    if (status != 0) {
      (void)hipdnn_ep_state_device_free(state, store);
      fprintf(stderr,
              "[REAL] wrap_winograd_conv_aot: filter transform failed\n");
      return finish(status);
    }
    ws->owner = state;
    ws->store = store;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_winograd_conv_aot(%lldx%lldx%lldx%lld->%lld, "
                    "nw=%lld kw=%lld sk=%lld fe=%lld ft=%lld, variants=%lld, "
                    "bias=%d)\n",
                    (long long)N, (long long)C, (long long)H, (long long)W,
                    (long long)K, (long long)waves, (long long)out_blocks,
                    (long long)channel_split, (long long)fold_at_end,
                    (long long)full_transform, (long long)variants,
                    bias ? 1 : 0);
  // The residual instances apply max(t, t * alpha2) after the add; alpha2 1
  // is no activation.
  int status =
      residual
          ? hip_winograd_f23_conv_f16_fused(
                stream, input, ws->store, bias, residual, output, N, C, H, W, K,
                static_cast<int>(waves), static_cast<int>(out_blocks),
                static_cast<int>(channel_split), static_cast<int>(fold_at_end),
                static_cast<int>(full_transform), static_cast<int>(act),
                static_cast<float>(alpha), static_cast<float>(post_scale),
                post_act ? static_cast<float>(post_alpha) : 1.0f, 1.0f,
                static_cast<int>(variants | 4))
          : hip_winograd_f23_conv_f16(
                stream, input, ws->store, bias, output, N, C, H, W, K,
                static_cast<int>(waves), static_cast<int>(out_blocks),
                static_cast<int>(channel_split), static_cast<int>(fold_at_end),
                static_cast<int>(full_transform), static_cast<int>(act),
                static_cast<float>(alpha), static_cast<int>(variants));
  if (status != 0) {
    fprintf(stderr,
            "[REAL] wrap_winograd_conv_aot: %lldx%lldx%lldx%lld->%lld with "
            "nw=%lld kw=%lld sk=%lld fe=%lld ft=%lld failed (%d%s)\n",
            (long long)N, (long long)C, (long long)H, (long long)W,
            (long long)K, (long long)waves, (long long)out_blocks,
            (long long)channel_split, (long long)fold_at_end,
            (long long)full_transform, status,
            status == -2 ? ": no such instance for this GPU" : "");
    return finish(status);
  }
  return 0;
}

} // namespace

int wrap_winograd_conv_aot(RuntimeState *state, int32_t op_state_slot,
                           const void *input, const void *weights,
                           const void *bias, void *output, int64_t N, int64_t C,
                           int64_t H, int64_t W, int64_t K, int64_t waves,
                           int64_t out_blocks, int64_t channel_split,
                           int64_t fold_at_end, int64_t full_transform,
                           int64_t act, double alpha, int64_t variants) {
  return runWinogradConv(state, op_state_slot, input, weights, bias, nullptr,
                         output, N, C, H, W, K, waves, out_blocks,
                         channel_split, fold_at_end, full_transform, act, alpha,
                         1.0, 0, 0.0, variants);
}

int wrap_winograd_conv_fused(
    RuntimeState *state, int32_t op_state_slot, const void *input,
    const void *weights, const void *bias, const void *residual, void *output,
    int64_t N, int64_t C, int64_t H, int64_t W, int64_t K, int64_t waves,
    int64_t out_blocks, int64_t channel_split, int64_t fold_at_end,
    int64_t full_transform, int64_t act, double alpha, double post_scale,
    int64_t post_act, double post_alpha, int64_t variants) {
  if (!residual) {
    fprintf(stderr, "[REAL] wrap_winograd_conv_fused: no residual\n");
    if (state)
      hipdnn_ep_state_set_error_flag(state, -1);
    return -1;
  }
  return runWinogradConv(state, op_state_slot, input, weights, bias, residual,
                         output, N, C, H, W, K, waves, out_blocks,
                         channel_split, fold_at_end, full_transform, act, alpha,
                         post_scale, post_act, post_alpha, variants);
}
