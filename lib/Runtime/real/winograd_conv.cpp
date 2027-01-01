/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../op_state.h"
#include "../runtime_state_internal.h"
#include "hip/artifact_abi.h"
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
// reads HIP_WINOGRAD_INPUT_GUARD_BYTES (16) around the input; the compiler
// only passes pooled
// inputs, and the runtime allocates every pool with slack at both ends
// (kPoolGuard in hipdnn_ep_runtime_state.cpp).
//
// wrap_winograd_conv_f32 does the same for the fp32 kernel, which has its own
// store, one form and no input guard.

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

// One definition of the guard (hip_custom_kernels.h); the compiler and the
// pool slack use the ABI constant.
static_assert(
    HIP_WINOGRAD_INPUT_GUARD_BYTES == hipdnn::abi::kWinogradInputGuardBytes,
    "the Winograd input guard of the kernels and the compiler differ");

namespace {

// "NxCxHxW->K nw=.. fe=.. ft=.. cls=.. bias=.. res=.." for the logs.
std::string describe(int64_t N, int64_t C, int64_t H, int64_t W, int64_t K,
                     int64_t waves, int64_t fold_at_end, int64_t full_transform,
                     int64_t shape_class, const void *bias,
                     const void *residual) {
  char b[160];
  snprintf(b, sizeof(b),
           "%lldx%lldx%lldx%lld->%lld nw=%lld fe=%lld ft=%lld cls=%lld "
           "bias=%d res=%d",
           (long long)N, (long long)C, (long long)H, (long long)W, (long long)K,
           (long long)waves, (long long)fold_at_end, (long long)full_transform,
           (long long)shape_class, bias ? 1 : 0, residual ? 1 : 0);
  return b;
}

} // namespace

int wrap_winograd_conv(RuntimeState *state, int32_t op_state_slot,
                       const void *input, const void *weights, const void *bias,
                       const void *residual, void *output, int64_t N, int64_t C,
                       int64_t H, int64_t W, int64_t K, int64_t waves,
                       int64_t fold_at_end, int64_t full_transform, int64_t act,
                       double alpha, double post_scale, int64_t post_act,
                       double post_alpha, int64_t shape_class) {
  // The generated code drops this status, so a failure must also land in the
  // device error flag that inference_compute reads after the stream sync.
  auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  auto what = [&] {
    return describe(N, C, H, W, K, waves, fold_at_end, full_transform,
                    shape_class, bias, residual);
  };
  OP_PROFILE("winograd_conv", what, state);
  if (!state || !input || !weights || !output || K <= 0 || C <= 0) {
    fprintf(stderr, "[REAL] wrap_winograd_conv: invalid argument\n");
    return finish(-1);
  }
  auto *ws = WinogradConvState::get_op_state(state, op_state_slot);
  if (!ws) {
    fprintf(stderr, "[REAL] wrap_winograd_conv: no op state in slot %d\n",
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
      fprintf(stderr,
              "[REAL] wrap_winograd_conv: filter store allocation failed\n");
      return finish(-1);
    }
    int status = hip_winograd_f23_weight_transform_f16(
        stream, weights, store, K, C, full_transform ? 1 : 0);
    if (status != 0) {
      (void)hipdnn_ep_state_device_free(state, store);
      fprintf(stderr, "[REAL] wrap_winograd_conv: filter transform failed\n");
      return finish(status);
    }
    ws->owner = state;
    ws->store = store;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_winograd_conv(%s)\n", what().c_str());
  // The residual instances apply max(t, t * alpha2) after the add; alpha2 1
  // is no activation.
  int status = hip_winograd_f23_conv_f16(
      stream, input, ws->store, bias, residual, output, N, C, H, W, K,
      static_cast<int>(waves), static_cast<int>(fold_at_end),
      static_cast<int>(full_transform), static_cast<int>(act),
      static_cast<float>(alpha), static_cast<float>(post_scale),
      post_act ? static_cast<float>(post_alpha) : 1.0f,
      static_cast<int>(shape_class));
  if (status != 0) {
    fprintf(stderr, "[REAL] wrap_winograd_conv: %s failed (%d%s)\n",
            what().c_str(), status,
            status == -2 ? ": no such instance for this GPU" : "");
    return finish(status);
  }
  return 0;
}

int wrap_winograd_conv_f32(RuntimeState *state, int32_t op_state_slot,
                           const void *input, const void *weights,
                           const void *bias, const void *residual, void *output,
                           int64_t N, int64_t C, int64_t H, int64_t W,
                           int64_t K, int64_t act, double alpha,
                           double post_scale, int64_t post_act,
                           double post_alpha) {
  auto finish = [&](int status) {
    if (status != 0 && state)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  auto what = [&] {
    char b[128];
    snprintf(b, sizeof(b), "%lldx%lldx%lldx%lld->%lld f32 bias=%d res=%d",
             (long long)N, (long long)C, (long long)H, (long long)W,
             (long long)K, bias ? 1 : 0, residual ? 1 : 0);
    return std::string(b);
  };
  OP_PROFILE("winograd_conv_f32", what, state);
  if (!state || !input || !weights || !output || K <= 0 || C <= 0) {
    fprintf(stderr, "[REAL] wrap_winograd_conv_f32: invalid argument\n");
    return finish(-1);
  }
  auto *ws = WinogradConvState::get_op_state(state, op_state_slot);
  if (!ws) {
    fprintf(stderr, "[REAL] wrap_winograd_conv_f32: no op state in slot %d\n",
            op_state_slot);
    return finish(-1);
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  // 0: the kernel library picks the block shape, the same one for the store
  // and the conv.
  constexpr int kRowsByRule = 0, kWidthByRule = 0;
  if (!ws->store) {
    const int64_t bytes = hip_winograd_f23_store_bytes_f32(K, C, kRowsByRule);
    void *store = nullptr;
    if (bytes <= 0 ||
        hipdnn_ep_state_device_alloc(
            state, &store, static_cast<size_t>(bytes)) != hipSuccess) {
      fprintf(
          stderr,
          "[REAL] wrap_winograd_conv_f32: filter store allocation failed\n");
      return finish(-1);
    }
    int status = hip_winograd_f23_weight_transform_f32(stream, weights, store,
                                                       K, C, kRowsByRule);
    if (status != 0) {
      (void)hipdnn_ep_state_device_free(state, store);
      fprintf(stderr,
              "[REAL] wrap_winograd_conv_f32: filter transform failed\n");
      return finish(status);
    }
    ws->owner = state;
    ws->store = store;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_winograd_conv_f32(%s)\n", what().c_str());
  int status = hip_winograd_f23_conv_f32(
      stream, input, ws->store, bias, residual, output, N, C, H, W, K,
      static_cast<int>(act), static_cast<float>(alpha),
      static_cast<float>(post_scale),
      post_act ? static_cast<float>(post_alpha) : 1.0f, kRowsByRule,
      kWidthByRule);
  if (status != 0) {
    fprintf(stderr, "[REAL] wrap_winograd_conv_f32: %s failed (%d%s)\n",
            what().c_str(), status,
            status == -2   ? ": no fp32 instances for this GPU"
            : status == -3 ? ": shape not supported"
                           : "");
    return finish(status);
  }
  return 0;
}
