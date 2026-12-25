/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../op_state.h"
#include "hip_custom_kernels.h"
#include "kv_mirror.h"
#include "runtime_types.h"

#include <cstdio>
#include <string>

//===----------------------------------------------------------------------===//
// CausalConvWithState: Stateful Causal Depthwise Convolution
//
// Used by Gated DeltaNet (Qwen3.5) and Mamba (Jamba, FalconMamba).
// Replaces the 3-op pattern (Concat + Conv + Slice) with a single fused op.
//
// Algorithm (1D, ndim=1):
//   1. Build virtual input by prepending past_state to input:
//      virtual = [past_state | input]  shape: (batch, channels, k-1 + L)
//   2. Depthwise causal convolution over virtual input:
//      For each output position t in [0, L):
//        output[b,c,t] = sum_{j=0}^{k-1} weight[c,0,j] * virtual[b,c,t+j]
//      Plus optional bias: output[b,c,t] += bias[c]
//   3. Extract present_state = last (k-1) positions of virtual input:
//      present_state[b,c,:] = virtual[b,c, L : L+k-1]
//      (equivalently the last k-1 elements of the concatenation)
//   4. Optional SiLU activation: output = output * sigmoid(output)
//
// The custom kernels never materialize that virtual buffer -- they read
// past_state and input directly and fuse steps 2-4 into a single launch -- so
// this wrapper is only validation and a two-way dispatch on sequence length.
//
// There used to be a MIOpen fallback here for widths past the templated
// kernels' k=8: build the virtual buffer with pitched device copies, then
// Find + ConvolutionForward, then a separate OpTensor pass for the bias, then
// Activation + Mul for the SiLU. The kernels now carry every width themselves
// through a dynamic-K path, so that fallback is gone, and with it the
// per-shape descriptor/algorithm cache it needed, the scratch workspace it
// packed, and the MIOpen handle. Nothing on this path calls MIOpen.
//===----------------------------------------------------------------------===//

namespace {

// Slot payload for this op. The op emits a construct call for its slot, so the
// symbol has to exist, but with the descriptor cache gone there is no
// per-instance state left to hold.
struct CausalConvState : OpStateT<CausalConvState> {};

} // namespace

extern "C" int8_t
hipdnn_ep_op_state_construct_causal_conv_with_state(RuntimeState *state,
                                                    int32_t slot) {
  hipdnn_ep_op_state_set(state, slot, CausalConvState::create().release());
  return 0;
}

int wrap_causal_conv_with_state(
    RuntimeState *state, int op_state_slot, const void *input,
    const void *weight, const void *bias, const void *past_state, void *output,
    void *present_state, int64_t batch_size, int64_t channels, int64_t seq_len,
    int64_t kernel_size, int64_t ndim, int64_t activation,
    int64_t element_size_bytes, int64_t channels_last, int64_t dilation,
    int64_t state_channels_last, int64_t state_window) {
  // Retained for ABI stability; this op holds no state (see above).
  (void)op_state_slot;

  // ---- Cheap, configuration-level validation FIRST. None of these touch the
  // device, so do them before any device work to keep the OP_PROFILE scope
  // tight around the actual GPU work.
  if (!state || !input || !weight || !output || !present_state) {
    fprintf(stderr,
            "error: wrap_causal_conv_with_state: null required argument\n");
    return -1;
  }

  if (ndim != 1) {
    fprintf(stderr,
            "error: wrap_causal_conv_with_state: ndim=%lld not yet supported "
            "(only ndim=1)\n",
            (long long)ndim);
    return -1;
  }

  if (element_size_bytes != 2 && element_size_bytes != 4) {
    fprintf(stderr,
            "error: wrap_causal_conv_with_state: unsupported element_size %lld "
            "(expect 2 for fp16 or 4 for fp32)\n",
            (long long)element_size_bytes);
    return -1;
  }

  if (seq_len < 1) {
    fprintf(
        stderr,
        "error: wrap_causal_conv_with_state: seq_len=%lld must be at least 1\n",
        (long long)seq_len);
    return -1;
  }
  if (state_window < 0) {
    fprintf(stderr,
            "error: wrap_causal_conv_with_state: state_window=%lld must be "
            "nonnegative\n",
            (long long)state_window);
    return -1;
  }

  if ((state_channels_last && !channels_last) || dilation < 1 ||
      (dilation != 1 && !state_channels_last)) {
    fprintf(stderr,
            "error: wrap_causal_conv_with_state: unsupported layout "
            "channels_last=%lld "
            "state_channels_last=%lld dilation=%lld\n",
            (long long)channels_last, (long long)state_channels_last,
            (long long)dilation);
    return -1;
  }

  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  if (!stream) {
    fprintf(stderr, "error: wrap_causal_conv_with_state: null stream\n");
    return -1;
  }

  const int64_t state_length = (kernel_size - 1) * dilation;
  const int64_t state_slot_bytes =
      batch_size * channels * state_length * element_size_bytes;
  const void *kernel_past_state = past_state;
  void *kernel_present_state = present_state;

  // Windowed state reads only the final input slot. Preserve that slot because
  // the caller may alias past_state and present_state, then materialize this
  // call's per-token states right-aligned in the output window.
  if (state_window > 0 && state_slot_bytes > 0) {
    const auto *past_bytes = static_cast<const unsigned char *>(past_state);
    auto *present_bytes = static_cast<unsigned char *>(present_state);
    const int64_t last_slot_offset = (state_window - 1) * state_slot_bytes;

    if (past_state) {
      if (hipdnn_ep_state_ensure_conv_scratch(
              state, static_cast<size_t>(state_slot_bytes)) != 0) {
        fprintf(stderr,
                "error: wrap_causal_conv_with_state: state-window scratch "
                "allocation failed\n");
        return -1;
      }
      void *saved_past = hipdnn_ep_state_get_conv_scratch(state);
      hipError_t copy_status =
          hipMemcpyAsync(saved_past, past_bytes + last_slot_offset,
                         state_slot_bytes, hipMemcpyDeviceToDevice, stream);
      if (copy_status != hipSuccess) {
        fprintf(stderr,
                "error: wrap_causal_conv_with_state: preserving final "
                "state-window slot failed (%s)\n",
                hipGetErrorString(copy_status));
        return -1;
      }
      kernel_past_state = saved_past;
    } else {
      kernel_past_state = nullptr;
    }
    kernel_present_state = present_bytes + last_slot_offset;

    int rc = hip_causal_conv_state_window(
        stream, input, kernel_past_state, present_state, batch_size, channels,
        seq_len, kernel_size, state_window, element_size_bytes, channels_last,
        dilation, state_channels_last);
    if (rc != 0) {
      fprintf(stderr,
              "error: wrap_causal_conv_with_state: state-window "
              "materialization failed (%d)\n",
              rc);
      return -1;
    }
  }

  OP_PROFILE(
      "causal_conv",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "%lldx%lldx%lld,k=%lld,d=%lld%s%s",
                 (long long)batch_size, (long long)channels, (long long)seq_len,
                 (long long)kernel_size, (long long)dilation,
                 channels_last ? ",nlc" : "",
                 state_channels_last ? ",nsc" : "");
        return std::string(b);
      },
      state);

  RUNTIME_DEBUG_LOG("[REAL] wrap_causal_conv_with_state: batch=%lld, "
                    "channels=%lld, seq_len=%lld, kernel=%lld, ndim=%lld, "
                    "activation=%lld, elem_size=%lld, channels_last=%lld, "
                    "state_window=%lld\n",
                    (long long)batch_size, (long long)channels,
                    (long long)seq_len, (long long)kernel_size, (long long)ndim,
                    (long long)activation, (long long)element_size_bytes,
                    (long long)channels_last, (long long)state_window);

  // Collect only a successfully written state. The following linear-attention
  // op records the shared layer event.
  if (state_channels_last) {
    int rc = hip_causal_conv_nlc_state(
        stream, input, weight, bias, kernel_past_state, output,
        kernel_present_state, batch_size, channels, seq_len, kernel_size,
        dilation, activation, element_size_bytes);
    if (rc != 0) {
      fprintf(stderr,
              "error: wrap_causal_conv_with_state: hip_causal_conv_nlc_state "
              "failed "
              "(%d)\n",
              rc);
      return -1;
    }
    hipdnn_ep_kv_mirror_after_op(state, present_state);
    return 0;
  }

  // ---- Single-step decode (seq_len == 1) ---------------------------------
  // The decode kernel skips the virtual buffer, the conv API and the bias /
  // activation chain entirely: one grid that reads past_state and input
  // directly, computes the dot product in registers, applies optional SiLU,
  // and writes output and present_state. Against the MIOpen chain this used to
  // replace, that was ~17 us/call versus ~7 ms/call -- the concat alone was
  // dominated by per-row hipMemcpy2DAsync overhead, since thousands of rows of
  // ~k bytes each is a degenerate DMA shape.
  //
  // channels_last needs no separate kernel here: at seq_len == 1 the flat
  // index of element (b, c) is b*channels + c under both layouts, since the
  // permuted axis has extent 1. The decode kernel is therefore layout-agnostic
  // by construction rather than by accident.
  if (seq_len == 1) {
    int rc = hip_causal_conv_step_decode(
        stream, input, weight, bias, kernel_past_state, output,
        kernel_present_state, batch_size, channels, kernel_size, activation,
        element_size_bytes);
    if (rc != 0) {
      fprintf(stderr,
              "error: wrap_causal_conv_with_state: hip_causal_conv_step_decode "
              "failed (%d)\n",
              rc);
      return -1;
    }
    RUNTIME_DEBUG_LOG(
        "[REAL] wrap_causal_conv_with_state: completed via decode\n");
    hipdnn_ep_kv_mirror_after_op(state, present_state);
    return 0;
  }

  // ---- Prefill (seq_len > 1) ---------------------------------------------
  // One fused launch for what is the single largest text-prefill op.
  //
  // channels_last takes the _nlc kernel, which reads and writes (B, L, C)
  // directly instead of paying the Transpose pair the channels-first kernel
  // needs to be spliced into a channels-last graph.
  int rc = channels_last
               ? hip_causal_conv_prefill_nlc(
                     stream, input, weight, bias, kernel_past_state, output,
                     kernel_present_state, batch_size, channels, seq_len,
                     kernel_size, activation, element_size_bytes)
               : hip_causal_conv_prefill(
                     stream, input, weight, bias, kernel_past_state, output,
                     kernel_present_state, batch_size, channels, seq_len,
                     kernel_size, activation, element_size_bytes);
  if (rc != 0) {
    fprintf(
        stderr,
        "error: wrap_causal_conv_with_state: hip_causal_conv_prefill%s failed "
        "(%d)\n",
        channels_last ? "_nlc" : "", rc);
    return -1;
  }
  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_causal_conv_with_state: completed via prefill%s\n",
      channels_last ? " (nlc)" : "");
  hipdnn_ep_kv_mirror_after_op(state, present_state);
  return 0;
}

int wrap_varlen_causal_conv_with_state(
    RuntimeState *state, const void *input, const void *weight,
    const void *cumulative_sequence_length, const void *bias,
    const void *initial_state, void *output, void *final_state,
    int64_t total_tokens, int64_t channels, int64_t batch, int64_t kernel_size,
    int64_t dilation, int64_t state_len, int64_t activation,
    int64_t element_size_bytes) {
  if (!state || !input || !weight || !cumulative_sequence_length ||
      !initial_state || !output || !final_state) {
    fprintf(
        stderr,
        "error: wrap_varlen_causal_conv_with_state: null required argument\n");
    return -1;
  }
  if (element_size_bytes != 2 && element_size_bytes != 4) {
    fprintf(stderr,
            "error: wrap_varlen_causal_conv_with_state: unsupported "
            "element_size %lld\n",
            (long long)element_size_bytes);
    return -1;
  }
  if (total_tokens < 1 || channels < 1 || batch < 1 || kernel_size < 1 ||
      dilation < 1 || state_len < 0 || activation < 0 || activation > 1) {
    fprintf(stderr,
            "error: wrap_varlen_causal_conv_with_state: invalid shape\n");
    return -1;
  }
  if (state_len != (kernel_size - 1) * dilation) {
    fprintf(stderr,
            "error: wrap_varlen_causal_conv_with_state: state_len=%lld does "
            "not match "
            "kernel=%lld dilation=%lld\n",
            (long long)state_len, (long long)kernel_size, (long long)dilation);
    return -1;
  }
  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  if (!stream) {
    fprintf(stderr, "error: wrap_varlen_causal_conv_with_state: null stream\n");
    return -1;
  }
  return hip_varlen_causal_conv(
      stream, input, weight, cumulative_sequence_length, bias, initial_state,
      output, final_state, total_tokens, channels, batch, kernel_size, dilation,
      state_len, activation, element_size_bytes);
}
