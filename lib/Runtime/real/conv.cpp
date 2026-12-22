/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../op_state.h"
#include "dense_gemm.h"
#include "hip_custom_kernels.h"
#include <runtime_types.h>

#include <climits>
#include <cstdint>
#include <cstdio>

//===----------------------------------------------------------------------===//
// Conv — forward convolution via the custom HIP kernel
//===----------------------------------------------------------------------===//
//
// Lowering signature (matches ConvLowering.cpp):
//   wrap_conv(state, input, weights, bias, output,
//             data_type, spatial_rank,
//             N, Cin, Cout,
//             in0, in1, in2,
//             out0, out1, out2,
//             k0..k2, s0..s2, p0..p2 (pad_begin), dil0..dil2,
//             group)
//
// This replaced MIOpen on the forward Conv path. The two differences that
// matter to a caller:
//
//   * `bias` is fused. The MIOpen path could not fuse it -- its
//     miopenConvolutionForwardBias only supports alpha=1/beta=0, i.e. it
//     overwrites rather than accumulates -- so it followed every convolution
//     with a separate miopenOpTensor pass over the whole output. That pass is
//     gone.
//   * There is no op state and no solution cache. MIOpen needed a per-shape
//     Find() and a cached solution; this kernel derives everything from its
//     arguments, so `op_state_slot` is accepted for ABI stability and ignored.
//     The one thing it may want from the runtime is scratch for split-K partial
//     sums; see conv_workspace below.
//
// Only pads_begin is passed. Pad positions are never read, so the trailing pad
// affects nothing except how many output positions exist, and that is already
// in out_d*.

namespace {

// Slot payload shared by Conv and ConvTranspose: both ops emit a construct call
// for their slot. This used to be the MIOpen descriptor/solution table
// (ConvState in real/miopen.cpp). Conv keeps whether its 1x1 GEMM route has an
// exact GEMM LUT point, for the batch it was last asked about.
struct ConvState : OpStateT<ConvState> {
  int64_t gemmBatch = -1;
  bool gemmSelected = false;
};

// A unit-stride, unpadded, ungrouped fp16 1x1 convolution is, per image, the
// GEMM Y[Cout][P] = W[Cout][Cin] * X[Cin][P] + bias[Cout] over the P spatial
// positions, with NCHW as it lies. It runs on the custom dense GEMM (W shared
// through a zero batch stride, bias as an [Cout][1] C) when that request has an
// exact general-family LUT point, which only gfx1151's table carries, and the
// general kernels' 16-byte operand alignment holds. A channels-last input,
// X[P][Cin] per image, is read transposed (transB). Returns 1 when the caller
// should keep hip_conv.
static int conv1x1AsGemm(RuntimeState *state, int32_t op_state_slot,
                         bool channelsLast, const void *input,
                         const void *weights, const void *bias, void *output,
                         int64_t data_type, int64_t N, int64_t Cin,
                         int64_t Cout, int64_t in0, int64_t in1, int64_t in2,
                         int64_t out0, int64_t out1, int64_t out2, int64_t k0,
                         int64_t k1, int64_t k2, int64_t s0, int64_t s1,
                         int64_t s2, int64_t p0, int64_t p1, int64_t p2,
                         int64_t dil0, int64_t dil1, int64_t dil2,
                         int64_t group) {
  using namespace hipdnn_ep::dense_gemm;
  if (data_type != HIPDNN_EP_DATATYPE_HALF || group != 1 || k0 != 1 ||
      k1 != 1 || k2 != 1 || s0 != 1 || s1 != 1 || s2 != 1 || p0 || p1 || p2 ||
      dil0 != 1 || dil1 != 1 || dil2 != 1 || out0 != in0 || out1 != in1 ||
      out2 != in2 || !hipdnn_ep_conv1x1_gemm_enabled())
    return 1;
  int64_t plane, inBatch, outBatch;
  if (!multiply(in0, in1, plane) || !multiply(plane, in2, plane) ||
      !multiply(Cin, plane, inBatch) || !multiply(Cout, plane, outBatch) ||
      N < 1 || N > 65535 || plane > INT_MAX || Cin > INT_MAX ||
      Cout > INT_MAX || inBatch % 8 ||
      ((reinterpret_cast<uintptr_t>(input) |
        reinterpret_cast<uintptr_t>(weights)) &
       15))
    return 1;

  ConvState *cs = ConvState::get_op_state(state, op_state_slot);
  bool selected;
  if (cs && cs->gemmBatch == N) {
    selected = cs->gemmSelected;
  } else {
    selected = hip_gemm_general_selected(
        static_cast<int>(Cout), static_cast<int>(plane), static_cast<int>(Cin),
        0, channelsLast, 0, static_cast<int>(N), bias != nullptr);
    if (cs) {
      cs->gemmBatch = N;
      cs->gemmSelected = selected;
    }
  }
  if (!selected)
    return 1;

  size_t bytes;
  const int64_t tb = channelsLast ? 1 : 0;
  if (!workspaceSize(Cout, plane, Cin, 0, tb, 0, 0, N, bytes) ||
      (bytes && hipdnn_ep_state_ensure_workspace(state, bytes)))
    return 1;
  int rc = launchBatched(
      hipdnn_ep_state_get_stream(state), weights, input, bias, output, Cout,
      plane, Cin, 1.0f, bias ? 1.0f : 0.0f, 0, tb, 0, 0, N, 0, inBatch, 0,
      outBatch, bytes ? hipdnn_ep_state_get_workspace(state) : nullptr, bytes,
      bias ? Cout : 1, 1);
  RUNTIME_DEBUG_LOG("[REAL] wrap_conv: 1x1 as GEMM M=%lld N=%lld K=%lld B=%lld "
                    "tb=%lld rc=%d\n",
                    (long long)Cout, (long long)plane, (long long)Cin,
                    (long long)N, (long long)tb, rc);
  return rc ? 1 : 0;
}

} // namespace

extern "C" int8_t hipdnn_ep_op_state_construct_conv(RuntimeState *state,
                                                    int32_t slot) {
  hipdnn_ep_op_state_set(state, slot, ConvState::create().release());
  return 0;
}

// Split-K workspace for hip_conv, served from the session's conv scratch: one
// buffer shared by every convolution on the session stream, grown on demand and
// freed with the session. Reuse across convolutions is safe because the stream
// serialises them. Returning NULL (allocation failure) is not an error -- the
// kernel falls back to a plan that needs no workspace.
static void *conv_workspace(void *ctx, size_t bytes) {
  auto *state = static_cast<RuntimeState *>(ctx);
  if (hipdnn_ep_state_ensure_conv_scratch(state, bytes) != 0)
    return nullptr;
  return hipdnn_ep_state_get_conv_scratch(state);
}

static int hipdnn_ep_to_hip_dtype(int64_t data_type) {
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_FLOAT:
    return HIP_DTYPE_FLOAT32;
  case HIPDNN_EP_DATATYPE_HALF:
    return HIP_DTYPE_FLOAT16;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return HIP_DTYPE_BFLOAT16;
  case HIPDNN_EP_DATATYPE_INT32:
    return HIP_DTYPE_INT32;
  default:
    return -1;
  }
}

int wrap_conv(RuntimeState *state, int32_t op_state_slot, const void *input,
              const void *weights, const void *bias, void *output,
              int64_t data_type, int64_t spatial_rank, int64_t N, int64_t Cin,
              int64_t Cout, int64_t in0, int64_t in1, int64_t in2, int64_t out0,
              int64_t out1, int64_t out2, int64_t k0, int64_t k1, int64_t k2,
              int64_t s0, int64_t s1, int64_t s2, int64_t p0, int64_t p1,
              int64_t p2, int64_t dil0, int64_t dil1, int64_t dil2,
              int64_t group) {
  OP_PROFILE(
      "conv",
      [&] {
        char b[128];
        snprintf(b, sizeof(b),
                 "%lldx%lldx[%lld,%lld,%lld],k=%lldx[%lld,%lld,%lld],g=%lld,%s",
                 (long long)N, (long long)Cin, (long long)in0, (long long)in1,
                 (long long)in2, (long long)Cout, (long long)k0, (long long)k1,
                 (long long)k2, (long long)group,
                 hipdnn_ep_datatype_name(data_type));
        return std::string(b);
      },
      state);

  if (!state || !input || !weights || !output) {
    fprintf(stderr, "error: [REAL] wrap_conv: null argument\n");
    return -1;
  }
  if (spatial_rank < 1 || spatial_rank > 3) {
    fprintf(stderr, "error: [REAL] wrap_conv: unsupported spatial_rank %lld\n",
            (long long)spatial_rank);
    return -1;
  }
  if (group < 1 || Cin % group != 0 || Cout % group != 0) {
    fprintf(
        stderr,
        "error: [REAL] wrap_conv: group %lld does not divide Cin %lld / Cout "
        "%lld\n",
        (long long)group, (long long)Cin, (long long)Cout);
    return -1;
  }

  int hip_dtype = hipdnn_ep_to_hip_dtype(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr, "error: [REAL] wrap_conv: unsupported data_type %lld\n",
            (long long)data_type);
    return -1;
  }

  if (conv1x1AsGemm(state, op_state_slot, false, input, weights, bias, output,
                    data_type, N, Cin, Cout, in0, in1, in2, out0, out1, out2,
                    k0, k1, k2, s0, s1, s2, p0, p1, p2, dil0, dil1, dil2,
                    group) == 0)
    return 0;

  // hip_conv caches no solution. Its split-K plans take their partial-sum
  // workspace from the session's conv scratch, through the callback below,
  // only when a shape wants one.
  void *stream = hipdnn_ep_state_get_stream(state);

  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_conv: dtype=%s(%lld) spatial_rank=%lld N=%lld Cin=%lld "
      "Cout=%lld group=%lld in=[%lld,%lld,%lld] out=[%lld,%lld,%lld] "
      "k=[%lld,%lld,%lld] s=[%lld,%lld,%lld] pbegin=[%lld,%lld,%lld] "
      "dil=[%lld,%lld,%lld] bias=%s\n",
      hipdnn_ep_datatype_name(data_type), (long long)data_type,
      (long long)spatial_rank, (long long)N, (long long)Cin, (long long)Cout,
      (long long)group, (long long)in0, (long long)in1, (long long)in2,
      (long long)out0, (long long)out1, (long long)out2, (long long)k0,
      (long long)k1, (long long)k2, (long long)s0, (long long)s1, (long long)s2,
      (long long)p0, (long long)p1, (long long)p2, (long long)dil0,
      (long long)dil1, (long long)dil2, bias ? "yes" : "null");

  int rc = hip_conv(stream, input, weights, bias, output, hip_dtype,
                    static_cast<int>(spatial_rank), N, Cin, Cout, in0, in1, in2,
                    out0, out1, out2, k0, k1, k2, s0, s1, s2, p0, p1, p2, dil0,
                    dil1, dil2, group, conv_workspace, state);
  if (rc != 0) {
    fprintf(stderr, "error: [REAL] wrap_conv: kernel launch failed (%d)\n", rc);
    return -1;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_conv: completed successfully\n");
  return 0;
}

// wrap_conv's arguments for a hip.conv with input_channels_last: the input is
// [N, in0, in1, in2, Cin], and the compiler emits it only for an ungrouped 1x1
// convolution with unit stride and no padding or dilation. The GEMM route reads
// that layout directly. Otherwise the input is transposed to [N, Cin, in...] in
// the session workspace and hip_conv runs as wrap_conv would; hip_conv's own
// scratch is the separate conv scratch.
int wrap_conv_channels_last_input(
    RuntimeState *state, int32_t op_state_slot, const void *input,
    const void *weights, const void *bias, void *output, int64_t data_type,
    int64_t spatial_rank, int64_t N, int64_t Cin, int64_t Cout, int64_t in0,
    int64_t in1, int64_t in2, int64_t out0, int64_t out1, int64_t out2,
    int64_t k0, int64_t k1, int64_t k2, int64_t s0, int64_t s1, int64_t s2,
    int64_t p0, int64_t p1, int64_t p2, int64_t dil0, int64_t dil1,
    int64_t dil2, int64_t group) {
  OP_PROFILE(
      "conv",
      [&] {
        char b[128];
        snprintf(b, sizeof(b),
                 "%lldx[%lld,%lld,%lld]x%lld,k=%lldx[1,1,1],g=1,%s,"
                 "channels_last",
                 (long long)N, (long long)in0, (long long)in1, (long long)in2,
                 (long long)Cin, (long long)Cout,
                 hipdnn_ep_datatype_name(data_type));
        return std::string(b);
      },
      state);

  using namespace hipdnn_ep::dense_gemm;
  int hip_dtype = hipdnn_ep_to_hip_dtype(data_type);
  int64_t plane, count;
  if (!state || !input || !weights || !output || spatial_rank < 1 ||
      spatial_rank > 3 || hip_dtype < 0 || group != 1 || k0 != 1 || k1 != 1 ||
      k2 != 1 || s0 != 1 || s1 != 1 || s2 != 1 || p0 || p1 || p2 || dil0 != 1 ||
      dil1 != 1 || dil2 != 1 || out0 != in0 || out1 != in1 || out2 != in2 ||
      !multiply(in0, in1, plane) || !multiply(plane, in2, plane) ||
      !multiply(N, plane, count) || !multiply(count, Cin, count)) {
    fprintf(stderr, "error: [REAL] wrap_conv_channels_last_input: invalid "
                    "arguments or not a plain 1x1 convolution\n");
    return -1;
  }

  if (conv1x1AsGemm(state, op_state_slot, true, input, weights, bias, output,
                    data_type, N, Cin, Cout, in0, in1, in2, out0, out1, out2,
                    k0, k1, k2, s0, s1, s2, p0, p1, p2, dil0, dil1, dil2,
                    group) == 0)
    return 0;

  const int elem =
      hip_dtype == HIP_DTYPE_FLOAT32 || hip_dtype == HIP_DTYPE_INT32 ? 4 : 2;
  size_t bytes;
  if (!byteSize(count, elem, bytes) ||
      hipdnn_ep_state_ensure_workspace(state, bytes)) {
    fprintf(stderr, "error: [REAL] wrap_conv_channels_last_input: no "
                    "workspace for the channels-first input\n");
    return -1;
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  void *channelsFirst = hipdnn_ep_state_get_workspace(state);
  // [N][P][Cin] -> [N][Cin][P].
  int rc =
      hip_transpose_2d_tiled(stream, input, channelsFirst, N, plane, Cin, elem);
  if (rc == 1) {
    const int64_t shape[3] = {N, plane, Cin}, perm[3] = {0, 2, 1};
    rc = hip_transpose(stream, input, channelsFirst, 3, shape, perm, count,
                       elem);
  }
  if (rc == 0)
    rc = hip_conv(stream, channelsFirst, weights, bias, output, hip_dtype,
                  static_cast<int>(spatial_rank), N, Cin, Cout, in0, in1, in2,
                  out0, out1, out2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1,
                  conv_workspace, state);
  if (rc != 0) {
    fprintf(stderr,
            "error: [REAL] wrap_conv_channels_last_input: launch failed (%d)\n",
            rc);
    return -1;
  }
  return 0;
}
