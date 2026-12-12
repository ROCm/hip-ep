/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runtime wrappers for ONNX QuantizeLinear / DequantizeLinear.
//
// This layer is the glue between the lowering ABI (all-i64 scalars plus bare
// shape pointers) and the GPU kernels (hip_quantize_linear /
// hip_dequantize_linear in lib/Runtime/Kernels). It handles:
//   * pulling the stream out of the opaque RuntimeState
//   * axis normalization (the lowering forwards the ONNX attribute verbatim,
//     so it may be negative)
//   * dtype mapping, HIPDNN_EP_DATATYPE_* -> HIP_DTYPE_*
//   * granularity self-check, i.e. whether per-tensor / per-axis / blocked is
//     consistent with scale_shape
//

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"
#include "runtime_types.h"

#include <cstdio>

namespace {

int map_to_hip_dtype(int64_t hipdnn_dtype) {
  switch (hipdnn_dtype) {
  case HIPDNN_EP_DATATYPE_FLOAT:
    return HIP_DTYPE_FLOAT32;
  case HIPDNN_EP_DATATYPE_HALF:
    return HIP_DTYPE_FLOAT16;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return HIP_DTYPE_BFLOAT16;
  case HIPDNN_EP_DATATYPE_INT32:
    return HIP_DTYPE_INT32;
  case HIPDNN_EP_DATATYPE_INT64:
    return HIP_DTYPE_INT64;
  case HIPDNN_EP_DATATYPE_INT8:
    return HIP_DTYPE_INT8;
  case HIPDNN_EP_DATATYPE_UINT8:
    return HIP_DTYPE_UINT8;
  case HIPDNN_EP_DATATYPE_INT16:
    return HIP_DTYPE_INT16;
  case HIPDNN_EP_DATATYPE_UINT16:
    return HIP_DTYPE_UINT16;
  default:
    return -1;
  }
}

int64_t total_elements(const int64_t *shape, int64_t rank) {
  int64_t total = 1;
  for (int64_t i = 0; i < rank; ++i)
    total *= shape[i];
  return total;
}

struct QdqParams {
  void *stream;
  int axis;
  int in_dtype;
  int scale_dtype;
  int out_dtype;
  int64_t total;
};

int prepare_qdq(const char *name, RuntimeState *state, const void *input,
                const void *scale, const void *output,
                const int64_t *input_shape, int64_t input_rank,
                const int64_t *scale_shape, int64_t scale_rank, int64_t axis,
                int64_t block_size, int64_t input_dtype, int64_t scale_dtype,
                int64_t output_dtype, QdqParams *out) {
  if (!state || !input || !scale || !output || !input_shape || !scale_shape) {
    fprintf(stderr, "[REAL] %s: null required argument\n", name);
    return -1;
  }

  int axis_n = static_cast<int>(axis);
  if (axis_n < 0)
    axis_n += static_cast<int>(input_rank);
  // A scalar scale -- rank 0, or the 1-element rank-1 spelling -- is
  // per-tensor, and ONNX ignores axis for it. QDQ exporters routinely leave
  // the schema default of 1 on a rank-1 bias, where it names no dimension, so
  // demanding a valid axis there rejects a conforming graph. Only require one
  // when the scale actually indexes along the axis, which is what the kernel's
  // own granularity check already does.
  bool axis_is_indexed =
      block_size > 0 ||
      (scale_rank > 0 && !(scale_rank == 1 && scale_shape[0] == 1));
  if (axis_is_indexed && (axis_n < 0 || axis_n >= input_rank)) {
    fprintf(stderr,
            "[REAL] %s: axis out of range (input_rank=%lld axis=%lld)\n", name,
            (long long)input_rank, (long long)axis);
    return -1;
  }

  if (block_size > 0) {
    if (scale_rank != input_rank || input_rank == 0) {
      fprintf(stderr,
              "[REAL] %s: blocked quantization needs scale_rank == "
              "input_rank (got %lld vs %lld)\n",
              name, (long long)scale_rank, (long long)input_rank);
      return -1;
    }
    int64_t blocks = scale_shape[axis_n];
    int64_t covered = blocks * block_size;
    if (covered < input_shape[axis_n] ||
        (blocks - 1) * block_size >= input_shape[axis_n]) {
      fprintf(stderr,
              "[REAL] %s: scale extent %lld with block_size %lld does not "
              "cover input extent %lld on axis %d\n",
              name, (long long)blocks, (long long)block_size,
              (long long)input_shape[axis_n], axis_n);
      return -1;
    }
  } else if (scale_rank == 1 && scale_shape[0] != 1 &&
             scale_shape[0] != input_shape[axis_n]) {
    fprintf(stderr,
            "[REAL] %s: per-axis scale length %lld does not match input "
            "extent %lld on axis %d\n",
            name, (long long)scale_shape[0], (long long)input_shape[axis_n],
            axis_n);
    return -1;
  }

  int in_dt = map_to_hip_dtype(input_dtype);
  int scale_dt = map_to_hip_dtype(scale_dtype);
  int out_dt = map_to_hip_dtype(output_dtype);
  if (in_dt < 0 || scale_dt < 0 || out_dt < 0) {
    fprintf(stderr,
            "[REAL] %s: unsupported dtype (input=%s scale=%s output=%s)\n",
            name, hipdnn_ep_datatype_name(input_dtype),
            hipdnn_ep_datatype_name(scale_dtype),
            hipdnn_ep_datatype_name(output_dtype));
    return -1;
  }

  int64_t total = total_elements(input_shape, input_rank);
  if (total <= 0)
    return 1;

  out->stream = hipdnn_ep_state_get_stream(state);
  out->axis = axis_n;
  out->in_dtype = in_dt;
  out->scale_dtype = scale_dt;
  out->out_dtype = out_dt;
  out->total = total;
  return 0;
}

// 4 is the only width the dtype cannot state for itself: ONNX INT4/UINT4
// arrives as an 8-bit dtype carrying just the signedness. Every other value
// has to agree with the dtype, so reject the disagreement here rather than
// hand the kernel a stride neither side agreed on.
// \p allow_32 is set only by the dequantize side, where ONNX admits an int32
// input carrying a quantized conv/gemm bias. QuantizeLinear has no int32
// output in the spec, so the quantize side keeps the width out.
int check_quant_bits(const char *name, int64_t bits, int hip_dtype,
                     int64_t hipdnn_dtype, bool allow_32) {
  if (bits == 4) {
    if (hip_dtype != HIP_DTYPE_INT8 && hip_dtype != HIP_DTYPE_UINT8) {
      fprintf(stderr,
              "error: [REAL] %s: a 4-bit quantized side needs an 8-bit dtype "
              "for its "
              "signedness, got %s\n",
              name, hipdnn_ep_datatype_name(hipdnn_dtype));
      return -1;
    }
    return 0;
  }
  if (bits != 8 && bits != 16 && !(allow_32 && bits == 32)) {
    fprintf(stderr,
            "error: [REAL] %s: unsupported quantized bit width %lld; expected "
            "4, 8, "
            "%s\n",
            name, (long long)bits, allow_32 ? "16, or 32" : "or 16");
    return -1;
  }
  return 0;
}

} // namespace

extern "C" int
wrap_quantize_linear(RuntimeState *state, const void *input, const void *scale,
                     const void *zero_point, void *output,
                     const int64_t *input_shape, int64_t input_rank,
                     const int64_t *scale_shape, int64_t scale_rank,
                     int64_t axis, int64_t block_size, int64_t precision,
                     int64_t saturate, int64_t input_dtype, int64_t scale_dtype,
                     int64_t output_dtype, int64_t output_bits) {
  OP_PROFILE(
      "quantize_linear",
      [&] {
        char b[128];
        snprintf(b, sizeof(b), "axis=%lld bs=%lld ir=%lld sr=%lld bits=%lld",
                 (long long)axis, (long long)block_size, (long long)input_rank,
                 (long long)scale_rank, (long long)output_bits);
        return std::string(b);
      },
      state);

  QdqParams p;
  int rc = prepare_qdq("wrap_quantize_linear", state, input, scale, output,
                       input_shape, input_rank, scale_shape, scale_rank, axis,
                       block_size, input_dtype, scale_dtype, output_dtype, &p);
  if (rc != 0)
    return rc < 0 ? rc : 0;

  if (check_quant_bits("wrap_quantize_linear", output_bits, p.out_dtype,
                       output_dtype, /*allow_32=*/false) != 0)
    return -1;

  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_quantize_linear: input_dtype=%s scale_dtype=%s "
      "output_dtype=%s output_bits=%lld axis=%d block_size=%lld "
      "precision=%lld saturate=%lld has_zp=%d input_rank=%lld scale_rank=%lld "
      "total=%lld\n",
      hipdnn_ep_datatype_name(input_dtype),
      hipdnn_ep_datatype_name(scale_dtype),
      hipdnn_ep_datatype_name(output_dtype), (long long)output_bits, p.axis,
      (long long)block_size, (long long)precision, (long long)saturate,
      zero_point ? 1 : 0, (long long)input_rank, (long long)scale_rank,
      (long long)p.total);

  // `saturate` stops here. Per the ONNX spec it only affects float8 targets,
  // and every quantized type the kernel supports is an integer whose range
  // clamp is unconditional, so forwarding it would only invite the kernel to
  // branch on something that cannot change its result.
  return hip_quantize_linear(
      p.stream, input, scale, zero_point, output, input_shape,
      static_cast<int>(input_rank), scale_shape, static_cast<int>(scale_rank),
      p.axis, static_cast<int>(block_size), static_cast<int>(precision),
      p.in_dtype, p.scale_dtype, p.out_dtype, static_cast<int>(output_bits));
}

extern "C" int wrap_dequantize_linear(
    RuntimeState *state, const void *input, const void *scale,
    const void *zero_point, void *output, const int64_t *input_shape,
    int64_t input_rank, const int64_t *scale_shape, int64_t scale_rank,
    int64_t axis, int64_t block_size, int64_t input_dtype, int64_t scale_dtype,
    int64_t output_dtype, int64_t input_bits) {
  OP_PROFILE(
      "dequantize_linear",
      [&] {
        char b[128];
        snprintf(b, sizeof(b), "axis=%lld bs=%lld ir=%lld sr=%lld bits=%lld",
                 (long long)axis, (long long)block_size, (long long)input_rank,
                 (long long)scale_rank, (long long)input_bits);
        return std::string(b);
      },
      state);

  QdqParams p;
  int rc = prepare_qdq("wrap_dequantize_linear", state, input, scale, output,
                       input_shape, input_rank, scale_shape, scale_rank, axis,
                       block_size, input_dtype, scale_dtype, output_dtype, &p);
  if (rc != 0)
    return rc < 0 ? rc : 0;

  if (check_quant_bits("wrap_dequantize_linear", input_bits, p.in_dtype,
                       input_dtype, /*allow_32=*/true) != 0)
    return -1;

  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_dequantize_linear: input_dtype=%s input_bits=%lld "
      "scale_dtype=%s output_dtype=%s axis=%d block_size=%lld has_zp=%d "
      "input_rank=%lld scale_rank=%lld total=%lld\n",
      hipdnn_ep_datatype_name(input_dtype), (long long)input_bits,
      hipdnn_ep_datatype_name(scale_dtype),
      hipdnn_ep_datatype_name(output_dtype), p.axis, (long long)block_size,
      zero_point ? 1 : 0, (long long)input_rank, (long long)scale_rank,
      (long long)p.total);

  return hip_dequantize_linear(
      p.stream, input, scale, zero_point, output, input_shape,
      static_cast<int>(input_rank), scale_shape, static_cast<int>(scale_rank),
      p.axis, static_cast<int>(block_size), p.in_dtype, p.scale_dtype,
      p.out_dtype, static_cast<int>(input_bits));
}
