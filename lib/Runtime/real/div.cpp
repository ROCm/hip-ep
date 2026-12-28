/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Div: y = lhs / rhs with ONNX multidirectional broadcast (rank <= 4).
//
// Operand shapes are passed as 4D (N, C, H, W); the compiler left-pads
// ranks 1-3 with 1. A broadcasting float Div runs in the native broadcasting
// kernel (hip_elementwise_binary_bcast), which divides in f32 (in f64 for f64).
// Otherwise, when lhs or rhs does not match the output shape, hip_expand
// materialises the broadcast into the per-session workspace, then
// hip_elementwise_div runs on same-shape buffers. Div is not commutative --
// operands are never swapped.
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <cstdio>

static int div_hipdnn_to_hip_dtype(int64_t hipdnn_type) {
  switch (hipdnn_type) {
  case HIPDNN_EP_DATATYPE_HALF:
    return HIP_DTYPE_FLOAT16;
  case HIPDNN_EP_DATATYPE_FLOAT:
    return HIP_DTYPE_FLOAT32;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return HIP_DTYPE_BFLOAT16;
  case HIPDNN_EP_DATATYPE_DOUBLE:
    return HIP_DTYPE_FLOAT64;
  case HIPDNN_EP_DATATYPE_INT32:
    return HIP_DTYPE_INT32;
  case HIPDNN_EP_DATATYPE_INT64:
    return HIP_DTYPE_INT64;
  default:
    return -1;
  }
}

// Broadcast expansion only copies payloads. Use an integer instantiation of
// the same width so FP16 subnormal bit patterns are not altered by a half
// typed load/store before the actual division.
static int div_expand_hip_dtype(int64_t hipdnn_type) {
  switch (hipdnn_ep_datatype_size(hipdnn_type)) {
  case 1:
    return HIP_DTYPE_INT8;
  case 2:
    return HIP_DTYPE_INT16;
  case 4:
    return HIP_DTYPE_INT32;
  case 8:
    return HIP_DTYPE_INT64;
  default:
    return -1;
  }
}

int wrap_div(RuntimeState *state, void *lhs, void *rhs, void *output,
             int64_t lhs_n, int64_t lhs_c, int64_t lhs_h, int64_t lhs_w,
             int64_t rhs_n, int64_t rhs_c, int64_t rhs_h, int64_t rhs_w,
             int64_t out_n, int64_t out_c, int64_t out_h, int64_t out_w,
             int64_t data_type) {
  OP_PROFILE(
      "div",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "%lldx%lldx%lldx%lld", (long long)out_n,
                 (long long)out_c, (long long)out_h, (long long)out_w);
        return std::string(b);
      },
      state);

  if (!state || !lhs || !rhs || !output) {
    fprintf(stderr, "error: [REAL] wrap_div: null argument\n");
    return -1;
  }

  const int64_t out_vol = out_n * out_c * out_h * out_w;
  if (out_vol <= 0)
    return 0;

  int hip_dtype = div_hipdnn_to_hip_dtype(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr,
            "error: [REAL] wrap_div: unsupported data_type=%s(%lld) "
            "(supported: f16, bf16, f32, f64, i32, i64)\n",
            hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);

  const bool lhs_eq_out =
      (lhs_n == out_n && lhs_c == out_c && lhs_h == out_h && lhs_w == out_w);
  const bool rhs_eq_out =
      (rhs_n == out_n && rhs_c == out_c && rhs_h == out_h && rhs_w == out_w);

  void *lhs_use = lhs;
  void *rhs_use = rhs;

  const bool is_float =
      hip_dtype == HIP_DTYPE_FLOAT16 || hip_dtype == HIP_DTYPE_BFLOAT16 ||
      hip_dtype == HIP_DTYPE_FLOAT32 || hip_dtype == HIP_DTYPE_FLOAT64;
  if (is_float && (!lhs_eq_out || !rhs_eq_out)) {
    const int64_t lhs_shape[4] = {lhs_n, lhs_c, lhs_h, lhs_w};
    const int64_t rhs_shape[4] = {rhs_n, rhs_c, rhs_h, rhs_w};
    const int64_t out_shape[4] = {out_n, out_c, out_h, out_w};
    int rc = hip_elementwise_binary_bcast(stream, lhs, rhs, output, lhs_shape,
                                          rhs_shape, out_shape, /*op=div*/ 4,
                                          hip_dtype);
    // -2: output exceeds the kernel's 32-bit index range; expand instead.
    if (rc != -2) {
      RUNTIME_DEBUG_LOG("[REAL] wrap_div: native broadcast out=[%lld,%lld,"
                        "%lld,%lld], dtype=%s\n",
                        (long long)out_n, (long long)out_c, (long long)out_h,
                        (long long)out_w, hipdnn_ep_datatype_name(data_type));
      return rc;
    }
  }

  if (!lhs_eq_out || !rhs_eq_out) {
    const int64_t elem_bytes = hipdnn_ep_datatype_size(data_type);
    const int expand_dtype = div_expand_hip_dtype(data_type);
    if (expand_dtype < 0) {
      fprintf(stderr, "error: [REAL] wrap_div: unsupported expand data type\n");
      return -1;
    }
    const size_t per_side = static_cast<size_t>(out_vol * elem_bytes);
    const size_t needed = per_side * static_cast<size_t>((!lhs_eq_out ? 1 : 0) +
                                                         (!rhs_eq_out ? 1 : 0));
    if (hipdnn_ep_state_ensure_workspace(state, needed) != 0) {
      fprintf(stderr,
              "error: [REAL] wrap_div: workspace ensure failed (%zu bytes)\n",
              needed);
      return -1;
    }
    void *ws = hipdnn_ep_state_get_workspace(state);
    uint8_t *ws_byte = static_cast<uint8_t *>(ws);
    const int64_t out_shape[4] = {out_n, out_c, out_h, out_w};

    if (!lhs_eq_out) {
      const int64_t in_lhs[4] = {lhs_n, lhs_c, lhs_h, lhs_w};
      int rc = hip_expand(stream, lhs, ws_byte, in_lhs, 4, out_shape, 4,
                          expand_dtype);
      if (rc != 0) {
        fprintf(stderr, "error: [REAL] wrap_div: hip_expand(lhs) failed (%d)\n",
                rc);
        return -1;
      }
      lhs_use = ws_byte;
      ws_byte += per_side;
    }
    if (!rhs_eq_out) {
      const int64_t in_rhs[4] = {rhs_n, rhs_c, rhs_h, rhs_w};
      int rc = hip_expand(stream, rhs, ws_byte, in_rhs, 4, out_shape, 4,
                          expand_dtype);
      if (rc != 0) {
        fprintf(stderr, "error: [REAL] wrap_div: hip_expand(rhs) failed (%d)\n",
                rc);
        return -1;
      }
      rhs_use = ws_byte;
    }

    RUNTIME_DEBUG_LOG(
        "[REAL] wrap_div: broadcast expand lhs%s rhs%s -> out=[%lld,%lld,%lld,"
        "%lld]\n",
        lhs_eq_out ? "(ok)" : "(expanded)", rhs_eq_out ? "(ok)" : "(expanded)",
        (long long)out_n, (long long)out_c, (long long)out_h, (long long)out_w);
  } else {
    RUNTIME_DEBUG_LOG(
        "[REAL] wrap_div: same-shape out=[%lld,%lld,%lld,%lld], dtype=%s\n",
        (long long)out_n, (long long)out_c, (long long)out_h, (long long)out_w,
        hipdnn_ep_datatype_name(data_type));
  }

  return hip_elementwise_div(stream, lhs_use, rhs_use, output, out_vol,
                             hip_dtype);
}
