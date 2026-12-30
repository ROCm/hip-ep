/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "dense_gemm.h"
#include "hip_custom_kernels.h"
#include "runtime_types.h"

#include <climits>
#include <cstdio>
#include <functional>

static int hipdnn_ep_to_hip_dtype_elementwise_unary(int64_t data_type) {
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_FLOAT:
    return HIP_DTYPE_FLOAT32;
  case HIPDNN_EP_DATATYPE_HALF:
    return HIP_DTYPE_FLOAT16;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return HIP_DTYPE_BFLOAT16;
  case HIPDNN_EP_DATATYPE_DOUBLE:
    return HIP_DTYPE_FLOAT64;
  default:
    return -1;
  }
}

//===----------------------------------------------------------------------===//
// Standalone Softmax (Custom HIP Kernel)
//===----------------------------------------------------------------------===//
// `ConvertHipToLLVM`'s `MiopenSoftmaxOpLowering` for `onnx.Softmax` paths
// outside fused attention (vision encoder self-attention, primarily; text
// decoders fuse softmax inside hip.gqa and don't reach this path).
// Dispatches to `hip_softmax_row_2d` (custom HIP kernel) — row-wise softmax
// over a contiguous row-major [rows, cols] buffer with `cols` = the softmax
// axis size (the last dim of the flattened input). Any other axis goes to
// `hip_softmax_strided_typed` below.
//
// `data_type` is the HIPDNN_EP_DATATYPE_* code of the MemRef element type
// (FLOAT, HALF or BFLOAT16). It selects the kernel; any other code is an
// error rather than a guess from the element size, because f16 and bf16 have
// the same size and different bit layouts.
//
// The symbol was `hip_miopen_softmax` while its last argument was the element
// size. It was renamed with the switch to a dtype code, so a cached artifact
// built against the old ABI fails to resolve the call instead of reading an
// element size as a dtype.
//
// Reusing `hip_gqa_softmax_inplace` (from gqa_kernel.hip) would not work:
// that kernel is column-wise over a GQA-specific layout AND its launcher
// only spawns `total_head_queries` blocks, not `total_head_queries * cols`.
// A standalone softmax wired to that path produces NaN downstream.
//
// `io` is null for a float tensor. With it, `data_type` is the 8- or 16-bit
// integer type of the codes in `input` and `output`, and the kernel
// dequantizes and quantizes them (hip_softmax_typed_qdq); `log` is then
// false.
static int softmax_typed(RuntimeState *state, const void *input, void *output,
                         int64_t rows, int64_t cols, int64_t data_type,
                         bool log, const hip_qdq_io_t *io) {
  RuntimeState *st = state;
  const char *name = log ? "hip_log_softmax_typed" : "hip_softmax_typed";
  OP_PROFILE(
      log ? "log_softmax" : "softmax",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "%lldx%lld", (long long)rows, (long long)cols);
        return std::string(b);
      },
      st);
  // A nonzero status also goes to the device error flag for compatibility
  // with older artifacts.
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };

  // An empty tensor has nothing to normalize; its buffers may be null.
  if (rows == 0 || cols == 0)
    return 0;
  if (!state || !input || !output) {
    fprintf(stderr, "[REAL] %s: null argument\n", name);
    return finish(-1);
  }
  if (rows < 0 || cols < 0 || rows > INT_MAX || cols > INT_MAX) {
    fprintf(stderr, "[REAL] %s: invalid dims rows=%lld cols=%lld\n", name,
            (long long)rows, (long long)cols);
    return finish(-1);
  }

  void *stream = hipdnn_ep_state_get_stream(st);

  RUNTIME_DEBUG_LOG("[REAL] %s: rows=%lld cols=%lld data_type=%s\n", name,
                    (long long)rows, (long long)cols,
                    hipdnn_ep_datatype_name(data_type));

  // The kernel reads `input` and writes `output` directly, and tolerates the
  // two being the same buffer, so no staging copy is needed either way. This
  // op used to copy input over output and softmax the copy in place, which
  // moved as many bytes again as the softmax itself and so cost the op double
  // its compulsory traffic regardless of how fast the kernel was.
  const int r = static_cast<int>(rows);
  const int c = static_cast<int>(cols);
  if (io) {
    int hip_dtype = -1;
    switch (data_type) {
    case HIPDNN_EP_DATATYPE_INT8:
      hip_dtype = HIP_DTYPE_INT8;
      break;
    case HIPDNN_EP_DATATYPE_UINT8:
      hip_dtype = HIP_DTYPE_UINT8;
      break;
    case HIPDNN_EP_DATATYPE_INT16:
      hip_dtype = HIP_DTYPE_INT16;
      break;
    case HIPDNN_EP_DATATYPE_UINT16:
      hip_dtype = HIP_DTYPE_UINT16;
      break;
    default:
      fprintf(stderr,
              "[REAL] hip_softmax_typed_qdq: unsupported data_type=%s(%lld)\n",
              hipdnn_ep_datatype_name(data_type), (long long)data_type);
      return finish(-1);
    }
    return finish(
        hip_softmax_row_2d_qdq(stream, input, output, r, c, hip_dtype, io));
  }
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_FLOAT:
    return finish(log ? hip_log_softmax_row_2d_fp32(stream, input, output, r, c)
                      : hip_softmax_row_2d_fp32(stream, input, output, r, c));
  case HIPDNN_EP_DATATYPE_HALF:
    return finish(log ? hip_log_softmax_row_2d(stream, input, output, r, c)
                      : hip_softmax_row_2d(stream, input, output, r, c));
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return finish(log ? hip_log_softmax_row_2d_bf16(stream, input, output, r, c)
                      : hip_softmax_row_2d_bf16(stream, input, output, r, c));
  default:
    fprintf(stderr, "[REAL] %s: unsupported data_type=%s(%lld)\n", name,
            hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return finish(-1);
  }
}

// hip.miopen.softmax over an axis that is not the last: the input is a
// contiguous [outer, axis_len, inner] buffer and each group of axis_len values
// is `inner` elements apart. The same data_type codes as hip_softmax_typed.
// inner == 1 is routed to the row kernels inside the launcher.
extern "C" int hip_softmax_strided_typed(RuntimeState *state, const void *input,
                                         void *output, int64_t outer,
                                         int64_t axis_len, int64_t inner,
                                         int64_t data_type) {
  RuntimeState *st = state;
  OP_PROFILE(
      "softmax_strided",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "%lldx%lldx%lld", (long long)outer,
                 (long long)axis_len, (long long)inner);
        return std::string(b);
      },
      st);
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };

  // An empty tensor has nothing to normalize; its buffers may be null.
  if (outer == 0 || axis_len == 0 || inner == 0)
    return 0;
  if (!state || !input || !output) {
    fprintf(stderr, "[REAL] hip_softmax_strided_typed: null argument\n");
    return finish(-1);
  }
  if (outer < 0 || axis_len < 0 || inner < 0 || outer > INT_MAX ||
      axis_len > INT_MAX || inner > INT_MAX) {
    fprintf(stderr,
            "[REAL] hip_softmax_strided_typed: invalid dims outer=%lld "
            "axis_len=%lld inner=%lld\n",
            (long long)outer, (long long)axis_len, (long long)inner);
    return finish(-1);
  }

  void *stream = hipdnn_ep_state_get_stream(st);

  RUNTIME_DEBUG_LOG(
      "[REAL] hip_softmax_strided_typed: outer=%lld axis_len=%lld inner=%lld "
      "data_type=%s\n",
      (long long)outer, (long long)axis_len, (long long)inner,
      hipdnn_ep_datatype_name(data_type));

  switch (data_type) {
  case HIPDNN_EP_DATATYPE_FLOAT:
    return finish(hip_softmax_strided_fp32(stream, input, output, outer,
                                           axis_len, inner));
  case HIPDNN_EP_DATATYPE_HALF:
    return finish(hip_softmax_strided_fp16(stream, input, output, outer,
                                           axis_len, inner));
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return finish(hip_softmax_strided_bf16(stream, input, output, outer,
                                           axis_len, inner));
  default:
    fprintf(
        stderr,
        "[REAL] hip_softmax_strided_typed: unsupported data_type=%s(%lld)\n",
        hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return finish(-1);
  }
}

extern "C" int hip_softmax_typed(RuntimeState *state, const void *input,
                                 void *output, int64_t rows, int64_t cols,
                                 int64_t data_type) {
  return softmax_typed(state, input, output, rows, cols, data_type,
                       /*log=*/false, nullptr);
}

// Log softmax over the last axis, x - max - log(sum(exp(x - max))), with the
// contract of hip_softmax_typed.
extern "C" int hip_log_softmax_typed(RuntimeState *state, const void *input,
                                     void *output, int64_t rows, int64_t cols,
                                     int64_t data_type) {
  return softmax_typed(state, input, output, rows, cols, data_type,
                       /*log=*/true, nullptr);
}

// hip.miopen.softmax with quantized I/O (its qdq_* attributes): the softmax
// of the dequantized codes, quantized, in the one kernel. The four trailing
// arguments are those every `*_qdq` entry takes.
extern "C" int hip_softmax_typed_qdq(RuntimeState *state, const void *input,
                                     void *output, int64_t rows, int64_t cols,
                                     int64_t data_type, float input_scale,
                                     int64_t input_zp, float output_scale,
                                     int64_t output_zp) {
  hip_qdq_io_t io = {input_scale, static_cast<int32_t>(input_zp), output_scale,
                     static_cast<int32_t>(output_zp)};
  return softmax_typed(state, input, output, rows, cols, data_type,
                       /*log=*/false, &io);
}

// hip.scaled_masked_softmax: softmax over the last axis of [outer, R, C]
// scores after the scale and the row_ids[r] == col_ids[c] mask (masked
// elements take `fill`). The ids stay on the device; the kernel compares them
// per element, so nothing here reads device memory.
extern "C" int
hip_scaled_masked_softmax(void *state, const void *input, const void *row_ids,
                          const void *col_ids, void *output, int64_t outer,
                          int64_t rows, int64_t cols, int64_t row_ids_len,
                          int64_t col_ids_len, int64_t elem_size_bytes,
                          float scale, float fill) {
  RuntimeState *st = static_cast<RuntimeState *>(state);
  OP_PROFILE(
      "scaled_masked_softmax",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "%lldx%lldx%lld", (long long)outer,
                 (long long)rows, (long long)cols);
        return std::string(b);
      },
      st);
  if (!state || !input || !row_ids || !col_ids || !output) {
    fprintf(stderr, "[REAL] hip_scaled_masked_softmax: null argument\n");
    return -1;
  }
  int rc = hip_softmax_row_scaled_masked(
      hipdnn_ep_state_get_stream(st), input, output,
      static_cast<const int64_t *>(row_ids), row_ids_len,
      static_cast<const int64_t *>(col_ids), col_ids_len, outer, rows, cols,
      scale, fill, static_cast<int>(elem_size_bytes));
  if (rc != 0)
    fprintf(stderr,
            "[REAL] hip_scaled_masked_softmax: rejected outer=%lld R=%lld "
            "C=%lld row_ids=%lld col_ids=%lld elem_size=%lld\n",
            (long long)outer, (long long)rows, (long long)cols,
            (long long)row_ids_len, (long long)col_ids_len,
            (long long)elem_size_bytes);
  return rc;
}

//===----------------------------------------------------------------------===//
// GELU Activation (Custom HIP Kernel)
//===----------------------------------------------------------------------===//
//
// Applies GELU activation using custom HIP kernel (hip_elementwise_gelu).
// Supports two modes (per ONNX Gelu spec):
//   - Exact (erf):  GELU(x) = x * 0.5 * (1.0 + erf(x / sqrt(2.0)))
//   - Tanh approx:  GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 *
//   x³)))
// Supports data types: f32, f16, bf16, f64.
//===----------------------------------------------------------------------===//

int wrap_gelu(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t data_type, int64_t approximate) {
  OP_PROFILE(
      "gelu",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "n=%lld", (long long)num_elements);
        return std::string(b);
      },
      state);
  if (!state || !input || !output) {
    fprintf(stderr, "error: [REAL] wrap_gelu: null argument\n");
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  int hip_dtype = hipdnn_ep_to_hip_dtype_elementwise_unary(data_type);

  if (hip_dtype < 0) {
    fprintf(stderr, "error: [REAL] wrap_gelu: unsupported data_type %lld\n",
            (long long)data_type);
    return -1;
  }

  const char *type_name = hipdnn_ep_datatype_name(data_type);
  int64_t elem_size = hipdnn_ep_datatype_size(data_type);
  const char *mode_name = (approximate == 1) ? "tanh" : "erf";
  RUNTIME_DEBUG_LOG("[REAL] wrap_gelu: num_elements=%lld, data_type=%s(%lld), "
                    "approximate=%s(%lld), element_size=%lld bytes, "
                    "total_size=%lld bytes\n",
                    (long long)num_elements, type_name, (long long)data_type,
                    mode_name, (long long)approximate, (long long)elem_size,
                    (long long)(num_elements * elem_size));

  // Call custom HIP kernel with approximate mode
  int result = hip_elementwise_gelu(stream, input, output, num_elements,
                                    hip_dtype, approximate);

  if (result != 0) {
    fprintf(stderr, "error: [REAL] wrap_gelu: kernel launch failed (%d)\n",
            result);
    return -1;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_gelu: completed successfully\n");
  return 0;
}

//===----------------------------------------------------------------------===//
// Softplus Activation (Custom HIP Kernel)
//===----------------------------------------------------------------------===//
//
// Applies softplus element-wise via hip_softplus. Formula matches MIOpen's
// miopenActivationSOFTRELU device path (ActivationFunction_BNLL on packed 1D
// tensors): y = x + log(1 + exp(-x)) when x > 0, else log(1 + exp(x)).
// Supports f32 and f16 only.
//===----------------------------------------------------------------------===//

int wrap_softplus(RuntimeState *state, void *input, void *output,
                  int64_t num_elements, int64_t data_type) {
  OP_PROFILE(
      "softplus",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "n=%lld", (long long)num_elements);
        return std::string(b);
      },
      state);
  if (!state || !input || !output) {
    fprintf(stderr, "error: [REAL] wrap_softplus: null argument\n");
    return -1;
  }

  int hip_dtype = hipdnn_ep_to_hip_dtype_elementwise_unary(data_type);
  if (hip_dtype != HIP_DTYPE_FLOAT32 && hip_dtype != HIP_DTYPE_FLOAT16) {
    fprintf(
        stderr,
        "error: [REAL] wrap_softplus: unsupported data_type %s(%lld); only f32 "
        "and f16 are supported\n",
        hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_softplus: num_elements=%lld, data_type=%s(%lld)\n",
      (long long)num_elements, hipdnn_ep_datatype_name(data_type),
      (long long)data_type);

  int result = hip_softplus(stream, input, output, num_elements, hip_dtype);
  if (result != 0) {
    fprintf(stderr, "error: [REAL] wrap_softplus: kernel launch failed (%d)\n",
            result);
    return -1;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_softplus: completed successfully\n");
  return 0;
}

int wrap_leaky_relu(RuntimeState *state, void *input, void *output,
                    int64_t num_elements, int64_t data_type, double alpha) {
  OP_PROFILE(
      "leaky_relu",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "n=%lld", (long long)num_elements);
        return std::string(b);
      },
      state);
  if (!state || !input || !output) {
    fprintf(stderr, "error: [REAL] wrap_leaky_relu: null argument\n");
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  int hip_dtype = hipdnn_ep_to_hip_dtype_elementwise_unary(data_type);

  if (hip_dtype < 0) {
    fprintf(stderr,
            "error: [REAL] wrap_leaky_relu: unsupported data_type %lld\n",
            (long long)data_type);
    return -1;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_leaky_relu: num_elements=%lld, "
                    "data_type=%s(%lld), alpha=%f\n",
                    (long long)num_elements, hipdnn_ep_datatype_name(data_type),
                    (long long)data_type, alpha);

  int result =
      hip_leaky_relu(stream, input, output, num_elements, hip_dtype, alpha);

  if (result != 0) {
    fprintf(stderr,
            "error: [REAL] wrap_leaky_relu: kernel launch failed (%d)\n",
            result);
    return -1;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_leaky_relu: completed successfully\n");
  return 0;
}

int wrap_prelu(RuntimeState *state, void *x, void *slope, void *output,
               const int64_t *x_shape, int64_t x_rank,
               const int64_t *slope_shape, int64_t slope_rank,
               const int64_t *out_shape, int64_t out_rank, int64_t data_type) {
  OP_PROFILE(
      "prelu",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "rank=%lld", (long long)out_rank);
        return std::string(b);
      },
      state);
  if (!state || !x || !slope || !output) {
    fprintf(stderr, "error: [REAL] wrap_prelu: null argument\n");
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  int hip_dtype = hipdnn_ep_to_hip_dtype_elementwise_unary(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr, "error: [REAL] wrap_prelu: unsupported data_type %lld\n",
            (long long)data_type);
    return -1;
  }

  int result = hip_prelu(stream, x, slope, output, x_shape, x_rank, slope_shape,
                         slope_rank, out_shape, out_rank, hip_dtype);
  if (result != 0) {
    fprintf(stderr, "error: [REAL] wrap_prelu: kernel launch failed (%d)\n",
            result);
    return -1;
  }
  return 0;
}

int wrap_lrn(RuntimeState *state, const void *input, void *output, int64_t n,
             int64_t channels, int64_t spatial, int64_t size, double alpha,
             double beta, double bias, int64_t data_type) {
  OP_PROFILE(
      "lrn",
      [&] {
        char buf[96];
        snprintf(buf, sizeof(buf), "%lldx%lldx%lld,size=%lld", (long long)n,
                 (long long)channels, (long long)spatial, (long long)size);
        return std::string(buf);
      },
      state);
  if (!state || !input || !output) {
    fprintf(stderr, "error: [REAL] wrap_lrn: null argument\n");
    return -1;
  }
  if (n < 0 || channels < 0 || spatial < 0 || size < 1) {
    fprintf(stderr, "error: [REAL] wrap_lrn: invalid geometry\n");
    return -1;
  }

  int hip_dtype = hipdnn_ep_to_hip_dtype_elementwise_unary(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr, "error: [REAL] wrap_lrn: unsupported data_type %lld\n",
            (long long)data_type);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  int result = hip_lrn(stream, input, output, n, channels, spatial, size, alpha,
                       beta, bias, hip_dtype);
  if (result != 0) {
    fprintf(stderr, "error: [REAL] wrap_lrn: kernel launch failed (%d)\n",
            result);
    return -1;
  }
  return 0;
}

int wrap_swish(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type, double alpha,
               double input_scale) {
  OP_PROFILE(
      "swish",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "n=%lld", (long long)num_elements);
        return std::string(b);
      },
      state);
  if (!state || !input || !output) {
    fprintf(stderr, "error: [REAL] wrap_swish: null argument\n");
    return -1;
  }

  int hip_dtype = hipdnn_ep_to_hip_dtype_elementwise_unary(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr, "error: [REAL] wrap_swish: unsupported data_type %lld\n",
            (long long)data_type);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  RUNTIME_DEBUG_LOG("[REAL] wrap_swish: num_elements=%lld, "
                    "data_type=%s(%lld), alpha=%f, input_scale=%f\n",
                    (long long)num_elements, hipdnn_ep_datatype_name(data_type),
                    (long long)data_type, alpha, input_scale);

  int result = hip_swish(stream, input, output, num_elements, hip_dtype, alpha,
                         input_scale);
  if (result != 0) {
    fprintf(stderr, "error: [REAL] wrap_swish: kernel launch failed (%d)\n",
            result);
    return -1;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_swish: completed successfully\n");
  return 0;
}

int wrap_swiglu(RuntimeState *state, void *gate, void *up, void *output,
                int64_t num_elements, int64_t data_type) {
  OP_PROFILE(
      "swiglu",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "n=%lld", (long long)num_elements);
        return std::string(b);
      },
      state);
  if (!state || !gate || !up || !output) {
    fprintf(stderr, "error: [REAL] wrap_swiglu: null argument\n");
    return -1;
  }

  int hip_dtype = hipdnn_ep_to_hip_dtype_elementwise_unary(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr, "error: [REAL] wrap_swiglu: unsupported data_type %lld\n",
            (long long)data_type);
    return -1;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  RUNTIME_DEBUG_LOG("[REAL] wrap_swiglu: num_elements=%lld, "
                    "data_type=%s(%lld)\n",
                    (long long)num_elements, hipdnn_ep_datatype_name(data_type),
                    (long long)data_type);

  int result = hip_swiglu(stream, gate, up, output, num_elements, hip_dtype);
  if (result != 0) {
    fprintf(stderr, "error: [REAL] wrap_swiglu: kernel launch failed (%d)\n",
            result);
    return -1;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_swiglu: completed successfully\n");
  return 0;
}

int wrap_geglu(RuntimeState *state, void *input, void *output, int64_t rows,
               int64_t half_cols, int64_t data_type) {
  OP_PROFILE(
      "geglu",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "%lldx%lld", (long long)rows,
                 (long long)half_cols);
        return std::string(b);
      },
      state);
  if (!state) {
    fprintf(stderr, "error: [REAL] wrap_geglu: null argument\n");
    return -1;
  }
  if (rows <= 0 || half_cols <= 0)
    return 0;
  if (!input || !output) {
    fprintf(stderr, "error: [REAL] wrap_geglu: null argument\n");
    return -1;
  }
  int hip_dtype = hipdnn_ep_to_hip_dtype_elementwise_unary(data_type);
  if (hip_dtype != HIP_DTYPE_FLOAT16 && hip_dtype != HIP_DTYPE_FLOAT32) {
    fprintf(stderr, "error: [REAL] wrap_geglu: unsupported data_type %lld\n",
            (long long)data_type);
    return -1;
  }
  int result = hip_geglu(hipdnn_ep_state_get_stream(state), input, output, rows,
                         half_cols, hip_dtype);
  if (result != 0) {
    fprintf(stderr, "error: [REAL] wrap_geglu: kernel launch failed (%d)\n",
            result);
    return -1;
  }
  return 0;
}

int wrap_gemm_geglu(RuntimeState *state, const void *input, const void *weight,
                    const void *bias, void *output, int64_t M, int64_t K,
                    int64_t H) {
  using namespace hipdnn_ep::dense_gemm;
  OP_PROFILE(
      "gemm_geglu",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "m=%lld,k=%lld,h=%lld", (long long)M,
                 (long long)K, (long long)H);
        return std::string(b);
      },
      state);
  if (!state || !input || !weight || !bias || !output || M < 0 || K <= 0 ||
      H <= 0) {
    fprintf(stderr,
            "error: wrap_gemm_geglu: invalid arguments (M=%lld K=%lld "
            "H=%lld)\n",
            (long long)M, (long long)K, (long long)H);
    return flagFailure(state, -1);
  }
  if (M == 0)
    return 0;

  void *stream = hipdnn_ep_state_get_stream(state);
  int rc = hip_gemm_geglu_f16(stream, input, weight, bias, output, M, K, H);
  if (rc > 0)
    fprintf(stderr, "error: wrap_gemm_geglu: launch failed: %s\n",
            hipGetErrorString(static_cast<hipError_t>(rc)));
  if (rc != -1)
    return flagFailure(state, rc);

  // Unfused: the [M, 2H] projection leads the session workspace and the GEMM's
  // own workspace follows it.
  int64_t N, projectionCount;
  size_t projectionBytes, gemmBytes;
  if (!multiply(2, H, N) || !multiply(M, N, projectionCount) ||
      !byteSize(projectionCount, sizeof(uint16_t), projectionBytes) ||
      projectionBytes > SIZE_MAX - 63 ||
      !workspaceSize(M, N, K, 0, 0, 0, 0, 1, gemmBytes))
    return flagFailure(state, -1);
  const size_t gemmOffset = (projectionBytes + 63) & ~size_t(63);
  if (gemmBytes > SIZE_MAX - gemmOffset ||
      hipdnn_ep_state_ensure_workspace(state, gemmOffset + gemmBytes))
    return flagFailure(state, -1);
  char *workspace = static_cast<char *>(hipdnn_ep_state_get_workspace(state));
  rc = launchBatched(stream, input, weight, bias, workspace, M, N, K,
                     /*alpha=*/1.0f, /*beta=*/1.0f, /*ta=*/0, /*tb=*/0,
                     /*input=*/0, /*output=*/0, /*batches=*/1, 0, 0, 0,
                     projectionCount,
                     gemmBytes ? workspace + gemmOffset : nullptr, gemmBytes,
                     /*cRows=*/1, /*cCols=*/N);
  if (rc != 0)
    return flagFailure(state, rc);
  return wrap_geglu(state, workspace, output, M, H, HIPDNN_EP_DATATYPE_HALF);
}

// The same flat shape contract as wrap_swiglu, with FP32 intermediates.
int wrap_swiglu_promoted(RuntimeState *state, void *gate, void *up,
                         void *output, int64_t num_elements, int64_t data_type,
                         int32_t round_before_cast) {
  OP_PROFILE(
      "swiglu_promoted",
      [&] { return std::string("n=") + std::to_string(num_elements); }, state);
  if (!state || !gate || !up || !output || data_type != 1) {
    fprintf(stderr,
            "error: [REAL] wrap_swiglu_promoted: invalid argument/type\n");
    return -1;
  }
  return hip_swiglu_promoted(hipdnn_ep_state_get_stream(state), gate, up,
                             output, num_elements, HIP_DTYPE_FLOAT16,
                             round_before_cast);
}

int wrap_swiglu_clamped(RuntimeState *state, void *gate, void *up, void *output,
                        int64_t num_elements, int64_t data_type, float alpha,
                        float beta, float limit) {
  OP_PROFILE(
      "swiglu_clamped",
      [&] { return std::string("n=") + std::to_string(num_elements); }, state);
  if (!state || !gate || !up || !output) {
    fprintf(stderr, "error: [REAL] wrap_swiglu_clamped: null argument\n");
    return -1;
  }
  int hip_dtype = hipdnn_ep_to_hip_dtype_elementwise_unary(data_type);
  if (hip_dtype != HIP_DTYPE_FLOAT32 && hip_dtype != HIP_DTYPE_FLOAT16 &&
      hip_dtype != HIP_DTYPE_BFLOAT16) {
    fprintf(stderr,
            "error: [REAL] wrap_swiglu_clamped: unsupported data_type %lld\n",
            (long long)data_type);
    return -1;
  }
  int result =
      hip_swiglu_clamped(hipdnn_ep_state_get_stream(state), gate, up, output,
                         num_elements, hip_dtype, alpha, beta, limit);
  if (result != 0) {
    fprintf(stderr,
            "error: [REAL] wrap_swiglu_clamped: kernel launch failed (%d)\n",
            result);
    return -1;
  }
  return 0;
}
