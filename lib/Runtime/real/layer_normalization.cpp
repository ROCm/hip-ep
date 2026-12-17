/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// LayerNormalization (ONNX-17): full LN with optional bias / mean /
// inv_std outputs.
//
//   y = (x - mean) * rsqrt(var + epsilon) * scale + bias
//
// Row-per-group HIP kernel with a block-per-row fallback (see
// layer_norm_kernel.hip). Internal math is FP32 regardless of I/O dtype. The
// optional `mean` and `inv_std` outputs are written in the dtype implied by
// `stash_type` (the ONNX attribute, raw TensorProto enum).
//
// Source: onnxruntime/core/providers/cuda/nn/layer_norm_impl.cu @ v1.22.2
//         (small-N branch -- block-per-row two-pass reduction).

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"
#include "runtime_types.h"

#include <cstdio>

// ONNX TensorProto.DataType enum values for stash_type. The lowering
// passes these through unchanged (NOT mapped through getHipdnnDataType).
static constexpr int64_t kOnnxStashFloat = 1; // FP32 (ONNX default)
static constexpr int64_t kOnnxStashFloat16 = 10;

int wrap_layer_normalization(RuntimeState *state, void *input, void *scale,
                             void *bias, void *output, void *mean,
                             void *inv_std, int64_t input_num_elements,
                             int64_t scale_num_elements,
                             int64_t element_size_bytes, int64_t axis,
                             float epsilon, int64_t stash_type) {
  OP_PROFILE(
      "layernorm",
      [&] {
        char b[64];
        int64_t outer = scale_num_elements > 0
                            ? input_num_elements / scale_num_elements
                            : 0;
        snprintf(b, sizeof(b), "%lldx%lld:%s%s%s", (long long)outer,
                 (long long)scale_num_elements,
                 (element_size_bytes == 2) ? "f16" : "f32", bias ? ":b" : "",
                 (mean || inv_std) ? ":stats" : "");
        return std::string(b);
      },
      state);

  (void)axis;

  if (!state || !input || !scale || !output) {
    fprintf(stderr,
            "error: [REAL] wrap_layer_normalization: null required arg\n");
    return -1;
  }
  if (scale_num_elements <= 0) {
    fprintf(stderr,
            "error: [REAL] wrap_layer_normalization: scale_num_elements=%lld\n",
            (long long)scale_num_elements);
    return -1;
  }
  if (input_num_elements % scale_num_elements != 0) {
    fprintf(
        stderr,
        "error: [REAL] wrap_layer_normalization: input_num(%lld) not divisible "
        "by scale_num(%lld)\n",
        (long long)input_num_elements, (long long)scale_num_elements);
    return -1;
  }

  int hip_dtype;
  if (element_size_bytes == 2) {
    hip_dtype = HIP_DTYPE_FLOAT16;
  } else if (element_size_bytes == 4) {
    hip_dtype = HIP_DTYPE_FLOAT32;
  } else {
    fprintf(
        stderr,
        "error: [REAL] wrap_layer_normalization: unsupported element_size=%lld "
        "(supported: 2=fp16, 4=fp32)\n",
        (long long)element_size_bytes);
    return -1;
  }

  // stash_type uses raw ONNX TensorProto.DataType. Map to our hip_dtype
  // enum. Per ONNX spec, default is FLOAT (1).
  int mean_dtype;
  if (stash_type == kOnnxStashFloat || stash_type == 0) {
    mean_dtype = HIP_DTYPE_FLOAT32;
  } else if (stash_type == kOnnxStashFloat16) {
    mean_dtype = HIP_DTYPE_FLOAT16;
  } else {
    fprintf(
        stderr,
        "error: [REAL] wrap_layer_normalization: unsupported stash_type=%lld "
        "(supported: 1=fp32, 10=fp16)\n",
        (long long)stash_type);
    return -1;
  }

  int64_t outer = input_num_elements / scale_num_elements;
  int64_t norm_size = scale_num_elements;

  void *stream = hipdnn_ep_state_get_stream(state);
  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_layer_normalization: outer=%lld, norm_size=%lld, "
      "elem_size=%lld, stash=%lld, eps=%e, bias=%s, mean=%s, inv_std=%s\n",
      (long long)outer, (long long)norm_size, (long long)element_size_bytes,
      (long long)stash_type, (double)epsilon, bias ? "yes" : "null",
      mean ? "yes" : "null", inv_std ? "yes" : "null");

  return hip_layer_norm(stream, input, scale, bias, output, mean, inv_std,
                        outer, norm_size, epsilon, hip_dtype, mean_dtype);
}

// Residual add fused with LayerNormalization over the last axis:
//   sum = input + skip [+ bias];  y = LN(sum) * gamma [+ beta]
// `input_skip_bias_sum` receives the sum when non-null. A skip with fewer
// elements than input holds the trailing rows and repeats over the input.
int wrap_skip_layer_norm(RuntimeState *state, void *input, void *skip,
                         void *gamma, void *beta, void *bias, void *output,
                         void *input_skip_bias_sum, int64_t input_num_elements,
                         int64_t skip_num_elements, int64_t gamma_num_elements,
                         int64_t element_size_bytes, float epsilon,
                         int32_t round_sum) {
  OP_PROFILE(
      "skip_layernorm",
      [&] {
        char b[64];
        int64_t outer = gamma_num_elements > 0
                            ? input_num_elements / gamma_num_elements
                            : 0;
        snprintf(b, sizeof(b), "%lldx%lld:%s%s%s", (long long)outer,
                 (long long)gamma_num_elements,
                 (element_size_bytes == 2) ? "f16" : "f32", bias ? ":b" : "",
                 input_skip_bias_sum ? ":sum" : "");
        return std::string(b);
      },
      state);

  // A nonzero status also goes to the device error flag for compatibility
  // with older artifacts.
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };

  // A zero-size buffer may be null, so an empty input returns first.
  if (input_num_elements == 0)
    return 0;
  if (!state || !input || !skip || !gamma || !output) {
    RUNTIME_DEBUG_LOG("[REAL] wrap_skip_layer_norm: null required arg\n");
    return finish(-1);
  }
  if (gamma_num_elements <= 0 || input_num_elements % gamma_num_elements != 0) {
    fprintf(stderr,
            "[REAL] wrap_skip_layer_norm: input_num(%lld) not a multiple of "
            "gamma_num(%lld)\n",
            (long long)input_num_elements, (long long)gamma_num_elements);
    return finish(-1);
  }
  int hip_dtype;
  if (element_size_bytes == 2) {
    hip_dtype = HIP_DTYPE_FLOAT16;
  } else if (element_size_bytes == 4) {
    hip_dtype = HIP_DTYPE_FLOAT32;
  } else {
    fprintf(stderr,
            "[REAL] wrap_skip_layer_norm: unsupported element_size=%lld "
            "(supported: 2=fp16, 4=fp32)\n",
            (long long)element_size_bytes);
    return finish(-1);
  }

  if (skip_num_elements <= 0 || skip_num_elements % gamma_num_elements != 0 ||
      input_num_elements % skip_num_elements != 0) {
    fprintf(stderr,
            "[REAL] wrap_skip_layer_norm: skip_num(%lld) does not tile "
            "input_num(%lld) in rows of %lld\n",
            (long long)skip_num_elements, (long long)input_num_elements,
            (long long)gamma_num_elements);
    return finish(-1);
  }

  int64_t outer = input_num_elements / gamma_num_elements;
  int64_t skip_rows = skip_num_elements / gamma_num_elements;
  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_skip_layer_norm: outer=%lld, skip_rows=%lld, "
      "norm_size=%lld, elem_size=%lld, eps=%e, beta=%s, bias=%s, "
      "sum=%s\n",
      (long long)outer, (long long)skip_rows, (long long)gamma_num_elements,
      (long long)element_size_bytes, (double)epsilon, beta ? "yes" : "null",
      bias ? "yes" : "null", input_skip_bias_sum ? "yes" : "null");

  void *stream = hipdnn_ep_state_get_stream(state);
  return finish(hip_skip_layer_norm(
      stream, input, skip, gamma, beta, bias, output, input_skip_bias_sum,
      outer, skip_rows, gamma_num_elements, epsilon, round_sum, hip_dtype));
}

// hip.qskip_layer_norm: wrap_skip_layer_norm with a quantized `skip`
// (DequantizeLinear folded in) and, when output_scale != 0, a quantized
// `output` (QuantizeLinear folded in). fp32 only, per-tensor 8-bit parameters.
int wrap_qskip_layer_norm(RuntimeState *state, void *input, void *skip,
                          void *gamma, void *beta, void *bias, void *output,
                          void *input_skip_bias_sum, int64_t input_num_elements,
                          int64_t skip_num_elements, int64_t gamma_num_elements,
                          float epsilon, int32_t round_sum, float skip_scale,
                          int64_t skip_zp, int64_t skip_unsigned,
                          float output_scale, int64_t output_zp,
                          int64_t output_unsigned) {
  OP_PROFILE(
      "qskip_layernorm",
      [&] {
        char b[64];
        int64_t outer = gamma_num_elements > 0
                            ? input_num_elements / gamma_num_elements
                            : 0;
        snprintf(b, sizeof(b), "%lldx%lld:%s", (long long)outer,
                 (long long)gamma_num_elements,
                 output_scale != 0.0f ? "q" : "f32");
        return std::string(b);
      },
      state);

  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (input_num_elements == 0)
    return 0;
  if (!state || !input || !skip || !gamma || !output) {
    RUNTIME_DEBUG_LOG("[REAL] wrap_qskip_layer_norm: null required arg\n");
    return finish(-1);
  }
  if (gamma_num_elements <= 0 || input_num_elements % gamma_num_elements != 0 ||
      skip_num_elements <= 0 || skip_num_elements % gamma_num_elements != 0 ||
      input_num_elements % skip_num_elements != 0) {
    fprintf(stderr,
            "[REAL] wrap_qskip_layer_norm: input_num(%lld), skip_num(%lld) "
            "and gamma_num(%lld) do not tile\n",
            (long long)input_num_elements, (long long)skip_num_elements,
            (long long)gamma_num_elements);
    return finish(-1);
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  return finish(hip_qskip_layer_norm(
      stream, input, skip, gamma, beta, bias, output, input_skip_bias_sum,
      input_num_elements / gamma_num_elements,
      skip_num_elements / gamma_num_elements, gamma_num_elements, epsilon,
      round_sum, skip_scale, static_cast<int>(skip_zp),
      static_cast<int>(skip_unsigned), output_scale,
      static_cast<int>(output_zp), static_cast<int>(output_unsigned)));
}

// hip.qlayer_norm: wrap_layer_normalization (fp32) with an 8-bit per-tensor
// quantized input (DequantizeLinear folded in) and, when output_scale != 0, an
// 8-bit quantized output (QuantizeLinear folded in).
int wrap_qlayer_norm(RuntimeState *state, void *input, void *gamma, void *beta,
                     void *output, int64_t input_num_elements,
                     int64_t gamma_num_elements, float epsilon,
                     float input_scale, int64_t input_zp,
                     int64_t input_unsigned, float output_scale,
                     int64_t output_zp, int64_t output_unsigned) {
  OP_PROFILE(
      "qlayernorm",
      [&] {
        char b[64];
        int64_t outer = gamma_num_elements > 0
                            ? input_num_elements / gamma_num_elements
                            : 0;
        snprintf(b, sizeof(b), "%lldx%lld:%s", (long long)outer,
                 (long long)gamma_num_elements,
                 output_scale != 0.0f ? "q" : "f32");
        return std::string(b);
      },
      state);

  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (input_num_elements == 0)
    return 0;
  if (!state || !input || !gamma || !output) {
    RUNTIME_DEBUG_LOG("[REAL] wrap_qlayer_norm: null required arg\n");
    return finish(-1);
  }
  if (gamma_num_elements <= 0 || input_num_elements % gamma_num_elements != 0) {
    fprintf(stderr,
            "[REAL] wrap_qlayer_norm: input_num(%lld) not a multiple of "
            "gamma_num(%lld)\n",
            (long long)input_num_elements, (long long)gamma_num_elements);
    return finish(-1);
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  return finish(hip_qlayer_norm(
      stream, input, gamma, beta, output,
      input_num_elements / gamma_num_elements, gamma_num_elements, epsilon,
      input_scale, static_cast<int>(input_zp), static_cast<int>(input_unsigned),
      output_scale, static_cast<int>(output_zp),
      static_cast<int>(output_unsigned)));
}
