/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// SkipSimplifiedLayerNormalization (com.microsoft), full MS spec:
//
//   input_skip_bias_sum = input + skip [+ bias]
//   output              = RMSNorm(input_skip_bias_sum) * gamma
//
// The residual add, the optional bias add, and the norm are fused into a
// single block-per-row HIP kernel (see skip_rms_norm_kernel.hip) with FP32
// internal math. Because the kernel can recompute the sum in its second pass,
// it needs no scratch workspace when input_skip_bias_sum is not requested.
//
// Tensor layout:
//   input / skip / input_skip_bias_sum:  [num_rows, hidden_dim]
//   gamma / bias:                        [hidden_dim], broadcast across rows
//   output:                              [num_rows, hidden_dim]

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"
#include "runtime_types.h"

#include <cstdio>

int wrap_skip_simplified_layer_norm(
    RuntimeState *state, void *input, void *skip, void *gamma, void *bias,
    void *output, void *input_skip_bias_sum, int64_t input_num_elements,
    int64_t gamma_num_elements, int64_t element_size_bytes, float epsilon,
    void *a_quant, void *a_scale, int64_t quant_block_size) {
  if (element_size_bytes != 2 && element_size_bytes != 4)
    return -1;
  return wrap_skip_simplified_layer_norm_typed(
      state, input, skip, gamma, bias, output, input_skip_bias_sum,
      input_num_elements, gamma_num_elements,
      element_size_bytes == 2 ? HIPDNN_EP_DATATYPE_HALF
                              : HIPDNN_EP_DATATYPE_FLOAT,
      epsilon, a_quant, a_scale, quant_block_size);
}

int wrap_skip_simplified_layer_norm_typed(
    RuntimeState *state, void *input, void *skip, void *gamma, void *bias,
    void *output, void *input_skip_bias_sum, int64_t input_num_elements,
    int64_t gamma_num_elements, int64_t data_type, float epsilon, void *a_quant,
    void *a_scale, int64_t quant_block_size) {
  OP_PROFILE(
      "skip_layernorm",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "%lldx%lld",
                 (long long)(gamma_num_elements > 0
                                 ? input_num_elements / gamma_num_elements
                                 : 0),
                 (long long)gamma_num_elements);
        return std::string(b);
      },
      state);

  if (!state || !input || !skip || !gamma || !output) {
    fprintf(stderr,
            "error: wrap_skip_simplified_layer_norm: null required argument\n");
    return -1;
  }
  if (gamma_num_elements <= 0) {
    fprintf(stderr,
            "error: wrap_skip_simplified_layer_norm: gamma_num_elements=%lld\n",
            (long long)gamma_num_elements);
    return -1;
  }

  int hip_dtype;
  if (data_type == HIPDNN_EP_DATATYPE_HALF)
    hip_dtype = HIP_DTYPE_FLOAT16;
  else if (data_type == HIPDNN_EP_DATATYPE_FLOAT)
    hip_dtype = HIP_DTYPE_FLOAT32;
  else if (data_type == HIPDNN_EP_DATATYPE_BFLOAT16)
    hip_dtype = HIP_DTYPE_BFLOAT16;
  else {
    fprintf(
        stderr,
        "error: wrap_skip_simplified_layer_norm: unsupported data_type %lld\n",
        (long long)data_type);
    return -1;
  }

  int64_t hidden_dim = gamma_num_elements;
  int64_t num_rows = input_num_elements / hidden_dim;

  RUNTIME_DEBUG_LOG("[REAL] wrap_skip_simplified_layer_norm: num_rows=%lld, "
                    "hidden_dim=%lld, data_type=%s, epsilon=%e, "
                    "bias=%s, input_skip_bias_sum=%s\n",
                    (long long)num_rows, (long long)hidden_dim,
                    hipdnn_ep_datatype_name(data_type), (double)epsilon,
                    bias ? "yes" : "no", input_skip_bias_sum ? "yes" : "no");

  if (a_quant && a_scale && data_type == HIPDNN_EP_DATATYPE_HALF &&
      hip_norm_quant_supported(num_rows, hidden_dim, quant_block_size))
    return hip_skip_rms_norm_quant(
        hipdnn_ep_state_get_stream(state), input, skip, gamma, bias, output,
        input_skip_bias_sum, num_rows, hidden_dim, epsilon, a_quant, a_scale);

  return hip_skip_rms_norm(hipdnn_ep_state_get_stream(state), input, skip,
                           gamma, bias, output, input_skip_bias_sum, num_rows,
                           hidden_dim, epsilon, hip_dtype);
}

static int floatDtypeForSize(int64_t element_size_bytes) {
  if (element_size_bytes == 2)
    return HIP_DTYPE_FLOAT16;
  if (element_size_bytes == 4)
    return HIP_DTYPE_FLOAT32;
  return -1;
}

int wrap_skip_simplified_layer_norm_mixed(
    RuntimeState *state, void *input, void *skip, void *gamma, void *bias,
    void *output, void *input_skip_bias_sum, int64_t input_num_elements,
    int64_t gamma_num_elements, int64_t input_element_size,
    int64_t skip_element_size, int64_t gamma_element_size,
    int64_t output_element_size, int64_t sum_element_size, float epsilon,
    int32_t round_sum) {
  OP_PROFILE(
      "skip_layernorm",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "%lldx%lld,mixed",
                 (long long)(gamma_num_elements > 0
                                 ? input_num_elements / gamma_num_elements
                                 : 0),
                 (long long)gamma_num_elements);
        return std::string(b);
      },
      state);

  if (!state || !input || !skip || !gamma || !output) {
    fprintf(stderr, "error: wrap_skip_simplified_layer_norm_mixed: null "
                    "required argument\n");
    return -1;
  }
  if (gamma_num_elements <= 0) {
    fprintf(stderr,
            "error: wrap_skip_simplified_layer_norm_mixed: "
            "gamma_num_elements=%lld\n",
            (long long)gamma_num_elements);
    return -1;
  }

  const int in_dt = floatDtypeForSize(input_element_size);
  const int skip_dt = floatDtypeForSize(skip_element_size);
  const int gamma_dt = floatDtypeForSize(gamma_element_size);
  const int out_dt = floatDtypeForSize(output_element_size);
  const int sum_dt =
      input_skip_bias_sum ? floatDtypeForSize(sum_element_size) : in_dt;
  if (in_dt < 0 || skip_dt < 0 || gamma_dt < 0 || out_dt < 0 || sum_dt < 0) {
    fprintf(stderr,
            "error: wrap_skip_simplified_layer_norm_mixed: unsupported element "
            "sizes "
            "in/skip/gamma/out/sum=%lld/%lld/%lld/%lld/%lld\n",
            (long long)input_element_size, (long long)skip_element_size,
            (long long)gamma_element_size, (long long)output_element_size,
            (long long)sum_element_size);
    return -1;
  }

  int64_t hidden_dim = gamma_num_elements;
  int64_t num_rows = input_num_elements / hidden_dim;

  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_skip_simplified_layer_norm_mixed: num_rows=%lld, "
      "hidden_dim=%lld, elem bytes in/skip/gamma/out/sum=%lld/%lld/%lld/%lld/"
      "%lld, bias=%s, input_skip_bias_sum=%s\n",
      (long long)num_rows, (long long)hidden_dim, (long long)input_element_size,
      (long long)skip_element_size, (long long)gamma_element_size,
      (long long)output_element_size, (long long)sum_element_size,
      bias ? "yes" : "no", input_skip_bias_sum ? "yes" : "no");

  return hip_skip_rms_norm_mixed(hipdnn_ep_state_get_stream(state), input, skip,
                                 gamma, bias, output, input_skip_bias_sum,
                                 num_rows, hidden_dim, epsilon, in_dt, skip_dt,
                                 gamma_dt, out_dt, sum_dt, round_sum);
}
