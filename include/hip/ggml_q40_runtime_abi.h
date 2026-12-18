/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_GGML_Q40_RUNTIME_ABI_H
#define HIP_GGML_Q40_RUNTIME_ABI_H

#include <stdint.h>

// Internal to HIP-EP. The GGML caller continues to use backend ABI 7.
typedef struct hipdnn_ggml_q40_runner {
  void *owner;
  int (*run)(void *owner, void *stream, const float *activation,
             const void *raw_weights, float *output, int64_t m, int64_t n,
             int64_t k);
} hipdnn_ggml_q40_runner;

#define HIP_GGML_Q40_MATMUL_NBITS_ATTR "ggml.q40_matmul_nbits"

#endif
