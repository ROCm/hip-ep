/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_GGML_Q40_RUNTIME_ABI_H
#define HIP_GGML_Q40_RUNTIME_ABI_H
#include <stdint.h>

// The backend prepares constant B/S; the artifact retains its normal dispatch.
typedef int (*hipdnn_ggml_q40_dispatch)(void *runtime, int32_t slot,
                                        const void *activation, const void *b,
                                        const void *scales, void *output,
                                        int64_t m, int64_t n, int64_t k);
typedef struct hipdnn_ggml_q40_runner {
  void *owner;
  int (*run)(void *owner, void *runtime, int32_t slot, void *stream,
             const void *activation, const void *raw_weights, void *output,
             int64_t m, int64_t n, int64_t k,
             hipdnn_ggml_q40_dispatch dispatch);
} hipdnn_ggml_q40_runner;
#define HIP_GGML_Q40_MATMUL_NBITS_ATTR "ggml.q40_matmul_nbits"
#endif
