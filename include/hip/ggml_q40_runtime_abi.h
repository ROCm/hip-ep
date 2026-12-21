/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_GGML_Q40_RUNTIME_ABI_H
#define HIP_GGML_Q40_RUNTIME_ABI_H

#include <stdint.h>

// Internal to HIP-EP. The GGML caller continues to use backend ABI 7.
//
// The GGML backend's prepared-weight cache, handed to every compiled graph
// state. `run` takes Q4_0 products (unchanged). `run_format` takes the other
// prepared formats (Q8_0, Q4_K: format is the HIP_KQUANT_FORMAT_* id): 0 on
// success, HIP_GGML_PREPARED_DECLINED when it enqueued nothing and the caller
// must compute the product on its native path, negative on failure.
typedef struct hipdnn_ggml_q40_runner {
  void *owner;
  int (*run)(void *owner, void *stream, const float *activation,
             const void *raw_weights, float *output, int64_t m, int64_t n,
             int64_t k);
  int (*run_format)(void *owner, void *stream, int64_t format,
                    const float *activation, const void *raw_weights,
                    float *output, int64_t m, int64_t n, int64_t k);
} hipdnn_ggml_q40_runner;

#define HIP_GGML_PREPARED_DECLINED 1

// Set on a module whose backend owns the prepared-weight cache, and on each
// dense product the compiler leaves on its F32 activation for it (Q4_0, Q8_0,
// Q4_K). Like every ggml.* annotation it is gone after the conversion.
#define HIP_GGML_Q40_MATMUL_NBITS_ATTR "ggml.q40_matmul_nbits"

#endif
