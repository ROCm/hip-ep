/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_TOKEN_MAJOR_GQA_AUTOTUNE_H
#define HIPDNN_EP_TOKEN_MAJOR_GQA_AUTOTUNE_H

// Which kernel runs a hip_token_major_gqa call, resolved from a measured
// table as gqa_autotune.h resolves GQA's launch configs. The resolver and
// its table live in custom_kernels_<arch>; token_major_gqa_plan.hip calls
// it for every call, the sweep (tools/) and the tests through the C-ABI
// below.

#include "../common/tune_source.h"

#include <cstdint>

namespace hipdnn_ep {

enum class TokenMajorGqaKernel : uint8_t {
  Tile = 0, // llama.cpp's tile kernel
  Wmma = 1, // the matrix-core kernel (token_major_gqa_wmma.hip)
};

struct TokenMajorGqaRequest {
  int head_dim;
  int batch;
  int num_heads;
  int kv_num_heads;
  int seq_q;  // query tokens of the step
  int seq_kv; // key rows it attends over
  // Whether the matrix-core kernel takes the call at all (device, head
  // width, mask, sizes); its instantiations are the resolver's to check.
  int wmma_available;
};

struct TokenMajorGqaConfig {
  TokenMajorGqaKernel kernel;
  int key_tile;   // Wmma: keys a step, 32 or 64
  int query_rows; // Wmma: query rows a block, 32 or 64
};

struct TokenMajorGqaResult {
  TokenMajorGqaConfig config;
  autotune::TuneSource source;
  // Weighted log2 distance to the point that answered; 0 on Exact and on
  // Heuristic.
  float distance;
};

} // namespace hipdnn_ep

extern "C" {

HIP_KERNEL_API void
hip_token_major_gqa_autotune_resolve(const hipdnn_ep::TokenMajorGqaRequest *req,
                                     hipdnn_ep::TokenMajorGqaResult *out);

// The compiled-in policy alone, for the sweep to mark the config a table
// entry must beat.
HIP_KERNEL_API void hip_token_major_gqa_autotune_heuristic(
    const hipdnn_ep::TokenMajorGqaRequest *req,
    hipdnn_ep::TokenMajorGqaConfig *out);

// Whether a config is one the request can run: Tile always, Wmma when the
// kernel takes the call and has the instantiation.
HIP_KERNEL_API int
hip_token_major_gqa_autotune_config_valid(
    const hipdnn_ep::TokenMajorGqaRequest *req,
    const hipdnn_ep::TokenMajorGqaConfig *config);

// Diagnostics: did a table load, how many points, how many were dropped as
// malformed.
HIP_KERNEL_API int hip_token_major_gqa_autotune_table_loaded();
HIP_KERNEL_API uint32_t hip_token_major_gqa_autotune_point_count();
HIP_KERNEL_API uint32_t hip_token_major_gqa_autotune_invalid_points();

} // extern "C"

#endif // HIPDNN_EP_TOKEN_MAJOR_GQA_AUTOTUNE_H
