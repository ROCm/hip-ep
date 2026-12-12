/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_token_major_gqa's kernel choice by a call's shape: the autotune
// resolver's (autotune/token_major_gqa), from the measured table or its
// heuristic.

#include "../autotune/token_major_gqa/token_major_gqa_autotune.h"
#include "token_major_gqa_tile.h"

namespace token_major_gqa {

AttentionPlan planOf(const hipdnn_ep::TokenMajorGqaConfig &config) {
  AttentionPlan plan;
  if (config.kernel == hipdnn_ep::TokenMajorGqaKernel::Wmma) {
    plan.kernel = AttentionKernel::Wmma;
    plan.wmma.keyTile = config.key_tile;
    plan.wmma.rowWaves = config.query_rows / 16;
  }
  return plan;
}

hipdnn_ep::TokenMajorGqaRequest autotuneRequest(const TileAttentionArgs &a) {
  hipdnn_ep::TokenMajorGqaRequest request;
  request.head_dim = static_cast<int>(a.headDimension);
  request.batch = static_cast<int>(a.batchCount);
  request.num_heads = static_cast<int>(a.queryHeads);
  request.kv_num_heads = static_cast<int>(a.kvHeads);
  request.seq_q = static_cast<int>(a.queryTokens);
  request.seq_kv = static_cast<int>(a.cacheCapacity);
  request.wmma_available = wmmaAttentionTakes(a, WmmaConfig{}) ? 1 : 0;
  return request;
}

AttentionPlan planAttention(const TileAttentionArgs &a) {
  const hipdnn_ep::TokenMajorGqaRequest request = autotuneRequest(a);
  hipdnn_ep::TokenMajorGqaResult result;
  hip_token_major_gqa_autotune_resolve(&request, &result);
  return planOf(result.config);
}

} // namespace token_major_gqa
