/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_PREFILL_WORKSPACE_ABI_H
#define HIP_PREFILL_WORKSPACE_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct RuntimeState;

uint64_t hipdnn_ep_matmul_workspace_size(uint64_t kind, uint64_t rows,
                                         uint64_t width, uint64_t block,
                                         uint64_t element);

void hipdnn_ep_plan_graph_pool(struct RuntimeState *state, int64_t domain,
                               uint64_t bytes);
void hipdnn_ep_plan_attention_workspace(struct RuntimeState *state,
                                        int64_t batch, int64_t tokens,
                                        int64_t heads, int64_t kv_heads,
                                        int64_t head_size, int64_t selected,
                                        int64_t prologue);
void hipdnn_ep_plan_indexer_workspace(struct RuntimeState *state, int64_t batch,
                                      int64_t tokens, int64_t past_rows,
                                      int64_t present_rows, int64_t heads,
                                      int64_t head_size, int64_t ratio,
                                      int64_t has_past_len);
void hipdnn_ep_plan_packed_indexer_workspace(struct RuntimeState *state,
                                             int64_t tokens, int64_t batch,
                                             int64_t heads, int64_t capacity);

#ifdef __cplusplus
}
#endif
#endif // HIP_PREFILL_WORKSPACE_ABI_H
