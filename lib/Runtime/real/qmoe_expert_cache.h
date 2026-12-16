/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_REAL_QMOE_EXPERT_CACHE_H
#define HIPDNN_EP_REAL_QMOE_EXPERT_CACHE_H

#include "../hipdnn_ep_runtime.h"

#include <cstdint>

// Replaces the expert operands of one hip.qmoe call with a slot pool.
// `prepare` runs after routing, with the num_tokens * k device expert indices
// on the state stream. It makes those experts resident, rewrites the indices
// to slot rows in [0, num_slots), and returns the fc1 weights, scales, bias,
// zero-points, then the corresponding fc2 tables (null for absent operands),
// each laid out like the original operand with num_slots expert rows. A
// non-null `d_order_ids` receives the routed expert ids before the rewrite.
struct QMoEExpertHook {
  int64_t num_slots;
  int (*prepare)(void *ctx, void *d_expert_indices, void *d_order_ids,
                 int64_t num_tokens, int64_t k, const void *pools[8]);
  void *ctx;
};

// Resolves the expert operands of one offloaded wrap_qmoe call. Resident
// tables come back in `tables` (fc1 weights, scales, bias, zero-points, fc2
// weights, scales, bias, zero-points) with `hook` null; otherwise `hook`
// points to a slot hook that stays valid for the session.
int qmoe_expert_cache_bind(RuntimeState *state,
                           const hipdnn_qmoe_offload_t *offload,
                           int64_t num_experts, const void *tables[8],
                           const QMoEExpertHook **hook);

#endif // HIPDNN_EP_REAL_QMOE_EXPERT_CACHE_H
