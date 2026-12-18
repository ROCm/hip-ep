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
// fc2 weights, scales, bias, fc1 zero points, fc2 zero points pool bases (null
// for an absent bias or zero points), each laid out like the original operand
// with num_slots expert rows. A non-null `d_order_ids` receives the routed
// expert ids before the rewrite.
struct QMoEExpertHook {
  int64_t num_slots;
  int (*prepare)(void *ctx, void *d_expert_indices, void *d_order_ids,
                 int64_t num_tokens, int64_t k, const void *pools[8]);
  void *ctx;
};

// Resolves the expert operands of one offloaded wrap_qmoe call into `tables`
// (in hipdnn_qmoe_offload_t::constants order, null for an absent segment).
// Resident tables come back with `hook` null; otherwise `tables` holds the slot
// pool bases that `hook->prepare` fills, and `hook` stays valid for the
// session.
int qmoe_expert_cache_bind(RuntimeState *state,
                           const hipdnn_qmoe_offload_t *offload,
                           int64_t num_experts, const void *tables[8],
                           const QMoEExpertHook **hook);

// Ends the call that the last successful bind started. Until then, device
// memory reclaim keeps that call's slot pool and `num_slots` stays valid.
void qmoe_expert_cache_release(RuntimeState *state);

#endif // HIPDNN_EP_REAL_QMOE_EXPERT_CACHE_H
