/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_REAL_QMOE_EXPERT_CACHE_H
#define HIPDNN_EP_REAL_QMOE_EXPERT_CACHE_H

#include "../hipdnn_ep_runtime.h"

#include <cstddef>

#include <cstdint>

// Replaces the expert operands of one hip.qmoe call with a slot pool.
// `prepare` runs after routing, with the num_tokens * k device expert indices
// on the state stream. It makes those experts resident, rewrites the indices
// to slot rows in [0, num_slots), and returns the fc1 weights, scales, bias,
// fc2 weights, scales, bias pool bases (null for an absent bias), each laid
// out like the original operand with num_slots expert rows. A non-null
// `d_order_ids` receives the routed expert ids before the rewrite.
struct QMoEExpertHook {
  int64_t num_slots;
  int (*prepare)(void *ctx, void *d_expert_indices, void *d_order_ids,
                 int64_t num_tokens, int64_t k, const void *pools[6]);
  void *ctx;
};

struct QMoEScratchShape {
  int64_t tokens, hidden, intermediate, top_k, bits, block, element_bytes;
  int64_t routing_experts;
  bool swiglu, geglu, symmetric, has_bias;
  size_t bytes(int64_t experts, bool offload) const;
  size_t peakBytes(int64_t experts, bool offload) const;
};

// Runs one offloaded wrap_qmoe call: resolves the node's expert operands and
// calls `run` with them. Resident tables come in `tables` (fc1 weights,
// scales, bias, fc2 weights, scales, bias) with `hook` null; otherwise `hook`
// is a slot hook. Both are valid only during `run`: between calls, an
// allocation on the same device may reclaim an idle pool. If workspace fails
// to grow, release the bound operands and retry growth before binding again.
int qmoe_expert_cache_run(RuntimeState *state,
                          const hipdnn_qmoe_offload_t *offload,
                          int64_t num_experts, const QMoEScratchShape &shape,
                          int (*run)(void *ctx, const void *const tables[6],
                                     const QMoEExpertHook *hook),
                          void *ctx);
// Resolves the expert operands of one offloaded wrap_qmoe call. Resident
// tables come back in `tables` (fc1 weights, scales, bias, fc2 weights,
// scales, bias) with `hook` null; otherwise `hook` points to a slot hook that
// stays valid for the session.
int qmoe_expert_cache_bind(RuntimeState *state,
                           const hipdnn_qmoe_offload_t *offload,
                           int64_t num_experts, const QMoEScratchShape &shape,
                           const void *tables[6], const QMoEExpertHook **hook);

// Ends the call that the last successful bind started. Until then, device
// memory reclaim keeps that call's slot pool and `num_slots` stays valid.
void qmoe_expert_cache_release(RuntimeState *state);

#endif // HIPDNN_EP_REAL_QMOE_EXPERT_CACHE_H
