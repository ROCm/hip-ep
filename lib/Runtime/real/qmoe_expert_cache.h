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
// fc2 weights, scales, bias pool bases (null for an absent bias), each laid
// out like the original operand with num_slots expert rows. A non-null
// `d_order_ids` receives the routed expert ids before the rewrite.
//
// When `next_router_probs` is set (the next node's softmax router logits on
// this call's input, [num_tokens, num_experts]), the caller routes them to
// their top `predict_k` per token and passes the ids to `prepare` right after
// the routed ones, num_tokens * predict_k more. They are a guess at the next
// node's experts, which the cache starts copying while this call computes.
struct QMoEExpertHook {
  int64_t num_slots;
  int (*prepare)(void *ctx, void *d_expert_indices, void *d_order_ids,
                 int64_t num_tokens, int64_t k, int64_t predict_k,
                 const void *pools[6]);
  void *ctx;
  const void *next_router_probs;
  int64_t predict_k;
};

// Runs one offloaded wrap_qmoe call: resolves the node's expert operands and
// calls `run` with them. Resident tables come in `tables` (fc1 weights,
// scales, bias, fc2 weights, scales, bias) with `hook` null; otherwise `hook`
// is a slot hook. Both are valid only during `run`: between calls, an
// out-of-memory allocation in any session may release the cache, and the
// next call rebuilds it. If `run` fails because the workspace it needs does
// not fit beside the cache, the cache is released, the workspace grown, and
// the call resolved and run once more.
int qmoe_expert_cache_run(RuntimeState *state,
                          const hipdnn_qmoe_offload_t *offload,
                          int64_t num_experts,
                          int (*run)(void *ctx, const void *const tables[6],
                                     const QMoEExpertHook *hook),
                          void *ctx);

// Whether the next offloaded call can use a guess at the following node's
// experts: only a slot cache with pinned host copies and a nonzero
// qmoe_expert_prefetch_k does. Before the cache is built, whether the
// provider option (or the device default) asks for guesses.
bool qmoe_expert_cache_wants_guess(RuntimeState *state);

#endif // HIPDNN_EP_REAL_QMOE_EXPERT_CACHE_H
