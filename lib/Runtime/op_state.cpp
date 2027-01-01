/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- op_state.cpp - Per-op state slot runtime ABI ---------------------===//
//
// Runtime side of the op-state-slots design (see
// docs/design/op-state-slots-design.md):
//   * hipdnn_ep_op_states_alloc / _get / _set manage the per-session
//     RuntimeState::op_states array, keeping its layout opaque to the op TUs.
//     Generated IR calls only _alloc (and the per-op construct_<op>); _get and
//     _set are reached from within the runtime bitcode, so _set is plain C++.
//
// The per-op constructors (hipdnn_ep_op_state_construct_<class>) live in each
// op's runtime TU (e.g. `matmul` in real/matmul.cpp), since their state usually
// owns device resources. This TU is host-only so the same bitcode serves both
// the real and mock runtimes.
//
//===----------------------------------------------------------------------===//

#include "op_state.h"

#include "hipdnn_ep_runtime.h"
#include "runtime_state_internal.h"

#include <cassert>
#include <cstdlib>
#include <new>

// A vision reload should reuse the same algorithm choices as a warm image.
// The per-device tables own CPU metadata and descriptors only. Keeping their
// weak-store entries alive does not retain weights, scratch or a HIP stream.
// The opaque handle is allocated and destroyed in this same artifact.
struct GemmAlgoTable;
struct MatmulAlgoTable;

extern "C" {
HIPDNN_EP_RT_EXPORT void *hipdnn_ep_vision_tuning(int device, void *release) {
  struct Tables {
    std::shared_ptr<GemmAlgoTable> gemm;
    std::shared_ptr<MatmulAlgoTable> matmul;
  };
  if (release) {
    static_cast<Tables *>(release)->~Tables();
    std::free(release);
    return nullptr;
  }
  // Retention is optional. The Windows JIT cannot resolve nothrow new.
  void *storage = std::malloc(sizeof(Tables));
  if (!storage)
    return nullptr;
  return new (storage) Tables{WeakStore<int, GemmAlgoTable>::find(device),
                              WeakStore<int, MatmulAlgoTable>::find(device)};
}

// Allocate the per-session op-state array (one entry per assigned slot).
// Zero-fills so unconstructed slots are null. `state` is always a valid
// RuntimeState* (the generated init passes inference_init's own state), so the
// only real failure is the allocation itself. Returns true on success.
bool hipdnn_ep_op_states_alloc(RuntimeState *state, int64_t n) {
  state->op_states = nullptr;
  state->num_op_states = 0;
  if (n <= 0)
    return true;
  state->op_states = static_cast<OpState **>(
      calloc(static_cast<size_t>(n), sizeof(OpState *)));
  if (!state->op_states)
    return false;
  state->num_op_states = static_cast<int>(n);
  return true;
}

void *hipdnn_ep_op_state_get(RuntimeState *state, int slot) {
  if (!state || !state->op_states)
    return nullptr;
  if (slot < 0 || slot >= state->num_op_states)
    return nullptr;
  return state->op_states[slot];
}

} // extern "C"

// Store a constructed state into its slot. Plain C++ (not a C-ABI symbol): the
// only callers are the per-op construct_<op> functions inside the runtime
// bitcode, never generated IR. They run only on the alloc-success path and pass
// a compiler-assigned slot in [0, num_op_states), so the store cannot fail; the
// assert just documents that contract for debug builds.
void hipdnn_ep_op_state_set(RuntimeState *state, int32_t slot, OpState *value) {
  assert(state->op_states && slot >= 0 && slot < state->num_op_states && value);
  state->op_states[slot] = value;
}

// NOTE: per-op constructors (hipdnn_ep_op_state_construct_<class>) live in each
// op's own runtime translation unit, not here, because their state typically
// owns device resources (HIP). For example `matmul` defines MatmulState +
// hipdnn_ep_op_state_construct_matmul in lib/Runtime/real/matmul.cpp (with a
// mock stub in lib/Runtime/mock/op_state_stubs.cpp). This TU stays host-only so
// it can be shared verbatim by the real and mock runtimes.
