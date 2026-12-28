/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_RESIDENCY_BUDGET_H
#define HIPDNN_EP_RESIDENCY_BUDGET_H

// Process-wide device-memory budget shared by every RuntimeState.
//
// Why this is native and not part of runtime.bc: each model artifact gets its
// own JIT instance and runtime.bc is added to that instance's JITDylib, so a
// static inside the bitcode runtime is per-JIT, not per-process. Sessions and
// partitions therefore cannot see each other's reservations through it. Same
// split as tls_stream.cpp: storage is native (hipdnn-ep-tls), and the JIT'd
// runtime reaches it as an ordinary external function (see
// LlvmIrJit::installRuntimeNativeShims).
//
// Native model DLLs (the NATIVE artifact mode) link their own copy of
// hipdnn-ep-tls, so each of them keeps a separate ledger that neither the JIT'd
// sessions nor the other DLLs see.
//
// Deliberately free of HIP calls so the mock runtime and the GPU-free unit test
// link it unchanged.
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Set the process budget in bytes. 0 means "accounting only, never reject",
// which is also the state before the first call. The first call wins: a later
// value that differs keeps the first and warns, because two sessions of one
// process sharing a device must agree on one number.
void hipdnn_ep_residency_budget_init(size_t budget_bytes);

enum {
  HIPDNN_EP_RESIDENCY_SHORTFALL = -1,
  HIPDNN_EP_RESIDENCY_REQUEST_TOO_LARGE = -2,
};

// Charge `bytes` against the budget. Returns 0 on success, SHORTFALL if freeing
// existing allocations could make room, or REQUEST_TOO_LARGE if the request
// exceeds the entire budget. A refused reservation does not change the charge.
// Always succeeds against an unlimited budget, which still counts the bytes.
int hipdnn_ep_residency_budget_reserve(size_t bytes);

// Return `bytes` to the budget. A release larger than what is reserved warns
// and clamps to 0 instead of wrapping, so one unbalanced release cannot be
// hidden by silently borrowing against later reservations.
void hipdnn_ep_residency_budget_release(size_t bytes);

// Snapshot for logging and tests. Any output pointer may be null.
//   budget:   configured budget, 0 when unlimited
//   reserved: bytes currently charged
//   peak:     high-water mark of `reserved`
//   rejects:  count of reserve calls refused by the budget
void hipdnn_ep_residency_budget_stats(size_t *budget, size_t *reserved,
                                      size_t *peak, size_t *rejects);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // HIPDNN_EP_RESIDENCY_BUDGET_H
