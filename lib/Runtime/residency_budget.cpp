/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "residency_budget.h"

#include <cstdio>
#include <mutex>

namespace {

struct Ledger {
  std::mutex mutex;
  bool initialized = false;
  size_t budget = 0;   // 0: unlimited (accounting only)
  size_t reserved = 0; // bytes currently charged
  size_t peak = 0;     // high-water mark of `reserved`
  size_t rejects = 0;  // reserve calls refused by the budget
};

// Intentionally never destroyed. This outlives the JIT instances and model
// DLLs that reference it, and a static destructor would run at an ordering the
// unload path cannot control (the same reason tls_stream's slot is native).
Ledger &ledger() {
  static Ledger *instance = new Ledger();
  return *instance;
}

} // namespace

extern "C" void hipdnn_ep_residency_budget_init(size_t budget_bytes) {
  Ledger &l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  if (!l.initialized) {
    l.initialized = true;
    l.budget = budget_bytes;
    return;
  }
  if (l.budget == budget_bytes) {
    return;
  }
  fprintf(stderr,
          "[RESIDENCY] budget already set to %zu bytes; ignoring the new %zu "
          "byte request. One process shares one device budget.\n",
          l.budget, budget_bytes);
}

extern "C" int hipdnn_ep_residency_budget_reserve(size_t bytes) {
  Ledger &l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  if (l.budget != 0 && bytes != 0 &&
      (l.reserved > l.budget || bytes > l.budget - l.reserved)) {
    ++l.rejects;
    return bytes > l.budget ? HIPDNN_EP_RESIDENCY_REQUEST_TOO_LARGE
                            : HIPDNN_EP_RESIDENCY_SHORTFALL;
  }
  l.reserved += bytes;
  if (l.reserved > l.peak) {
    l.peak = l.reserved;
  }
  return 0;
}

extern "C" void hipdnn_ep_residency_budget_release(size_t bytes) {
  Ledger &l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  if (bytes > l.reserved) {
    fprintf(stderr,
            "[RESIDENCY] releasing %zu bytes with only %zu reserved; clamping "
            "to 0. An allocation path is missing its reserve.\n",
            bytes, l.reserved);
    l.reserved = 0;
    return;
  }
  l.reserved -= bytes;
}

extern "C" void hipdnn_ep_residency_budget_stats(size_t *budget,
                                                 size_t *reserved, size_t *peak,
                                                 size_t *rejects) {
  Ledger &l = ledger();
  std::lock_guard<std::mutex> lock(l.mutex);
  if (budget) {
    *budget = l.budget;
  }
  if (reserved) {
    *reserved = l.reserved;
  }
  if (peak) {
    *peak = l.peak;
  }
  if (rejects) {
    *rejects = l.rejects;
  }
}
