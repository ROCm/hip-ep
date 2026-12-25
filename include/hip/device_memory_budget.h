/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DEVICE_MEMORY_BUDGET_H
#define HIP_DEVICE_MEMORY_BUDGET_H

#include <stdint.h>

#define HIP_BUDGET_WORKSPACE_SYMBOL "inference_model_workspace_layouts"
#define HIP_BUDGET_POOL_GUARD_BYTES 256

#define HIP_BUDGET_CHECKED_OUTPUTS_SYMBOL                                      \
  "inference_supports_checked_output_allocations"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  HIP_BUDGET_FIXED,
  HIP_BUDGET_STATE,
  HIP_BUDGET_WORKSPACE,
  HIP_BUDGET_EXPERTS,
  HIP_BUDGET_SHARED_SCRATCH,
  HIP_BUDGET_OPTIONAL,
  HIP_BUDGET_CATEGORIES
};

typedef struct {
  uint64_t account;
  uint32_t category;
  uint64_t graph;
} HipBudgetScope;

typedef struct {
  uint64_t limit;
  uint64_t used[HIP_BUDGET_CATEGORIES];
  uint64_t workspace_floor;
  uint64_t workspace_pending;
  uint64_t peak;
  uint64_t context;
  uint64_t chunk;
  uint64_t batch;
} HipBudgetSnapshot;

int hipdnn_ep_budget_snapshot(HipBudgetSnapshot *out);
uint32_t hipdnn_ep_budget_category(uint32_t category);

// A cache belongs to the current model account (bound to one device).
// Unregister drains callbacks before the runtime or its JIT code is destroyed.
// A zero-byte request queries the currently reclaimable bytes.
typedef uint64_t (*HipBudgetReclaim)(void *owner, uint64_t missing);
void *hipdnn_ep_budget_register_cache(void *owner, HipBudgetReclaim reclaim);
void hipdnn_ep_budget_unregister_cache(void *registration);

#ifdef __cplusplus
}

namespace hipdnn_ep::device_budget {

uint64_t create(uint64_t limit) noexcept;
bool setShape(uint64_t account, uint64_t context, uint64_t chunk,
              uint64_t batch) noexcept;
bool addWorkspace(uint64_t account, uint64_t bytes) noexcept;
void removeWorkspace(uint64_t account, uint64_t graph, uint64_t bytes) noexcept;
uint64_t reclaim(uint64_t bytes, bool driverFailure, uint64_t freed) noexcept;
void close(uint64_t account) noexcept;
int enter(HipBudgetScope scope, HipBudgetScope *previous) noexcept;
void leave(HipBudgetScope previous) noexcept;
int reserveWorkspace(uint64_t account, uint64_t bytes) noexcept;
int snapshot(uint64_t account, HipBudgetSnapshot *out) noexcept;
HipBudgetScope current() noexcept;

// A reservation spans the driver call. A failed allocation gives back the
// charge, and a successful allocation associates it with the backing pointer.
struct Charge {
  HipBudgetScope scope{};
  uint64_t bytes = 0;
};
bool charge(uint64_t bytes, Charge &out) noexcept;
void release(Charge charge) noexcept;
bool remember(void *pointer, Charge charge) noexcept;
Charge take(void *pointer) noexcept;

class ScopedAccount {
public:
  ScopedAccount(uint64_t account, uint32_t category,
                uint64_t graph = 0) noexcept
      : entered_(account && enter({account, category, graph}, &previous_)) {}
  ~ScopedAccount() {
    if (entered_)
      leave(previous_);
  }
  bool entered() const { return entered_; }
  ScopedAccount(const ScopedAccount &) = delete;
  ScopedAccount &operator=(const ScopedAccount &) = delete;

private:
  HipBudgetScope previous_{};
  bool entered_;
};

} // namespace hipdnn_ep::device_budget
#endif
#endif
