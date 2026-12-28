/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/* GPU-free tests for the process-wide device-memory ledger
 * (lib/Runtime/residency_budget.cpp): accounting, the unlimited default, budget
 * rejection, the high-water mark, release underflow and the first-call-wins
 * rule for the configured budget.
 *
 * The ledger is process-global and never reset, so every case runs in the
 * order below and each one starts from the state the previous one left.
 */
#include "hipdnn_ep_runtime.h"
#include "oom_retry.h"
#include "residency_budget.h"

#include <cstdio>

static int failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

struct Stats {
  size_t budget = 0;
  size_t reserved = 0;
  size_t peak = 0;
  size_t rejects = 0;
};

static Stats stats() {
  Stats s;
  hipdnn_ep_residency_budget_stats(&s.budget, &s.reserved, &s.peak, &s.rejects);
  return s;
}

// Unlimited by default: reserves always succeed, but are still accounted.
static void testUnlimitedAccounts() {
  Stats before = stats();
  CHECK(before.budget == 0, "budget starts unlimited");
  CHECK(before.reserved == 0, "nothing reserved at start");

  CHECK(hipdnn_ep_residency_budget_reserve(1000) == 0,
        "unlimited reserve succeeds");
  CHECK(stats().reserved == 1000, "unlimited reserve is accounted");
  CHECK(stats().peak == 1000, "peak follows the reservation");

  hipdnn_ep_residency_budget_release(400);
  CHECK(stats().reserved == 600, "release subtracts");
  CHECK(stats().peak == 1000, "peak is a high-water mark, not the current");
}

// Releasing more than is reserved clamps to zero instead of wrapping.
static void testReleaseUnderflowClamps() {
  hipdnn_ep_residency_budget_release(1000000);
  CHECK(stats().reserved == 0, "underflow clamps to zero");
}

// A configured budget rejects a charge that would exceed it, and charges
// nothing when it does.
static void testBudgetRejects() {
  hipdnn_ep_residency_budget_init(4096);
  CHECK(stats().budget == 4096, "budget is recorded");
  const size_t rejects_before = stats().rejects;

  CHECK(hipdnn_ep_residency_budget_reserve(4096) == 0,
        "a charge equal to the budget fits");
  CHECK(stats().reserved == 4096, "the filling charge is accounted");

  CHECK(hipdnn_ep_residency_budget_reserve(1) == HIPDNN_EP_RESIDENCY_SHORTFALL,
        "a charge that fits the total budget reports a temporary shortfall");
  CHECK(stats().reserved == 4096, "a rejected charge changes nothing");
  CHECK(stats().rejects == rejects_before + 1, "the rejection is counted");

  hipdnn_ep_residency_budget_release(4096);
  CHECK(hipdnn_ep_residency_budget_reserve(4096) == 0,
        "the budget is reusable after release");
  hipdnn_ep_residency_budget_release(4096);
}

// The first budget wins: a second session must not resize the shared number
// underneath the first.
static void testFirstBudgetWins() {
  hipdnn_ep_residency_budget_init(8192);
  CHECK(stats().budget == 4096, "a later differing budget is ignored");
  hipdnn_ep_residency_budget_init(0);
  CHECK(stats().budget == 4096, "a later unlimited budget is ignored");
  hipdnn_ep_residency_budget_init(4096);
  CHECK(stats().budget == 4096, "repeating the same budget is a no-op");
}

static void testOomRetry() {
  constexpr int oom = -1;
  constexpr int other_error = -2;
  size_t hints[2] = {};
  size_t reclaims = 0;
  size_t attempts = 0;
  auto allocate = [&] { return ++attempts == 2 ? 0 : oom; };
  auto reclaim = [&](size_t missing) -> size_t {
    if (reclaims == 2)
      return 0;
    hints[reclaims++] = missing;
    return 96;
  };
  using hipdnn_ep::retryOnOom;
  CHECK(retryOnOom(oom, oom, 128, allocate, reclaim, false) == oom,
        "optional allocation returns OOM without reclaim");
  CHECK(retryOnOom(other_error, oom, 128, allocate, reclaim) == other_error,
        "errors other than OOM do not retry");
  CHECK(attempts == 0 && reclaims == 0,
        "optional and non-OOM calls do no work");
  CHECK(retryOnOom(oom, oom, 128, allocate, reclaim) == 0,
        "allocation is retried after each successful reclaim");
  CHECK(hints[0] == 128 && hints[1] == 32,
        "later victims get only the shortfall");
  CHECK(attempts == 2, "retry stops after success");
  CHECK(retryOnOom(oom, oom, 128, allocate, reclaim) == oom && attempts == 2,
        "retry stops if no memory was reclaimed");
}

static void testOversizedRequestPreservesCache() {
  size_t pool_bytes = 3072;
  CHECK(hipdnn_ep_residency_budget_reserve(pool_bytes) == 0,
        "the existing cache holds a residency charge");
  hipdnn_ep_qmoe_cache_register(&pool_bytes, 0, [](void *owner, size_t) {
    auto &bytes = *static_cast<size_t *>(owner);
    const size_t freed = bytes;
    bytes = 0;
    hipdnn_ep_residency_budget_release(freed);
    return freed;
  });
  auto reclaim = [](size_t bytes) {
    return hipdnn_ep_qmoe_cache_release_one(0, nullptr, bytes);
  };
  constexpr int shortfall = HIPDNN_EP_RESIDENCY_SHORTFALL;
  auto reserve = [] { return hipdnn_ep_residency_budget_reserve(4097); };
  CHECK(hipdnn_ep::retryOnOom(reserve(), shortfall, 4097, reserve, reclaim) ==
            HIPDNN_EP_RESIDENCY_REQUEST_TOO_LARGE,
        "a request above the entire cap is not retried");
  CHECK(pool_bytes == 3072 && stats().reserved == 3072,
        "the impossible request leaves the cache intact");

  auto reserve_fitting = [] {
    return hipdnn_ep_residency_budget_reserve(2048);
  };
  CHECK(hipdnn_ep::retryOnOom(reserve_fitting(), shortfall, 2048,
                              reserve_fitting, reclaim) == 0,
        "a temporary shortfall still reclaims a cache and retries");
  CHECK(pool_bytes == 0 && stats().reserved == 2048,
        "only the successful allocation remains charged");
  hipdnn_ep_qmoe_cache_unregister(&pool_bytes);
  hipdnn_ep_residency_budget_release(stats().reserved);
}

int main() {
  testUnlimitedAccounts();
  testReleaseUnderflowClamps();
  testBudgetRejects();
  testFirstBudgetWins();
  testOomRetry();
  testOversizedRequestPreservesCache();

  if (failures != 0) {
    std::fprintf(stderr, "%d residency budget check(s) failed\n", failures);
    return 1;
  }
  std::printf("residency budget: all checks passed\n");
  return 0;
}
