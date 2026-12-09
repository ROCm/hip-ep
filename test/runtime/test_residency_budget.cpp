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
  hipdnn_ep_residency_budget_init(4096, 1);
  CHECK(stats().budget == 4096, "budget is recorded");
  const size_t rejects_before = stats().rejects;

  CHECK(hipdnn_ep_residency_budget_reserve(4096) == 0,
        "a charge equal to the budget fits");
  CHECK(stats().reserved == 4096, "the filling charge is accounted");

  CHECK(hipdnn_ep_residency_budget_reserve(1) != 0,
        "a charge past the budget is rejected");
  CHECK(stats().reserved == 4096, "a rejected charge changes nothing");
  CHECK(stats().rejects == rejects_before + 1, "the rejection is counted");

  hipdnn_ep_residency_budget_release(4096);
  CHECK(hipdnn_ep_residency_budget_reserve(4096) == 0,
        "the budget is reusable after release");
  hipdnn_ep_residency_budget_release(4096);
}

// The first budget wins, whether it was a default or explicit: a second session
// must not resize the shared number underneath the first. A later default
// (derived from free memory the first session already shrank) is dropped.
static void testFirstBudgetWins() {
  hipdnn_ep_residency_budget_init(2048, 1);
  CHECK(stats().budget == 4096, "a later default is ignored");
  hipdnn_ep_residency_budget_init(8192, 0);
  CHECK(stats().budget == 4096, "a later differing explicit budget is ignored");
  hipdnn_ep_residency_budget_init(0, 0);
  CHECK(stats().budget == 4096, "a later explicit unlimited is ignored");
  hipdnn_ep_residency_budget_init(4096, 0);
  CHECK(stats().budget == 4096, "repeating the same budget is a no-op");
}

int main() {
  testUnlimitedAccounts();
  testReleaseUnderflowClamps();
  testBudgetRejects();
  testFirstBudgetWins();

  if (failures != 0) {
    std::fprintf(stderr, "%d residency budget check(s) failed\n", failures);
    return 1;
  }
  std::printf("residency budget: all checks passed\n");
  return 0;
}
