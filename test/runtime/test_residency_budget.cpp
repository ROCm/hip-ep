/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/* GPU-free tests for the process-wide device-memory ledger
 * (lib/Runtime/residency_budget.cpp): accounting, the unlimited default, budget
 * rejection, the high-water mark, release underflow, the first-call-wins
 * rule for the configured budget and the reclaim registry.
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
  hipdnn_ep_residency_budget_init(4096);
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

struct FakeReclaimer {
  size_t held = 0;
  int calls = 0;
};

static size_t fakeReclaim(void *ctx, size_t) {
  auto *f = static_cast<FakeReclaimer *>(ctx);
  ++f->calls;
  const size_t freed = f->held;
  f->held = 0;
  return freed;
}

static void testReclaimRegistry() {
  CHECK(hipdnn_ep_residency_reclaim(100) == 0,
        "an empty registry frees nothing");

  FakeReclaimer a{300};
  FakeReclaimer b{500};
  hipdnn_ep_residency_register_reclaimer(&a, fakeReclaim);
  hipdnn_ep_residency_register_reclaimer(&b, fakeReclaim);

  CHECK(hipdnn_ep_residency_reclaim(200) == 300,
        "the first reclaimer covers the request");
  CHECK(b.calls == 0, "reclaim stops once the request is covered");

  CHECK(hipdnn_ep_residency_reclaim(400) == 500,
        "a reclaimer with nothing left passes on to the next");
  CHECK(a.calls == 2 && b.calls == 1, "both reclaimers were asked");

  CHECK(hipdnn_ep_residency_reclaim(0) == 0,
        "reclaim returns 0 when every reclaimer returns 0");
  CHECK(a.calls == 3 && b.calls == 2, "every reclaimer was asked");

  hipdnn_ep_residency_unregister_reclaimer(&a);
  a.held = 100;
  b.held = 100;
  CHECK(hipdnn_ep_residency_reclaim(0) == 100,
        "a zero-byte reclaim takes the first reclaimer that frees anything");
  CHECK(a.calls == 3, "an unregistered reclaimer is not asked");

  hipdnn_ep_residency_unregister_reclaimer(&b);
  b.held = 100;
  CHECK(hipdnn_ep_residency_reclaim(100) == 0,
        "the registry is empty after unregistering everything");
}

int main() {
  testUnlimitedAccounts();
  testReleaseUnderflowClamps();
  testBudgetRejects();
  testFirstBudgetWins();
  testReclaimRegistry();

  if (failures != 0) {
    std::fprintf(stderr, "%d residency budget check(s) failed\n", failures);
    return 1;
  }
  std::printf("residency budget: all checks passed\n");
  return 0;
}
