/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "qmoe_prefetch.h"

#include <cstdio>

using hipdnn_ep::QMoELayerCycleNextUse;
using hipdnn_ep::QMoEPrefetchPlanner;
using Copies = std::vector<QMoEPrefetchPlanner::Copy>;

static int failures = 0;

static void check(bool ok, const char *description) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", description);
    ++failures;
  }
}

static bool same(const Copies &a, const Copies &b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].expert != b[i].expert || a[i].slot != b[i].slot) {
      return false;
    }
  }
  return true;
}

static void testOrderAndVacancies() {
  QMoELayerCycleNextUse policy(2, 4, 8);
  QMoEPrefetchPlanner planner(4);
  Copies copies;
  const std::vector<int64_t> owners(4, -1);
  const std::vector<int32_t> free_slots{0, 1, 2, 3};
  const std::vector<int32_t> guesses{3, 1, 3, 2, 1, 3};
  auto all = [](int32_t) { return true; };

  check(planner.plan(policy, 1, 1, guesses, all, owners, free_slots, {},
                     copies) == 3 &&
            same(copies, {{3, 3}, {1, 2}, {2, 1}}),
        "most often guessed first, vacant slots from the back");
  check(planner.plan(
            policy, 1, 1, guesses, [](int32_t e) { return e != 1; }, owners,
            free_slots, {}, copies) == 2 &&
            same(copies, {{3, 3}, {2, 2}}),
        "experts that need no copy are skipped");
  check(planner.plan(policy, 1, 1, {2, 0}, all, owners, free_slots, {},
                     copies) == 2 &&
            same(copies, {{2, 3}, {0, 2}}),
        "ties keep the first guess first");
  check(planner.plan(policy, 1, 1, {-1, 4}, all, owners, free_slots, {},
                     copies) == 0 &&
            copies.empty(),
        "invalid guesses are ignored");
}

static void testVictims() {
  QMoELayerCycleNextUse policy(2, 4, 8);
  QMoEPrefetchPlanner planner(4);
  Copies copies;
  // Slot 0 holds an expert the current layer (0) reads; slot 2 holds a guessed
  // expert of layer 1 that is already cached.
  const std::vector<int64_t> owners{0, 1, 5, 6, -1};
  const std::vector<int32_t> guesses{0, 1, 3};
  auto uncached = [](int32_t e) { return e != 1; };

  check(planner.plan(policy, 1, 1, guesses, uncached, owners, {}, {0},
                     copies) == 0 &&
            same(copies, {{0, 1}, {3, 3}}),
        "victims skip busy slots and guessed experts, farthest first");
  check(planner.plan(policy, 1, 1, guesses, uncached, owners, {}, {0, 1},
                     copies) == 0 &&
            same(copies, {{0, 3}}),
        "copies stop when the pool runs out of candidates");
  check(planner.plan(policy, 1, 1, guesses, uncached, owners, {4}, {0, 1},
                     copies) == 1 &&
            same(copies, {{0, 4}, {3, 3}}),
        "vacant slots come before victims");
  check(planner.plan(policy, 1, 1, guesses, uncached, owners, {}, {0, 1, 3},
                     copies) == 0 &&
            copies.empty(),
        "no candidates, no copies");
}

int main() {
  testOrderAndVacancies();
  testVictims();
  return failures != 0;
}
