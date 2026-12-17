/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "qmoe_lcnu.h"

#include <cstdio>

using hipdnn_ep::QMoELayerCycleNextUse;

static int failures = 0;

static void check(bool ok, const char *description) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", description);
    ++failures;
  }
}

static void testEligibilityAndTies() {
  QMoELayerCycleNextUse policy(4, 4, 8);
  std::vector<int32_t> victims;
  const std::vector<int64_t> owners{13, 5, 4, 0, 1, -1, 12};
  const std::vector<uint8_t> demanded{1, 0, 0, 0};
  policy.observe(3, 1, {0});

  // The current layer is 3, so layer 1 is farther away than layer 0.
  // Keys 4 and 5 have equal scores and must be ordered by key, not slot.
  check(policy.selectVictims(3, 1, owners, demanded, 5, victims) &&
            victims == std::vector<int32_t>{2, 1, 3, 4, 0},
        "cyclic distance, ties, protected expert, and vacant slot");
  check(!policy.selectVictims(3, 1, owners, demanded, 6, victims) &&
            victims.empty(),
        "insufficient eligible victims returns no partial plan");
  check(policy.selectVictims(3, 1, owners, demanded, 0, victims) &&
            victims.empty(),
        "vacancies can satisfy all misses without scoring victims");

  const std::vector<int64_t> second_pool{10, 9};
  check(policy.selectVictims(3, 1, second_pool, demanded, 1, victims) &&
            victims == std::vector<int32_t>{1},
        "victim selection is confined to the supplied pool");
}

static void testRoutingEvidence() {
  QMoELayerCycleNextUse policy(2, 4, 4);
  std::vector<int32_t> victims;
  const std::vector<uint8_t> demanded(4);
  const std::vector<int64_t> owners{0, 1, 2, 3};
  // Three experts can be requested in one callback even with top-k = 1
  // when different rows select different experts.
  policy.observe(0, 1, {0, 1, 2});
  check(policy.selectVictims(1, 1, owners, demanded, 4, victims) &&
            victims == std::vector<int32_t>{3, 0, 1, 2},
        "each expert in a multi-row demand gains one hit in the same visit");

  policy.observe(0, 1, {1});
  check(policy.selectVictims(1, 1, owners, demanded, 4, victims) &&
            victims == std::vector<int32_t>{3, 0, 2, 1},
        "a new hit favors that expert over those missed on the next visit");

  for (int i = 0; i < 100000; ++i) {
    policy.observe(0, 1, {});
  }
  check(policy.selectVictims(1, 1, owners, demanded, 4, victims) &&
            victims == std::vector<int32_t>{0, 2, 1, 3},
        "long sessions decay old evidence and keep smoothed frequency");
  for (int i = 0; i < 4; ++i) {
    policy.observe(0, 1, {0});
  }
  check(policy.selectVictims(1, 1, owners, demanded, 3, victims) &&
            victims == std::vector<int32_t>{2, 1, 3},
        "repeated hits dominate after a long gap");
}

int main() {
  testEligibilityAndTies();
  testRoutingEvidence();
  return failures != 0;
}
