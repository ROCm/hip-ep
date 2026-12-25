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
  const int32_t route = 0;
  policy.observe(3, 1, 1, &route);

  // An unrequested layer-3 expert waits a full cycle. Keys 4 and 5
  // have equal scores and must be ordered by key, not slot.
  check(policy.selectVictims(3, 3, owners, demanded, 5, victims) &&
            victims == std::vector<int32_t>{0, 2, 1, 3, 4},
        "cyclic distance, ties, protected expert, and vacant slot");
  check(!policy.selectVictims(3, 3, owners, demanded, 6, victims) &&
            victims.empty(),
        "insufficient eligible victims returns no partial plan");
  check(policy.selectVictims(3, 3, owners, demanded, 0, victims) &&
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
  // Repeated demand for expert 0 breaks the tie with experts 1 and 2.
  const int32_t routes[] = {0, 2, 0, 1};
  policy.observe(0, 4, 1, routes);
  check(policy.selectVictims(1, 1, owners, demanded, 4, victims) &&
            victims == std::vector<int32_t>{3, 1, 2, 0},
        "repeated selections shorten the wait without changing equal routes");

  const int32_t next = 1;
  policy.observe(0, 1, 1, &next);
  check(policy.selectVictims(1, 1, owners, demanded, 4, victims) &&
            victims == std::vector<int32_t>{3, 2, 0, 1},
        "the expert routed on both visits is evicted last");

  for (int i = 0; i < 100000; ++i) {
    const int32_t padding = -1;
    policy.observe(0, 1, 1, &padding);
  }
  check(policy.selectVictims(1, 1, owners, demanded, 4, victims) &&
            victims == std::vector<int32_t>{0, 2, 1, 3},
        "long sessions decay old evidence and keep smoothed frequency");
  for (int i = 0; i < 4; ++i) {
    policy.observe(0, 1, 1, routes);
  }
  check(policy.selectVictims(1, 1, owners, demanded, 3, victims) &&
            victims == std::vector<int32_t>{2, 1, 3},
        "repeated hits dominate after a long gap");
}

static void testPoolPressure() {
  QMoELayerCycleNextUse policy(4, 8, 8);
  std::vector<int32_t> victims;
  const std::vector<uint8_t> demanded(8);
  const std::vector<int64_t> owners{0, 1, -1, -1, -1, -1, -1, -1};
  for (int32_t id : {1, 1, 1, 0, 0}) {
    policy.observe(0, 1, 1, &id);
  }
  // Expert 1 has more visits, but expert 0 has both recent visits.
  check(policy.selectVictims(1, 3, owners, demanded, 1, victims) &&
            victims.front() == 0,
        "a pool covering more than two passes retains longer history");
  check(
      policy.selectVictims(1, 4, owners, demanded, 1, victims) &&
          victims.front() == 1,
      "a pool merge invalidates the cached estimate at the two-pass boundary");
}

static void testPaddedRoutes() {
  QMoELayerCycleNextUse policy(2, 4, 4);
  const int32_t ids[] = {0, 2, -1, 0, 1, INT32_MAX};
  policy.observe(0, 3, 2, ids);
  std::vector<int32_t> victims;
  const std::vector<uint8_t> demanded(4);
  check(policy.selectVictims(1, 1, {0, 1, 2}, demanded, 3, victims) &&
            victims == std::vector<int32_t>{1, 2, 0},
        "ignore invalid IDs and count expert 0 in both top-k positions");
}

int main() {
  testEligibilityAndTies();
  testRoutingEvidence();
  testPoolPressure();
  testPaddedRoutes();
  return failures != 0;
}
