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
  const std::vector<int> pools{0, 0, 1, 0};
  const std::vector<int32_t> slots{3,  4, -1, -1, 2, 1, -1, -1,
                                   -1, 1, 0,  -1, 6, 0, -1, -1};
  const std::vector<uint8_t> demanded{1, 0, 0, 0};
  const int32_t route = 0;
  policy.observe(3, 1, 1, &route);

  // An unrequested layer-3 expert waits a full cycle. Keys 4 and 5
  // have equal scores and must be ordered by key, not slot.
  check(policy.selectVictims(3, 7, pools, slots, demanded, 5, victims) &&
            victims == std::vector<int32_t>{0, 2, 1, 3, 4},
        "cyclic distance, ties, protected expert, and vacant slot");
  check(!policy.selectVictims(3, 7, pools, slots, demanded, 6, victims) &&
            victims.empty(),
        "insufficient eligible victims returns no partial plan");
  check(policy.selectVictims(3, 7, pools, slots, demanded, 0, victims) &&
            victims.empty(),
        "vacancies can satisfy all misses without scoring victims");

  check(policy.selectVictims(2, 2, pools, slots, demanded, 1, victims) &&
            victims == std::vector<int32_t>{1},
        "victim selection is confined to the supplied pool");
}

static void testRoutingEvidence() {
  QMoELayerCycleNextUse policy(2, 4, 4);
  std::vector<int32_t> victims;
  const std::vector<uint8_t> demanded(4);
  const std::vector<int> pools{0, 0};
  const std::vector<int32_t> slots{0, 1, 2, 3, -1, -1, -1, -1};
  // Repeated demand for expert 0 breaks the tie with experts 1 and 2.
  const int32_t routes[] = {0, 2, 0, 1};
  policy.observe(0, 4, 1, routes);
  check(policy.selectVictims(1, 8, pools, slots, demanded, 4, victims) &&
            victims == std::vector<int32_t>{3, 1, 2, 0},
        "repeated selections shorten the wait without changing equal routes");

  const int32_t next = 1;
  policy.observe(0, 1, 1, &next);
  check(policy.selectVictims(1, 8, pools, slots, demanded, 4, victims) &&
            victims == std::vector<int32_t>{3, 2, 0, 1},
        "the expert routed on both visits is evicted last");

  for (int i = 0; i < 100000; ++i) {
    const int32_t padding = -1;
    policy.observe(0, 1, 1, &padding);
  }
  check(policy.selectVictims(1, 8, pools, slots, demanded, 4, victims) &&
            victims == std::vector<int32_t>{0, 2, 1, 3},
        "long sessions decay old evidence and keep smoothed frequency");
  for (int i = 0; i < 4; ++i) {
    policy.observe(0, 1, 1, routes);
  }
  check(policy.selectVictims(1, 8, pools, slots, demanded, 3, victims) &&
            victims == std::vector<int32_t>{2, 1, 3},
        "repeated hits dominate after a long gap");
}

static void testPoolPressure() {
  QMoELayerCycleNextUse policy(4, 8, 8);
  std::vector<int32_t> victims;
  const std::vector<uint8_t> demanded(8);
  std::vector<int32_t> slots(32, -1);
  slots[0] = 0;
  slots[1] = 1;
  for (int32_t id : {1, 1, 1, 0, 0}) {
    policy.observe(0, 1, 1, &id);
  }
  // Expert 1 has more visits, but expert 0 has both recent visits.
  check(policy.selectVictims(1, 8, {0, 0, 0, 1}, slots, demanded, 1, victims) &&
            victims.front() == 0,
        "a pool covering more than two passes retains longer history");
  check(
      policy.selectVictims(1, 8, {0, 0, 0, 0}, slots, demanded, 1, victims) &&
          victims.front() == 1,
      "a pool merge invalidates the cached estimate at the two-pass boundary");
}

static void testPaddedRoutes() {
  QMoELayerCycleNextUse policy(2, 4, 4);
  const int32_t ids[] = {0, 2, -1, 0, 1, INT32_MAX};
  policy.observe(0, 3, 2, ids);
  std::vector<int32_t> victims;
  const std::vector<uint8_t> demanded(4);
  const std::vector<int32_t> slots{0, 1, 2, -1, -1, -1, -1, -1};
  check(policy.selectVictims(1, 3, {0, 0}, slots, demanded, 3, victims) &&
            victims == std::vector<int32_t>{1, 2, 0},
        "ignore invalid IDs and count expert 0 in both top-k positions");
}

static void testSlotChangesBetweenVisits() {
  QMoELayerCycleNextUse policy(2, 4, 4);
  std::vector<int32_t> victims;
  const std::vector<int> pools{0, 0};
  std::vector<int32_t> slots{0, 1, -1, -1, 2, 3, -1, -1};
  const int32_t routes[]{2, 3};
  policy.observe(0, 1, 2, routes);
  check(policy.selectVictims(0, 4, pools, slots, {0, 0, 1, 1}, 2, victims) &&
            victims == std::vector<int32_t>{2, 3},
        "keep only the two farthest candidates");

  // One pending load succeeds and the other fails. The old owners of
  // slots 2 and 3 must disappear even though their layer was not visited.
  slots = {0, 1, 2, -1, -1, -1, -1, -1};
  const std::vector<uint8_t> none(4);
  check(policy.selectVictims(1, 4, pools, slots, none, 3, victims) &&
            victims == std::vector<int32_t>{0, 1, 2},
        "include the admitted expert and skip the failed load");
  check(!policy.selectVictims(1, 4, pools, slots, none, 4, victims) &&
            victims.empty(),
        "an evicted owner cannot supply a second victim for one slot");
}

int main() {
  testEligibilityAndTies();
  testRoutingEvidence();
  testPoolPressure();
  testPaddedRoutes();
  testSlotChangesBetweenVisits();
  return failures != 0;
}
