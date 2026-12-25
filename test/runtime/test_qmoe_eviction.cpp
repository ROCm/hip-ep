/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "qmoe_eviction.h"

#include <cstdio>

using hipdnn_ep::QMoEExpertEviction;

static int failures = 0;

static void check(bool ok, const char *description) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", description);
    ++failures;
  }
}

static void testEligibilityAndTies() {
  QMoEExpertEviction policy(4, 4, 8);
  std::vector<int32_t> victims;
  const int32_t routes[] = {0, 1, 1, 0};
  // Equal frequency, last position and mean rank within each layer.
  policy.observe(0, 2, 2, routes);
  policy.observe(1, 2, 2, routes);
  policy.observe(3, 2, 2, routes);
  const std::vector<int64_t> owners{13, 5, 4, 0, 1, -1, 12};
  const std::vector<uint8_t> demanded{1, 1, 0, 0};
  // From layer 3, layer 1 is farther away than layer 0. Ties within
  // either layer must be resolved by expert key, independent of slot ID.
  check(policy.selectVictims(3, 2, 3, owners, demanded, 4, victims) &&
            victims == std::vector<int32_t>{2, 1, 3, 4},
        "cyclic distance, ties, protected experts and vacant slot");
  check(!policy.selectVictims(3, 2, 3, owners, demanded, 5, victims) &&
            victims.empty(),
        "insufficient eligible victims returns no partial plan");
  check(policy.selectVictims(3, 2, 3, owners, demanded, 0, victims) &&
            victims.empty(),
        "vacancies can satisfy all misses without scoring victims");
  check(policy.selectVictims(3, 2, 1, {1, 0}, demanded, 1, victims) &&
            victims == std::vector<int32_t>{1},
        "victim selection is confined to the supplied pool");
}

static void testWidthChanges() {
  QMoEExpertEviction policy(2, 4, 4);
  std::vector<int32_t> victims;
  const std::vector<uint8_t> demanded(4);
  const std::vector<int64_t> owners{1, 0};
  const int32_t ranked[] = {0, 1};
  policy.observe(0, 1, 2, ranked);
  // With no new visit to layer 0, a change in the current call's width
  // must still invalidate its cached score. Only the short score uses rank.
  for (int rows : {1, 2, 4, 8, 9, 256, 1}) {
    const std::vector<int32_t> routes(rows, 3);
    policy.observe(1, rows, 1, routes.data());
    const int expected = rows <= 8 ? 0 : 1;
    check(policy.selectVictims(1, rows, 2, owners, demanded, 1, victims) &&
              victims == std::vector<int32_t>{expected},
          "short calls favor the higher-ranked expert, bulk calls tie");
  }
}

static void testRoutingEvidence() {
  QMoEExpertEviction policy(2, 4, 4);
  std::vector<int32_t> victims;
  const std::vector<uint8_t> demanded(4);
  const std::vector<int64_t> owners{0, 1, 2, 3};
  // A repeated route on earlier rows outweighs one late appearance.
  // Ignore both padding sentinels just as the slot hook does.
  const int32_t verify[] = {2, -1, 2, 4, 2, 2, 2, 1};
  policy.observe(0, 8, 1, verify);
  check(policy.selectVictims(1, 8, 2, owners, demanded, 4, victims) &&
            victims == std::vector<int32_t>{0, 3, 1, 2},
        "verification retains repeated routes including speculative rows");

  const int32_t recent[] = {0};
  for (int i = 0; i < 100000; ++i) {
    policy.observe(0, 1, 1, recent);
  }
  check(policy.selectVictims(1, 1, 2, owners, demanded, 3, victims) &&
            victims == std::vector<int32_t>{3, 1, 2},
        "old routes decay across long gaps and retain relative frequency");

  QMoEExpertEviction bulk(2, 4, 4);
  const int32_t prompt[] = {0, 0, 0, 0, 1, 1, 1, 1, 1};
  bulk.observe(0, 9, 1, prompt);
  check(bulk.selectVictims(1, 9, 2, {0, 1}, demanded, 1, victims) &&
            victims == std::vector<int32_t>{0},
        "bulk calls favor frequent routes near the end of the prompt");
}

int main() {
  testEligibilityAndTies();
  testWidthChanges();
  testRoutingEvidence();
  return failures != 0;
}
