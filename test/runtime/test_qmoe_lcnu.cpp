/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "qmoe_class_lru.h"
#include "qmoe_lcnu.h"
#include "qmoe_pool_balance.h"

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

static void testClassLRU() {
  hipdnn_ep::QMoEClassLRU policy(2, 4, 1);
  std::vector<int64_t> owners(3, -1);
  std::vector<int32_t> key_slot(8, -1);
  std::vector<int32_t> victims;

  policy.observe(0, 0, {0, 1}, owners, key_slot);
  owners[0] = key_slot[0] = 0;
  owners[1] = key_slot[1] = 1;
  policy.commit(0, 0, 1, owners, {{0, 0}, {1, 1}});
  for (int visit = 0; visit < 2; ++visit) {
    policy.observe(0, 0, {0}, owners, key_slot);
    policy.commit(0, 0, 1, owners, {});
  }
  policy.observe(0, 0, {2}, owners, key_slot);
  owners[2] = key_slot[2] = 2;
  policy.commit(0, 0, 1, owners, {{2, 2}});

  policy.observe(0, 1, {0}, owners, key_slot);
  check(policy.selectVictims(0, 1, owners, {1, 0, 0, 0}, 1, victims) &&
            victims == std::vector<int32_t>{1},
        "ClassLRU evicts a colder expert from another layer");

  // LCNU can place an expert in any occupied slot during decode.
  owners[1] = 4;
  key_slot[4] = 1;
  key_slot[1] = -1;
  policy.commit(0, 1, 1, owners, {{1, 0}});
  policy.observe(0, 0, {2, 3}, owners, key_slot);
  check(policy.selectVictims(0, 0, owners, {0, 0, 1, 1}, 1, victims) &&
            victims == std::vector<int32_t>{1},
        "ClassLRU observes decode placements and breaks ties by class");

  policy.discardSlot(0, 1);
  owners[1] = key_slot[4] = -1;
  check(policy.selectVictims(0, 0, owners, {0, 0, 1, 1}, 1, victims) &&
            victims == std::vector<int32_t>{0},
        "ClassLRU skips a slot released after a failed upload");

  policy.discardPool(0);
  owners = {-1, 1, -1};
  key_slot = {-1, 1, -1, -1, -1, -1, -1, -1};
  policy.observe(0, 0, {}, owners, key_slot);
  check(policy.selectVictims(0, 0, owners, {0, 0, 0, 0}, 1, victims) &&
            victims == std::vector<int32_t>{1},
        "ClassLRU rebuilds its lists from live slot ownership");
}

static void testPoolMerge() {
  struct Pool {
    int64_t slots;
  };
  auto merge = [](const std::vector<Pool> &pools, std::vector<int> nodes,
                  int dropped, int largest) {
    const auto plan =
        hipdnn_ep::planQMoEPoolMerge(pools, nodes, dropped, largest);
    for (size_t i = 0; i < nodes.size(); ++i)
      if (nodes[i] == dropped)
        nodes[i] = plan.destination(i);
    return nodes;
  };

  std::vector<int> nodes;
  for (int p = 0; p < 4; ++p)
    nodes.insert(nodes.end(), 12, p);
  nodes = merge({{512}, {817}, {0}, {939}}, nodes, 2, 3);
  for (int n = 0; n < 48; ++n)
    check(nodes[n] == (n < 12   ? 0
                       : n < 29 ? 1
                                : 3),
          "Flash-Next assigns 12, 17 and 19 layers to its surviving pools");

  // Qwen4's largest pool can absorb all five layers within its share.
  nodes.clear();
  for (int p = 0; p < 7; ++p)
    nodes.insert(nodes.end(), p < 5 ? 6 : 5, p);
  const auto initial = nodes;
  nodes = merge({{450}, {378}, {863}, {450}, {863}, {0}, {938}}, nodes, 5, 6);
  for (int n = 0; n < 40; ++n)
    check(nodes[n] == (n < 30 ? n / 6 : 6), "retain a well-sized merge");

  // A direct jump to 128K leaves two consecutive pools awaiting rebuild.
  const std::vector<Pool> gap{{431}, {863}, {0}, {0}, {939}, {939}, {938}};
  nodes = merge(gap, initial, 2, 4);
  for (int n = 12; n < 24; ++n)
    check(nodes[n] == (n < 17    ? 1
                       : n == 17 ? 4
                                 : 3),
          "leave the second pool free to rebuild");
  nodes = merge(gap, nodes, 3, 4);
  for (int n = 0; n < 40; ++n) {
    const int expected = n < 12 || n >= 30 ? initial[n] : n < 17 ? 1 : 4;
    check(nodes[n] == expected, "share adjacent merges across live pools");
  }

  const std::vector<Pool> same{{4}, {0}, {4}};
  check(merge(same, {0, 1, 1, 2}, 1, 0) == std::vector<int>({0, 0, 2, 2}),
        "balance when the largest neighbor is on the left");
  check(merge(same, {0, 0, 0, 1, 2}, 1, 0) == std::vector<int>({0, 0, 0, 2, 2}),
        "never move layers outside the dropped range");
  check(merge(same, {0, 1, 2, 1, 0}, 1, 0) == std::vector<int>({0, 0, 2, 0, 0}),
        "a prior merge may have created a noncontiguous range");
  check(merge({{0}, {0}, {8}}, {0, 1, 2}, 1, 2) == std::vector<int>({0, 2, 2}),
        "do not assign layers to a pool awaiting rebuild");
  check(merge({{0}, {8}}, {0, 0, 1}, 0, 1) == std::vector<int>({1, 1, 1}),
        "an edge merge can leave just one pool");
}

static void testPoolRecovery() {
  struct Pool {
    std::vector<int64_t> owner;
    std::vector<int32_t> free_slots;
  };
  // Two adjacent merges. Layer 1 is in pool 0, layers 2 and 3 are in
  // pool 3. Only experts for layers moved back may be invalidated.
  std::vector<Pool> pools(4);
  pools[0].owner = {0, 2};
  pools[3].owner = {4, 6};
  std::vector<int32_t> keySlot{0, -1, 1, -1, 0, -1, 1, -1};
  std::vector<int> saved{0, 1, 2, 3}, current{0, 0, 3, 3};
  std::vector<int> discarded;
  auto restore = [&](int target, bool fits) {
    return hipdnn_ep::restoreQMoEPool(
        target, 2, saved, current, pools, keySlot,
        [&] {
          if (fits) {
            pools[target].owner.assign(2, -1);
            pools[target].free_slots = {1, 0};
          }
          return fits;
        },
        [&](int from) { discarded.push_back(from); });
  };
  check(!restore(1, false) && keySlot[2] == 1 && current[1] == 0 &&
            discarded.empty() && pools[0].free_slots.empty(),
        "failed restore is atomic");
  check(restore(2, true) && current[2] == 2 && current[1] == 0 &&
            keySlot[4] == -1 && keySlot[6] == 1 && pools[3].owner[0] == -1,
        "restore one of two lost pools");
  check(restore(1, true) && current == saved && keySlot[2] == -1 &&
            keySlot[0] == 0 && pools[0].owner[0] == 0 &&
            pools[0].free_slots == std::vector<int32_t>{1} &&
            pools[3].free_slots == std::vector<int32_t>{0} &&
            discarded == std::vector<int>({3, 0}),
        "preserve unrelated experts");

  // The saved mapping can already include unrelated earlier merges.
  saved = {0, 1, 1, 3};
  current = {0, 0, 3, 3};
  check(!restore(2, true), "never resurrect a pool absent before the loan");
  check(restore(1, true) && current == saved,
        "undo a split across both neighbors");
  current = {0, 0, 0, 0};
  check(restore(1, true) && current == std::vector<int>({0, 1, 1, 0}),
        "one survivor can return a range without changing other layers");
}

static void testDecodePlacement() {
  struct Pool {
    int64_t slots;
  };
  const std::vector<Pool> pools{{4}, {0}, {8}};
  const std::vector<int> mapping{0, 0, 0, 2, 2};
  std::vector<int32_t> keys(20, -1);
  keys[4] = 0;
  const auto next = hipdnn_ep::planQMoEDecode(pools, mapping, keys, 4);
  check(next == std::vector<int>({0, 0, 2, 2, 2}),
        "keep bound and warm layers and skip merged pools");
  check(hipdnn_ep::planQMoEDecode(pools, next, keys, 4) == next,
        "balanced placement is stable");
  const std::vector<int> skewed{0, 0, 0, 0, 2};
  check(hipdnn_ep::planQMoEDecode(pools, skewed, keys, 4) == next,
        "move multiple layers without displacing the bound or warm layer");
  const std::vector<int> one{2, 2, 2, 2, 2};
  check(hipdnn_ep::planQMoEDecode(pools, one, keys, 4) == one,
        "leave the surviving pool alone after a merge");
}

static void testDecodeSlotOwnership() {
  struct Pool {
    std::vector<int64_t> owner;
    std::vector<int32_t> free_slots;
  };
  Pool pool{{0, 3, 2}, {}};
  std::vector<int32_t> keys{0, -1, 2, 1};
  hipdnn_ep::QMoEClassLRU lru(2, 2, 1);
  lru.observe(0, 0, {0}, pool.owner, keys);
  auto drop = [&](int32_t slot) { lru.discardSlot(0, slot); };
  hipdnn_ep::releaseQMoELayer(1, 2, pool, keys, drop);
  std::vector<int32_t> victims;
  check(pool.owner == std::vector<int64_t>({0, -1, -1}) &&
            pool.free_slots == std::vector<int32_t>({2, 1}) &&
            keys == std::vector<int32_t>({0, -1, -1, -1}) &&
            lru.selectVictims(0, 1, pool.owner, {0, 0}, 1, victims) &&
            victims == std::vector<int32_t>{0},
        "release only moved experts and remove them from the victim lists");
  lru.discardPool(0);
  hipdnn_ep::releaseQMoELayer(0, 2, pool, keys, drop);
  hipdnn_ep::releaseQMoELayer(0, 2, pool, keys, drop);
  check(pool.free_slots == std::vector<int32_t>({2, 1, 0}) && keys[0] == -1,
        "return a warm slot once even before recovery rebuilds the lists");
}

static void testRebuildRetry() {
  using hipdnn_ep::qmoeRebuildRetry;
  check(qmoeRebuildRetry(512, 256, 640, 2) == 288,
        "share space across two pending rebuilds");
  check(qmoeRebuildRetry(512, 256, 450, 2) == 418,
        "avoid reserving a pool that cannot fit");
  check(qmoeRebuildRetry(657, 256, 600, 3) == 328,
        "do not crowd out the existing fallback under multiple reclaims");
  check(qmoeRebuildRetry(257, 256, 2000, 1) == 256 &&
            qmoeRebuildRetry(800, 256, 120, 1) == 400,
        "stale memory readings still make progress");
}

int main() {
  testDecodePlacement();
  testDecodeSlotOwnership();
  testRebuildRetry();
  testEligibilityAndTies();
  testRoutingEvidence();
  testPoolPressure();
  testPaddedRoutes();
  testSlotChangesBetweenVisits();
  testClassLRU();
  testPoolMerge();
  testPoolRecovery();
  return failures != 0;
}
