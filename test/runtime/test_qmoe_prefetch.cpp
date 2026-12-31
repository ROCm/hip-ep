/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "qmoe_class_lru.h"
#include "qmoe_lcnu.h"
#include "qmoe_prefetch.h"

#include <cstdio>

using hipdnn_ep::QMoEClassLRU;
using hipdnn_ep::QMoEGuessGate;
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

constexpr int64_t kExperts = 4;

// A policy that evicts from the highest slot down, honoring the planner's
// masks the way the real policies do.
struct HighestSlotFirst {
  const std::vector<int64_t> *owners;
  int64_t layer;
  bool operator()(const std::vector<uint8_t> &guessed,
                  const std::vector<uint8_t> &skip, size_t count,
                  std::vector<int32_t> &victims) const {
    victims.clear();
    for (int32_t s = static_cast<int32_t>(owners->size()) - 1;
         s >= 0 && victims.size() < count; --s) {
      const int64_t key = (*owners)[s];
      if (key >= 0 && !skip[s] &&
          !(key / kExperts == layer && guessed[key % kExperts])) {
        victims.push_back(s);
      }
    }
    return victims.size() == count;
  }
};

static void testOrderAndVacancies() {
  QMoEPrefetchPlanner planner(kExperts);
  Copies copies;
  const std::vector<int64_t> owners(4, -1);
  const std::vector<int32_t> free_slots{0, 1, 2, 3};
  const std::vector<int32_t> guesses{3, 1, 3, 2, 1, 3};
  const HighestSlotFirst policy{&owners, 1};
  auto all = [](int32_t) { return true; };

  check(planner.plan(1, guesses, all, owners, free_slots, {}, policy, copies) ==
                3 &&
            same(copies, {{3, 3}, {1, 2}, {2, 1}}),
        "most often guessed first, vacant slots from the back");
  check(planner.plan(
            1, guesses, [](int32_t e) { return e != 1; }, owners, free_slots,
            {}, policy, copies) == 2 &&
            same(copies, {{3, 3}, {2, 2}}),
        "experts that need no copy are skipped");
  check(planner.plan(1, {2, 0}, all, owners, free_slots, {}, policy, copies) ==
                2 &&
            same(copies, {{2, 3}, {0, 2}}),
        "ties keep the first guess first");
  check(planner.plan(1, {-1, 4}, all, owners, free_slots, {}, policy, copies) ==
                0 &&
            copies.empty(),
        "invalid guesses are ignored");
}

static void testVictims() {
  QMoEPrefetchPlanner planner(kExperts);
  Copies copies;
  // Slot 0 holds an expert the current layer (0) reads; slot 2 holds a guessed
  // expert of layer 1 that is already cached.
  const std::vector<int64_t> owners{0, 1, 5, 6, -1};
  const std::vector<int32_t> guesses{0, 1, 3};
  const HighestSlotFirst policy{&owners, 1};
  auto uncached = [](int32_t e) { return e != 1; };

  check(planner.plan(1, guesses, uncached, owners, {}, {0}, policy, copies) ==
                0 &&
            same(copies, {{0, 3}, {3, 1}}),
        "victims skip busy slots and guessed experts, in policy order");
  check(planner.plan(1, guesses, uncached, owners, {}, {0, 1}, policy,
                     copies) == 0 &&
            same(copies, {{0, 3}}),
        "copies stop when the pool runs out of candidates");
  check(planner.plan(1, guesses, uncached, owners, {4}, {0, 1}, policy,
                     copies) == 1 &&
            same(copies, {{0, 4}, {3, 3}}),
        "vacant slots come before victims");
  check(planner.plan(1, guesses, uncached, owners, {}, {0, 1, 3}, policy,
                     copies) == 0 &&
            copies.empty(),
        "no candidates, no copies");
  check(planner.plan(
            1, guesses, uncached, owners, {}, {0},
            [](const std::vector<uint8_t> &, const std::vector<uint8_t> &,
               size_t, std::vector<int32_t> &) { return false; },
            copies) == 0 &&
            copies.empty(),
        "a policy that finds too few victims stops the copies");
}

// Layer 0's experts sit in slots 0-3 and layer 1's expert 1 in slot 4, all
// in one pool. Layer 0 ran last, so LCNU would evict its experts first.
static void testPolicySkip() {
  const std::vector<int64_t> owners{0, 1, 2, 3, 5};
  std::vector<int32_t> key_slot(2 * kExperts, -1);
  for (int32_t s = 0; s < static_cast<int32_t>(owners.size()); ++s) {
    key_slot[owners[s]] = s;
  }
  const std::vector<int> node_pool{0, 0};
  const std::vector<int32_t> routes{0, 1, 2, 3};
  std::vector<uint8_t> skip(owners.size(), 0);
  skip[0] = skip[2] = 1;
  const std::vector<uint8_t> guessed{0, 1, 0, 0};
  std::vector<int32_t> victims;

  QMoELayerCycleNextUse lcnu(2, kExperts, owners.size());
  lcnu.observe(0, 1, 4, routes.data());
  check(lcnu.selectVictims(1, 5, node_pool, key_slot, guessed, 2, victims,
                           &skip) &&
            victims.size() == 2 && victims[0] != 0 && victims[0] != 2 &&
            victims[1] != 0 && victims[1] != 2 && victims[0] != 4 &&
            victims[1] != 4,
        "LCNU skips masked slots and guessed experts");
  check(!lcnu.selectVictims(1, 5, node_pool, key_slot, guessed, 3, victims,
                            &skip),
        "LCNU fails when the mask leaves too few slots");

  QMoEClassLRU lru(2, kExperts, 1);
  lru.observe(0, 0, {0, 1, 2, 3}, owners, key_slot);
  lru.observe(0, 1, {1}, owners, key_slot);
  check(lru.selectVictims(0, 1, owners, guessed, 2, victims, &skip) &&
            victims.size() == 2 && victims[0] != 0 && victims[0] != 2 &&
            victims[1] != 0 && victims[1] != 2 && victims[0] != 4 &&
            victims[1] != 4,
        "ClassLRU skips masked slots and guessed experts");
  check(!lru.selectVictims(0, 1, owners, guessed, 3, victims, &skip),
        "ClassLRU fails when the mask leaves too few slots");
}

static void testGuessGate() {
  QMoEGuessGate gate;
  check(gate.on(), "the gate starts on");
  int calls = 0;
  while (gate.on() && calls < 1000) {
    gate.observe(0);
    ++calls;
  }
  // The average starts at kOn, and each call without misses keeps 63/64 of
  // it: 19 calls take it below kOff = 0.75 kOn.
  check(calls == 19, "calls without misses turn it off below kOff");
  gate.observe(4);
  check(!gate.on(), "one burst below kOn leaves it off");
  for (int i = 0; i < 1000 && !gate.on(); ++i) {
    gate.observe(2);
  }
  check(gate.on(), "an average back at kOn turns it on");
  for (int i = 0; i < 1000; ++i) {
    gate.observe(i % 3 == 0 ? 1 : 0);
  }
  check(gate.on(), "an average between kOff and kOn keeps it on");
}

int main() {
  testOrderAndVacancies();
  testVictims();
  testPolicySkip();
  testGuessGate();
  return failures != 0;
}
