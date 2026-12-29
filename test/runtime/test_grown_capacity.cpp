/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/* GPU-free tests for the growth policy of the runtime's grow-on-demand buffers
 * (lib/Runtime/grown_capacity.h): its cases, the demand of a pool that follows
 * a growing KV cache, and the bounds its comment states, over generated demand
 * sequences.
 */
#include "grown_capacity.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using hipdnn_ep::grownCapacity;

static int failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

constexpr size_t kMiB = size_t{1} << 20;

static void testCases() {
  CHECK(grownCapacity(0, 0) == 0, "nothing needed, nothing allocated");
  CHECK(grownCapacity(100, 100) == 100,
        "a demand that fits keeps the capacity");
  CHECK(grownCapacity(100, 1) == 100, "a smaller demand keeps the capacity");
  CHECK(grownCapacity(0, 240 * kMiB) == 240 * kMiB,
        "the first allocation is exact");
  CHECK(grownCapacity(240 * kMiB, 240 * kMiB + 1) == 360 * kMiB,
        "a small step grows to 1.5x");
  CHECK(grownCapacity(100, 1000) == 1000, "a demand past 1.5x is taken whole");
  CHECK(grownCapacity(1, 2) == 2, "the smallest capacity still grows");
}

static void testSaturates() {
  const size_t nearMax = SIZE_MAX - 10;
  CHECK(grownCapacity(nearMax, SIZE_MAX) == SIZE_MAX,
        "growth past SIZE_MAX saturates");
  const size_t twoThirds = SIZE_MAX / 3 * 2 + 3;
  const size_t grown = grownCapacity(twoThirds, twoThirds + 1);
  CHECK(grown == SIZE_MAX, "1.5x that would wrap saturates");
}

// One buffer serving `demands` in order: its regrowths, the capacities it
// allocated and the one it ends with.
struct Replay {
  size_t regrowths = 0;
  size_t allocated = 0;
  size_t capacity = 0;
  bool covered = true;
};

static Replay replay(const std::vector<size_t> &demands, bool exact) {
  Replay r;
  for (size_t needed : demands) {
    if (needed > r.capacity) {
      if (r.capacity > 0)
        ++r.regrowths;
      r.capacity = exact ? needed : grownCapacity(r.capacity, needed);
      r.allocated += r.capacity;
    }
    r.covered = r.covered && r.capacity >= needed;
  }
  return r;
}

// A pool whose dynamic part follows the KV-cache length: 240 MiB at the first
// prefill chunk, 1.4 MiB more each chunk, 39 chunks (an image and a 16k-token
// prompt, ~18.6k tokens, in 512-token chunks). Regrown to the demand it
// reallocated on every chunk.
static void testKvCacheFollowingPool() {
  std::vector<size_t> demands;
  for (size_t chunk = 0; chunk < 39; ++chunk)
    demands.push_back(240 * kMiB + chunk * (1434 * size_t{1024}));
  const Replay exact = replay(demands, /*exact=*/true);
  const Replay grown = replay(demands, /*exact=*/false);
  CHECK(exact.regrowths == 38, "exact regrowth reallocates on every chunk");
  CHECK(grown.regrowths == 1, "amortized growth reallocates once");
  CHECK(grown.capacity == 360 * kMiB, "and ends at 1.5x the first chunk");
  CHECK(grown.allocated == 600 * kMiB, "having allocated 240 + 360 MiB");
  CHECK(exact.allocated > 10000 * kMiB,
        "against over 10 GiB of exact-fit blocks");
}

// Deterministic generator for the sequences below.
static uint64_t nextRandom(uint64_t &state) {
  state = state * 6364136223846793005ull + 1442695040888963407ull;
  return state >> 33;
}

// The bounds grown_capacity.h states, on monotone and fluctuating demands from
// 1 KiB to 64 GiB.
static void testBounds() {
  const int failuresBefore = failures;
  uint64_t seed = 12345;
  for (int sequence = 0; sequence < 2000; ++sequence) {
    const bool fluctuating = sequence % 2 == 1;
    const size_t steps = 1 + nextRandom(seed) % 400;
    size_t demand = 1024 + nextRandom(seed) % (64 * kMiB);
    std::vector<size_t> demands;
    for (size_t s = 0; s < steps; ++s) {
      demands.push_back(demand);
      const size_t step = nextRandom(seed) % (demand / 8 + 1);
      if (fluctuating && nextRandom(seed) % 3 == 0)
        demand = std::max<size_t>(1024, demand - std::min(demand, step));
      else
        demand = std::min<size_t>(demand + step, 64ull << 30);
    }
    const size_t first = demands.front();
    const size_t peak = *std::max_element(demands.begin(), demands.end());
    const Replay r = replay(demands, /*exact=*/false);

    CHECK(r.covered, "every demand fits the capacity it is served from");
    CHECK(r.capacity <= peak + peak / 2, "capacity is at most 1.5x the peak");
    const double logBound =
        std::log(static_cast<double>(peak) / first) / std::log(1.5);
    CHECK(r.regrowths <= static_cast<size_t>(std::ceil(logBound)) + 1,
          "regrowths are O(log(peak / first))");
    // Each capacity is at least 1.5x its predecessor up to one byte of
    // rounding, so all of them sum to under 3x the last plus that rounding.
    CHECK(r.allocated <= 3 * r.capacity + r.regrowths,
          "the capacities allocated sum to about 3x the last");
    if (failures > failuresBefore) {
      std::fprintf(stderr, "  sequence %d: %zu steps, first %zu, peak %zu\n",
                   sequence, steps, first, peak);
      return;
    }
  }
}

int main() {
  testCases();
  testSaturates();
  testKvCacheFollowingPool();
  testBounds();
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("grown_capacity: all tests passed\n");
  return 0;
}
