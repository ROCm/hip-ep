/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "prefill_workspace_budget.h"

using hipdnn_ep::planWorkspaceGrowth;
using hipdnn_ep::PrefillWorkspaceBudget;
using hipdnn_ep::subtractAtMost;

// No reserve: the existing forecast charges both the late pool and scratch.
static_assert(PrefillWorkspaceBudget{1600, 100, 250, 0}.forExperts(75) == 1175);

// The forecast and reserve describe the same workspace. Charge the larger.
static_assert(PrefillWorkspaceBudget{1600, 100, 250, 400}.forExperts(75) ==
              1100);
static_assert(PrefillWorkspaceBudget{1600, 100, 250, 400}.forExperts(200) ==
              1050);

// Direct capacity is already reflected in free memory. An arena slice
// provides zero credit because freeing the slice releases no device memory.
static_assert(PrefillWorkspaceBudget{1600, 100, 250, subtractAtMost(400, 100)}
                  .forExperts(75) == 1175);
static_assert(PrefillWorkspaceBudget{1600, 100, 250, subtractAtMost(400, 0)}
                  .forExperts(75) == 1100);
static_assert(subtractAtMost(400, 500) == 0);

constexpr auto kMax = std::numeric_limits<size_t>::max();
static_assert(PrefillWorkspaceBudget{100, 100, 250, 400}.forExperts(75) == 0);
static_assert(PrefillWorkspaceBudget{kMax, 1, kMax, kMax}.forExperts(kMax) ==
              0);
static_assert(PrefillWorkspaceBudget{kMax, 1, kMax - 2, 0}.forExperts(1) == 0);

// Keep geometric growth while headroom permits it, and limit only padding.
static_assert(planWorkspaceGrowth(0, 132, 0).target == 132);
static_assert(planWorkspaceGrowth(128, 132, 128, 64).target == 192);
static_assert(planWorkspaceGrowth(128, 132, 128, 16).target == 144);
static_assert(planWorkspaceGrowth(128, 132, 128, 0).target == 132);
static_assert(planWorkspaceGrowth(128, 132, 128, 0).pending == 4);
static_assert(planWorkspaceGrowth(128, 132, 0, 136).pending == 136);
static_assert(planWorkspaceGrowth(128, 132, 0, 16).pending == 132);
static_assert(planWorkspaceGrowth(128, 32, 128, 0).pending == 0);
static_assert(planWorkspaceGrowth(kMax - 1, kMax, kMax - 1).pending == 1);

int main() { return 0; }
