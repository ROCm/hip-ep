/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/device_memory_budget.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace hipdnn_ep::device_budget {
namespace {
struct Reservation {
  uint64_t floor = 0, live = 0;
  uint64_t pending() const { return floor - std::min(floor, live); }
};
struct CacheRegistration {
  std::mutex gate;
  uint64_t account;
  void *owner;
  HipBudgetReclaim callback;
};
struct Account {
  std::unordered_map<uint64_t, Reservation> graphs;
  HipBudgetSnapshot snapshot{};
  bool closed = false;
};

std::mutex mutex;
std::unordered_map<uint64_t, Account> accounts;
std::unordered_map<void *, Charge> committed;
std::unordered_map<void *, std::shared_ptr<CacheRegistration>> caches;
thread_local bool recovering = false;
std::atomic<size_t> committedCount{0};
uint64_t nextAccount = 1;
thread_local HipBudgetScope active{};

uint64_t used(const HipBudgetSnapshot &s) {
  uint64_t total = 0;
  for (uint64_t n : s.used)
    total += n;
  return total;
}

// Only a graph's own retained buffers consume its reservation. The shared
// attention/QMoE scratch lives alongside those buffers.
uint64_t available(const Account &account, HipBudgetScope scope) {
  const auto &s = account.snapshot;
  uint64_t pending = s.workspace_pending;
  if (scope.category == HIP_BUDGET_WORKSPACE) {
    auto it = account.graphs.find(scope.graph);
    if (it != account.graphs.end())
      pending -= it->second.pending();
  }
  return s.limit - used(s) - pending;
}
} // namespace

uint64_t create(uint64_t limit) noexcept {
  if (!limit)
    return 0;
  std::lock_guard lock(mutex);
  if (!nextAccount)
    return 0;
  try {
    const uint64_t id = nextAccount++;
    accounts[id].snapshot.limit = limit;
    return id;
  } catch (...) {
    return 0;
  }
}

bool setShape(uint64_t id, uint64_t context, uint64_t chunk,
              uint64_t batch) noexcept {
  std::lock_guard lock(mutex);
  const auto it = accounts.find(id);
  if (it == accounts.end() || it->second.closed || !context || !chunk ||
      chunk > context || batch != 1 || context > INT32_MAX)
    return false;
  auto &s = it->second.snapshot;
  if (s.context)
    return s.context == context && s.chunk == chunk && s.batch == batch;
  s.context = context;
  s.chunk = chunk;
  s.batch = batch;
  return true;
}

// Compiled graphs own distinct retained pools. Register them before expert
// admission, even if the first invocation happens to be a single token.
bool addWorkspace(uint64_t id, uint64_t bytes) noexcept {
  std::lock_guard lock(mutex);
  const auto it = accounts.find(id);
  if (it == accounts.end() || it->second.closed)
    return false;
  auto &a = it->second;
  auto &s = a.snapshot;
  if (s.used[HIP_BUDGET_EXPERTS] ||
      bytes > s.limit - used(s) - s.workspace_pending)
    return false;
  try {
    auto &r = a.graphs[active.account == id ? active.graph : 0];
    const auto before = r.pending();
    r.floor += bytes;
    s.workspace_floor += bytes;
    s.workspace_pending += r.pending() - before;
    return true;
  } catch (...) {
    return false;
  }
}

void removeWorkspace(uint64_t id, uint64_t graph, uint64_t bytes) noexcept {
  std::lock_guard lock(mutex);
  auto it = accounts.find(id);
  if (it == accounts.end())
    return;
  auto &a = it->second;
  auto entry = a.graphs.find(graph);
  if (entry == a.graphs.end())
    return;
  auto &r = entry->second;
  const auto before = r.pending();
  bytes = std::min(bytes, r.floor);
  r.floor -= bytes;
  a.snapshot.workspace_floor -= bytes;
  a.snapshot.workspace_pending -= before - r.pending();
  if (!r.live && !r.floor)
    a.graphs.erase(entry);
}

void close(uint64_t id) noexcept {
  std::lock_guard lock(mutex);
  auto it = accounts.find(id);
  if (it == accounts.end())
    return;
  if (!used(it->second.snapshot))
    accounts.erase(it);
  else
    it->second.closed = true;
}

int enter(HipBudgetScope scope, HipBudgetScope *previous) noexcept {
  if (!previous || scope.category >= HIP_BUDGET_CATEGORIES)
    return 0;
  if (scope.account && active.account != scope.account) {
    std::lock_guard lock(mutex);
    const auto it = accounts.find(scope.account);
    if (it == accounts.end() || it->second.closed)
      return 0;
  }
  *previous = active;
  active = scope;
  return 1;
}

void leave(HipBudgetScope previous) noexcept { active = previous; }

HipBudgetScope current() noexcept { return active; }

int reserveWorkspace(uint64_t id, uint64_t bytes) noexcept {
  std::lock_guard lock(mutex);
  const auto it = accounts.find(id);
  if (it == accounts.end() || it->second.closed)
    return 0;
  auto &a = it->second;
  auto &s = a.snapshot;
  try {
    auto &r = a.graphs[0];
    const auto other = s.workspace_pending - r.pending();
    if (bytes > s.limit - used(s) - other + r.live)
      return 0;
    s.workspace_floor = s.workspace_floor - r.floor + bytes;
    r.floor = bytes;
    s.workspace_pending = other + r.pending();
    return 1;
  } catch (...) {
    return 0;
  }
}

int snapshot(uint64_t id, HipBudgetSnapshot *out) noexcept {
  if (!out)
    return 0;
  std::lock_guard lock(mutex);
  const auto it = accounts.find(id);
  if (it == accounts.end())
    return 0;
  *out = it->second.snapshot;
  return 1;
}

bool charge(uint64_t bytes, Charge &out) noexcept {
  out = {};
  if (!active.account || !bytes)
    return true;
  std::lock_guard lock(mutex);
  const auto it = accounts.find(active.account);
  if (it == accounts.end() || it->second.closed)
    return false;
  auto &s = it->second.snapshot;
  if (bytes > available(it->second, active))
    return false;
  if (active.category == HIP_BUDGET_WORKSPACE) {
    auto entry = it->second.graphs.find(active.graph);
    if (entry != it->second.graphs.end()) {
      auto &r = entry->second;
      s.workspace_pending -= std::min(bytes, r.pending());
      r.live += bytes;
    }
  }
  s.used[active.category] += bytes;
  s.peak = std::max(s.peak, used(s));
  out = {active, bytes};
  return true;
}

void release(Charge charge) noexcept {
  if (!charge.scope.account)
    return;
  std::lock_guard lock(mutex);
  auto it = accounts.find(charge.scope.account);
  if (it == accounts.end())
    return;
  auto &s = it->second.snapshot;
  if (charge.scope.category == HIP_BUDGET_WORKSPACE) {
    auto entry = it->second.graphs.find(charge.scope.graph);
    if (entry != it->second.graphs.end()) {
      auto &r = entry->second;
      const auto before = r.pending();
      r.live -= std::min(r.live, charge.bytes);
      s.workspace_pending += r.pending() - before;
    }
  }
  s.used[charge.scope.category] -= charge.bytes;
  if (it->second.closed && !used(s))
    accounts.erase(it);
}

// Called only on allocation failure. Pin registrations under the account
// lock, then drop it before calling into a JIT or synchronizing a stream.
uint64_t reclaim(uint64_t bytes, bool driverFailure, uint64_t freed) noexcept {
  if (!active.account || recovering || active.category == HIP_BUDGET_EXPERTS ||
      active.category == HIP_BUDGET_OPTIONAL || freed >= bytes)
    return 0;
  try {
    struct Candidate {
      std::shared_ptr<CacheRegistration> entry;
      uint64_t capacity = 0;
    };
    std::vector<Candidate> eligible;
    uint64_t missing = bytes - freed;
    bool budgetDenial = false;
    {
      std::lock_guard lock(mutex);
      auto it = accounts.find(active.account);
      if (it == accounts.end() || it->second.closed)
        return 0;
      const auto &s = it->second.snapshot;
      const auto room = available(it->second, active);
      if (bytes > room) {
        budgetDenial = true;
        missing = bytes - room;
        if (missing > s.used[HIP_BUDGET_EXPERTS])
          return 0;
      } else if (!driverFailure) {
        return 0;
      }
      for (const auto &entry : caches)
        if (entry.second->account == active.account)
          eligible.push_back({entry.second});
    }
    struct RecoveryScope {
      HipBudgetScope previous = active;
      RecoveryScope() { recovering = true; }
      ~RecoveryScope() {
        active = previous;
        recovering = false;
      }
    } scope;
    uint64_t reclaimable = 0;
    for (auto &candidate : eligible) {
      const auto &entry = candidate.entry;
      std::unique_lock lock(entry->gate, std::try_to_lock);
      if (lock && entry->callback) {
        candidate.capacity = entry->callback(entry->owner, 0);
        reclaimable += std::min(candidate.capacity, missing - reclaimable);
      }
    }
    // We can predict an account shortfall. Driver fragmentation and memory
    // held by other processes can make a much smaller release sufficient.
    if (budgetDenial && reclaimable < missing)
      return 0;
    for (const auto &candidate : eligible) {
      if (!candidate.capacity)
        continue;
      const auto &entry = candidate.entry;
      std::unique_lock lock(entry->gate, std::try_to_lock);
      if (lock && entry->callback) {
        const auto released = entry->callback(
            entry->owner, std::min(missing, candidate.capacity));
        if (released)
          return released;
      }
    }
  } catch (...) {
    // Failure to prepare recovery preserves the original allocation error.
  }
  return 0;
}

bool remember(void *pointer, Charge charge) noexcept {
  if (!charge.scope.account)
    return true;
  std::lock_guard lock(mutex);
  try {
    if (!committed.emplace(pointer, charge).second)
      return false;
    committedCount.fetch_add(1, std::memory_order_release);
    return true;
  } catch (...) {
    return false;
  }
}

Charge take(void *pointer) noexcept {
  if (!committedCount.load(std::memory_order_acquire))
    return {};
  std::lock_guard lock(mutex);
  const auto it = committed.find(pointer);
  if (it == committed.end())
    return {};
  const Charge charge = it->second;
  committed.erase(it);
  committedCount.fetch_sub(1, std::memory_order_release);
  return charge;
}
} // namespace hipdnn_ep::device_budget

extern "C" int hipdnn_ep_budget_snapshot(HipBudgetSnapshot *out) {
  using namespace hipdnn_ep::device_budget;
  return current().account && snapshot(current().account, out);
}

extern "C" uint32_t hipdnn_ep_budget_category(uint32_t category) {
  using namespace hipdnn_ep::device_budget;
  auto scope = current();
  const uint32_t prior = scope.category;
  if (category < HIP_BUDGET_CATEGORIES) {
    scope.category = category;
    leave(scope);
  }
  return prior;
}

extern "C" void *hipdnn_ep_budget_register_cache(void *owner,
                                                 HipBudgetReclaim callback) {
  using namespace hipdnn_ep::device_budget;
  if (!owner || !callback || !active.account)
    return nullptr;
  try {
    auto entry = std::make_shared<CacheRegistration>();
    entry->account = active.account;
    entry->owner = owner;
    entry->callback = callback;
    std::lock_guard lock(mutex);
    const auto it = accounts.find(active.account);
    if (it == accounts.end() || it->second.closed)
      return nullptr;
    caches.emplace(entry.get(), entry);
    return entry.get();
  } catch (...) {
    return nullptr;
  }
}

extern "C" void hipdnn_ep_budget_unregister_cache(void *registration) {
  using namespace hipdnn_ep::device_budget;
  std::shared_ptr<CacheRegistration> entry;
  {
    std::lock_guard lock(mutex);
    auto it = caches.find(registration);
    if (it == caches.end())
      return;
    entry = std::move(it->second);
    caches.erase(it);
  }
  std::lock_guard drain(entry->gate);
  entry->callback = nullptr;
}
