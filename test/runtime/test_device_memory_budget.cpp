/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/device_memory_allocator.h"
#include "hip/model_budget.h"
#include "oom_retry.h"
#include <stdexcept>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>

using namespace hipdnn_ep::device_budget;

static void require(bool value, const char *message) {
  if (!value) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
  }
}

static void checkModelBinding() {
  using Options = ModelBudget::Options;
  Options a{{"id", std::string(32, 'a')},
            {"bytes", "100"},
            {"context", "2048"},
            {"chunk", "512"},
            {"batch", "1"}};
  auto b = a;
  b["id"] = std::string(32, 'b');
  auto owner = ModelBudget::bind(a, 0);
  auto other = ModelBudget::bind(b, 0);
  auto rejects = [](const Options &options, int device = 0) {
    try {
      ModelBudget::bind(options, device);
      require(false, "invalid model request accepted");
    } catch (const std::invalid_argument &) {
    }
  };
  require(!ModelBudget::bind({}, 0), "ordinary sessions stay unbound");
  rejects(a);
  Options join{{"id", a.at("id")}};
  rejects(join, 1);
  for (const auto &key : a) {
    auto partial = a;
    partial.erase(key.first);
    rejects(partial);
    auto invalid = a;
    invalid[key.first] = "18446744073709551616";
    rejects(invalid);
  }
  for (auto bytes : {"0", "-1", "01x", "9223372036854775808"}) {
    auto invalid = a;
    invalid["id"] = std::string(32, 'c');
    invalid["bytes"] = bytes;
    rejects(invalid);
  }
  auto conflict = join;
  conflict["chunk"] = "26";
  rejects(conflict);
  auto unknown = join;
  unknown["unknown"] = "1";
  rejects(unknown);
  auto graph = ModelBudget::bind(join, 0);
  require(graph->id() == owner->id() && graph->id() != other->id() &&
              graph->graph() != owner->graph(),
          "graph joins the correct device account");
  HipBudgetSnapshot shape{};
  require(snapshot(owner->id(), &shape) && shape.chunk == 512 &&
              shape.context == 2048 && shape.workspace_floor == 0,
          "binding carries shape limits, never a manual reserve");
  {
    ScopedAccount use(owner->id(), HIP_BUDGET_WORKSPACE, owner->graph());
    require(addWorkspace(owner->id(), 10), "reserve first graph workspace");
  }
  {
    ScopedAccount use(graph->id(), HIP_BUDGET_WORKSPACE, graph->graph());
    require(addWorkspace(owner->id(), 15) &&
                !addWorkspace(owner->id(), UINT64_MAX),
            "aggregate bounds from independent graphs without overflow");
  }
  Charge state, output;
  {
    ScopedAccount use(owner->id(), HIP_BUDGET_FIXED, owner->graph());
    require(charge(75, state), "state leaves workspace");
    Charge rejected;
    require(!charge(1, rejected), "state cannot take workspace");
  }
  std::thread worker([&] {
    require(!current().account, "independent ORT worker");
    ScopedAccount use(graph->id(), HIP_BUDGET_WORKSPACE, graph->graph());
    require(charge(15, output), "graph uses its reserved workspace");
    Charge rejected;
    require(!charge(1, rejected), "graph cannot take the owner's reservation");
  });
  worker.join();
  Charge owner_workspace;
  {
    ScopedAccount use(owner->id(), HIP_BUDGET_WORKSPACE, owner->graph());
    require(charge(10, owner_workspace),
            "owner graph uses its own reservation");
  }
  HipBudgetSnapshot s{};
  const auto id = owner->id();
  require(snapshot(id, &s) && s.peak == 100 && snapshot(other->id(), &s) &&
              !s.peak,
          "isolate model charges");
  owner.reset();
  rejects(join);
  release(owner_workspace);
  graph.reset();
  std::thread cleanup([&] {
    release(output);
    release(state);
  });
  cleanup.join();
  require(!snapshot(id, &s), "final release retires the account");
}

// Script the HIP driver to exercise the same allocator as ORT and the JIT.
static hipError_t nextDriverError = hipSuccess;
static unsigned driverAttempts = 0;
hipError_t hipMalloc(void **out, size_t bytes) {
  ++driverAttempts;
  const auto status = nextDriverError;
  nextDriverError = hipSuccess;
  *out = status == hipSuccess ? std::malloc(bytes) : nullptr;
  return *out                   ? hipSuccess
         : status == hipSuccess ? hipErrorOutOfMemory
                                : status;
}
hipError_t hipFree(void *pointer) {
  std::free(pointer);
  return hipSuccess;
}
hipError_t hipGetLastError() { return hipSuccess; }

struct TestCache {
  Charge experts;
  unsigned calls = 0;
  static uint64_t reclaimExperts(void *owner, uint64_t missing) {
    auto &cache = *static_cast<TestCache *>(owner);
    if (!missing)
      return cache.experts.bytes;
    ++cache.calls;
    require(!reclaim(missing, true, 0), "recovery cannot recurse");
    if (missing > cache.experts.bytes)
      return 0;
    const auto bytes = cache.experts.bytes;
    release(cache.experts);
    cache.experts = {};
    return bytes;
  }
};

static void checkRecovery() {
  const auto model = create(100);
  const auto other = create(80);
  constexpr auto decoder = 1;
  constexpr auto output = 2;
  TestCache cache{}, foreign{};
  void *registered = nullptr, *unrelated = nullptr;
  {
    ScopedAccount scope(model, HIP_BUDGET_WORKSPACE, decoder);
    require(addWorkspace(model, 20), "reserve decoder pool");
  }
  {
    ScopedAccount scope(model, HIP_BUDGET_WORKSPACE, output);
    require(addWorkspace(model, 10), "reserve output pool");
  }
  {
    ScopedAccount scope(other, HIP_BUDGET_EXPERTS, 1);
    require(charge(80, foreign.experts), "charge another model");
    unrelated =
        hipdnn_ep_budget_register_cache(&foreign, TestCache::reclaimExperts);
  }
  {
    ScopedAccount scope(model, HIP_BUDGET_EXPERTS, decoder);
    registered =
        hipdnn_ep_budget_register_cache(&cache, TestCache::reclaimExperts);
    require(charge(70, cache.experts), "fill this model");
  }
  require(registered && unrelated, "register test caches");
  void *backing = nullptr;
  require(allocate(&backing, 101) == hipSuccess && backing,
          "an unbudgeted allocation is independent of session limits");
  require(hipdnn_ep::device_budget::free(backing) == hipSuccess,
          "free the unbudgeted allocation");
  nextDriverError = hipErrorOutOfMemory;
  require(allocate(&backing, 1) == hipErrorOutOfMemory && !backing &&
              !cache.calls && !foreign.calls,
          "unbudgeted pressure cannot reclaim another session's experts");
  {
    ScopedAccount scope(model, HIP_BUDGET_SHARED_SCRATCH, decoder);
    Charge scratch;
    require(!charge(1, scratch),
            "shared scratch cannot consume graph reservations");
  }
  {
    ScopedAccount scope(model, HIP_BUDGET_OPTIONAL, output);
    require(allocate(&backing, 1) == hipErrorOutOfMemory && !cache.calls,
            "optional work cannot trigger reclamation");
  }
  {
    ScopedAccount scope(model, HIP_BUDGET_WORKSPACE, output);
    driverAttempts = 0;
    require(
        allocate(&backing, 11) == hipSuccess && backing &&
            driverAttempts == 1 && cache.calls == 1 && !foreign.calls,
        "budget denial reclaims only the matching model before calling HIP");
    HipBudgetSnapshot s{};
    require(snapshot(model, &s) && s.workspace_pending == 20 &&
                s.used[HIP_BUDGET_WORKSPACE] == 11,
            "output consumes its own reservation");
    require(hipdnn_ep::device_budget::free(backing) == hipSuccess,
            "release output");
  }
  {
    ScopedAccount scope(model, HIP_BUDGET_EXPERTS, decoder);
    require(charge(70, cache.experts), "rebuild cache");
  }
  {
    ScopedAccount scope(model, HIP_BUDGET_WORKSPACE, output);
    driverAttempts = 0;
    nextDriverError = hipErrorInvalidValue;
    require(allocate(&backing, 8) == hipErrorInvalidValue && !backing &&
                driverAttempts == 1 && cache.calls == 1,
            "unrelated HIP errors must leave experts resident");
    driverAttempts = 0;
    nextDriverError = hipErrorOutOfMemory;
    require(allocate(&backing, 8) == hipSuccess && backing &&
                driverAttempts == 2 && cache.calls == 2 && !foreign.calls,
            "retry a driver OOM after releasing same-model experts");
    require(hipdnn_ep::device_budget::free(backing) == hipSuccess,
            "release retry");
    nextDriverError = hipErrorOutOfMemory;
    driverAttempts = 0;
    require(allocate(&backing, 8) == hipErrorOutOfMemory && !backing &&
                driverAttempts == 1,
            "zero progress must stop a retry");
  }

  TestCache peer{};
  void *peerRegistration = nullptr;
  {
    ScopedAccount scope(model, HIP_BUDGET_EXPERTS, decoder);
    require(charge(40, cache.experts) && charge(30, peer.experts),
            "allocate experts in two sessions on the model");
    peerRegistration =
        hipdnn_ep_budget_register_cache(&peer, TestCache::reclaimExperts);
    require(peerRegistration, "register the second session");
  }
  {
    ScopedAccount scope(model, HIP_BUDGET_WORKSPACE, output);
    driverAttempts = 0;
    require(allocate(&backing, 81) == hipErrorOutOfMemory && !backing &&
                !driverAttempts && cache.experts.bytes && peer.experts.bytes,
            "avoid evicting for a request that still cannot fit");
    require(allocate(&backing, 65) == hipSuccess && backing &&
                driverAttempts == 1 && !cache.experts.bytes &&
                !peer.experts.bytes && !foreign.calls,
            "combine idle pools across sessions in the same model");
    require(hipdnn_ep::device_budget::free(backing) == hipSuccess,
            "release output after combined reclamation");
  }
  hipdnn_ep_budget_unregister_cache(peerRegistration);
  hipdnn_ep_budget_unregister_cache(registered);
  hipdnn_ep_budget_unregister_cache(unrelated);
  release(foreign.experts);
  close(other);
  close(model);
}

static void checkReclaimTeardown() {
  struct PausedCache {
    std::mutex mutex;
    std::condition_variable changed;
    bool running = false;
    bool finish = false;
    bool exited = false;
    static uint64_t callback(void *owner, uint64_t missing) {
      if (!missing)
        return 1;
      auto &cache = *static_cast<PausedCache *>(owner);
      std::unique_lock lock(cache.mutex);
      cache.running = true;
      cache.changed.notify_all();
      cache.changed.wait(lock, [&] { return cache.finish; });
      cache.exited = true;
      return 0;
    }
  } cache;
  const auto id = create(16);
  ScopedAccount use(id, HIP_BUDGET_STATE);
  auto *registration =
      hipdnn_ep_budget_register_cache(&cache, PausedCache::callback);
  require(registration, "register paused recovery");
  std::thread recovery([&] {
    ScopedAccount sameModel(id, HIP_BUDGET_STATE);
    reclaim(1, true, 0);
  });
  {
    std::unique_lock lock(cache.mutex);
    cache.changed.wait(lock, [&] { return cache.running; });
  }
  std::atomic<bool> destroying{false};
  std::thread unload([&] {
    destroying = true;
    hipdnn_ep_budget_unregister_cache(registration);
    std::lock_guard lock(cache.mutex);
    require(cache.exited, "teardown must drain the callback before returning");
  });
  while (!destroying)
    std::this_thread::yield();
  {
    std::lock_guard lock(cache.mutex);
    cache.finish = true;
  }
  cache.changed.notify_all();
  recovery.join();
  unload.join();
  cache.running = false;
  require(!reclaim(1, true, 0) && !cache.running,
          "no callbacks after teardown");
  close(id);
}

static void testOomRetry() {
  constexpr int oom = -1;
  constexpr int other_error = -2;
  size_t hints[2] = {};
  size_t reclaims = 0;
  size_t attempts = 0;
  auto allocate = [&] { return ++attempts == 2 ? 0 : oom; };
  auto reclaim = [&](size_t missing) -> size_t {
    if (reclaims == 2)
      return 0;
    hints[reclaims++] = missing;
    return 96;
  };
  using hipdnn_ep::retryOnOom;
  require(retryOnOom(oom, oom, 128, allocate, reclaim, false) == oom,
          "optional allocation returns OOM without reclaim");
  require(retryOnOom(other_error, oom, 128, allocate, reclaim) == other_error,
          "errors other than OOM do not retry");
  require(attempts == 0 && reclaims == 0,
          "optional and non-OOM calls do no work");
  require(retryOnOom(oom, oom, 128, allocate, reclaim) == 0,
          "allocation is retried after each successful reclaim");
  require(hints[0] == 128 && hints[1] == 32,
          "later victims get only the shortfall");
  require(attempts == 2, "retry stops after success");
  require(retryOnOom(oom, oom, 128, allocate, reclaim) == oom && attempts == 2,
          "retry stops if no memory was reclaimed");
}

int main() {
  testOomRetry();
  checkModelBinding();
  checkRecovery();
  checkReclaimTeardown();
  const auto first = create(100);
  const auto second = create(40);
  require(first && second && first != second, "expected independent accounts");
  require(reserveWorkspace(first, 30), "reserve future workspace");
  require(!reserveWorkspace(first, 101), "reject an excessive workspace floor");

  Charge fixed, scratch, experts, rejected;
  char workspaceBacking;
  HipBudgetSnapshot stats{};
  {
    ScopedAccount weights(first, HIP_BUDGET_FIXED);
    require(weights.entered() && charge(25, fixed), "charge fixed allocations");
    {
      ScopedAccount workspace(first, HIP_BUDGET_WORKSPACE);
      require(charge(20, scratch), "workspace consumes its reservation");
      require(remember(&workspaceBacking, scratch),
              "associate backing pointer");
    }
    require(current().category == HIP_BUDGET_FIXED,
            "restore outer allocation category");
    {
      ScopedAccount cache(first, HIP_BUDGET_EXPERTS);
      require(!charge(46, rejected),
              "experts cannot consume pending workspace");
      require(charge(45, experts), "remaining bytes admit experts");
    }
    {
      ScopedAccount other(second, HIP_BUDGET_STATE);
      Charge state;
      require(charge(40, state), "other account has its own capacity");
      release(state);
    }
    require(hipdnn_ep_budget_snapshot(&stats) && stats.peak == 90 &&
                stats.used[HIP_BUDGET_FIXED] == 25 &&
                stats.used[HIP_BUDGET_WORKSPACE] == 20 &&
                stats.used[HIP_BUDGET_EXPERTS] == 45,
            "record allocation by owner and preserve the high-water mark");
  }
  require(!current().account, "restore an unbudgeted thread after the scope");
  release(experts); // A failing driver allocation rolls back its charge.
  require(snapshot(first, &stats) && !stats.used[HIP_BUDGET_EXPERTS],
          "rolled-back allocation leaves no charge");
  close(first);
  require(!ScopedAccount(first, HIP_BUDGET_FIXED).entered(),
          "closed accounts reject new allocations");
  release(take(&workspaceBacking)); // May be freed outside the original scope.
  require(!take(&workspaceBacking).scope.account, "a backing is charged once");
  release(fixed);
  require(!snapshot(first, &stats),
          "the final free removes the closed account");
  close(second);

  const auto large = create((uint64_t{1} << 53) - 1);
  require(snapshot(large, &stats) && stats.limit == (uint64_t{1} << 53) - 1,
          "keep the exact integer budget across the native interface");
  close(large);

  const auto concurrent = create(100);
  std::atomic<int> admitted{0};
  Charge left, right;
  const auto attempt = [&](Charge &allocation) {
    ScopedAccount scope(concurrent, HIP_BUDGET_STATE);
    if (charge(75, allocation))
      ++admitted;
  };
  std::thread a(attempt, std::ref(left));
  std::thread b(attempt, std::ref(right));
  a.join();
  b.join();
  require(admitted == 1, "concurrent reservations must fit in one account");
  release(left);
  release(right);
  close(concurrent);
}
