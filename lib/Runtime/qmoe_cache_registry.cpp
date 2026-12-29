/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Process-wide registry of QMoE expert caches, compiled natively and never
// into runtime.bc: every JIT'd module has its own copy of runtime.bc's globals,
// so only host-native storage is shared by all sessions and partitions.
#include "hipdnn_ep_runtime.h"

#include <condition_variable>
#include <mutex>
#include <vector>

namespace {

struct Entry {
  void *owner;
  int device;
  size_t (*release)(void *owner, size_t bytes);
  bool busy;
  // Set while release_one runs the owner's callback outside the lock.
  bool releasing;
};

// Leaked so that no session outlives them at process exit.
std::mutex &registryMutex() {
  static auto *mutex = new std::mutex();
  return *mutex;
}

// Notified whenever a release finishes.
std::condition_variable &releaseDone() {
  static auto *cv = new std::condition_variable();
  return *cv;
}

std::vector<Entry> &entries() {
  static auto *list = new std::vector<Entry>();
  return *list;
}

Entry *find(void *owner) {
  for (Entry &e : entries()) {
    if (e.owner == owner)
      return &e;
  }
  return nullptr;
}

Entry &findOrAdd(void *owner) {
  if (Entry *e = find(owner))
    return *e;
  entries().push_back({owner, -1, nullptr, false, false});
  return entries().back();
}

// Blocks, with `lock` held on return, until no release of `owner` runs.
void waitForRelease(std::unique_lock<std::mutex> &lock, void *owner) {
  releaseDone().wait(lock, [owner] {
    const Entry *e = find(owner);
    return !e || !e->releasing;
  });
}

} // namespace

extern "C" HIPDNN_EP_RT_EXPORT void
hipdnn_ep_qmoe_cache_register(void *owner, int device,
                              size_t (*release)(void *owner, size_t bytes)) {
  std::lock_guard<std::mutex> lock(registryMutex());
  Entry &e = findOrAdd(owner);
  e.device = device;
  e.release = release;
}

extern "C" HIPDNN_EP_RT_EXPORT void
hipdnn_ep_qmoe_cache_unregister(void *owner) {
  std::unique_lock<std::mutex> lock(registryMutex());
  waitForRelease(lock, owner);
  std::vector<Entry> &list = entries();
  for (size_t i = 0; i < list.size(); ++i) {
    if (list[i].owner == owner) {
      list.erase(list.begin() + static_cast<std::ptrdiff_t>(i));
      return;
    }
  }
}

extern "C" HIPDNN_EP_RT_EXPORT void hipdnn_ep_qmoe_cache_set_busy(void *owner,
                                                                  int busy) {
  std::unique_lock<std::mutex> lock(registryMutex());
  if (busy)
    waitForRelease(lock, owner);
  findOrAdd(owner).busy = busy != 0;
}

extern "C" HIPDNN_EP_RT_EXPORT size_t
hipdnn_ep_qmoe_cache_release_one(int device, void *preferred, size_t bytes) {
  if (device < 0)
    return 0;
  std::unique_lock<std::mutex> lock(registryMutex());
  // Owners whose callback found no cache; at most one try each.
  std::vector<void *> tried;
  auto eligible = [&](const Entry &e) {
    if (e.busy || e.releasing || !e.release || e.device != device)
      return false;
    for (void *t : tried) {
      if (t == e.owner)
        return false;
    }
    return true;
  };
  for (;;) {
    Entry *victim = find(preferred);
    if (!victim || !eligible(*victim)) {
      victim = nullptr;
      for (Entry &e : entries()) {
        if (eligible(e)) {
          victim = &e;
          break;
        }
      }
    }
    if (!victim)
      return 0;
    // The callback synchronizes the streams and frees the pool; other owners
    // and devices must not wait for that.
    void *owner = victim->owner;
    auto release = victim->release;
    victim->releasing = true;
    lock.unlock();
    const size_t released = release(owner, bytes);
    lock.lock();
    // Unregister and set_busy wait for this, so the entry is still there.
    find(owner)->releasing = false;
    releaseDone().notify_all();
    if (released)
      return released;
    tried.push_back(owner);
  }
}
