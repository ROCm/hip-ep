/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Process-wide registry of QMoE expert caches, compiled natively and never
// into runtime.bc: every JIT'd module has its own copy of runtime.bc's globals,
// so only host-native storage is shared by all sessions and partitions.
#include "hipdnn_ep_runtime.h"

#include <mutex>
#include <vector>

namespace {

struct Entry {
  void *owner;
  int device;
  int (*release)(void *owner);
  bool busy;
};

// Leaked so that no session outlives them at process exit.
std::mutex &registryMutex() {
  static auto *mutex = new std::mutex();
  return *mutex;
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
  entries().push_back({owner, -1, nullptr, false});
  return entries().back();
}

} // namespace

extern "C" HIPDNN_EP_RT_EXPORT void
hipdnn_ep_qmoe_cache_register(void *owner, int device,
                              int (*release)(void *owner)) {
  std::lock_guard<std::mutex> lock(registryMutex());
  Entry &e = findOrAdd(owner);
  e.device = device;
  e.release = release;
}

extern "C" HIPDNN_EP_RT_EXPORT void
hipdnn_ep_qmoe_cache_unregister(void *owner) {
  std::lock_guard<std::mutex> lock(registryMutex());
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
  std::lock_guard<std::mutex> lock(registryMutex());
  findOrAdd(owner).busy = busy != 0;
}

extern "C" HIPDNN_EP_RT_EXPORT int
hipdnn_ep_qmoe_cache_release_one(int device, void *preferred) {
  std::lock_guard<std::mutex> lock(registryMutex());
  auto release = [&](Entry &e) {
    return !e.busy && e.release && e.device == device &&
           e.release(e.owner) != 0;
  };
  if (Entry *e = find(preferred); e && release(*e))
    return 1;
  for (Entry &e : entries()) {
    if (e.owner != preferred && release(e))
      return 1;
  }
  return 0;
}
