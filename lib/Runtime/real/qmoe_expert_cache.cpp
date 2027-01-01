/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "qmoe_expert_cache.h"
#include "qmoe_class_lru.h"
#include "qmoe_lcnu.h"
#include "qmoe_pool_balance.h"

#include "../hipdnn_ep_runtime.h"
#include "../residency_budget.h"
#include "../runtime_state_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

constexpr int kSegments = 6;
constexpr size_t kAlign = 256;
constexpr int64_t kReserveBytes = 1024ll << 20;
constexpr size_t kUploadChunk = 64u << 20;
constexpr int kRingChunks = 4;
constexpr size_t kRingChunkBytes = 8u << 20;
// Pinned host copies are registered in pieces of this size. Registering a
// whole table holds a lock that stalls other threads' host-to-device copies
// for its duration (440 ms for 434 MiB on ROCm 7, against under 1 ms per
// 32 MiB piece), and a copy may not span two registrations.
constexpr size_t kPinPiece = 32u << 20;

size_t alignUp(size_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

size_t bytesForSlots(int64_t slots, const int64_t seg_bytes[kSegments]) {
  size_t bytes = 0;
  for (int j = 0; j < kSegments; ++j) {
    if (seg_bytes[j] > 0) {
      bytes += alignUp(static_cast<size_t>(slots) *
                       static_cast<size_t>(seg_bytes[j]));
    }
  }
  return bytes;
}

// Bytes the process device budget can still charge; INT64_MAX when unlimited.
int64_t budgetHeadroom() {
  size_t budget = 0;
  size_t reserved = 0;
  hipdnn_ep_residency_budget_stats(&budget, &reserved, nullptr, nullptr);
  if (budget == 0) {
    return INT64_MAX;
  }
  return budget > reserved ? static_cast<int64_t>(budget - reserved) : 0;
}

hipError_t chargedMalloc(RuntimeState *state, void **ptr, size_t bytes) {
  if (hipdnn_ep_residency_budget_reserve(bytes) != 0) {
    return hipErrorOutOfMemory;
  }
  const hipError_t err = hipdnn_ep_state_igpu_malloc(state, ptr, bytes);
  if (err != hipSuccess) {
    (void)hipGetLastError();
    hipdnn_ep_residency_budget_release(bytes);
  }
  return err;
}

void chargedFree(void *ptr, size_t bytes) {
  if (ptr) {
    (void)hipFree(ptr);
    hipdnn_ep_residency_budget_release(bytes);
  }
}

// Provider option `name`, given in MiB, as bytes; 0 when unset. A value that is
// not a positive integer is reported and ignored.
int64_t optionBytes(RuntimeState *state, const char *name) {
  const char *v = hipdnn_ep_runtime_get_provider_option(state, name);
  if (!v || !v[0]) {
    return 0;
  }
  char *end = nullptr;
  const unsigned long long mib = strtoull(v, &end, 10);
  if (end == v || *end != '\0' || mib == 0 || mib > (1ull << 30)) {
    fprintf(stderr, "[QMoE offload] ignoring malformed %s='%s'\n", name, v);
    return 0;
  }
  return static_cast<int64_t>(mib) << 20;
}

// 0 when unknown.
size_t physicalMemoryBytes() {
#ifdef _WIN32
  MEMORYSTATUSEX status = {};
  status.dwLength = sizeof(status);
  if (GlobalMemoryStatusEx(&status)) {
    return static_cast<size_t>(status.ullTotalPhys);
  }
#else
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long page = sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && page > 0) {
    return static_cast<size_t>(pages) * static_cast<size_t>(page);
  }
#endif
  return 0;
}

// 0 when unknown.
size_t availablePhysicalMemoryBytes() {
#ifdef _WIN32
  MEMORYSTATUSEX status = {};
  status.dwLength = sizeof(status);
  if (GlobalMemoryStatusEx(&status)) {
    return static_cast<size_t>(status.ullAvailPhys);
  }
#else
  // MemAvailable counts reclaimable page cache, unlike _SC_AVPHYS_PAGES.
  size_t kb = 0;
  if (std::FILE *f = std::fopen("/proc/meminfo", "r")) {
    char line[128];
    while (std::fgets(line, sizeof(line), f)) {
      if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) {
        break;
      }
    }
    std::fclose(f);
  }
  return kb * 1024;
#endif
  return 0;
}

// Bytes an integrated GPU's shared segment can still take after kReserveBytes
// and the pending pool bytes; INT64_MAX when the segment is not checked.
int64_t sharedRoom(RuntimeState *state) {
  const int64_t pending =
      static_cast<int64_t>(hipdnn_ep_state_pending_pool_bytes(state));
  const int64_t headroom = hipdnn_ep_state_igpu_shared_headroom(state);
  return headroom < 0 ? INT64_MAX : headroom - kReserveBytes - pending;
}

// Bytes a rebuilt slot pool may take: what is left in the shared segment or,
// when that is more, in the carve-out.
int64_t poolRoom(RuntimeState *state) {
  const int64_t pending =
      static_cast<int64_t>(hipdnn_ep_state_pending_pool_bytes(state));
  return std::max(sharedRoom(state),
                  hipdnn_ep_state_igpu_carve_out_room(state) - pending);
}

// Bytes of pinned host memory for the expert tables of nodes served by the
// slot cache. The provider option qmoe_expert_ddr_budget_mb sets it and 0
// turns it off; otherwise it is the available physical memory, measured after
// the slot pools are allocated, minus the larger of 4 GiB and a quarter of
// physical memory. On an integrated GPU it is capped at what the shared
// segment can still take, minus kReserveBytes and the pending pool bytes.
int64_t ddrBudget(RuntimeState *state) {
  const char *v =
      hipdnn_ep_runtime_get_provider_option(state, "qmoe_expert_ddr_budget_mb");
  if (v && std::strcmp(v, "0") == 0) {
    return 0;
  }
  int64_t budget = optionBytes(state, "qmoe_expert_ddr_budget_mb");
  if (budget <= 0) {
    const int64_t physical = static_cast<int64_t>(physicalMemoryBytes());
    const int64_t keep = std::max<int64_t>(4ll << 30, physical / 4);
    budget = static_cast<int64_t>(availablePhysicalMemoryBytes()) - keep;
  }
  return std::max<int64_t>(std::min(budget, sharedRoom(state)), 0);
}

// Largest single hipMalloc that succeeds right now. Each attempt is freed, so
// the result is a budget, not a held allocation. hipMemGetInfo reports 0 free
// on some iGPUs that can still allocate.
size_t probeContiguousDeviceBytes(size_t upper) {
  constexpr size_t kStep = 16u << 20;
  if (upper < kStep) {
    return 0;
  }
  upper -= upper % kStep;
  size_t best = 0;
  size_t lo = kStep;
  size_t hi = upper;
  while (lo <= hi) {
    size_t mid = lo + (hi - lo) / 2;
    mid -= mid % kStep;
    if (mid < lo) {
      mid = lo;
    }
    void *ptr = nullptr;
    if (hipMalloc(&ptr, mid) == hipSuccess) {
      (void)hipFree(ptr);
      best = mid;
      if (mid >= hi) {
        break;
      }
      lo = mid + kStep;
    } else if (mid <= lo) {
      break;
    } else {
      hi = mid - kStep;
    }
  }
  return best;
}

// Slot count whose pools each hold at least num_experts rows and whose
// allocations fit in budget. n_pools is 0 when no such count exists.
bool planSlotCache(int64_t budget, int64_t num_nodes, int64_t num_experts,
                   int64_t all, const int64_t seg_bytes[kSegments],
                   int64_t expert_bytes, int64_t *total, int64_t *n_pools) {
  if (budget <= 0 || expert_bytes <= 0 || num_experts <= 0 || num_nodes <= 0) {
    return false;
  }
  int64_t slots = std::min(all, budget / expert_bytes);
  const int64_t cap = num_nodes * kQMoEMaxPoolSlots;
  if (slots > cap) {
    slots = cap;
  }
  while (slots >= num_experts) {
    const int64_t pools = (slots + kQMoEMaxPoolSlots - 1) / kQMoEMaxPoolSlots;
    if (pools <= 0 || pools > num_nodes || slots / pools < num_experts) {
      --slots;
      continue;
    }
    size_t need = 0;
    bool fits = true;
    for (int64_t p = 0; p < pools; ++p) {
      const int64_t pool_slots = slots / pools + (p < slots % pools ? 1 : 0);
      need += bytesForSlots(pool_slots, seg_bytes);
      if (need > static_cast<size_t>(budget)) {
        fits = false;
        break;
      }
    }
    if (fits) {
      *total = slots;
      *n_pools = pools;
      return true;
    }
    --slots;
  }
  return false;
}

struct Pool {
  int64_t slots = 0;
  void *base = nullptr;
  size_t bytes = 0;
  char *seg[kSegments] = {};
  std::vector<int64_t> owner; // slot -> node * num_experts + expert, or -1
  std::vector<int32_t> free_slots;
  // Non-zero while the pool is freed by reclaim: the slot count its rebuild
  // tries first.
  int64_t rebuild_slots = 0;
  // Previous size when another session borrowed this pool's space.
  int64_t restore_slots = 0;
};

struct Cache;

struct PrepareCtx {
  RuntimeState *state;
  Cache *cache;
  int64_t node;
};

struct Cache {
  int64_t num_nodes = 0;
  int64_t num_experts = 0;
  int64_t seg_bytes[kSegments] = {};
  int64_t expert_bytes = 0;
  std::vector<std::array<int64_t, kSegments>> node_constants;
  std::vector<bool> node_registered;
  std::vector<int> node_pool;
  std::vector<Pool> pools;
  std::vector<int32_t> key_slot;
  std::vector<PrepareCtx> node_ctx;
  std::vector<QMoEExpertHook> node_hook;
  std::optional<hipdnn_ep::QMoELayerCycleNextUse> eviction;
  std::optional<hipdnn_ep::QMoEClassLRU> class_lru;
  std::vector<int32_t> demand, victims;
  std::vector<uint8_t> demanded;
  // Pool of the wrap_qmoe call between bind and release; reclaim skips it.
  int locked_pool = -1;

  // All experts fit: each node uploads its whole tables once and runs
  // without the slot hook, so there is no per-call readback.
  bool resident = false;
  int last_reclaimed = -1;
  // Snapshot before the first vision reclaim. A later merge can reassign
  // layers to either neighbor, including a pool that is itself reclaimed.
  std::vector<int> restore_mapping;
  bool retry_growth = false;
  bool balance_decode = false;
  bool size_rebuilds = false;
  // A resized cache may use a temporary layout for one-token steps.
  // Keep this separate from the layout saved for a vision loan.
  bool decode_armed = false;
  bool resized = false;
  bool reset_placement = false;
  std::vector<int> prefill_mapping;
  size_t node_bytes = 0;
  std::vector<void *> node_base;
  std::vector<std::array<char *, kSegments>> node_seg;

  // Pinned host copy of each of the first host_nodes nodes' expert tables,
  // laid out like the resident tables. The pin thread publishes a node's copy
  // once registered; until then, and for the other nodes, misses read the file.
  // An expert's rows are read from the file on its first miss and marked in
  // host_filled, which only the stream thread touches.
  std::unique_ptr<std::atomic<uint8_t *>[]> node_host;
  int64_t host_nodes = 0;
  size_t host_table_bytes = 0;
  size_t host_seg_off[kSegments] = {};
  std::vector<uint8_t> host_filled;
  // Written by the pin thread, read after it is joined: each node's mapping,
  // set once all of its pieces are registered.
  std::vector<uint8_t *> host_mapped;
  int pin_device = 0;
  RuntimeState *state = nullptr;
  std::atomic<bool> pin_stop{false};
#ifdef _WIN32
  HANDLE pin_thread = nullptr;
#else
  pthread_t pin_thread{};
  bool pin_started = false;
#endif

  int32_t *host_idx = nullptr;
  size_t host_idx_cap = 0;
  uint8_t *staging = nullptr;
  size_t staging_cap = 0;
  std::vector<std::pair<int32_t, int32_t>> misses; // (slot, expert)
  std::vector<std::pair<const char *, std::FILE *>> files;

  // Slot uploads go through a ring of pinned chunks on copy_stream, so the
  // read of one chunk overlaps the upload of the previous one. A chunk's event
  // marks when its last upload has read it.
  struct RingChunk {
    uint8_t *buf = nullptr;
    hipEvent_t uploaded = nullptr;
    bool pending = false;
  };
  hipStream_t copy_stream = nullptr;
  std::array<RingChunk, kRingChunks> ring;
  size_t ring_bytes = 0;
  int ring_next = 0;
  // Set when a failed call's uploads could not be drained. They may still
  // write slots it released, so every later call fails.
  bool upload_failed = false;
};

size_t pieceCount(size_t bytes) { return (bytes + kPinPiece - 1) / kPinPiece; }

void unmapTable(uint8_t *base, size_t bytes) {
#ifdef _WIN32
  (void)bytes;
  VirtualFree(base, 0, MEM_RELEASE);
#else
  munmap(base, bytes);
#endif
}

// Queues a copy of bytes [off, off + bytes) of a pinned copy to dst, one
// copy per registered piece it touches.
bool copyFromHost(char *dst, const uint8_t *host, size_t off, size_t bytes,
                  hipStream_t stream) {
  while (bytes > 0) {
    const size_t n = std::min(bytes, kPinPiece - off % kPinPiece);
    if (hipMemcpyAsync(dst, host + off, n, hipMemcpyHostToDevice, stream) !=
        hipSuccess) {
      return false;
    }
    dst += n;
    off += n;
    bytes -= n;
  }
  return true;
}

void destroyRing(Cache *c) {
  if (c->copy_stream) {
    (void)hipStreamSynchronize(c->copy_stream);
  }
  for (Cache::RingChunk &chunk : c->ring) {
    if (chunk.uploaded) {
      (void)hipEventDestroy(chunk.uploaded);
    }
    if (chunk.buf) {
      (void)hipHostFree(chunk.buf);
    }
    chunk = {};
  }
  if (c->copy_stream) {
    (void)hipStreamDestroy(c->copy_stream);
    c->copy_stream = nullptr;
  }
  c->ring_next = 0;
}

void destroyCache(RuntimeState *state) {
  auto *c = static_cast<Cache *>(state->qmoe_expert_cache);
  if (!c) {
    return;
  }
  c->pin_stop.store(true, std::memory_order_relaxed);
#ifdef _WIN32
  if (c->pin_thread) {
    WaitForSingleObject(c->pin_thread, INFINITE);
    CloseHandle(c->pin_thread);
  }
#else
  if (c->pin_started) {
    pthread_join(c->pin_thread, nullptr);
  }
#endif
  destroyRing(c);
  for (Pool &p : c->pools) {
    chargedFree(p.base, p.bytes);
  }
  for (void *base : c->node_base) {
    chargedFree(base, c->node_bytes);
  }
  for (int64_t n = 0; n < c->host_nodes; ++n) {
    uint8_t *base = c->host_mapped[n];
    if (!base) {
      continue;
    }
    for (size_t p = 0; p < pieceCount(c->host_table_bytes); ++p) {
      (void)hipHostUnregister(base + p * kPinPiece);
    }
    unmapTable(base, c->host_table_bytes);
  }
  if (c->host_idx) {
    (void)hipHostFree(c->host_idx);
  }
  if (c->staging) {
    (void)hipHostFree(c->staging);
  }
  for (auto &file : c->files) {
    std::fclose(file.second);
  }
  delete c;
  state->qmoe_expert_cache = nullptr;
  state->qmoe_expert_cache_destroy = nullptr;
  state->qmoe_expert_cache_reclaim = nullptr;
}

// `error`, when given, receives the reason for a failure.
bool allocPool(Cache *c, Pool &pool, int64_t slots,
               hipError_t *error = nullptr) {
  const size_t bytes = bytesForSlots(slots, c->seg_bytes);
  void *base = nullptr;
  const hipError_t err = static_cast<int64_t>(bytes) > budgetHeadroom()
                             ? hipErrorOutOfMemory
                             : chargedMalloc(c->state, &base, bytes);
  if (err != hipSuccess) {
    if (error) {
      *error = err;
    }
    return false;
  }
  pool.slots = slots;
  pool.base = base;
  pool.bytes = bytes;
  char *cursor = static_cast<char *>(base);
  for (int j = 0; j < kSegments; ++j) {
    pool.seg[j] = c->seg_bytes[j] > 0 ? cursor : nullptr;
    cursor += alignUp(static_cast<size_t>(slots * c->seg_bytes[j]));
  }
  pool.owner.assign(slots, -1);
  pool.free_slots.clear();
  pool.free_slots.reserve(slots);
  for (int32_t s = static_cast<int32_t>(slots) - 1; s >= 0; --s) {
    pool.free_slots.push_back(s);
  }
  return true;
}

void setHookSlots(Cache *c, int p) {
  for (int64_t n = 0; n < c->num_nodes; ++n) {
    if (c->node_pool[n] == p) {
      c->node_hook[n].num_slots = c->pools[p].slots;
    }
  }
}

// Discard all references before a pool's allocation can be reused.
void discardPool(Cache *c, int p) {
  Pool &pool = c->pools[p];
  for (int64_t key : pool.owner)
    if (key >= 0)
      c->key_slot[key] = -1;
  if (c->class_lru)
    c->class_lru->discardPool(p);
  (void)hipdnn_ep_state_igpu_free(c->state, pool.base);
  hipdnn_ep_residency_budget_release(pool.bytes);
  pool.base = nullptr;
  pool.bytes = 0;
  pool.slots = 0;
  std::fill(std::begin(pool.seg), std::end(pool.seg), nullptr);
  pool.owner.clear();
  pool.free_slots.clear();
}

// All indices are local to a pool. Do not carry an old layer's keys into
// another pool, or discard the warm entries of layers that stayed put.
// Called inside BusyCache or under the registry's exclusive reclaim lock.
void changePlacement(Cache *c, const std::vector<int> &next) {
  for (size_t n = 1; n < next.size(); ++n) {
    const int source = c->node_pool[n];
    if (source == next[n])
      continue;
    hipdnn_ep::releaseQMoELayer(
        n, c->num_experts, c->pools[source], c->key_slot,
        [&](int32_t slot) { c->class_lru->discardSlot(source, slot); });
    c->node_pool[n] = next[n];
    c->node_hook[n].num_slots = c->pools[next[n]].slots;
  }
}

void restorePrefill(Cache *c) {
  if (!c->prefill_mapping.empty()) {
    changePlacement(c, c->prefill_mapping);
    c->prefill_mapping.clear();
  }
  c->reset_placement = false;
}

void beginExpertStep(Cache *c, int64_t tokens) {
  if (tokens > 1) {
    restorePrefill(c);
    c->decode_armed = true;
    return;
  }
  if (tokens != 1 || !c->decode_armed)
    return;
  c->decode_armed = false;
  if (!c->resized || c->retry_growth || !c->restore_mapping.empty() ||
      c->pools.size() < 2 || !c->class_lru || !c->prefill_mapping.empty())
    return;
  for (const Pool &pool : c->pools)
    if (pool.rebuild_slots || pool.restore_slots)
      return;
  const auto next = hipdnn_ep::planQMoEDecode(c->pools, c->node_pool,
                                              c->key_slot, c->num_experts);
  if (next != c->node_pool) {
    c->prefill_mapping = c->node_pool;
    changePlacement(c, next);
  }
}

// Only on a vision-release notification, inside BusyCache. The original
// 1 GiB margin covers decoder workspaces that may now be live. Do not charge
// that margin a second time when restoring slots that fit before the image.
void growAfterVision(RuntimeState *state, Cache *c) {
  // Keep room for graph pools that have been declared but not allocated.
  const size_t pendingGraph = hipdnn_ep_state_pending_pool_bytes(state);
  size_t free = 0, total = 0;
  if (hipMemGetInfo(&free, &total) != hipSuccess || free > INT64_MAX ||
      free <= pendingGraph)
    return;
  const int64_t cap = optionBytes(state, "qmoe_expert_gpu_budget_mb");
  int64_t room = std::min<int64_t>(free - pendingGraph, budgetHeadroom());
  int64_t used = 0;
  for (const Pool &pool : c->pools) {
    const size_t pending = bytesForSlots(pool.rebuild_slots, c->seg_bytes);
    room -= static_cast<int64_t>(pending);
    used += pool.bytes + pending;
  }
  if (cap > 0)
    room = std::min(room, cap - used);
  if (room < c->expert_bytes ||
      (state->stream && hipStreamSynchronize(state->stream) != hipSuccess) ||
      (c->copy_stream && hipStreamSynchronize(c->copy_stream) != hipSuccess))
    return;
  // Restore the most recently borrowed pool first. A cache created while
  // vision was loaded has no earlier size. In that case use only spare
  // headroom above the normal reserve and keep the existing pool layout.
  const int count = static_cast<int>(c->pools.size());
  const bool initial = c->last_reclaimed < 0;
  if (initial)
    room -= kReserveBytes;
  // poolRoom already discounts graph pools and the shared-memory reserve.
  room = std::min(room, poolRoom(state));
  const int first = initial ? 0 : c->last_reclaimed;
  for (int i = 0; i < count && room >= c->expert_bytes; ++i) {
    const int p = (first + i) % count;
    Pool &pool = c->pools[p];
    const int64_t old = pool.base ? pool.slots : pool.rebuild_slots;
    int64_t slots = pool.restore_slots;
    if (initial) {
      const auto nodes = hipdnn_ep::countQMoEPoolLayers(c->node_pool, p);
      // The initializer-list overload imports __std_min_8i on Windows.
      const auto limit = std::min(kQMoEMaxPoolSlots, nodes * c->num_experts);
      slots = std::min(limit, old + room / c->expert_bytes);
    }
    if (slots <= old) {
      pool.restore_slots = 0;
      continue;
    }
    const auto extra = static_cast<int64_t>(bytesForSlots(slots, c->seg_bytes) -
                                            bytesForSlots(old, c->seg_bytes));
    if (extra > room)
      continue;
    // On an iGPU, replacing a pool may move it from the carve-out to
    // shared memory. Check the entire allocation before dropping live slots.
    if (state->igpu_usage_query && static_cast<int64_t>(bytesForSlots(
                                       slots, c->seg_bytes)) > poolRoom(state))
      continue;
    if (!old) {
      if (initial ||
          !hipdnn_ep::restoreQMoEPool(
              p, c->num_experts, c->restore_mapping, c->node_pool, c->pools,
              c->key_slot, [&] { return allocPool(c, pool, slots); },
              [&](int from) {
                // A pool that only saw decode may have no ClassLRU lists.
                // Rebuild them lazily from its surviving slot owners.
                if (c->class_lru)
                  c->class_lru->discardPool(from);
              }))
        continue;
    } else {
      if (pool.base) {
        // Only the difference in sizes fits on a full card. Invalidate stale
        // slots before reusing their budget. Keep the smaller size for retry.
        discardPool(c, p);
        pool.rebuild_slots = old;
      }
      if (!allocPool(c, pool, slots)) {
        // An external allocation raced us. Rebuild at the old size first.
        // If that also fails, bind retains the normal shrink/merge fallback.
        if (allocPool(c, pool, old)) {
          pool.rebuild_slots = 0;
          setHookSlots(c, p);
        }
        break;
      }
    }
    pool.rebuild_slots = 0;
    pool.restore_slots = 0;
    setHookSlots(c, p);
    room -= extra;
    fprintf(stderr,
            "[QMoE offload] vision release: pool %d slots %lld -> %lld\n", p,
            (long long)old, (long long)slots);
  }
  if (std::none_of(c->pools.begin(), c->pools.end(),
                   [](const Pool &pool) { return pool.restore_slots > 0; }))
    c->restore_mapping.clear();
}

// Frees the largest pool not in use by the current call, dropping its experts
// from the cache. The next bind of one of its nodes rebuilds it, smaller by
// the slots `bytes` takes. The last of equal pools is most likely to use an
// integrated GPU's shared segment. Lenders may regrow after vision exits.
size_t reclaim(RuntimeState *state, size_t bytes, bool cross_session) {
  auto *c = static_cast<Cache *>(state->qmoe_expert_cache);
  if (!c) {
    return 0;
  }
  int victim = -1;
  for (int p = static_cast<int>(c->pools.size()) - 1; p >= 0; --p) {
    // Planned pools differ by at most one slot, which counts as equal.
    if (c->pools[p].base && p != c->locked_pool &&
        (victim < 0 || c->pools[p].slots > c->pools[victim].slots + 1)) {
      victim = p;
    }
  }
  if (victim < 0) {
    return 0;
  }
  // On an integrated GPU the pin thread would see the pool's bytes as free
  // until it is rebuilt.
  if (state->igpu_usage_query) {
    c->pin_stop.store(true, std::memory_order_release);
  }
  // A different session can exchange its compute stream while this callback
  // runs. Synchronize the device in that case, as the registry selects a pool
  // on the caller's current device. Within one session, synchronize both its
  // compute and upload streams: a failed prepare may leave uploads in flight.
  const bool synchronized =
      cross_session ? hipDeviceSynchronize() == hipSuccess
                    : (!state->stream ||
                       hipStreamSynchronize(state->stream) == hipSuccess) &&
                          (!c->copy_stream ||
                           hipStreamSynchronize(c->copy_stream) == hipSuccess);
  if (!synchronized) {
    return 0;
  }
  Pool &pool = c->pools[victim];
  const int64_t slots = pool.slots;
  const size_t freed = pool.bytes;
  const int64_t taken =
      static_cast<int64_t>((bytes + c->expert_bytes - 1) / c->expert_bytes);
  c->resized = true;
  if (!c->prefill_mapping.empty()) {
    // A local workspace retry may still have a hook bound. Delay changing
    // its pool until the next bind. Cross-session reclaim is exclusive.
    if (c->locked_pool >= 0)
      c->reset_placement = true;
    else
      restorePrefill(c);
  }
  if (cross_session && hipdnn_ep_qmoe_cache_vision_active()) {
    if (c->restore_mapping.empty())
      c->restore_mapping = c->node_pool;
    pool.restore_slots = std::max(pool.restore_slots, slots);
    c->last_reclaimed = victim;
  }
  discardPool(c, victim);
  pool.rebuild_slots = std::max(c->num_experts, slots - taken);
  fprintf(stderr,
          "[QMoE offload] reclaimed %zu bytes, %zu were missing: pool %d drops "
          "its %lld slots and is rebuilt with at most %lld\n",
          freed, bytes, victim, (long long)slots,
          (long long)pool.rebuild_slots);
  return freed;
}

// Rebuilds a pool freed by reclaim, halving its slot count down to
// num_experts until the allocation fits. When even that does not fit, its
// layers can share the surviving pools without another GPU allocation.
// On an integrated GPU a rebuilt pool must fit poolRoom unless it would
// be the only pool. hipMalloc can succeed past the shared segment limit.
bool rebuildPool(Cache *c, int p) {
  Pool &pool = c->pools[p];
  int target = -1;
  for (int q = 0; q < static_cast<int>(c->pools.size()); ++q) {
    if (c->pools[q].base &&
        (target < 0 || c->pools[q].slots > c->pools[target].slots)) {
      target = q;
    }
  }
  int64_t room = poolRoom(c->state);
  auto fits = [&](int64_t slots) {
    return static_cast<int64_t>(bytesForSlots(slots, c->seg_bytes)) <= room;
  };
  int64_t slots = std::max(
      c->num_experts, std::min(pool.rebuild_slots, room / c->expert_bytes));
  while (slots > c->num_experts && !fits(slots)) {
    --slots;
  }
  bool sized = false;
  int64_t deferred = 0;
  while (fits(slots) || target < 0) {
    hipError_t error = hipSuccess;
    if (allocPool(c, pool, slots, &error)) {
      pool.rebuild_slots = 0;
      setHookSlots(c, p);
      fprintf(stderr, "[QMoE offload] pool %d rebuilt with %lld slots\n", p,
              (long long)slots);
      return true;
    }
    if (error == hipErrorLaunchFailure) {
      return false;
    }
    if (slots == c->num_experts) {
      break;
    }
    room = poolRoom(c->state);
    if (deferred > 0) {
      slots = deferred;
      deferred = 0;
      continue;
    }
    const int64_t fallback = std::max(c->num_experts, slots / 2);
    // One bounded retry on a dGPU. Keep the existing fallback if the
    // reported free space is stale, fragmented, or already committed.
    if (c->size_rebuilds && !sized && error == hipErrorOutOfMemory &&
        c->restore_mapping.empty() && !c->retry_growth) {
      sized = true;
      size_t free = 0, total = 0;
      const size_t graph = hipdnn_ep_state_pending_pool_bytes(c->state);
      if (hipMemGetInfo(&free, &total) == hipSuccess && free > graph &&
          free <= INT64_MAX) {
        const int64_t bytes = std::min<int64_t>(free - graph, budgetHeadroom());
        int64_t pending = 0;
        for (const Pool &other : c->pools)
          pending += other.rebuild_slots > 0;
        const int64_t probe = hipdnn_ep::qmoeRebuildRetry(
            slots, c->num_experts, bytes / c->expert_bytes, pending);
        if (probe > fallback) {
          deferred = fallback;
          slots = probe;
          continue;
        }
      }
    }
    slots = fallback;
  }
  if (target < 0) {
    fprintf(stderr,
            "[QMoE offload] no device memory left for a pool of %lld "
            "experts\n",
            (long long)c->num_experts);
    return false;
  }
  const auto plan =
      hipdnn_ep::planQMoEPoolMerge(c->pools, c->node_pool, p, target);
  for (int64_t n = 0; n < c->num_nodes; ++n) {
    if (c->node_pool[n] != p)
      continue;
    const int dest = plan.destination(n);
    c->node_pool[n] = dest;
    c->node_hook[n].num_slots = c->pools[dest].slots;
  }
  pool.rebuild_slots = 0;
  if (plan.left == plan.right) {
    fprintf(stderr, "[QMoE offload] pool %d merged into pool %d (%lld slots)\n",
            p, plan.left, (long long)c->pools[plan.left].slots);
  } else {
    fprintf(
        stderr,
        "[QMoE offload] pool %d merged into pools %d and %d at layer %lld\n", p,
        plan.left, plan.right, (long long)plan.boundary);
  }
  return true;
}

// Maps and registers node n's table, or returns null with none of it left
// mapped or registered. `no_room` tells a full shared segment from a failed
// registration.
uint8_t *pinTable(Cache *c, int64_t n, bool &no_room) {
  const size_t bytes = c->host_table_bytes;
#ifdef _WIN32
  auto *base = static_cast<uint8_t *>(
      VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
  void *map = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  auto *base = map == MAP_FAILED ? nullptr : static_cast<uint8_t *>(map);
#endif
  if (!base) {
    return nullptr;
  }
  for (size_t p = 0; p < pieceCount(bytes); ++p) {
    const size_t off = p * kPinPiece;
    const size_t piece = std::min(kPinPiece, bytes - off);
    // The stream thread can allocate while a table is being pinned.
    no_room = static_cast<int64_t>(piece) > sharedRoom(c->state);
    // A reclaim stops pinning before it frees a pool, so a room that already
    // counts the freed pool comes with the stop.
    if (c->pin_stop.load(std::memory_order_acquire) || no_room ||
        hipHostRegister(base + off, piece, hipHostRegisterDefault) !=
            hipSuccess) {
      while (p-- > 0) {
        (void)hipHostUnregister(base + p * kPinPiece);
      }
      unmapTable(base, bytes);
      return nullptr;
    }
  }
  c->host_mapped[n] = base;
  return base;
}

// Pinning a full set of tables takes seconds, so it runs off the stream thread.
void pinTables(Cache *c) {
  if (hipSetDevice(c->pin_device) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] pinned copy not started: hipSetDevice "
                    "failed\n");
    return;
  }
  for (int64_t n = 0;
       n < c->host_nodes && !c->pin_stop.load(std::memory_order_relaxed); ++n) {
    // Transient allocations made since the budget was planned count too.
    const int64_t room = sharedRoom(c->state);
    if (static_cast<int64_t>(c->host_table_bytes) > room) {
      fprintf(stderr,
              "[QMoE offload] pinned copy stopped at node %lld of %lld: "
              "%lld bytes of shared GPU memory left for it\n",
              (long long)n, (long long)c->host_nodes,
              (long long)std::max<int64_t>(room, 0));
      return;
    }
    bool no_room = false;
    uint8_t *host = pinTable(c, n, no_room);
    if (!host) {
      if (!c->pin_stop.load(std::memory_order_relaxed)) {
        fprintf(
            stderr,
            "[QMoE offload] pinning stopped at %lld of %lld nodes (%s); the "
            "rest read misses from the file\n",
            (long long)n, (long long)c->host_nodes,
            no_room ? "no shared GPU memory left" : "registration failed");
      }
      return;
    }
    c->node_host[n].store(host, std::memory_order_release);
  }
}

#ifdef _WIN32
DWORD WINAPI pinThread(LPVOID arg) {
  pinTables(static_cast<Cache *>(arg));
  return 0;
}
#else
void *pinThread(void *arg) {
  pinTables(static_cast<Cache *>(arg));
  return nullptr;
}
#endif

int growPinned(void **buf, size_t *cap, size_t need) {
  if (need <= *cap) {
    return 0;
  }
  if (*buf) {
    (void)hipHostFree(*buf);
    *buf = nullptr;
    *cap = 0;
  }
  if (hipHostMalloc(buf, need, hipHostMallocDefault) != hipSuccess) {
    *buf = nullptr;
    return -1;
  }
  *cap = need;
  return 0;
}

// Reads bytes [offset, offset + bytes) of a disk constant's file into dst.
// Expert tables are read with fread rather than through a mapped view so the
// pages stay in the OS file cache instead of the process working set.
int readTable(Cache *c, const DiskConstant &dc, int64_t offset, void *dst,
              size_t bytes) {
  std::FILE *fp = nullptr;
  for (auto &file : c->files) {
    if (std::strcmp(file.first, dc.path) == 0) {
      fp = file.second;
      break;
    }
  }
  if (!fp) {
    fp = std::fopen(dc.path, "rb");
    if (!fp) {
      fprintf(stderr, "[QMoE offload] cannot open %s\n", dc.path);
      return -1;
    }
    std::setvbuf(fp, nullptr, _IONBF, 0);
    c->files.push_back({dc.path, fp});
  }
  const int64_t pos = dc.file_offset + offset;
#ifdef _WIN32
  const int seek = _fseeki64(fp, pos, SEEK_SET);
#else
  const int seek = fseeko(fp, static_cast<off_t>(pos), SEEK_SET);
#endif
  if (seek != 0 || std::fread(dst, 1, bytes, fp) != bytes) {
    fprintf(stderr, "[QMoE offload] read of %zu bytes at %lld from %s failed\n",
            bytes, (long long)pos, dc.path);
    return -1;
  }
  return 0;
}

Cache *createCache(RuntimeState *state, const int64_t constants[kSegments],
                   int64_t num_nodes, int64_t num_experts,
                   bool &out_of_memory) {
  // Another session's thread can call reclaim once the cache is registered,
  // and reads what the first headroom call sets up.
  (void)hipdnn_ep_state_igpu_shared_headroom(state);
  auto *c = new Cache();
  c->state = state;
  c->num_nodes = num_nodes;
  c->num_experts = num_experts;
  for (int j = 0; j < kSegments; ++j) {
    const int64_t idx = constants[j];
    if (idx < 0) {
      continue;
    }
    if (static_cast<size_t>(idx) >= state->num_constants ||
        !state->disk_constants[idx].path ||
        state->disk_constants[idx].size % num_experts != 0) {
      fprintf(stderr,
              "[QMoE offload] constant %lld is not a disk-resident expert "
              "table\n",
              (long long)idx);
      delete c;
      return nullptr;
    }
    c->seg_bytes[j] = state->disk_constants[idx].size / num_experts;
    c->expert_bytes += c->seg_bytes[j];
  }

  const int64_t all = num_nodes * num_experts;
  const size_t resident_bytes =
      bytesForSlots(num_experts, c->seg_bytes) * static_cast<size_t>(num_nodes);
  if (state->expert_resident_bytes > 0 &&
      static_cast<size_t>(state->expert_resident_bytes) != resident_bytes)
    fprintf(
        stderr,
        "[QMoE offload] expert storage mismatch: metadata %lld, runtime %zu\n",
        (long long)state->expert_resident_bytes, resident_bytes);
  const int64_t min_pool =
      static_cast<int64_t>(bytesForSlots(num_experts, c->seg_bytes));
  const int64_t pending =
      static_cast<int64_t>(hipdnn_ep_state_pending_pool_bytes(state));
  const int64_t configured = optionBytes(state, "qmoe_expert_gpu_budget_mb");
  const bool retry_resident = state->qmoe_expert_cache_resident_oom;
  int64_t budget = configured;
  bool probed_budget = false;
  if (budget <= 0 || retry_resident) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    const bool mem_info_ok =
        hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess;
    if (!mem_info_ok) {
      fprintf(stderr, "[QMoE offload] hipMemGetInfo failed\n");
      free_bytes = 0;
      total_bytes = 0;
    }
    const int64_t reported = static_cast<int64_t>(free_bytes) - kReserveBytes;
    int64_t ignored_total = 0;
    int64_t ignored_pools = 0;
    const bool reported_cache =
        reported > 0 &&
        planSlotCache(reported, num_nodes, num_experts, all, c->seg_bytes,
                      c->expert_bytes, &ignored_total, &ignored_pools);
    const bool reported_resident =
        reported > 0 && static_cast<size_t>(reported) >= resident_bytes;
    // free==0 is a bad report on some iGPUs: hipMalloc can still succeed.
    // Probe instead of uploading every expert into a budget of zero.
    budget = reported;
    if (!mem_info_ok || free_bytes == 0 ||
        (!reported_resident && !reported_cache)) {
      size_t upper =
          total_bytes > 0 ? total_bytes : static_cast<size_t>(16ull << 30);
      // hipMalloc can succeed past what the machine can back; never probe
      // beyond physical memory.
      const size_t physical = physicalMemoryBytes();
      if (physical > static_cast<size_t>(kReserveBytes)) {
        upper = std::min(upper, physical - static_cast<size_t>(kReserveBytes));
      }
      const size_t probed = probeContiguousDeviceBytes(upper);
      // The probe can allocate past an integrated GPU's carve-out.
      state->igpu_spilled = true;
      budget = static_cast<int64_t>(probed) - kReserveBytes;
      probed_budget = true;
    }
    // The declared bounds can be far above the real pool sizes, so they never
    // take the last minimal pool.
    budget = std::max(budget - pending, std::min(budget, min_pool));
    if (configured > 0)
      budget = std::min(budget, configured);
  }
  // Leave kReserveBytes of the process budget for later transients unless that
  // would leave too little for even one minimal pool; reclaim covers the rest.
  const int64_t headroom = budgetHeadroom();
  budget = std::min(budget, headroom - kReserveBytes >= min_pool
                                ? headroom - kReserveBytes
                                : headroom);
  // A probed budget can exceed what an iGPU carve-out backs, so it only sizes
  // a slot cache and never selects resident tables.
  c->resident = !retry_resident && !probed_budget && budget > 0 &&
                static_cast<size_t>(budget) >= resident_bytes;
  int64_t total = all;
  int64_t n_pools = 0;
  if (!c->resident &&
      !planSlotCache(budget, num_nodes, num_experts, all, c->seg_bytes,
                     c->expert_bytes, &total, &n_pools)) {
    fprintf(stderr,
            "[QMoE offload] %lld bytes cannot hold a slot cache of %lld "
            "experts\n",
            (long long)std::max<int64_t>(budget, 0), (long long)num_experts);
    out_of_memory = true;
    delete c;
    return nullptr;
  }

  c->node_constants.resize(num_nodes);
  c->node_registered.assign(num_nodes, false);
  if (c->resident) {
    c->node_base.assign(num_nodes, nullptr);
    c->node_seg.resize(num_nodes);
  }
  c->node_pool.resize(num_nodes);
  if (!c->resident) {
    c->key_slot.assign(all, -1);
    c->eviction.emplace(num_nodes, num_experts, kQMoEMaxPoolSlots);
    c->demand.reserve(num_experts);
    c->demanded.resize(num_experts);
    c->victims.reserve(num_experts);
    c->misses.reserve(num_experts);
  }
  c->pools.resize(n_pools);
  int64_t node = 0;
  for (int64_t p = 0; p < n_pools; ++p) {
    const int64_t nodes_in_pool =
        num_nodes / n_pools + (p < num_nodes % n_pools ? 1 : 0);
    for (int64_t i = 0; i < nodes_in_pool; ++i) {
      c->node_pool[node++] = static_cast<int>(p);
    }
    const int64_t slots = total / n_pools + (p < total % n_pools ? 1 : 0);
    if (!allocPool(c, c->pools[p], slots)) {
      fprintf(stderr, "[QMoE offload] pool alloc of %zu bytes failed\n",
              bytesForSlots(slots, c->seg_bytes));
      state->qmoe_expert_cache = c;
      destroyCache(state);
      out_of_memory = true;
      return nullptr;
    }
  }
  if (!c->resident) {
    c->host_table_bytes = resident_bytes / num_nodes;
    size_t off = 0;
    for (int j = 0; j < kSegments; ++j) {
      c->host_seg_off[j] = off;
      off += alignUp(static_cast<size_t>(num_experts * c->seg_bytes[j]));
    }
    c->host_nodes = std::min<int64_t>(
        num_nodes,
        ddrBudget(state) / static_cast<int64_t>(c->host_table_bytes));
    if (c->host_nodes > 0) {
      c->node_host.reset(new std::atomic<uint8_t *>[c->host_nodes]);
      for (int64_t n = 0; n < c->host_nodes; ++n) {
        c->node_host[n].store(nullptr, std::memory_order_relaxed);
      }
      c->host_filled.assign(c->host_nodes * num_experts, 0);
      c->host_mapped.assign(c->host_nodes, nullptr);
      bool started = hipGetDevice(&c->pin_device) == hipSuccess;
#ifdef _WIN32
      if (started) {
        c->pin_thread = CreateThread(nullptr, 0, pinThread, c, 0, nullptr);
        started = c->pin_thread != nullptr;
      }
#else
      if (started) {
        c->pin_started =
            pthread_create(&c->pin_thread, nullptr, pinThread, c) == 0;
        started = c->pin_started;
      }
#endif
      if (!started) {
        fprintf(stderr, "[QMoE offload] pinned copy not started\n");
      }
    }
    // Unconditional: decode through the slot cache is much slower than with
    // resident experts, and nothing else tells the user which one ran.
    fprintf(stderr,
            "[QMoE offload] warning: expert tables need %zu bytes but %lld "
            "bytes are available, %lld pending for pools; serving %lld experts "
            "from %lld slots in %lld pools; %lld of %lld nodes keep their "
            "tables in %zu bytes of pinned host memory, pinned in the "
            "background\n",
            resident_bytes, (long long)std::max<int64_t>(budget, 0),
            (long long)pending, (long long)all, (long long)total,
            (long long)n_pools, (long long)c->host_nodes, (long long)num_nodes,
            static_cast<size_t>(c->host_nodes) * c->host_table_bytes);
  }

  state->qmoe_expert_cache = c;
  state->qmoe_expert_cache_destroy = destroyCache;
  if (!c->resident) {
    state->qmoe_expert_cache_reclaim = [](RuntimeState *owner, size_t bytes) {
      return reclaim(owner, bytes, false);
    };
    int device = -1;
    if (hipGetDevice(&device) == hipSuccess) {
      // The shared-memory usage query is Windows-only. Check the device
      // itself so integrated GPUs keep their existing behavior everywhere.
      hipDeviceProp_t props{};
      if (hipGetDeviceProperties(&props, device) != hipSuccess) {
        (void)hipGetLastError();
      } else if (!props.integrated && !state->igpu_usage_query) {
        const char *balance = std::getenv("HIPDNN_EP_QMOE_BALANCE_DECODE");
        const char *size = std::getenv("HIPDNN_EP_QMOE_SIZE_REBUILDS");
        c->balance_decode = !balance || std::strcmp(balance, "0") != 0;
        c->size_rebuilds = size && std::strcmp(size, "1") == 0;
      }
      hipdnn_ep_qmoe_cache_register(
          state, device, [](void *owner, size_t bytes) {
            return reclaim(static_cast<RuntimeState *>(owner), bytes, true);
          });
    }
  }
  return c;
}

constexpr int kExpertAllocationFailed = -2;

int registerNode(RuntimeState *state, Cache *c, int64_t node,
                 const int64_t constants[kSegments]) {
  if (node < 0 || node >= c->num_nodes) {
    return -1;
  }
  if (c->node_registered[node]) {
    return 0;
  }
  for (int j = 0; j < kSegments; ++j) {
    const int64_t idx = constants[j];
    const bool present = idx >= 0;
    if (present != (c->seg_bytes[j] > 0)) {
      return -1;
    }
    if (!present) {
      continue;
    }
    if (static_cast<size_t>(idx) >= state->num_constants ||
        !state->disk_constants || !state->disk_constants[idx].path ||
        state->disk_constants[idx].size != c->seg_bytes[j] * c->num_experts) {
      return -1;
    }
    c->node_constants[node][j] = idx;
  }
  if (c->resident) {
    size_t bytes = 0;
    for (int j = 0; j < kSegments; ++j) {
      bytes += alignUp(static_cast<size_t>(c->num_experts * c->seg_bytes[j]));
    }
    c->node_bytes = bytes;
    const hipError_t alloc = chargedMalloc(state, &c->node_base[node], bytes);
    if (alloc != hipSuccess) {
      c->node_base[node] = nullptr;
      fprintf(stderr, "[QMoE offload] expert alloc of %zu bytes failed\n",
              bytes);
      return alloc == hipErrorOutOfMemory ? kExpertAllocationFailed : -1;
    }
    char *cursor = static_cast<char *>(c->node_base[node]);
    for (int j = 0; j < kSegments; ++j) {
      const size_t table =
          static_cast<size_t>(c->num_experts * c->seg_bytes[j]);
      c->node_seg[node][j] = nullptr;
      if (table > 0) {
        c->node_seg[node][j] = cursor;
        const DiskConstant &dc =
            state->disk_constants[c->node_constants[node][j]];
        const size_t chunk = std::min(table, kUploadChunk);
        if (growPinned(reinterpret_cast<void **>(&c->staging), &c->staging_cap,
                       chunk) != 0) {
          fprintf(stderr, "[QMoE offload] staging alloc of %zu bytes failed\n",
                  chunk);
          chargedFree(c->node_base[node], bytes);
          c->node_base[node] = nullptr;
          return -1;
        }
        for (size_t done = 0; done < table; done += chunk) {
          const size_t n = std::min(chunk, table - done);
          if (readTable(c, dc, static_cast<int64_t>(done), c->staging, n) !=
                  0 ||
              hipMemcpy(cursor + done, c->staging, n, hipMemcpyHostToDevice) !=
                  hipSuccess) {
            fprintf(stderr, "[QMoE offload] expert upload failed\n");
            chargedFree(c->node_base[node], bytes);
            c->node_base[node] = nullptr;
            return -1;
          }
        }
      }
      cursor += alignUp(table);
    }
  }
  c->node_registered[node] = true;
  return 0;
}

// Creates the copy stream and the staging ring on the first slot upload.
int ensureRing(Cache *c) {
  if (c->copy_stream) {
    return 0;
  }
  size_t widest = 0;
  for (int j = 0; j < kSegments; ++j) {
    widest = std::max(widest, static_cast<size_t>(c->seg_bytes[j]));
  }
  c->ring_bytes = std::max(kRingChunkBytes, alignUp(widest));
  if (hipStreamCreateWithFlags(&c->copy_stream, hipStreamNonBlocking) !=
      hipSuccess) {
    c->copy_stream = nullptr;
    fprintf(stderr, "[QMoE offload] copy stream creation failed\n");
    return -1;
  }
  for (Cache::RingChunk &chunk : c->ring) {
    if (hipHostMalloc(reinterpret_cast<void **>(&chunk.buf), c->ring_bytes,
                      hipHostMallocDefault) != hipSuccess ||
        hipEventCreateWithFlags(&chunk.uploaded, hipEventDisableTiming) !=
            hipSuccess) {
      fprintf(stderr, "[QMoE offload] staging alloc of %zu bytes failed\n",
              c->ring_bytes);
      destroyRing(c);
      return -1;
    }
  }
  return 0;
}

// Reads misses [first, first + n) of segment j into the next ring chunk and
// queues their uploads to the slots on the copy stream.
int uploadPiece(RuntimeState *state, Cache *c, int64_t node, Pool &pool, int j,
                size_t first, size_t n) {
  const size_t sb = static_cast<size_t>(c->seg_bytes[j]);
  const std::pair<int32_t, int32_t> *misses = c->misses.data() + first;
  Cache::RingChunk &chunk = c->ring[c->ring_next];
  c->ring_next = (c->ring_next + 1) % kRingChunks;
  // The chunk's previous upload may still read it.
  if (chunk.pending && hipEventSynchronize(chunk.uploaded) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] expert upload failed\n");
    return -1;
  }
  chunk.pending = false;
  const DiskConstant &dc = state->disk_constants[c->node_constants[node][j]];
  for (size_t m = 0; m < n;) {
    size_t run = 1;
    while (m + run < n && misses[m + run].second ==
                              misses[m].second + static_cast<int32_t>(run)) {
      ++run;
    }
    if (readTable(c, dc, static_cast<int64_t>(misses[m].second) * sb,
                  chunk.buf + m * sb, run * sb) != 0) {
      return -1;
    }
    m += run;
  }
  for (size_t m = 0; m < n;) {
    size_t run = 1;
    while (m + run < n && misses[m + run].first ==
                              misses[m].first + static_cast<int32_t>(run)) {
      ++run;
    }
    if (hipMemcpyAsync(pool.seg[j] + static_cast<size_t>(misses[m].first) * sb,
                       chunk.buf + m * sb, run * sb, hipMemcpyHostToDevice,
                       c->copy_stream) != hipSuccess) {
      fprintf(stderr, "[QMoE offload] expert upload failed\n");
      return -1;
    }
    m += run;
  }
  if (hipEventRecord(chunk.uploaded, c->copy_stream) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] expert upload failed\n");
    return -1;
  }
  chunk.pending = true;
  return 0;
}

// Pinned rows are written once, before their first copy, and never reused for
// another expert, so in-flight copies need no synchronization.
int loadFromHost(RuntimeState *state, Cache *c, int64_t node, Pool &pool,
                 hipStream_t stream, uint8_t *host) {
  const int64_t base = node * c->num_experts;
  const auto &misses = c->misses;
  const size_t nm = misses.size();
  for (int j = 0; j < kSegments; ++j) {
    const size_t sb = static_cast<size_t>(c->seg_bytes[j]);
    if (sb == 0) {
      continue;
    }
    const DiskConstant &dc = state->disk_constants[c->node_constants[node][j]];
    uint8_t *table = host + c->host_seg_off[j];
    for (size_t m = 0; m < nm;) {
      const int32_t e = misses[m].second;
      if (c->host_filled[base + e]) {
        ++m;
        continue;
      }
      size_t run = 1;
      while (m + run < nm &&
             misses[m + run].second == e + static_cast<int32_t>(run) &&
             !c->host_filled[base + e + static_cast<int64_t>(run)]) {
        ++run;
      }
      if (readTable(c, dc, static_cast<int64_t>(e) * sb, table + e * sb,
                    run * sb) != 0) {
        return -1;
      }
      m += run;
    }
  }
  for (const auto &miss : misses) {
    c->host_filled[base + miss.second] = 1;
  }
  for (size_t m = 0; m < nm;) {
    size_t run = 1;
    while (m + run < nm &&
           misses[m + run].first ==
               misses[m].first + static_cast<int32_t>(run) &&
           misses[m + run].second ==
               misses[m].second + static_cast<int32_t>(run)) {
      ++run;
    }
    for (int j = 0; j < kSegments; ++j) {
      const size_t sb = static_cast<size_t>(c->seg_bytes[j]);
      if (sb == 0) {
        continue;
      }
      if (!copyFromHost(
              pool.seg[j] + static_cast<size_t>(misses[m].first) * sb, host,
              c->host_seg_off[j] + static_cast<size_t>(misses[m].second) * sb,
              run * sb, stream)) {
        fprintf(stderr, "[QMoE offload] expert upload failed\n");
        return -1;
      }
    }
    m += run;
  }
  return 0;
}

// Uploads the misses to their slots and makes `stream` wait for them. The host
// waits only to reuse a ring chunk, never for the last uploads.
int loadMisses(RuntimeState *state, Cache *c, int64_t node, Pool &pool,
               hipStream_t stream) {
  // Expert order makes adjacent misses one contiguous read per segment.
  std::sort(c->misses.begin(), c->misses.end(),
            [](const auto &a, const auto &b) { return a.second < b.second; });
  uint8_t *host = node < c->host_nodes
                      ? c->node_host[node].load(std::memory_order_acquire)
                      : nullptr;
  if (host) {
    return loadFromHost(state, c, node, pool, stream, host);
  }
  if (ensureRing(c) != 0) {
    return -1;
  }
  const size_t nm = c->misses.size();
  const Cache::RingChunk *last = nullptr;
  for (int j = 0; j < kSegments; ++j) {
    const size_t sb = static_cast<size_t>(c->seg_bytes[j]);
    if (sb == 0) {
      continue;
    }
    const size_t per_chunk = c->ring_bytes / sb;
    for (size_t first = 0; first < nm; first += per_chunk) {
      last = &c->ring[c->ring_next];
      if (uploadPiece(state, c, node, pool, j, first,
                      std::min(per_chunk, nm - first)) != 0) {
        return -1;
      }
    }
  }
  // The copy stream is in order, so its last event covers every upload.
  if (last && hipStreamWaitEvent(stream, last->uploaded, 0) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] expert upload failed\n");
    return -1;
  }
  return 0;
}

int prepareSlots(PrepareCtx *ctx, void *d_expert_indices, void *d_order_ids,
                 int64_t num_tokens, int64_t k, const void *pools_out[6]) {
  RuntimeState *state = ctx->state;
  Cache *c = ctx->cache;
  const int64_t node = ctx->node;
  // External allocations may outlive the image. After a failed recovery
  // retry on a later prompt, never on every decode token. The next bind
  // rechecks outstanding loans before it can change any mappings.
  if (c->retry_growth && node == 0 && num_tokens > 8)
    state->expert_growth_pending = true;
  const int pool_index = c->node_pool[node];
  Pool &pool = c->pools[pool_index];
  hipStream_t stream = state->stream;
  const int64_t routes = num_tokens * k;
  const size_t idx_bytes = static_cast<size_t>(routes) * sizeof(int32_t);

  c->misses.clear();
  // The previous call's slot-id upload may still read host_idx, so it is
  // only replaced after the stream drains.
  if ((idx_bytes > c->host_idx_cap &&
       (hipStreamSynchronize(stream) != hipSuccess ||
        growPinned(reinterpret_cast<void **>(&c->host_idx), &c->host_idx_cap,
                   idx_bytes) != 0)) ||
      hipMemcpyAsync(c->host_idx, d_expert_indices, idx_bytes,
                     hipMemcpyDeviceToHost, stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] expert index readback failed\n");
    return -1;
  }

  // The stream has drained. Layer zero is already bound, so move only
  // later layers before they query their hooks for this step.
  if (node == 0 && c->balance_decode)
    beginExpertStep(c, num_tokens);

  const int64_t E = c->num_experts;
  const int64_t base = node * E;
  c->demand.clear();
  std::fill(c->demanded.begin(), c->demanded.end(), 0);
  size_t missing = 0;
  for (int64_t r = 0; r < routes; ++r) {
    const int32_t e = c->host_idx[r];
    if (e < 0 || e >= E || c->demanded[e]) {
      continue;
    }
    c->demanded[e] = 1;
    c->demand.push_back(e);
    missing += c->key_slot[base + e] < 0;
  }

  // Record per-row routing before the indices are rewritten to GPU slots.
  c->eviction->observe(node, num_tokens, k, c->host_idx);
  const bool use_class_lru = num_tokens > 8;
  if (use_class_lru && !c->class_lru) {
    c->class_lru.emplace(c->num_nodes, E, c->pools.size());
  }
  if (c->class_lru) {
    c->class_lru->observe(pool_index, node, c->demand, pool.owner, c->key_slot);
  }
  const size_t evictions = missing - std::min(missing, pool.free_slots.size());
  const bool selected =
      use_class_lru
          ? c->class_lru->selectVictims(pool_index, node, pool.owner,
                                        c->demanded, evictions, c->victims)
          : c->eviction->selectVictims(node, pool.slots, c->node_pool,
                                       c->key_slot, c->demanded, evictions,
                                       c->victims);
  if (!selected) {
    fprintf(stderr, "[QMoE offload] no free slot for node %lld\n",
            (long long)node);
    return -1;
  }

  if (use_class_lru && missing > 1) {
    // ClassLRU assigns its selected slots to misses in expert order.
    std::sort(c->demand.begin(), c->demand.end());
  }
  size_t victim = 0;
  for (int32_t e : c->demand) {
    const int64_t key = base + e;
    if (c->key_slot[key] >= 0) {
      continue;
    }
    int32_t s;
    if (!pool.free_slots.empty()) {
      s = pool.free_slots.back();
      pool.free_slots.pop_back();
    } else {
      s = c->victims[victim++];
      c->key_slot[pool.owner[s]] = -1;
    }
    pool.owner[s] = key;
    c->key_slot[key] = s;
    c->misses.push_back({s, e});
  }
  for (int64_t r = 0; r < routes; ++r) {
    const int32_t e = c->host_idx[r];
    c->host_idx[r] = (e >= 0 && e < E) ? c->key_slot[base + e] : INT32_MAX;
  }

  if (!c->misses.empty() && loadMisses(state, c, node, pool, stream) != 0) {
    return -1;
  }

  if ((d_order_ids &&
       hipMemcpyAsync(d_order_ids, d_expert_indices, idx_bytes,
                      hipMemcpyDeviceToDevice, stream) != hipSuccess) ||
      hipMemcpyAsync(d_expert_indices, c->host_idx, idx_bytes,
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] slot index upload failed\n");
    return -1;
  }
  if (c->class_lru) {
    c->class_lru->commit(pool_index, node, num_tokens, pool.owner, c->misses);
  }
  for (int j = 0; j < kSegments; ++j) {
    pools_out[j] = pool.seg[j];
  }
  return 0;
}

// A failed prepare can leave its misses owning slots whose rows were never
// written, so they are released once the uploads it queued have finished;
// only this call fails.
int prepare(void *ctx_ptr, void *d_expert_indices, void *d_order_ids,
            int64_t num_tokens, int64_t k, const void *pools_out[6]) {
  auto *ctx = static_cast<PrepareCtx *>(ctx_ptr);
  Cache *c = ctx->cache;
  if (c->upload_failed) {
    return -1;
  }
  const int rc = prepareSlots(ctx, d_expert_indices, d_order_ids, num_tokens, k,
                              pools_out);
  if (rc != 0) {
    if (c->copy_stream && hipStreamSynchronize(c->copy_stream) != hipSuccess) {
      fprintf(stderr, "[QMoE offload] expert uploads could not be drained; "
                      "later offloaded calls fail\n");
      c->upload_failed = true;
      return rc;
    }
    const int pool_index = c->node_pool[ctx->node];
    Pool &pool = c->pools[pool_index];
    for (const auto &[slot, expert] : c->misses) {
      c->key_slot[ctx->node * c->num_experts + expert] = -1;
      pool.owner[slot] = -1;
      pool.free_slots.push_back(slot);
      if (c->class_lru) {
        c->class_lru->discardSlot(pool_index, slot);
      }
    }
    c->misses.clear();
  }
  return rc;
}

int bindExperts(RuntimeState *state, const hipdnn_qmoe_offload_t *offload,
                int64_t num_experts, const void *tables[kSegments],
                const QMoEExpertHook **hook) {
  const int64_t node = offload->node;
  const int64_t num_nodes = offload->num_nodes;
  if (!state || num_experts <= 0 || num_nodes <= 0 || !state->disk_constants) {
    fprintf(stderr, "wrap_qmoe: invalid expert offload arguments\n");
    return -1;
  }
  if (state->qmoe_expert_cache_failed) {
    return -1;
  }
  auto *c = static_cast<Cache *>(state->qmoe_expert_cache);
  if (!c) {
    bool out_of_memory = false;
    c = createCache(state, offload->constants, num_nodes, num_experts,
                    out_of_memory);
    if (!c) {
      state->qmoe_expert_cache_failed = !out_of_memory;
      return -1;
    }
    if (!c->resident) {
      c->node_ctx.resize(num_nodes);
      c->node_hook.resize(num_nodes);
      for (int64_t n = 0; n < num_nodes; ++n) {
        c->node_ctx[n] = {state, c, n};
        c->node_hook[n] = {c->pools[c->node_pool[n]].slots, prepare,
                           &c->node_ctx[n]};
      }
    }
  }
  if (c->reset_placement || state->expert_growth_pending)
    restorePrefill(c);
  if (state->expert_growth_pending) {
    state->expert_growth_pending = false;
    if (!c->resident &&
        (c->last_reclaimed < 0 || !c->restore_mapping.empty())) {
      growAfterVision(state, c);
      c->retry_growth = !c->restore_mapping.empty();
      if (!c->retry_growth)
        hipdnn_ep_qmoe_cache_recovered(state);
    }
  }
  const int registered =
      c->num_nodes != num_nodes || c->num_experts != num_experts
          ? -1
          : registerNode(state, c, node, offload->constants);
  if (registered == kExpertAllocationFailed) {
    // Recheck free memory and use slots next time, even with a configured cap.
    state->qmoe_expert_cache_resident_oom = true;
    destroyCache(state);
    return -1;
  }
  if (registered != 0) {
    fprintf(stderr,
            "wrap_qmoe: node %lld does not match the expert cache layout\n",
            (long long)node);
    state->qmoe_expert_cache_failed = true;
    return -1;
  }
  if (!c->resident) {
    if (!c->pools[c->node_pool[node]].base &&
        !rebuildPool(c, c->node_pool[node])) {
      return -1;
    }
    c->locked_pool = c->node_pool[node];
  }
  for (int j = 0; j < kSegments; ++j) {
    tables[j] = c->resident ? c->node_seg[node][j] : nullptr;
  }
  *hook = c->resident ? nullptr : &c->node_hook[node];
  return 0;
}

// Keep other sessions' reclaim requests off this cache while its operands
// are in use. Local reclaim can still release pools outside locked_pool.
struct BusyCache {
  explicit BusyCache(RuntimeState *state) : state(state) {
    // Coalesce the paired decoder's notification and actual loans. If a
    // borrower reloaded in the meantime, wait for its next release.
    const int recovery = hipdnn_ep_qmoe_cache_begin(state);
    if (recovery)
      state->expert_growth_pending = recovery > 0;
    state->qmoe_expert_cache_busy = true;
  }
  ~BusyCache() {
    if (auto *cache = static_cast<Cache *>(state->qmoe_expert_cache))
      cache->locked_pool = -1;
    state->qmoe_expert_cache_busy = false;
    hipdnn_ep_qmoe_cache_set_busy(state, 0);
  }
  RuntimeState *state;
};

} // namespace

// Optional artifact hook. Only the owning decoder calls this, between runs.
// Return 1 for partial residency, 0 if the first bind must decide, -1 for
// other graphs or a fully resident allocation. Never infer from free VRAM.
extern "C" HIPDNN_EP_RT_EXPORT int
hipdnn_ep_expert_cache_control(RuntimeState *state, int released) {
  if (!state)
    return -1;
  if (auto *cache = static_cast<Cache *>(state->qmoe_expert_cache)) {
    if (cache->resident)
      return -1;
    if (released)
      state->expert_growth_pending = true;
    return 1;
  }
  if (state->expert_resident_bytes <= 0)
    return -1;
  int64_t limit = optionBytes(state, "qmoe_expert_gpu_budget_mb");
  if (!limit) {
    size_t free = 0, total = 0;
    if (hipMemGetInfo(&free, &total) != hipSuccess || !total ||
        total > INT64_MAX)
      return 0;
    limit = static_cast<int64_t>(total);
  }
  return state->expert_resident_bytes > limit ? 1 : 0;
}

int qmoe_expert_cache_run(RuntimeState *state,
                          const hipdnn_qmoe_offload_t *offload,
                          int64_t num_experts,
                          int (*run)(void *ctx, const void *const tables[6],
                                     const QMoEExpertHook *hook),
                          void *ctx) {
  if (!state)
    return -1;
  int rc = 0;
  for (int attempt = 0; attempt < 2; ++attempt) {
    {
      const BusyCache busy(state);
      const void *tables[kSegments] = {};
      const QMoEExpertHook *hook = nullptr;
      state->workspace_unmet = 0;
      rc = bindExperts(state, offload, num_experts, tables, &hook);
      if (rc == 0)
        rc = run(ctx, tables, hook);
    }
    const size_t unmet = state->workspace_unmet;
    if (rc == 0 || unmet == 0)
      break;
    if (attempt > 0) {
      fprintf(stderr, "wrap_qmoe: workspace of %zu bytes cannot be allocated\n",
              unmet);
      break;
    }
    // Retry workspace growth after releasing the bound operands, so even
    // their pool may yield. Bind again after the workspace fits.
    if (hipdnn_ep_state_ensure_workspace(state, unmet) != 0)
      break;
  }
  return rc;
}

bool qmoe_expert_cache_planned(const RuntimeState *state) {
  return !state || state->qmoe_expert_cache || state->qmoe_expert_cache_failed;
}
