/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "qmoe_expert_cache.h"

#include "../hipdnn_ep_runtime.h"
#include "../runtime_state_internal.h"
#include "hip/env.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <psapi.h>
#endif

namespace {

constexpr int kSegments = 6;
// hip_qmoe_bucket_tokens_ragged keeps a num_experts-entry LDS histogram and
// rejects more than this many experts.
constexpr int64_t kMaxPoolSlots = 1024;
constexpr size_t kAlign = 256;
constexpr size_t kSector = 4096;
constexpr int kDirectQueueDepth = 32;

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
  const int64_t cap = num_nodes * kMaxPoolSlots;
  if (slots > cap) {
    slots = cap;
  }
  while (slots >= num_experts) {
    const int64_t pools = (slots + kMaxPoolSlots - 1) / kMaxPoolSlots;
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

double secondsSince(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t)
      .count();
}

struct Pool {
  int64_t slots = 0;
  void *base = nullptr;
  char *seg[kSegments] = {};
  std::vector<int64_t> owner; // slot -> node * num_experts + expert, or -1
  std::vector<uint64_t> stamp;
  std::vector<int32_t> prev, next; // LRU list, head = most recently used
  int32_t head = -1, tail = -1;

  void unlink(int32_t s) {
    if (prev[s] >= 0) {
      next[prev[s]] = next[s];
    } else {
      head = next[s];
    }
    if (next[s] >= 0) {
      prev[next[s]] = prev[s];
    } else {
      tail = prev[s];
    }
  }
  void pushFront(int32_t s) {
    prev[s] = -1;
    next[s] = head;
    if (head >= 0) {
      prev[head] = s;
    }
    head = s;
    if (tail < 0) {
      tail = s;
    }
  }
};

struct PhaseStats {
  uint64_t calls = 0, hits = 0, misses = 0;
  double t_wait = 0, t_lookup = 0, t_read = 0, t_h2d = 0;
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
  uint64_t call = 0;

  // All experts fit: each node uploads its whole tables once and runs
  // without the slot hook, so there is no per-call readback.
  bool resident = false;
  std::vector<void *> node_base;
  std::vector<std::array<char *, kSegments>> node_seg;

  int32_t *host_idx = nullptr;
  size_t host_idx_cap = 0;
  uint8_t *staging = nullptr;
  size_t staging_cap = 0;
  std::vector<std::pair<int32_t, int32_t>> misses; // (slot, expert)

  // HIPDNN_EP_QMOE_EXPERT_IO=direct: misses bypass the page cache and are read
  // with unbuffered overlapped I/O instead of from the mapped views.
  bool direct = false;
#ifdef _WIN32
  std::vector<std::pair<std::wstring, HANDLE>> files;
  std::vector<std::array<HANDLE, kSegments>> node_files;
  HANDLE io_events[kDirectQueueDepth] = {};
#endif

  bool stats = false;
  PhaseStats decode, prefill;
};

struct PrepareCtx {
  RuntimeState *state;
  Cache *cache;
  int64_t node;
};

void destroyCache(RuntimeState *state) {
  auto *c = static_cast<Cache *>(state->qmoe_expert_cache);
  if (!c) {
    return;
  }
  if (c->stats) {
    auto print = [&](const char *name, const PhaseStats &p) {
      const uint64_t n = p.hits + p.misses;
      fprintf(stderr,
              "[QMoE offload] %s calls=%llu hits=%llu misses=%llu "
              "hit_rate=%.4f miss_bytes=%llu wait=%.3fs lookup=%.3fs "
              "read=%.3fs h2d_enqueue=%.3fs\n",
              name, (unsigned long long)p.calls, (unsigned long long)p.hits,
              (unsigned long long)p.misses,
              n ? static_cast<double>(p.hits) / static_cast<double>(n) : 0.0,
              (unsigned long long)(p.misses * c->expert_bytes), p.t_wait,
              p.t_lookup, p.t_read, p.t_h2d);
    };
    print("decode", c->decode);
    print("prefill", c->prefill);
  }
  for (Pool &p : c->pools) {
    if (p.base) {
      (void)hipFree(p.base);
    }
  }
  for (void *base : c->node_base) {
    if (base) {
      (void)hipFree(base);
    }
  }
  if (c->host_idx) {
    (void)hipHostFree(c->host_idx);
  }
  if (c->staging) {
    (void)hipHostFree(c->staging);
  }
#ifdef _WIN32
  for (auto &[path, h] : c->files) {
    CloseHandle(h);
  }
  for (HANDLE e : c->io_events) {
    if (e) {
      CloseHandle(e);
    }
  }
#endif
  delete c;
  state->qmoe_expert_cache = nullptr;
  state->qmoe_expert_cache_destroy = nullptr;
}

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

Cache *createCache(RuntimeState *state, const int64_t constants[kSegments],
                   int64_t num_nodes, int64_t num_experts) {
  auto *c = new Cache();
  c->num_nodes = num_nodes;
  c->num_experts = num_experts;
  for (int j = 0; j < kSegments; ++j) {
    const int64_t idx = constants[j];
    if (idx < 0) {
      continue;
    }
    if (static_cast<size_t>(idx) >= state->num_constants ||
        !state->disk_constants[idx].data ||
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
  int64_t budget = 0;
  size_t free_bytes = 0;
  const bool force_cache =
      hipdnn_ep::env_string("HIPDNN_EP_QMOE_EXPERT_OFFLOAD") == "1";
  const std::string mb =
      hipdnn_ep::env_string("HIPDNN_EP_QMOE_EXPERT_CACHE_MB");
  const std::string reserve_text =
      hipdnn_ep::env_string("HIPDNN_EP_QMOE_EXPERT_RESERVE_MB");
  const int64_t reserve_bytes =
      static_cast<int64_t>(reserve_text.empty() ? 1024
                                                : atoll(reserve_text.c_str()))
      << 20;
  const size_t resident_bytes =
      bytesForSlots(num_experts, c->seg_bytes) * static_cast<size_t>(num_nodes);
  if (!mb.empty()) {
    // An explicit cache size is not resized and is never promoted to resident.
    budget = static_cast<int64_t>(atoll(mb.c_str())) << 20;
  } else {
    size_t total_bytes = 0;
    const bool mem_info_ok =
        hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess;
    if (!mem_info_ok) {
      fprintf(stderr, "[QMoE offload] hipMemGetInfo failed\n");
      free_bytes = 0;
      total_bytes = 0;
    }
    const int64_t reported =
        static_cast<int64_t>(free_bytes) - reserve_bytes;
    int64_t ignored_total = 0;
    int64_t ignored_pools = 0;
    const bool reported_cache =
        reported > 0 &&
        planSlotCache(reported, num_nodes, num_experts, all, c->seg_bytes,
                      c->expert_bytes, &ignored_total, &ignored_pools);
    const bool reported_resident =
        !force_cache && reported > 0 &&
        static_cast<size_t>(reported) >= resident_bytes;
    // free==0 is a bad report on some iGPUs: hipMalloc can still succeed.
    // Probe instead of uploading every expert into a budget of zero.
    if (!mem_info_ok || free_bytes == 0 ||
        (!reported_resident && !reported_cache)) {
      const size_t upper =
          total_bytes > 0 ? total_bytes : static_cast<size_t>(16ull << 30);
      const size_t probed = probeContiguousDeviceBytes(upper);
      fprintf(stderr,
              "[QMoE offload] hipMemGetInfo free=%zu; probed %zu contiguous "
              "bytes\n",
              free_bytes, probed);
      free_bytes = probed;
      budget = static_cast<int64_t>(probed) - reserve_bytes;
    } else {
      budget = reported;
    }
    c->resident = !force_cache && budget > 0 &&
                  static_cast<size_t>(budget) >= resident_bytes;
  }
  int64_t total = all;
  int64_t n_pools = 0;
  if (!c->resident &&
      !planSlotCache(budget, num_nodes, num_experts, all, c->seg_bytes,
                     c->expert_bytes, &total, &n_pools)) {
    fprintf(stderr,
            "[QMoE offload] %lld bytes cannot hold a slot cache of %lld "
            "experts\n",
            (long long)std::max<int64_t>(budget, 0), (long long)num_experts);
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
  }
  c->pools.resize(n_pools);
  int64_t node = 0;
  for (int64_t p = 0; p < n_pools; ++p) {
    const int64_t nodes_in_pool =
        num_nodes / n_pools + (p < num_nodes % n_pools ? 1 : 0);
    for (int64_t i = 0; i < nodes_in_pool; ++i) {
      c->node_pool[node++] = static_cast<int>(p);
    }
    Pool &pool = c->pools[p];
    pool.slots = total / n_pools + (p < total % n_pools ? 1 : 0);
    size_t bytes = 0;
    for (int j = 0; j < kSegments; ++j) {
      bytes += alignUp(static_cast<size_t>(pool.slots * c->seg_bytes[j]));
    }
    if (hipMalloc(&pool.base, bytes) != hipSuccess) {
      fprintf(stderr, "[QMoE offload] pool alloc of %zu bytes failed\n", bytes);
      pool.base = nullptr;
      state->qmoe_expert_cache = c;
      destroyCache(state);
      return nullptr;
    }
    char *cursor = static_cast<char *>(pool.base);
    for (int j = 0; j < kSegments; ++j) {
      if (c->seg_bytes[j] > 0) {
        pool.seg[j] = cursor;
      }
      cursor += alignUp(static_cast<size_t>(pool.slots * c->seg_bytes[j]));
    }
    pool.owner.assign(pool.slots, -1);
    pool.stamp.assign(pool.slots, 0);
    pool.prev.assign(pool.slots, -1);
    pool.next.assign(pool.slots, -1);
    for (int32_t s = static_cast<int32_t>(pool.slots) - 1; s >= 0; --s) {
      pool.pushFront(s);
    }
  }

  const std::string io = hipdnn_ep::env_string("HIPDNN_EP_QMOE_EXPERT_IO");
  if (io == "direct") {
#ifdef _WIN32
    c->direct = true;
    c->node_files.resize(num_nodes);
    for (HANDLE &e : c->io_events) {
      e = CreateEventA(nullptr, TRUE, FALSE, nullptr);
      if (!e) {
        fprintf(stderr, "[QMoE offload] CreateEvent failed\n");
        state->qmoe_expert_cache = c;
        destroyCache(state);
        return nullptr;
      }
    }
#else
    fprintf(stderr, "[QMoE offload] HIPDNN_EP_QMOE_EXPERT_IO=direct needs "
                    "Windows\n");
    state->qmoe_expert_cache = c;
    destroyCache(state);
    return nullptr;
#endif
  } else if (!io.empty() && io != "mmap") {
    fprintf(stderr, "[QMoE offload] unknown HIPDNN_EP_QMOE_EXPERT_IO=%s\n",
            io.c_str());
    state->qmoe_expert_cache = c;
    destroyCache(state);
    return nullptr;
  }

  c->stats = hipdnn_ep::env_enabled("HIPDNN_EP_QMOE_EXPERT_STATS");
  if (c->stats) {
    fprintf(stderr,
            "[QMoE offload] mode=%s nodes=%lld experts=%lld "
            "expert_bytes=%lld slots=%lld of %lld pools=%lld io=%s "
            "free_bytes=%zu\n",
            c->resident ? "resident" : "cache", (long long)num_nodes,
            (long long)num_experts, (long long)c->expert_bytes,
            (long long)total, (long long)all, (long long)n_pools,
            c->direct ? "direct" : "mmap", free_bytes);
  }
  state->qmoe_expert_cache = c;
  state->qmoe_expert_cache_destroy = destroyCache;
  return c;
}

#ifdef _WIN32
HANDLE openDirect(Cache *c, void *view) {
  wchar_t device[MAX_PATH];
  const DWORD n =
      GetMappedFileNameW(GetCurrentProcess(), view, device, MAX_PATH);
  if (n == 0) {
    fprintf(stderr, "[QMoE offload] GetMappedFileName failed (%lu)\n",
            GetLastError());
    return nullptr;
  }
  const std::wstring path = L"\\\\?\\GLOBALROOT" + std::wstring(device, n);
  for (const auto &[p, h] : c->files) {
    if (p == path) {
      return h;
    }
  }
  HANDLE h = CreateFileW(
      path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
      FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    fprintf(stderr, "[QMoE offload] unbuffered open failed (%lu)\n",
            GetLastError());
    return nullptr;
  }
  c->files.push_back({path, h});
  return h;
}
#endif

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
        !state->disk_constants || !state->disk_constants[idx].data ||
        state->disk_constants[idx].size != c->seg_bytes[j] * c->num_experts) {
      return -1;
    }
    c->node_constants[node][j] = idx;
#ifdef _WIN32
    if (c->direct) {
      HANDLE h = openDirect(c, state->disk_constants[idx].view);
      if (!h) {
        return -1;
      }
      c->node_files[node][j] = h;
    }
#endif
  }
  if (c->resident) {
    size_t bytes = 0;
    for (int j = 0; j < kSegments; ++j) {
      bytes += alignUp(static_cast<size_t>(c->num_experts * c->seg_bytes[j]));
    }
    if (hipMalloc(&c->node_base[node], bytes) != hipSuccess) {
      c->node_base[node] = nullptr;
      fprintf(stderr, "[QMoE offload] expert alloc of %zu bytes failed\n",
              bytes);
      return -1;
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
        if (hipMemcpy(cursor, dc.data, table, hipMemcpyHostToDevice) !=
            hipSuccess) {
          fprintf(stderr, "[QMoE offload] expert upload failed\n");
          (void)hipFree(c->node_base[node]);
          c->node_base[node] = nullptr;
          return -1;
        }
      }
      cursor += alignUp(table);
    }
  }
  c->node_registered[node] = true;
  return 0;
}

void prefetch(RuntimeState *state, Cache *c, int64_t node) {
#ifdef _WIN32
  std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
  ranges.reserve(c->misses.size() * kSegments);
  for (const auto &[slot, expert] : c->misses) {
    for (int j = 0; j < kSegments; ++j) {
      if (c->seg_bytes[j] == 0) {
        continue;
      }
      const DiskConstant &dc =
          state->disk_constants[c->node_constants[node][j]];
      ranges.push_back({const_cast<uint8_t *>(dc.data) +
                            static_cast<size_t>(expert) * c->seg_bytes[j],
                        static_cast<SIZE_T>(c->seg_bytes[j])});
    }
  }
  PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
#else
  (void)state;
  (void)c;
  (void)node;
#endif
}

#ifdef _WIN32
// Unbuffered reads need sector-aligned offsets, sizes, and buffers, so each
// segment is read as the enclosing sector range and uploaded from its skew.
int loadDirect(RuntimeState *state, Cache *c, int64_t node, Pool &pool,
               hipStream_t stream, PhaseStats &phase) {
  struct Piece {
    HANDLE file;
    uint64_t offset;
    DWORD bytes;
    size_t staging;
    size_t skew;
    char *dst;
    size_t len;
  };
  std::vector<Piece> pieces;
  size_t need = 0;
  for (const auto &[slot, expert] : c->misses) {
    for (int j = 0; j < kSegments; ++j) {
      const size_t sb = static_cast<size_t>(c->seg_bytes[j]);
      if (sb == 0) {
        continue;
      }
      const DiskConstant &dc =
          state->disk_constants[c->node_constants[node][j]];
      const uint64_t off =
          static_cast<uint64_t>(dc.data -
                                static_cast<const uint8_t *>(dc.view)) +
          static_cast<uint64_t>(expert) * sb;
      const uint64_t lo = off & ~static_cast<uint64_t>(kSector - 1);
      const size_t bytes = static_cast<size_t>(
          (off + sb - lo + kSector - 1) & ~static_cast<uint64_t>(kSector - 1));
      pieces.push_back({c->node_files[node][j], lo, static_cast<DWORD>(bytes),
                        need, static_cast<size_t>(off - lo),
                        pool.seg[j] + static_cast<size_t>(slot) * sb, sb});
      need += bytes;
    }
  }
  if (growPinned(reinterpret_cast<void **>(&c->staging), &c->staging_cap,
                 need) != 0 ||
      reinterpret_cast<uintptr_t>(c->staging) % kSector != 0) {
    fprintf(stderr,
            "[QMoE offload] sector-aligned staging of %zu bytes "
            "failed\n",
            need);
    return -1;
  }

  auto t = std::chrono::steady_clock::now();
  OVERLAPPED ov[kDirectQueueDepth];
  bool ok = true;
  for (size_t i = 0; ok && i < pieces.size(); i += kDirectQueueDepth) {
    const size_t n = std::min<size_t>(kDirectQueueDepth, pieces.size() - i);
    size_t issued = 0;
    for (; issued < n; ++issued) {
      const Piece &p = pieces[i + issued];
      ov[issued] = {};
      ov[issued].Offset = static_cast<DWORD>(p.offset);
      ov[issued].OffsetHigh = static_cast<DWORD>(p.offset >> 32);
      ov[issued].hEvent = c->io_events[issued];
      if (!ReadFile(p.file, c->staging + p.staging, p.bytes, nullptr,
                    &ov[issued]) &&
          GetLastError() != ERROR_IO_PENDING) {
        ok = false;
        break;
      }
    }
    for (size_t q = 0; q < issued; ++q) {
      const Piece &p = pieces[i + q];
      DWORD got = 0;
      if (!GetOverlappedResult(p.file, &ov[q], &got, TRUE) ||
          got < p.skew + p.len) {
        ok = false;
      }
    }
  }
  phase.t_read += secondsSince(t);
  if (!ok) {
    fprintf(stderr, "[QMoE offload] unbuffered expert read failed (%lu)\n",
            GetLastError());
    return -1;
  }

  t = std::chrono::steady_clock::now();
  for (const Piece &p : pieces) {
    if (hipMemcpyAsync(p.dst, c->staging + p.staging + p.skew, p.len,
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
      fprintf(stderr, "[QMoE offload] expert upload failed\n");
      return -1;
    }
  }
  phase.t_h2d += secondsSince(t);
  return 0;
}
#else
int loadDirect(RuntimeState *, Cache *, int64_t, Pool &, hipStream_t,
               PhaseStats &) {
  return -1;
}
#endif

int loadMmap(RuntimeState *state, Cache *c, int64_t node, Pool &pool,
             hipStream_t stream, PhaseStats &phase) {
  const size_t nm = c->misses.size();
  auto t = std::chrono::steady_clock::now();
  size_t seg_off[kSegments] = {};
  size_t need = 0;
  for (int j = 0; j < kSegments; ++j) {
    seg_off[j] = need;
    need += alignUp(nm * static_cast<size_t>(c->seg_bytes[j]));
  }
  if (growPinned(reinterpret_cast<void **>(&c->staging), &c->staging_cap,
                 need) != 0) {
    fprintf(stderr, "[QMoE offload] staging alloc of %zu bytes failed\n", need);
    return -1;
  }
  prefetch(state, c, node);
  for (int j = 0; j < kSegments; ++j) {
    const size_t sb = static_cast<size_t>(c->seg_bytes[j]);
    if (sb == 0) {
      continue;
    }
    const uint8_t *src = state->disk_constants[c->node_constants[node][j]].data;
    for (size_t m = 0; m < nm; ++m) {
      memcpy(c->staging + seg_off[j] + m * sb,
             src + static_cast<size_t>(c->misses[m].second) * sb, sb);
    }
  }
  phase.t_read += secondsSince(t);

  t = std::chrono::steady_clock::now();
  for (size_t m = 0; m < nm;) {
    size_t run = 1;
    while (m + run < nm && c->misses[m + run].first ==
                               c->misses[m].first + static_cast<int32_t>(run)) {
      ++run;
    }
    for (int j = 0; j < kSegments; ++j) {
      const size_t sb = static_cast<size_t>(c->seg_bytes[j]);
      if (sb == 0) {
        continue;
      }
      if (hipMemcpyAsync(pool.seg[j] +
                             static_cast<size_t>(c->misses[m].first) * sb,
                         c->staging + seg_off[j] + m * sb, run * sb,
                         hipMemcpyHostToDevice, stream) != hipSuccess) {
        fprintf(stderr, "[QMoE offload] expert upload failed\n");
        return -1;
      }
    }
    m += run;
  }
  phase.t_h2d += secondsSince(t);
  return 0;
}
int prepare(void *ctx_ptr, void *d_expert_indices, void *d_order_ids,
            int64_t num_tokens, int64_t k, const void *pools_out[6]) {
  auto *ctx = static_cast<PrepareCtx *>(ctx_ptr);
  RuntimeState *state = ctx->state;
  Cache *c = ctx->cache;
  const int64_t node = ctx->node;
  Pool &pool = c->pools[c->node_pool[node]];
  hipStream_t stream = state->stream;
  const int64_t routes = num_tokens * k;
  const size_t idx_bytes = static_cast<size_t>(routes) * sizeof(int32_t);
  PhaseStats &phase = num_tokens == 1 ? c->decode : c->prefill;

  auto t = std::chrono::steady_clock::now();
  if (growPinned(reinterpret_cast<void **>(&c->host_idx), &c->host_idx_cap,
                 idx_bytes) != 0 ||
      hipMemcpyAsync(c->host_idx, d_expert_indices, idx_bytes,
                     hipMemcpyDeviceToHost, stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] expert index readback failed\n");
    return -1;
  }
  phase.t_wait += secondsSince(t);

  t = std::chrono::steady_clock::now();
  const uint64_t call = ++c->call;
  ++phase.calls;
  c->misses.clear();
  const int64_t E = c->num_experts;
  for (int64_t r = 0; r < routes; ++r) {
    const int32_t e = c->host_idx[r];
    if (e < 0 || e >= E) {
      if (e >= E) {
        c->host_idx[r] = INT32_MAX;
      }
      continue;
    }
    const int64_t key = node * E + e;
    int32_t s = c->key_slot[key];
    if (s >= 0) {
      if (pool.stamp[s] != call) {
        ++phase.hits;
        pool.stamp[s] = call;
      }
    } else {
      s = pool.tail;
      while (pool.stamp[s] == call) {
        s = pool.prev[s];
      }
      if (pool.owner[s] >= 0) {
        c->key_slot[pool.owner[s]] = -1;
      }
      pool.owner[s] = key;
      pool.stamp[s] = call;
      c->key_slot[key] = s;
      c->misses.push_back({s, e});
      ++phase.misses;
    }
    pool.unlink(s);
    pool.pushFront(s);
    c->host_idx[r] = s;
  }
  phase.t_lookup += secondsSince(t);

  if (!c->misses.empty()) {
    const int rc = c->direct ? loadDirect(state, c, node, pool, stream, phase)
                             : loadMmap(state, c, node, pool, stream, phase);
    if (rc != 0) {
      return -1;
    }
  }

  if ((d_order_ids &&
       hipMemcpyAsync(d_order_ids, d_expert_indices, idx_bytes,
                      hipMemcpyDeviceToDevice, stream) != hipSuccess) ||
      hipMemcpyAsync(d_expert_indices, c->host_idx, idx_bytes,
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] slot index upload failed\n");
    return -1;
  }
  for (int j = 0; j < kSegments; ++j) {
    pools_out[j] = pool.seg[j];
  }
  return 0;
}

} // namespace

int wrap_qmoe_offload(RuntimeState *state, const void *input,
                      const void *router_probs, const void *router_weights,
                      int64_t fc1_weights, int64_t fc1_scales, int64_t fc1_bias,
                      int64_t fc2_weights, int64_t fc2_scales, int64_t fc2_bias,
                      const void *fc3_weights, const void *fc3_scales,
                      const void *fc3_bias, const void *fc1_zero_points,
                      const void *fc2_zero_points, const void *fc3_zero_points,
                      void *output, int64_t num_tokens, int64_t hidden_size,
                      int64_t inter_size, int64_t num_experts, int64_t k,
                      int64_t expert_weight_bits, int64_t block_size,
                      int64_t swiglu_fusion, int64_t activation_type,
                      float activation_alpha, float activation_beta,
                      float swiglu_limit, int64_t normalize_routing_weights,
                      int64_t elem_size, const void *correction_bias,
                      int64_t routing_type, float routed_scaling_factor,
                      float routing_norm_eps, int64_t node, int64_t num_nodes) {
  if (!state || num_experts <= 0 || num_nodes <= 0 || !state->disk_constants) {
    fprintf(stderr, "wrap_qmoe_offload: invalid arguments\n");
    return -1;
  }
  const int64_t constants[kSegments] = {fc1_weights, fc1_scales, fc1_bias,
                                        fc2_weights, fc2_scales, fc2_bias};
  if (state->qmoe_expert_cache_failed) {
    return -1;
  }
  auto *c = static_cast<Cache *>(state->qmoe_expert_cache);
  if (!c) {
    c = createCache(state, constants, num_nodes, num_experts);
    if (!c) {
      state->qmoe_expert_cache_failed = true;
      return -1;
    }
  }
  if (c->num_nodes != num_nodes || c->num_experts != num_experts ||
      registerNode(state, c, node, constants) != 0) {
    fprintf(stderr,
            "wrap_qmoe_offload: node %lld does not match the expert cache "
            "layout\n",
            (long long)node);
    return -1;
  }
  if (c->resident) {
    const auto &seg = c->node_seg[node];
    return hipdnn_ep_qmoe_run(
        state, input, router_probs, router_weights, seg[0], seg[1], seg[2],
        seg[3], seg[4], seg[5], fc3_weights, fc3_scales, fc3_bias,
        fc1_zero_points, fc2_zero_points, fc3_zero_points, output, num_tokens,
        hidden_size, inter_size, num_experts, k, expert_weight_bits, block_size,
        swiglu_fusion, activation_type, activation_alpha, activation_beta,
        swiglu_limit, normalize_routing_weights, elem_size, correction_bias,
        routing_type, routed_scaling_factor, routing_norm_eps, nullptr);
  }
  PrepareCtx ctx{state, c, node};
  const QMoEExpertHook hook{c->pools[c->node_pool[node]].slots, prepare, &ctx};
  return hipdnn_ep_qmoe_run(
      state, input, router_probs, router_weights, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, fc3_weights, fc3_scales, fc3_bias,
      fc1_zero_points, fc2_zero_points, fc3_zero_points, output, num_tokens,
      hidden_size, inter_size, num_experts, k, expert_weight_bits, block_size,
      swiglu_fusion, activation_type, activation_alpha, activation_beta,
      swiglu_limit, normalize_routing_weights, elem_size, correction_bias,
      routing_type, routed_scaling_factor, routing_norm_eps, &hook);
}
