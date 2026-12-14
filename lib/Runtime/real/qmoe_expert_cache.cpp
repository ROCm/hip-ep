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
#include <cmath>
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
#endif

namespace {

constexpr int kSegments = 6;
// hip_qmoe_bucket_tokens_ragged keeps a num_experts-entry LDS histogram and
// rejects more than this many experts.
constexpr int64_t kMaxPoolSlots = 1024;
constexpr size_t kAlign = 256;
constexpr int64_t kReserveBytes = 1024ll << 20;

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

enum Phase { kDecode = 0, kPrefill = 1 };

// HIPDNN_EP_QMOE_EXPERT_STATS=1 totals, printed at session teardown. Host
// times are steady_clock; device times are hipEvent pairs read back after the
// next prepare's synchronize, so collecting them adds no synchronization.
struct PhaseStats {
  int64_t calls = 0;
  int64_t routes = 0;
  int64_t hits = 0;
  int64_t cold_misses = 0;     // first use of this expert in the session
  int64_t capacity_misses = 0; // resident before, evicted since
  int64_t miss_bytes = 0;
  double readback_ms = 0; // host wait for the routed ids
  double host_ms = 0;     // host work from the wait to the slot-id upload
  double read_ms = 0;     // mmap -> pinned staging copy, part of host_ms
  // Host time in the expert hipMemcpyAsync calls, part of host_ms. The
  // transfer itself runs on a copy engine that stream events do not bracket,
  // so it shows up as device idle inside the bubble instead.
  double h2d_ms = 0;
  double moe_ms = 0;    // device: slot ids uploaded -> op end
  double bubble_ms = 0; // device: ids copied to host -> slot-id upload
  int64_t bubble_calls = 0;
  // The same over calls without misses: no upload in the bubble, so what is
  // left after host work is the synchronize round trip alone.
  double hit_bubble_ms = 0;
  double hit_host_ms = 0;
  int64_t hit_calls = 0;
};

// Events of one slot-cache call. Calls alternate between two sets: a call
// records its d2h event before synchronizing and only then collects the
// previous call's set.
struct PendingEvents {
  bool valid = false;
  bool has_op_end = false;
  bool missed = false;
  Phase phase = kDecode;
  double host_ms = 0;
  hipEvent_t d2h = nullptr;    // routed ids copied to the host
  hipEvent_t resume = nullptr; // first enqueue after the host work
  hipEvent_t prep_end = nullptr;
  hipEvent_t op_end = nullptr;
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

  // HIPDNN_EP_QMOE_ROUTE_SUBST_TOL, 0 = exact routing.
  float subst_tol = 0.0f;
  uint16_t *host_logits = nullptr;
  size_t host_logits_cap = 0;
  uint16_t *host_weights = nullptr;
  size_t host_weights_cap = 0;
  std::vector<float> probs;
  int64_t subst_candidates = 0; // decode misses outside the top-1
  int64_t subst_swapped = 0;

  bool stats_on = false;
  PhaseStats stats[2];
  std::vector<bool> seen; // node * num_experts + expert
  PendingEvents events[2];
  int cur = 0;
  double read_ms = 0; // set by loadMmap for the current call
  double h2d_ms = 0;
  FILE *dump = nullptr;
  int64_t dump_seq = 0;

  PendingEvents &ev() { return events[cur]; }
};

double msSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

float eventMs(hipEvent_t a, hipEvent_t b) {
  float ms = 0;
  return hipEventElapsedTime(&ms, a, b) == hipSuccess ? ms : 0.0f;
}

void collectEvents(Cache *c, PendingEvents &ev) {
  if (!ev.valid) {
    return;
  }
  PhaseStats &s = c->stats[ev.phase];
  const float bubble = eventMs(ev.d2h, ev.resume);
  s.host_ms += ev.host_ms;
  s.bubble_ms += bubble;
  ++s.bubble_calls;
  if (!ev.missed) {
    s.hit_bubble_ms += bubble;
    s.hit_host_ms += ev.host_ms;
    ++s.hit_calls;
  }
  if (ev.has_op_end) {
    s.moe_ms += eventMs(ev.prep_end, ev.op_end);
  }
  ev.valid = false;
}

void recordResume(Cache *c, hipStream_t stream,
                  std::chrono::steady_clock::time_point woke) {
  PendingEvents &ev = c->ev();
  if (c->stats_on && !ev.valid) {
    ev.host_ms = msSince(woke);
    (void)hipEventRecord(ev.resume, stream);
    ev.valid = true;
  }
}

void printStats(const Cache *c) {
  static const char *const kNames[2] = {"decode", "prefill"};
  if (c->resident) {
    fprintf(stderr,
            "[QMoE offload] mode=resident nodes=%lld experts=%lld "
            "decode_calls=%lld prefill_calls=%lld\n",
            (long long)c->num_nodes, (long long)c->num_experts,
            (long long)c->stats[kDecode].calls,
            (long long)c->stats[kPrefill].calls);
    return;
  }
  int64_t slots = 0;
  for (const auto &p : c->pools) {
    slots += p.slots;
  }
  fprintf(stderr,
          "[QMoE offload] mode=slots nodes=%lld experts=%lld slots=%lld "
          "pools=%zu expert_bytes=%lld\n",
          (long long)c->num_nodes, (long long)c->num_experts, (long long)slots,
          c->pools.size(), (long long)c->expert_bytes);
  for (int p = 0; p < 2; ++p) {
    const PhaseStats &s = c->stats[p];
    if (s.calls == 0) {
      continue;
    }
    const int64_t misses = s.cold_misses + s.capacity_misses;
    const double miss_mb = static_cast<double>(s.miss_bytes) / (1 << 20);
    const double host_other = s.host_ms - s.read_ms - s.h2d_ms;
    // Device idle per call beyond host work: the expert transfer plus the
    // synchronize round trip. Over hit-only calls it is the round trip alone.
    const double idle_us =
        s.bubble_calls > 0
            ? 1e3 * std::max(0.0, s.bubble_ms - s.host_ms) / s.bubble_calls
            : 0.0;
    const double sync_us =
        s.hit_calls > 0
            ? 1e3 * std::max(0.0, s.hit_bubble_ms - s.hit_host_ms) / s.hit_calls
            : 0.0;
    fprintf(
        stderr,
        "[QMoE offload] phase=%s calls=%lld routes=%lld hit=%lld "
        "cold=%lld cap=%lld hit_rate=%.4f miss_mb=%.1f readback_ms=%.1f "
        "read_ms=%.1f read_mbps=%.0f host_other_ms=%.1f h2d_ms=%.1f "
        "moe_ms=%.1f bubble_ms=%.1f idle_us=%.1f sync_us=%.1f "
        "hit_calls=%lld\n",
        kNames[p], (long long)s.calls, (long long)s.routes, (long long)s.hits,
        (long long)s.cold_misses, (long long)s.capacity_misses,
        s.hits + misses > 0 ? static_cast<double>(s.hits) / (s.hits + misses)
                            : 0.0,
        miss_mb, s.readback_ms, s.read_ms,
        s.read_ms > 0 ? miss_mb / (s.read_ms / 1e3) : 0.0, host_other, s.h2d_ms,
        s.moe_ms, s.bubble_ms, idle_us, sync_us, (long long)s.hit_calls);
  }
  if (c->subst_tol > 0) {
    fprintf(stderr,
            "[QMoE offload] route_subst tol=%.3f candidates=%lld "
            "swapped=%lld\n",
            c->subst_tol, (long long)c->subst_candidates,
            (long long)c->subst_swapped);
  }
}

struct PrepareCtx {
  RuntimeState *state;
  Cache *cache;
  int64_t node;
  bool normalize;
};

void destroyCache(RuntimeState *state) {
  auto *c = static_cast<Cache *>(state->qmoe_expert_cache);
  if (!c) {
    return;
  }
  if (c->stats_on) {
    if (c->ev().valid) {
      (void)hipStreamSynchronize(state->stream);
      collectEvents(c, c->ev());
    }
    if (c->stats[kDecode].calls + c->stats[kPrefill].calls > 0) {
      printStats(c);
    }
  }
  for (PendingEvents &ev : c->events) {
    for (hipEvent_t e : {ev.d2h, ev.resume, ev.prep_end, ev.op_end}) {
      if (e) {
        (void)hipEventDestroy(e);
      }
    }
  }
  if (c->dump) {
    std::fclose(c->dump);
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
  for (void *p : {static_cast<void *>(c->host_logits),
                  static_cast<void *>(c->host_weights)}) {
    if (p) {
      (void)hipHostFree(p);
    }
  }
  if (c->staging) {
    (void)hipHostFree(c->staging);
  }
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
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  const bool mem_info_ok =
      hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess;
  if (!mem_info_ok) {
    fprintf(stderr, "[QMoE offload] hipMemGetInfo failed\n");
    free_bytes = 0;
    total_bytes = 0;
  }
  const size_t resident_bytes =
      bytesForSlots(num_experts, c->seg_bytes) * static_cast<size_t>(num_nodes);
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
  int64_t budget = reported;
  if (!mem_info_ok || free_bytes == 0 ||
      (!reported_resident && !reported_cache)) {
    const size_t upper =
        total_bytes > 0 ? total_bytes : static_cast<size_t>(16ull << 30);
    const size_t probed = probeContiguousDeviceBytes(upper);
    budget = static_cast<int64_t>(probed) - kReserveBytes;
  }
  c->resident = budget > 0 && static_cast<size_t>(budget) >= resident_bytes;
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

  c->stats_on = hipdnn_ep::env_enabled("HIPDNN_EP_QMOE_EXPERT_STATS");
  if (c->stats_on && !c->resident) {
    c->seen.assign(all, false);
    for (PendingEvents &ev : c->events) {
      for (hipEvent_t *e : {&ev.d2h, &ev.resume, &ev.prep_end, &ev.op_end}) {
        if (hipEventCreate(e) != hipSuccess) {
          *e = nullptr;
          c->stats_on = false;
        }
      }
    }
    if (!c->stats_on) {
      fprintf(stderr, "[QMoE offload] stats disabled: hipEventCreate failed\n");
    }
  }
  const std::string dump_path =
      hipdnn_ep::env_string("HIPDNN_EP_QMOE_ROUTING_DUMP");
  if (!dump_path.empty()) {
    if (c->resident) {
      fprintf(stderr, "[QMoE offload] routing dump needs the slot cache; every "
                      "expert is resident, nothing is dumped\n");
    } else if (!(c->dump = std::fopen(dump_path.c_str(), "wb"))) {
      fprintf(stderr, "[QMoE offload] routing dump fopen failed: %s\n",
              dump_path.c_str());
    }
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
    const std::string tol =
        hipdnn_ep::env_string("HIPDNN_EP_QMOE_ROUTE_SUBST_TOL");
    if (!tol.empty()) {
      c->subst_tol = std::clamp(std::strtof(tol.c_str(), nullptr), 0.0f, 1.0f);
      c->probs.assign(num_experts, 0.0f);
    }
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

  state->qmoe_expert_cache = c;
  state->qmoe_expert_cache_destroy = destroyCache;
  return c;
}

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

int loadMmap(RuntimeState *state, Cache *c, int64_t node, Pool &pool,
             hipStream_t stream) {
  const size_t nm = c->misses.size();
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
  const auto read_start = std::chrono::steady_clock::now();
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
  const auto h2d_start = std::chrono::steady_clock::now();
  if (c->stats_on) {
    c->read_ms =
        std::chrono::duration<double, std::milli>(h2d_start - read_start)
            .count();
  }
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
  if (c->stats_on) {
    c->h2d_ms = msSince(h2d_start);
  }
  return 0;
}

void dumpRoutes(Cache *c, int64_t node, int64_t num_tokens, int64_t k) {
  const int64_t routes = num_tokens * k;
  const int64_t header[5] = {c->dump_seq, node, num_tokens, k, c->num_experts};
  if (std::fwrite(header, sizeof(header), 1, c->dump) != 1 ||
      (routes > 0 &&
       std::fwrite(c->host_idx, sizeof(int32_t), static_cast<size_t>(routes),
                   c->dump) != static_cast<size_t>(routes))) {
    fprintf(stderr, "[QMoE offload] routing dump fwrite failed\n");
    std::fclose(c->dump);
    c->dump = nullptr;
    return;
  }
  ++c->dump_seq;
}

float halfToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t man = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0x1f) {
    bits = sign | 0x7f800000u | (man << 13);
  } else if (exp != 0) {
    bits = sign | ((exp + 112) << 23) | (man << 13);
  } else if (man == 0) {
    bits = sign;
  } else {
    int e = -1;
    do {
      ++e;
      man <<= 1;
    } while (!(man & 0x400u));
    bits = sign | ((112 - e) << 23) | ((man & 0x3ffu) << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// Round to nearest even; the weights are in [0, 1], so no overflow handling.
uint16_t floatToHalf(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 112;
  uint32_t man = bits & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10) {
      return sign;
    }
    man |= 0x800000u;
    const int shift = 14 - exp;
    uint32_t h = man >> shift;
    const uint32_t rem = man & ((1u << shift) - 1);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1u))) {
      ++h;
    }
    return static_cast<uint16_t>(sign | h);
  }
  uint32_t h = (static_cast<uint32_t>(exp) << 10) | (man >> 13);
  const uint32_t rem = man & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
    ++h;
  }
  return static_cast<uint16_t>(sign | h);
}

// Cache-aware routing for one decode token: each routed expert after the
// top-1 that would miss is swapped for the likeliest resident expert whose
// probability is within subst_tol of it. When anything changed, the k weights
// are recomputed as hip_qmoe_topk_routing does (softmax over all experts,
// optionally renormalized over the k) into host_weights. Returns whether
// anything changed.
bool substituteRoutes(Cache *c, int64_t node, int64_t k, bool normalize) {
  const int64_t E = c->num_experts;
  float *p = c->probs.data();
  float mx = -INFINITY;
  for (int64_t e = 0; e < E; ++e) {
    p[e] = halfToFloat(c->host_logits[e]);
    mx = std::max(mx, p[e]);
  }
  float sum = 0.0f;
  for (int64_t e = 0; e < E; ++e) {
    p[e] = std::exp(p[e] - mx);
    sum += p[e];
  }
  for (int64_t e = 0; e < E; ++e) {
    p[e] /= sum;
  }
  const int32_t *key_slot = c->key_slot.data() + node * E;
  int32_t *ids = c->host_idx;
  bool changed = false;
  for (int64_t r = 1; r < k; ++r) {
    const int32_t e = ids[r];
    if (e < 0 || e >= E || key_slot[e] >= 0) {
      continue;
    }
    ++c->subst_candidates;
    const float floor = (1.0f - c->subst_tol) * p[e];
    int32_t best = -1;
    float best_p = 0.0f;
    for (int32_t j = 0; j < E; ++j) {
      if (key_slot[j] < 0 || p[j] < floor || p[j] <= best_p) {
        continue;
      }
      bool routed = false;
      for (int64_t q = 0; q < k && !routed; ++q) {
        routed = ids[q] == j;
      }
      if (!routed) {
        best = j;
        best_p = p[j];
      }
    }
    if (best >= 0) {
      ids[r] = best;
      ++c->subst_swapped;
      changed = true;
    }
  }
  if (!changed) {
    return false;
  }
  float wsum = 0.0f;
  for (int64_t r = 0; r < k; ++r) {
    wsum += ids[r] >= 0 && ids[r] < E ? p[ids[r]] : 0.0f;
  }
  const float scale = normalize ? (wsum != 0.0f ? 1.0f / wsum : 0.0f) : 1.0f;
  for (int64_t r = 0; r < k; ++r) {
    const float w = ids[r] >= 0 && ids[r] < E ? p[ids[r]] * scale : 0.0f;
    c->host_weights[r] = floatToHalf(w);
  }
  return true;
}

int prepare(void *ctx_ptr, void *d_expert_indices, void *d_expert_weights,
            void *d_order_ids, const void *router_logits, int64_t num_tokens,
            int64_t k, const void *pools_out[6]) {
  auto *ctx = static_cast<PrepareCtx *>(ctx_ptr);
  RuntimeState *state = ctx->state;
  Cache *c = ctx->cache;
  const int64_t node = ctx->node;
  Pool &pool = c->pools[c->node_pool[node]];
  hipStream_t stream = state->stream;
  const int64_t routes = num_tokens * k;
  const size_t idx_bytes = static_cast<size_t>(routes) * sizeof(int32_t);

  if (growPinned(reinterpret_cast<void **>(&c->host_idx), &c->host_idx_cap,
                 idx_bytes) != 0 ||
      hipMemcpyAsync(c->host_idx, d_expert_indices, idx_bytes,
                     hipMemcpyDeviceToHost, stream) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] expert index readback failed\n");
    return -1;
  }
  // d_order_ids would keep the unswapped ids, so only the fused decode path
  // (which passes none) is eligible.
  const bool subst = c->subst_tol > 0 && num_tokens == 1 && router_logits &&
                     d_expert_weights && !d_order_ids;
  if (subst) {
    const size_t logit_bytes =
        static_cast<size_t>(c->num_experts) * sizeof(uint16_t);
    if (growPinned(reinterpret_cast<void **>(&c->host_logits),
                   &c->host_logits_cap, logit_bytes) != 0 ||
        growPinned(reinterpret_cast<void **>(&c->host_weights),
                   &c->host_weights_cap,
                   static_cast<size_t>(k) * sizeof(uint16_t)) != 0 ||
        hipMemcpyAsync(c->host_logits, router_logits, logit_bytes,
                       hipMemcpyDeviceToHost, stream) != hipSuccess) {
      fprintf(stderr, "[QMoE offload] router logit readback failed\n");
      return -1;
    }
  }
  const bool stats = c->stats_on;
  if (stats) {
    c->cur ^= 1;
    (void)hipEventRecord(c->ev().d2h, stream);
  }
  const auto wait_start = std::chrono::steady_clock::now();
  if (hipStreamSynchronize(stream) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] expert index readback failed\n");
    return -1;
  }
  const auto woke = std::chrono::steady_clock::now();
  PhaseStats &st = c->stats[num_tokens == 1 ? kDecode : kPrefill];
  if (stats) {
    collectEvents(c, c->events[c->cur ^ 1]);
    PendingEvents &ev = c->ev();
    ev.valid = false;
    ev.phase = num_tokens == 1 ? kDecode : kPrefill;
    ev.has_op_end = false;
    c->read_ms = 0;
    c->h2d_ms = 0;
    st.readback_ms +=
        std::chrono::duration<double, std::milli>(woke - wait_start).count();
    ++st.calls;
    st.routes += routes;
  }
  if (c->dump) {
    dumpRoutes(c, node, num_tokens, k);
  }

  const bool reweighted = subst && substituteRoutes(c, node, k, ctx->normalize);

  const uint64_t call = ++c->call;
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
      if (stats && pool.stamp[s] != call) {
        ++st.hits;
      }
      pool.stamp[s] = call;
    } else {
      if (stats) {
        if (c->seen[key]) {
          ++st.capacity_misses;
        } else {
          ++st.cold_misses;
          c->seen[key] = true;
        }
      }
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
    }
    pool.unlink(s);
    pool.pushFront(s);
    c->host_idx[r] = s;
  }

  if (!c->misses.empty() && loadMmap(state, c, node, pool, stream) != 0) {
    return -1;
  }
  if (stats) {
    st.miss_bytes += static_cast<int64_t>(c->misses.size()) * c->expert_bytes;
    st.read_ms += c->read_ms;
    st.h2d_ms += c->h2d_ms;
    c->ev().missed = !c->misses.empty();
    recordResume(c, stream, woke);
  }

  if ((d_order_ids &&
       hipMemcpyAsync(d_order_ids, d_expert_indices, idx_bytes,
                      hipMemcpyDeviceToDevice, stream) != hipSuccess) ||
      hipMemcpyAsync(d_expert_indices, c->host_idx, idx_bytes,
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] slot index upload failed\n");
    return -1;
  }
  if (reweighted &&
      hipMemcpyAsync(d_expert_weights, c->host_weights,
                     static_cast<size_t>(k) * sizeof(uint16_t),
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] routing weight upload failed\n");
    return -1;
  }
  if (stats) {
    (void)hipEventRecord(c->ev().prep_end, stream);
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
    state->qmoe_expert_cache_failed = true;
    return -1;
  }
  if (c->resident) {
    if (c->stats_on) {
      ++c->stats[num_tokens == 1 ? kDecode : kPrefill].calls;
    }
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
  PrepareCtx ctx{state, c, node, normalize_routing_weights != 0};
  const QMoEExpertHook hook{c->pools[c->node_pool[node]].slots, prepare, &ctx};
  const int rc = hipdnn_ep_qmoe_run(
      state, input, router_probs, router_weights, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, fc3_weights, fc3_scales, fc3_bias,
      fc1_zero_points, fc2_zero_points, fc3_zero_points, output, num_tokens,
      hidden_size, inter_size, num_experts, k, expert_weight_bits, block_size,
      swiglu_fusion, activation_type, activation_alpha, activation_beta,
      swiglu_limit, normalize_routing_weights, elem_size, correction_bias,
      routing_type, routed_scaling_factor, routing_norm_eps, &hook);
  PendingEvents &ev = c->ev();
  if (rc == 0 && c->stats_on && ev.valid && !ev.has_op_end) {
    (void)hipEventRecord(ev.op_end, state->stream);
    ev.has_op_end = true;
  }
  return rc;
}
