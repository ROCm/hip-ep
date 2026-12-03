/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "qmoe_expert_cache.h"
#include "qmoe_reuse_table.h"

#include "../hipdnn_ep_runtime.h"
#include "../runtime_state_internal.h"
#include "hip/env.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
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

extern "C" uint64_t hipdnn_ep_get_qmoe_request(void);

namespace {

constexpr int kSegments = 6;
// hip_qmoe_bucket_tokens_ragged keeps a num_experts-entry LDS histogram and
// rejects more than this many experts.
constexpr int64_t kMaxPoolSlots = 1024;
constexpr size_t kAlign = 256;
constexpr int64_t kReserveBytes = 1024ll << 20;
constexpr size_t kUploadChunk = 64u << 20;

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
#endif
  return 0;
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
  int32_t vacant = 0;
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

  // Vacant slots stay at the LRU end so they are filled before eviction.
  void release(int32_t s) {
    owner[s] = -1;
    ++vacant;
    unlink(s);
    prev[s] = tail;
    next[s] = -1;
    if (tail >= 0) {
      next[tail] = s;
    } else {
      head = s;
    }
    tail = s;
  }
};

struct Cache;

struct PrepareCtx {
  RuntimeState *state;
  Cache *cache;
  int64_t node;
};

enum class ExpertPolicy { Lru, GroupedLru, Reuse };

constexpr size_t kReuseWindow = 16;
constexpr std::array<uint64_t, 7> kAgeBins{1, 2, 3, 5, 9, 17, 33};
constexpr std::array<uint64_t, 6> kIntervalBins{2, 3, 5, 9, 17, 33};
constexpr size_t kFrequencyLevels = 8;
static_assert(std::size(hipdnn_ep::kQmoeReuseRanks) ==
              (kAgeBins.size() + 1) * kFrequencyLevels *
                  (kIntervalBins.size() + 1));

struct ReuseExpert {
  uint64_t last = 0;
  uint8_t count = 0;
  uint8_t interval_bucket = kIntervalBins.size();
};

struct ReuseLayer {
  uint64_t step = 0;
  std::array<std::vector<int32_t>, kReuseWindow> window;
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
  uint64_t call = 0;
  ExpertPolicy policy = ExpertPolicy::Lru;
  uint64_t reuse_epoch = 0;
  std::vector<ReuseLayer> reuse_layers;
  std::vector<ReuseExpert> reuse_experts;
  std::vector<uint64_t> demand_stamp;
  std::vector<int32_t> demand;
  std::vector<int32_t> ranked_victims;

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
  std::vector<std::pair<const char *, std::FILE *>> files;
};

void observeReuse(Cache &c, int64_t node) {
  ReuseLayer &layer = c.reuse_layers[node];
  ReuseExpert *row = c.reuse_experts.data() + node * c.num_experts;
  auto &previous = layer.window[layer.step % kReuseWindow];
  ++layer.step;
  for (int32_t expert : previous)
    --row[expert].count;
  for (int32_t expert : c.demand) {
    auto &history = row[expert];
    if (history.last != 0) {
      const auto interval = layer.step - history.last;
      history.interval_bucket =
          std::upper_bound(kIntervalBins.begin(), kIntervalBins.end(),
                           interval) -
          kIntervalBins.begin();
    }
    history.last = layer.step;
    ++history.count;
  }
  previous.assign(c.demand.begin(), c.demand.end());
}

void rankVictims(Cache &c, const Pool &pool, int32_t count, uint64_t call) {
  c.ranked_victims.clear();
  if (count <= 0)
    return;

  // Walk oldest first. Each rank bucket therefore already has the LRU tie
  // order. Ranking once handles all misses in this callback.
  std::array<int32_t, hipdnn_ep::kQmoeReuseRankCount> first, last;
  first.fill(-1);
  std::array<int32_t, kMaxPoolSlots> next;
  for (int32_t slot = pool.tail; slot >= 0; slot = pool.prev[slot]) {
    const int64_t key = pool.owner[slot];
    if (pool.stamp[slot] == call || key < 0)
      continue;
    const auto &history = c.reuse_experts[key];
    const uint64_t step = c.reuse_layers[key / c.num_experts].step;
    const size_t age = history.last == 0
                           ? kAgeBins.size()
                           : std::upper_bound(kAgeBins.begin(), kAgeBins.end(),
                                              step - history.last) -
                                 kAgeBins.begin();
    const size_t frequency =
        std::min<size_t>(history.count, kFrequencyLevels - 1);
    const size_t feature =
        (age * kFrequencyLevels + frequency) * (kIntervalBins.size() + 1) +
        history.interval_bucket;
    const size_t rank = hipdnn_ep::kQmoeReuseRanks[feature];
    if (first[rank] < 0)
      first[rank] = slot;
    else
      next[last[rank]] = slot;
    last[rank] = slot;
    next[slot] = -1;
  }
  for (const int32_t oldest : first) {
    for (int32_t slot = oldest; slot >= 0; slot = next[slot]) {
      c.ranked_victims.push_back(slot);
      if (--count == 0)
        return;
    }
  }
}

void destroyCache(RuntimeState *state) {
  auto *c = static_cast<Cache *>(state->qmoe_expert_cache);
  if (!c) {
    return;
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
  for (auto &file : c->files) {
    std::fclose(file.second);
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

// Reads bytes [offset, offset + bytes) of a disk constant's file into dst.
// Expert tables are read with fread rather than through the mapped view so the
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
                   int64_t num_nodes, int64_t num_experts) {
  auto *c = new Cache();
  c->num_nodes = num_nodes;
  c->num_experts = num_experts;
  const auto policy = hipdnn_ep::env_string("HIPDNN_EP_QMOE_EXPERT_POLICY");
  if (policy == "grouped_lru") {
    c->policy = ExpertPolicy::GroupedLru;
  } else if (policy == "reuse") {
    c->policy = ExpertPolicy::Reuse;
  } else if (!policy.empty() && policy != "lru") {
    fprintf(stderr, "[QMoE offload] unsupported expert policy '%s'\n",
            policy.c_str());
    delete c;
    return nullptr;
  }
  const auto cache_mb = hipdnn_ep::env_string("HIPDNN_EP_QMOE_EXPERT_CACHE_MB");
  int64_t forced_budget = 0;
  if (!cache_mb.empty()) {
    const auto end = cache_mb.data() + cache_mb.size();
    const auto parsed = std::from_chars(cache_mb.data(), end, forced_budget);
    if (parsed.ec != std::errc{} || parsed.ptr != end || forced_budget <= 0 ||
        forced_budget > (std::numeric_limits<int64_t>::max() >> 20)) {
      fprintf(stderr, "[QMoE offload] invalid expert cache size '%s'\n",
              cache_mb.c_str());
      delete c;
      return nullptr;
    }
    forced_budget <<= 20;
  }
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
  const size_t resident_bytes =
      bytesForSlots(num_experts, c->seg_bytes) * static_cast<size_t>(num_nodes);
  const int64_t host_budget = optionBytes(state, "qmoe_expert_host_budget_mb");
  int64_t budget = optionBytes(state, "qmoe_expert_gpu_budget_mb");
  if (forced_budget > 0) {
    budget = budget > 0 ? std::min(budget, forced_budget) : forced_budget;
  }
  bool probed_budget = false;
  if (budget <= 0) {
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
      const size_t physical = host_budget > 0 ? static_cast<size_t>(host_budget)
                                              : physicalMemoryBytes();
      if (physical > static_cast<size_t>(kReserveBytes)) {
        upper = std::min(upper, physical - static_cast<size_t>(kReserveBytes));
      }
      const size_t probed = probeContiguousDeviceBytes(upper);
      budget = static_cast<int64_t>(probed) - kReserveBytes;
      probed_budget = true;
    }
  }
  // On an iGPU, device allocations come out of host memory.
  if (host_budget > 0) {
    budget = std::min(budget, host_budget - kReserveBytes);
  }
  // A probed budget can exceed what an iGPU carve-out backs, so it only sizes
  // a slot cache and never selects resident tables.
  c->resident = !forced_budget && !probed_budget && budget > 0 &&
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
    if (c->policy != ExpertPolicy::Lru) {
      c->demand_stamp.assign(num_experts, 0);
      c->demand.reserve(num_experts);
    }
    if (c->policy == ExpertPolicy::Reuse) {
      c->reuse_experts.resize(all);
      c->reuse_layers.resize(num_nodes);
      c->ranked_victims.reserve(num_experts);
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
    pool.vacant = static_cast<int32_t>(pool.slots);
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
  if (!c->resident) {
    // Unconditional: decode through the slot cache is much slower than with
    // resident experts, and nothing else tells the user which one ran.
    fprintf(stderr,
            "[QMoE offload] warning: expert tables need %zu bytes but %lld "
            "bytes are available; serving %lld experts from %lld slots in "
            "%lld pools\n",
            resident_bytes, (long long)std::max<int64_t>(budget, 0),
            (long long)all, (long long)total, (long long)n_pools);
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
        const size_t chunk = std::min(table, kUploadChunk);
        if (growPinned(reinterpret_cast<void **>(&c->staging), &c->staging_cap,
                       chunk) != 0) {
          fprintf(stderr, "[QMoE offload] staging alloc of %zu bytes failed\n",
                  chunk);
          (void)hipFree(c->node_base[node]);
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
            (void)hipFree(c->node_base[node]);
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

int loadBatch(RuntimeState *state, Cache *c, int64_t node, Pool &pool,
              hipStream_t stream, const std::pair<int32_t, int32_t> *misses,
              size_t nm) {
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
  for (int j = 0; j < kSegments; ++j) {
    const size_t sb = static_cast<size_t>(c->seg_bytes[j]);
    if (sb == 0) {
      continue;
    }
    const DiskConstant &dc = state->disk_constants[c->node_constants[node][j]];
    for (size_t m = 0; m < nm;) {
      size_t run = 1;
      while (m + run < nm && misses[m + run].second ==
                                 misses[m].second + static_cast<int32_t>(run)) {
        ++run;
      }
      if (readTable(c, dc, static_cast<int64_t>(misses[m].second) * sb,
                    c->staging + seg_off[j] + m * sb, run * sb) != 0) {
        return -1;
      }
      m += run;
    }
  }
  for (size_t m = 0; m < nm;) {
    size_t run = 1;
    while (m + run < nm && misses[m + run].first ==
                               misses[m].first + static_cast<int32_t>(run)) {
      ++run;
    }
    for (int j = 0; j < kSegments; ++j) {
      const size_t sb = static_cast<size_t>(c->seg_bytes[j]);
      if (sb == 0) {
        continue;
      }
      if (hipMemcpyAsync(pool.seg[j] +
                             static_cast<size_t>(misses[m].first) * sb,
                         c->staging + seg_off[j] + m * sb, run * sb,
                         hipMemcpyHostToDevice, stream) != hipSuccess) {
        fprintf(stderr, "[QMoE offload] expert upload failed\n");
        return -1;
      }
    }
    m += run;
  }
  return 0;
}

int loadMisses(RuntimeState *state, Cache *c, int64_t node, Pool &pool,
               hipStream_t stream) {
  // Expert order makes adjacent misses one contiguous read per segment.
  std::sort(c->misses.begin(), c->misses.end(),
            [](const auto &a, const auto &b) { return a.second < b.second; });
  const size_t nm = c->misses.size();
  const size_t batch =
      std::max<size_t>(1, kUploadChunk / static_cast<size_t>(c->expert_bytes));
  for (size_t first = 0; first < nm; first += batch) {
    // The previous batch's uploads still read the staging buffer.
    if (first > 0 && hipStreamSynchronize(stream) != hipSuccess) {
      fprintf(stderr, "[QMoE offload] expert upload failed\n");
      return -1;
    }
    if (loadBatch(state, c, node, pool, stream, c->misses.data() + first,
                  std::min(batch, nm - first)) != 0) {
      return -1;
    }
  }
  return 0;
}

int prepareSlots(PrepareCtx *ctx, void *d_expert_indices, void *d_order_ids,
                 int64_t num_tokens, int64_t k, const void *pools_out[6]) {
  RuntimeState *state = ctx->state;
  Cache *c = ctx->cache;
  const int64_t node = ctx->node;
  Pool &pool = c->pools[c->node_pool[node]];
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

  const uint64_t call = ++c->call;
  const int64_t E = c->num_experts;
  const uint64_t request =
      c->policy == ExpertPolicy::Lru ? 0 : hipdnn_ep_get_qmoe_request();
  const uint64_t epoch = request >> 1;
  const bool grouped = epoch != 0;
  const bool score =
      grouped && (request & 1) && c->policy == ExpertPolicy::Reuse;
  size_t victim_index = 0;
  if (grouped) {
    const int64_t base = node * E;
    c->demand.clear();
    int32_t missing = 0;
    for (int64_t r = 0; r < routes; ++r) {
      const int32_t e = c->host_idx[r];
      if (e < 0 || e >= E || c->demand_stamp[e] == call)
        continue;
      c->demand_stamp[e] = call;
      c->demand.push_back(e);
      const int32_t slot = c->key_slot[base + e];
      if (slot < 0) {
        ++missing;
      } else {
        pool.stamp[slot] = call;
      }
    }
    if (score) {
      if (c->reuse_epoch != epoch) {
        c->reuse_epoch = epoch;
        std::fill(c->reuse_experts.begin(), c->reuse_experts.end(),
                  ReuseExpert{});
        for (auto &layer : c->reuse_layers) {
          layer.step = 0;
          for (auto &step : layer.window)
            step.clear();
        }
      }
      observeReuse(*c, node);
      rankVictims(*c, pool, missing - pool.vacant, call);
    }
  }

  for (int64_t r = 0; r < routes; ++r) {
    const int32_t e = c->host_idx[r];
    if (e < 0 || e >= E) {
      c->host_idx[r] = INT32_MAX;
      continue;
    }
    const int64_t key = node * E + e;
    int32_t s = c->key_slot[key];
    if (s >= 0) {
      pool.stamp[s] = call;
    } else {
      if (score && pool.vacant == 0) {
        s = victim_index < c->ranked_victims.size()
                ? c->ranked_victims[victim_index++]
                : -1;
      } else {
        s = pool.tail;
        while (s >= 0 && pool.stamp[s] == call) {
          s = pool.prev[s];
        }
      }
      if (s < 0) {
        fprintf(stderr, "[QMoE offload] no free slot for node %lld\n",
                (long long)node);
        return -1;
      }
      if (pool.owner[s] >= 0) {
        c->key_slot[pool.owner[s]] = -1;
      } else {
        --pool.vacant;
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
  for (int j = 0; j < kSegments; ++j) {
    pools_out[j] = pool.seg[j];
  }
  return 0;
}

// A failed prepare can leave its misses owning slots whose rows were never
// written, so they are released; only this call fails.
int prepare(void *ctx_ptr, void *d_expert_indices, void *d_order_ids,
            int64_t num_tokens, int64_t k, const void *pools_out[6]) {
  auto *ctx = static_cast<PrepareCtx *>(ctx_ptr);
  const int rc = prepareSlots(ctx, d_expert_indices, d_order_ids, num_tokens, k,
                              pools_out);
  if (rc != 0) {
    Cache *c = ctx->cache;
    Pool &pool = c->pools[c->node_pool[ctx->node]];
    for (const auto &[slot, expert] : c->misses) {
      c->key_slot[ctx->node * c->num_experts + expert] = -1;
      pool.release(slot);
    }
    c->misses.clear();
  }
  return rc;
}

} // namespace

int qmoe_expert_cache_bind(RuntimeState *state,
                           const hipdnn_qmoe_offload_t *offload,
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
    c = createCache(state, offload->constants, num_nodes, num_experts);
    if (!c) {
      state->qmoe_expert_cache_failed = true;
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
  if (c->num_nodes != num_nodes || c->num_experts != num_experts ||
      registerNode(state, c, node, offload->constants) != 0) {
    fprintf(stderr,
            "wrap_qmoe: node %lld does not match the expert cache layout\n",
            (long long)node);
    state->qmoe_expert_cache_failed = true;
    return -1;
  }
  for (int j = 0; j < kSegments; ++j) {
    tables[j] = c->resident ? c->node_seg[node][j] : nullptr;
  }
  *hook = c->resident ? nullptr : &c->node_hook[node];
  return 0;
}
