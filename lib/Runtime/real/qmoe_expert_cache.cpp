/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "qmoe_expert_cache.h"

#include "../hipdnn_ep_runtime.h"
#include "../runtime_state_internal.h"
#include "hip/env.h"
#include "hip_custom_kernels.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstring>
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

// These functions receive host shape metadata from the compiled graph. They do
// no device readback. The cache decision is made once per runtime state.
extern "C" void hipdnn_ep_plan_graph_pool(RuntimeState *state, size_t domain,
                                          size_t bytes) {
  if (!state || state->qmoe_expert_cache)
    return;
  const bool exists = domain < static_cast<size_t>(state->num_pool_domains);
  state->pending_prefill_pool_bytes = hipdnn_ep_pending_device_bytes(
      state, exists ? state->pool_base[domain] : nullptr,
      exists ? state->pool_size[domain] : 0, bytes, false);
}

extern "C" void hipdnn_ep_plan_attention_workspace(
    RuntimeState *state, int64_t batch, int64_t chunk, int64_t heads,
    int64_t kv_heads, int64_t head_size, int64_t selected, int64_t prologue) {
  if (!state || state->qmoe_expert_cache || batch <= 0 || chunk <= 0)
    return;
  const size_t bytes = hip_dynamic_sparse_attention_workspace_size(
      batch, chunk, heads, kv_heads, head_size, selected, prologue != 0);
  state->prefill_workspace_bytes =
      std::max(state->prefill_workspace_bytes, bytes);
}

extern "C" void
hipdnn_ep_plan_indexer_workspace(RuntimeState *state, int64_t batch,
                                 int64_t chunk, int64_t capacity, int64_t heads,
                                 int64_t head_size, int64_t ratio) {
  if (!state || state->qmoe_expert_cache || batch <= 0 || chunk <= 0 ||
      capacity < 0 || heads <= 0 || ratio <= 0)
    return;
  // The indexer tiles its workspace to a byte budget. Rounding down the
  // number of tile rows makes its size non-monotonic in past length.
  // Visit full chunks that fit in this invocation's KV allocation. A later
  // request with a larger chunk or cache still uses normal grow-on-demand.
  const int64_t last = std::max<int64_t>(capacity - chunk, 0);
  // With one query row the tile height is fixed and sizes grow monotonically.
  for (int64_t past = chunk == 1 ? last : 0;;) {
    size_t bytes = hip_sparse_attention_indexer_workspace_size(
        batch, chunk, past, heads, head_size, ratio);
    state->prefill_workspace_bytes =
        std::max(state->prefill_workspace_bytes, bytes);
    if (past == last)
      break;
    past += std::min(chunk, last - past);
  }
}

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
size_t probeContiguousDeviceBytes(RuntimeState *state, size_t upper) {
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
    if (traced_device_alloc(state, "expert_probe", &ptr, mid) == hipSuccess) {
      (void)traced_device_free(state, ptr);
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
                   int64_t expert_bytes, const QMoEScratchShape &shape,
                   RuntimeState *state, int64_t *total, int64_t *n_pools) {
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
      // Pools differ by at most one slot. Their grouped kernel paths can
      // differ, so evaluate both layouts using the execution sizing code.
      const int64_t small = slots / pools;
      const int64_t large = small + (slots % pools != 0);
      size_t scratch = shape.bytes(small, true);
      if (large != small)
        scratch = std::max(scratch, shape.bytes(large, true));
      size_t outstanding = hipdnn_ep_pending_device_bytes(
          state, state->qmoe_scratch, state->qmoe_scratch_size, scratch, true);
      fits = outstanding <= static_cast<size_t>(budget) - need;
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

struct Cache {
  bool trace_transfers = false;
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
  for (Pool &p : c->pools) {
    if (p.base) {
      (void)traced_device_free(state, p.base);
    }
  }
  for (void *base : c->node_base) {
    if (base) {
      (void)traced_device_free(state, base);
    }
  }
  if (c->host_idx) {
    (void)traced_host_free(state, c->host_idx);
  }
  if (c->staging) {
    (void)traced_host_free(state, c->staging);
  }
  delete c;
  state->qmoe_expert_cache = nullptr;
  state->qmoe_expert_cache_destroy = nullptr;
}

int growPinned(RuntimeState *state, void **buf, size_t *cap, size_t need) {
  if (need <= *cap) {
    return 0;
  }
  if (*buf) {
    (void)traced_host_free(state, *buf);
    *buf = nullptr;
    *cap = 0;
  }
  if (traced_host_alloc(state, "expert_staging", buf, need,
                        hipHostMallocDefault) != hipSuccess) {
    *buf = nullptr;
    return -1;
  }
  *cap = need;
  return 0;
}

Cache *createCache(RuntimeState *state, const int64_t constants[kSegments],
                   int64_t num_nodes, int64_t num_experts,
                   const QMoEScratchShape &shape) {
  // Back the shared operator workspace first. The allocator can use its arena
  // or grow on device. hipMemGetInfo below observes the actual outcome.
  if (hipdnn_ep_state_ensure_workspace(state, state->prefill_workspace_bytes) !=
      0)
    return nullptr;
  auto *c = new Cache();
  c->trace_transfers =
      hipdnn_ep::env_enabled("HIPDNN_EP_TRACE_EXPERT_TRANSFERS");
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
  const auto budgetAfterReserve = [&](size_t available) -> int64_t {
    if (available <= kReserveBytes ||
        available - kReserveBytes <= state->pending_prefill_pool_bytes)
      return 0;
    return static_cast<int64_t>(available - kReserveBytes -
                                state->pending_prefill_pool_bytes);
  };
  const size_t resident_scratch = shape.bytes(num_experts, false);
  const size_t extra_scratch = hipdnn_ep_pending_device_bytes(
      state, state->qmoe_scratch, state->qmoe_scratch_size, resident_scratch,
      true);
  const auto fitsResident = [&](int64_t budget) {
    return budget > 0 && resident_bytes <= static_cast<size_t>(budget) &&
           extra_scratch <= static_cast<size_t>(budget) - resident_bytes;
  };
  const int64_t reported = budgetAfterReserve(free_bytes);
  int64_t ignored_total = 0;
  int64_t ignored_pools = 0;
  const bool reported_cache =
      reported > 0 && planSlotCache(reported, num_nodes, num_experts, all,
                                    c->seg_bytes, c->expert_bytes, shape, state,
                                    &ignored_total, &ignored_pools);
  const bool reported_resident = fitsResident(reported);
  // free==0 is a bad report on some iGPUs: hipMalloc can still succeed.
  // Probe instead of uploading every expert into a budget of zero.
  int64_t budget = reported;
  if (!mem_info_ok || free_bytes == 0 ||
      (!reported_resident && !reported_cache)) {
    const size_t upper =
        total_bytes > 0 ? total_bytes : static_cast<size_t>(16ull << 30);
    const size_t probed = probeContiguousDeviceBytes(state, upper);
    budget = budgetAfterReserve(probed);
  }
  c->resident = fitsResident(budget);
  int64_t total = all;
  int64_t n_pools = 0;
  if (!c->resident &&
      !planSlotCache(budget, num_nodes, num_experts, all, c->seg_bytes,
                     c->expert_bytes, shape, state, &total, &n_pools)) {
    fprintf(stderr,
            "[QMoE offload] %lld bytes cannot hold a slot cache of %lld "
            "experts\n",
            (long long)std::max<int64_t>(budget, 0), (long long)num_experts);
    delete c;
    return nullptr;
  }

  if (hipdnn_ep::memory_trace::enabled()) {
    fprintf(stderr,
            "[QMoE budget] free=%zu desktop=%lld late_pool=%zu "
            "shared_workspace=%zu expert_budget_including_scratch=%lld "
            "slots=%lld pools=%lld resident=%d\n",
            free_bytes, (long long)kReserveBytes,
            state->pending_prefill_pool_bytes, state->workspace_size,
            (long long)budget, (long long)total, (long long)n_pools,
            c->resident);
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
    if (traced_device_alloc(state, "expert_cache", &pool.base, bytes) !=
        hipSuccess) {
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
    if (traced_device_alloc(state, "expert_cache", &c->node_base[node],
                            bytes) != hipSuccess) {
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
          (void)traced_device_free(state, c->node_base[node]);
          c->node_base[node] = nullptr;
          return -1;
        }
      }
      cursor += alignUp(table);
    }
    if (c->trace_transfers) {
      fprintf(stderr, "[QMoE transfer] resident node=%lld expert_h2d=%lld\n",
              (long long)node, (long long)(c->num_experts * c->expert_bytes));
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
  if (growPinned(state, reinterpret_cast<void **>(&c->staging), &c->staging_cap,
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

  if (growPinned(state, reinterpret_cast<void **>(&c->host_idx),
                 &c->host_idx_cap, idx_bytes) != 0 ||
      hipMemcpyAsync(c->host_idx, d_expert_indices, idx_bytes,
                     hipMemcpyDeviceToHost, stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] expert index readback failed\n");
    return -1;
  }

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
      pool.stamp[s] = call;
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
    }
    pool.unlink(s);
    pool.pushFront(s);
    c->host_idx[r] = s;
  }

  if (!c->misses.empty() && loadMmap(state, c, node, pool, stream) != 0) {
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
  if (c->trace_transfers) {
    fprintf(stderr,
            "[QMoE transfer] slots node=%lld tokens=%lld "
            "expert_h2d=%zu indices_h2d=%zu indices_d2h=%zu\n",
            (long long)node, (long long)num_tokens,
            c->misses.size() * static_cast<size_t>(c->expert_bytes), idx_bytes,
            idx_bytes);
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
  hipdnn_ep::memory_trace::event("op", state, "qmoe", "none", nullptr, 0, node,
                                 -1, num_tokens);
  if (state->qmoe_expert_cache_failed) {
    return -1;
  }
  auto *c = static_cast<Cache *>(state->qmoe_expert_cache);
  if (!c) {
    if (num_tokens <= 0 || hidden_size <= 0 || inter_size <= 0 || k <= 0 ||
        block_size <= 0 || elem_size <= 0 ||
        (expert_weight_bits != 2 && expert_weight_bits != 4))
      return -1;
    const QMoEScratchShape shape{
        num_tokens, hidden_size,        inter_size,
        k,          expert_weight_bits, block_size,
        elem_size,  swiglu_fusion == 1, !fc1_zero_points && !fc2_zero_points};
    c = createCache(state, constants, num_nodes, num_experts, shape);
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
