/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "qmoe_expert_cache.h"
#include "qmoe_lcnu.h"

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../prefill_workspace_budget.h"
#include "../runtime_state_internal.h"
#include "hip/prefill_workspace_abi.h"
#include "hip_custom_kernels.h"

#include <algorithm>
#include <array>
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
#endif

// These functions receive host shape metadata from the compiled graph. They do
// no device readback. The cache decision is made once per runtime state.
extern "C" void hipdnn_ep_plan_graph_pool(RuntimeState *state, int64_t domain,
                                          uint64_t bytes) {
  if (!state || domain < 0 || domain >= INT_MAX)
    return;
  const size_t pending = hipdnn_ep_pending_pool_bytes(
      state, static_cast<size_t>(domain), std::min<uint64_t>(bytes, SIZE_MAX));
  if (pending == SIZE_MAX) {
    RUNTIME_DEBUG_LOG("[QMoE budget] graph pool forecast exceeds size range\n");
    return;
  }
  state->prefill_pool_domain = static_cast<int>(domain);
  state->pending_prefill_pool_bytes = pending;
  RUNTIME_DEBUG_LOG("[QMoE budget] graph pool %lld forecast=%llu pending=%zu\n",
                    (long long)domain, (unsigned long long)bytes,
                    state->pending_prefill_pool_bytes);
}

extern "C" void hipdnn_ep_plan_attention_workspace(
    RuntimeState *state, int64_t batch, int64_t chunk, int64_t heads,
    int64_t kv_heads, int64_t head_size, int64_t selected, int64_t prologue) {
  if (!state || state->qmoe_expert_cache || batch <= 0 || chunk <= 0 ||
      heads <= 0 || kv_heads <= 0 || head_size <= 0 || selected <= 0)
    return;
  const size_t bytes = hip_dynamic_sparse_attention_workspace_size(
      batch, chunk, heads, kv_heads, head_size, selected, prologue != 0);
  state->prefill_workspace_bytes =
      std::max(state->prefill_workspace_bytes, bytes);
}

extern "C" void hipdnn_ep_plan_indexer_workspace(
    RuntimeState *state, int64_t batch, int64_t chunk, int64_t past_rows,
    int64_t present_rows, int64_t heads, int64_t head_size, int64_t ratio,
    int64_t has_past_len) {
  if (!state || state->qmoe_expert_cache || batch <= 0 || chunk <= 0 ||
      past_rows < 0 || past_rows > INT64_MAX - chunk || heads <= 0 ||
      head_size <= 0 || ratio <= 0)
    return;
  auto record = [&](int64_t past) {
    const size_t bytes = hip_sparse_attention_indexer_workspace_size(
        batch, chunk, past, heads, head_size, ratio);
    state->prefill_workspace_bytes =
        std::max(state->prefill_workspace_bytes, bytes);
  };
  // With no runtime past length, the indexer uses the entire past buffer.
  if (!has_past_len) {
    record(past_rows);
    return;
  }
  if (present_rows >= 0 && present_rows < chunk)
    return;
  const int64_t last =
      present_rows < 0 ? past_rows : std::min(past_rows, present_rows - chunk);
  if (chunk == 1) {
    record(last);
    return;
  }
  // The indexer changes tile height at compression-block boundaries. Within
  // a block, the size only increases. Sample the end of every such range,
  // since later appends can start at any past length.
  for (int64_t past = 0;; ++past) {
    past += std::min(last - past, ratio - 1 - (past + chunk) % ratio);
    record(past);
    if (past == last)
      break;
  }
}

extern "C" void hipdnn_ep_plan_packed_indexer_workspace(RuntimeState *state,
                                                        int64_t tokens,
                                                        int64_t batch,
                                                        int64_t heads,
                                                        int64_t capacity) {
  if (!state || state->qmoe_expert_cache || tokens <= 0 || batch <= 0 ||
      heads <= 0 || capacity <= 0)
    return;
  const size_t bytes = hip_packed_sparse_attention_indexer_workspace_size(
      tokens, batch, heads, capacity);
  state->prefill_workspace_bytes =
      std::max(state->prefill_workspace_bytes, bytes);
}

namespace {

constexpr int kSegments = 6;
// hip_qmoe_bucket_tokens_ragged keeps a num_experts-entry LDS histogram and
// rejects more than this many experts.
constexpr int64_t kMaxPoolSlots = 1024;
constexpr size_t kAlign = 256;
using hipdnn_ep::kExpertCacheDesktopReserve;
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

struct ScratchPlan {
  size_t required = 0;
  hipdnn_ep::WorkspaceGrowth growth{};
};

ScratchPlan planScratch(RuntimeState *state, size_t requested,
                        size_t headroom) {
  const size_t reclaimable = hipdnn_ep_direct_device_bytes(
      state, state->qmoe_scratch, state->qmoe_scratch_size);
  return {requested,
          hipdnn_ep::planWorkspaceGrowth(state->qmoe_scratch_size, requested,
                                         reclaimable, headroom)};
}

// Slot count whose pools each hold at least num_experts rows and whose
// allocations fit in budget. n_pools is 0 when no such count exists.
bool planSlotCache(hipdnn_ep::PrefillWorkspaceBudget budget, int64_t num_nodes,
                   int64_t num_experts, int64_t all,
                   const int64_t seg_bytes[kSegments], int64_t expert_bytes,
                   const QMoEScratchShape &shape, RuntimeState *state,
                   int64_t *total, int64_t *n_pools,
                   ScratchPlan *scratch_plan) {
  if (expert_bytes <= 0 || num_experts <= 0 || num_nodes <= 0) {
    return false;
  }
  const int64_t cap = num_nodes * kMaxPoolSlots;
  const size_t max_weight_bytes = budget.forExperts(0);
  int64_t slots =
      std::min<size_t>(std::min(all, cap), max_weight_bytes / expert_bytes);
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
      const size_t pool_bytes = bytesForSlots(pool_slots, seg_bytes);
      if (pool_bytes > max_weight_bytes - need) {
        fits = false;
        break;
      }
      need += pool_bytes;
    }
    if (fits) {
      // Pools differ by at most one slot. Their grouped kernel paths can
      // differ, so evaluate both layouts using the execution sizing code.
      const int64_t small = slots / pools;
      const int64_t large = small + (slots % pools != 0);
      size_t scratch = shape.bytes(small, true);
      if (large != small)
        scratch = std::max(scratch, shape.bytes(large, true));
      const ScratchPlan candidate =
          planScratch(state, scratch, budget.available - need);
      if (need <= budget.forExperts(candidate.growth.pending)) {
        *total = slots;
        *n_pools = pools;
        *scratch_plan = candidate;
        return true;
      }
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
  std::vector<int32_t> free_slots;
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
  std::vector<int32_t> demand, victims;
  std::vector<uint8_t> demanded;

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

void freeCache(Cache *c) {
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
}

void destroyCache(RuntimeState *state) {
  if (auto *c = static_cast<Cache *>(state->qmoe_expert_cache))
    freeCache(c);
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

int createCache(RuntimeState *state, const int64_t constants[kSegments],
                int64_t num_nodes, int64_t num_experts,
                const QMoEScratchShape &shape, Cache *&cache) {
  std::unique_ptr<Cache, decltype(&freeCache)> c(new Cache(), freeCache);
  c->num_nodes = num_nodes;
  c->num_experts = num_experts;
  for (int j = 0; j < kSegments; ++j) {
    const int64_t idx = constants[j];
    if (idx < 0) {
      continue;
    }
    if (static_cast<size_t>(idx) >= state->num_constants ||
        !state->disk_constants[idx].data ||
        state->disk_constants[idx].size <= 0 ||
        state->disk_constants[idx].size % num_experts != 0) {
      fprintf(stderr,
              "[QMoE offload] constant %lld is not a disk-resident expert "
              "table\n",
              (long long)idx);
      return -1;
    }
    c->seg_bytes[j] = state->disk_constants[idx].size / num_experts;
    c->expert_bytes += c->seg_bytes[j];
  }

  const int64_t all = num_nodes * num_experts;
  const size_t resident_bytes =
      bytesForSlots(num_experts, c->seg_bytes) * static_cast<size_t>(num_nodes);
  const int64_t host_budget = optionBytes(state, "qmoe_expert_host_budget_mb");
  const int64_t gpu_budget = optionBytes(state, "qmoe_expert_gpu_budget_mb");

  size_t pending_reserve = state->prefill_workspace_reserve_bytes;
  size_t direct_pools = 0;
  size_t direct_workspace = 0;
  size_t direct_scratch = 0;
  if (pending_reserve) {
    for (int i = 0; i < state->num_pool_domains; ++i)
      direct_pools += hipdnn_ep_direct_pool_bytes(state, i);
    direct_workspace = hipdnn_ep_direct_device_bytes(state, state->workspace,
                                                     state->workspace_size);
    direct_scratch = hipdnn_ep_direct_device_bytes(state, state->qmoe_scratch,
                                                   state->qmoe_scratch_size);
    pending_reserve = hipdnn_ep::subtractAtMost(pending_reserve, direct_pools);
    pending_reserve =
        hipdnn_ep::subtractAtMost(pending_reserve, direct_workspace);
    pending_reserve =
        hipdnn_ep::subtractAtMost(pending_reserve, direct_scratch);
  }

  const size_t resident_scratch = shape.bytes(num_experts, false);
  size_t budget_bytes = 0;
  int64_t total = all;
  int64_t n_pools = 0;
  ScratchPlan scratch;
  const auto tryPlan = [&](size_t available, size_t desktop,
                           bool allow_resident) {
    if (host_budget > 0) {
      const size_t host_cap = hipdnn_ep::subtractAtMost(
          static_cast<size_t>(host_budget), kExpertCacheDesktopReserve);
      available = std::min(available, host_cap + desktop);
    }
    const hipdnn_ep::PrefillWorkspaceBudget budget{
        available, desktop, state->pending_prefill_pool_bytes, pending_reserve};
    budget_bytes = budget.forExperts(0);
    if (allow_resident && resident_bytes <= budget_bytes) {
      scratch = planScratch(state, resident_scratch,
                            budget.available - resident_bytes);
      c->resident = resident_bytes <= budget.forExperts(scratch.growth.pending);
    }
    return c->resident || planSlotCache(budget, num_nodes, num_experts, all,
                                        c->seg_bytes, c->expert_bytes, shape,
                                        state, &total, &n_pools, &scratch);
  };
  size_t available = 0;
  bool probed_budget = false;
  bool fits;
  if (gpu_budget > 0) {
    available = static_cast<size_t>(gpu_budget);
    fits = tryPlan(available, 0, true);
  } else {
    size_t total_bytes = 0;
    const bool mem_info_ok =
        hipMemGetInfo(&available, &total_bytes) == hipSuccess;
    if (!mem_info_ok)
      fprintf(stderr, "[QMoE offload] hipMemGetInfo failed\n");
    fits = mem_info_ok && available > 0 &&
           tryPlan(available, kExpertCacheDesktopReserve, true);
    if (!fits) {
      size_t upper =
          total_bytes > 0 ? total_bytes : static_cast<size_t>(16ull << 30);
      const size_t physical = host_budget > 0 ? static_cast<size_t>(host_budget)
                                              : physicalMemoryBytes();
      if (physical > kExpertCacheDesktopReserve)
        upper = std::min(upper, physical - kExpertCacheDesktopReserve);
      available = probeContiguousDeviceBytes(upper);
      probed_budget = true;
      // A successful probe can exceed the iGPU carve-out. Use it only for
      // slots.
      fits = tryPlan(available, kExpertCacheDesktopReserve, false);
    }
  }
  if (!fits) {
    fprintf(
        stderr,
        "[QMoE offload] %zu bytes cannot hold a slot cache of %lld experts\n",
        budget_bytes, (long long)num_experts);
    return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
  }

  // Back the scratch size used for admission before committing expert memory.
  // If optional padding fails, the allocator can still use the requested size.
  const int scratch_status = hipdnn_ep_state_reserve_qmoe_scratch(
      state, scratch.required, scratch.growth.target);
  if (scratch_status != 0)
    return scratch_status;

  RUNTIME_DEBUG_LOG("[QMoE budget] available=%zu probed=%d late_pool=%zu "
                    "shared_workspace=%zu "
                    "pending_scratch=%zu expert_budget_including_scratch=%zu "
                    "slots=%lld pools=%lld resident=%d\n",
                    available, probed_budget, state->pending_prefill_pool_bytes,
                    state->workspace_size, scratch.growth.pending, budget_bytes,
                    (long long)total, (long long)n_pools, c->resident);
  if (state->prefill_workspace_reserve_bytes)
    RUNTIME_DEBUG_LOG(
        "[QMoE reserve] configured=%zu direct_pools=%zu direct_workspace=%zu "
        "direct_scratch=%zu pending_reserve=%zu\n",
        state->prefill_workspace_reserve_bytes, direct_pools, direct_workspace,
        direct_scratch, pending_reserve);
  c->node_constants.resize(num_nodes);
  c->node_registered.assign(num_nodes, false);
  if (c->resident) {
    c->node_base.assign(num_nodes, nullptr);
    c->node_seg.resize(num_nodes);
  }
  c->node_pool.resize(num_nodes);
  if (!c->resident) {
    c->key_slot.assign(all, -1);
    c->eviction.emplace(num_nodes, num_experts, kMaxPoolSlots);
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
    Pool &pool = c->pools[p];
    pool.slots = total / n_pools + (p < total % n_pools ? 1 : 0);
    size_t bytes = 0;
    for (int j = 0; j < kSegments; ++j) {
      bytes += alignUp(static_cast<size_t>(pool.slots * c->seg_bytes[j]));
    }
    if (hipMalloc(&pool.base, bytes) != hipSuccess) {
      fprintf(stderr, "[QMoE offload] pool alloc of %zu bytes failed\n", bytes);
      pool.base = nullptr;
      (void)hipGetLastError();
      return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
    }
    char *cursor = static_cast<char *>(pool.base);
    for (int j = 0; j < kSegments; ++j) {
      if (c->seg_bytes[j] > 0) {
        pool.seg[j] = cursor;
      }
      cursor += alignUp(static_cast<size_t>(pool.slots * c->seg_bytes[j]));
    }
    pool.owner.assign(pool.slots, -1);
    pool.free_slots.reserve(pool.slots);
    for (int32_t s = static_cast<int32_t>(pool.slots) - 1; s >= 0; --s) {
      pool.free_slots.push_back(s);
    }
  }
  if (!c->resident) {
    // Unconditional: decode through the slot cache is much slower than with
    // resident experts, and nothing else tells the user which one ran.
    fprintf(stderr,
            "[QMoE offload] warning: expert tables need %zu bytes but %zu "
            "bytes are available; serving %lld experts from %lld slots in "
            "%lld pools\n",
            resident_bytes, budget_bytes, (long long)all, (long long)total,
            (long long)n_pools);
  }

  cache = c.release();
  state->qmoe_expert_cache = cache;
  state->qmoe_expert_cache_destroy = destroyCache;
  return 0;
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
      (void)hipGetLastError();
      return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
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
          (void)hipGetLastError();
          return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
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

  // The slot hook knows the row count. A single row supplies decode
  // evidence, while multi-row calls still advance the layer visit clock.
  c->eviction->observe(node, k, num_tokens == 1, c->demand);
  const size_t evictions = missing - std::min(missing, pool.free_slots.size());
  if (!c->eviction->selectVictims(node, k, pool.owner, c->demanded, evictions,
                                  c->victims)) {
    fprintf(stderr, "[QMoE offload] no free slot for node %lld\n",
            (long long)node);
    return -1;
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
      pool.owner[slot] = -1;
      pool.free_slots.push_back(slot);
    }
    c->misses.clear();
  }
  return rc;
}

} // namespace

int qmoe_expert_cache_bind(RuntimeState *state,
                           const hipdnn_qmoe_offload_t *offload,
                           int64_t num_experts, const QMoEScratchShape &shape,
                           const void *tables[kSegments],
                           const QMoEExpertHook **hook) {
  if (!state || !offload || num_experts <= 0 || offload->num_nodes <= 0 ||
      !state->disk_constants) {
    fprintf(stderr, "wrap_qmoe: invalid expert offload arguments\n");
    return -1;
  }
  if (state->qmoe_expert_cache_failed) {
    return -1;
  }
  const int64_t node = offload->node;
  const int64_t num_nodes = offload->num_nodes;
  auto *c = static_cast<Cache *>(state->qmoe_expert_cache);
  if (!c) {
    // A speculative workspace failure belongs to this invocation. No expert
    // placement has been committed, so the caller can retry with a new shape.
    if (hipdnn_ep_state_ensure_workspace(state,
                                         state->prefill_workspace_bytes) != 0) {
      fprintf(stderr,
              "[QMoE offload] cannot back the %zu-byte workspace forecast\n",
              state->prefill_workspace_bytes);
      return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
    }
    const int status = createCache(state, offload->constants, num_nodes,
                                   num_experts, shape, c);
    if (status != 0) {
      state->qmoe_expert_cache_failed =
          status != HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
      return status;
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
  const int registration_status =
      c->num_nodes == num_nodes && c->num_experts == num_experts
          ? registerNode(state, c, node, offload->constants)
          : -1;
  if (registration_status == HIPDNN_EP_ERR_GPU_ALLOC_FAILED)
    return registration_status;
  if (registration_status != 0) {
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
