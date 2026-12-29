/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "qmoe_expert_cache.h"
#include "cache_utils.h"
#include "qmoe_class_lru.h"
#include "qmoe_lcnu.h"

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../prefill_workspace_budget.h"
#include "../runtime_state_internal.h"
#include "hip/device_memory_budget.h"
#include "hip/prefill_workspace_abi.h"
#include "hip_custom_kernels.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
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
  HipBudgetSnapshot budget{};
  size_t bytes = 0;
  // Split attention can use more scratch on a short append than on the
  // longest chunk. Check each supported query length once, before placement.
  const bool bounded = hipdnn_ep_budget_snapshot(&budget);
  const int64_t last = bounded ? static_cast<int64_t>(budget.chunk) : chunk;
  for (int64_t length = bounded ? 1 : chunk; length <= last; ++length)
    bytes = std::max(bytes, hip_dynamic_sparse_attention_workspace_size(
                                batch, length, heads, kv_heads, head_size,
                                selected, prologue != 0));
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
  HipBudgetSnapshot budget{};
  if (hipdnn_ep_budget_snapshot(&budget) && has_past_len) {
    // Tile layout changes with the number of compressed rows. For a
    // fixed total, the largest legal query bounds the shorter queries.
    int64_t capacity = static_cast<int64_t>(budget.context);
    if (present_rows >= 0)
      capacity = std::min(capacity, present_rows);
    for (int64_t total = 1; total <= capacity;) {
      total += std::min(capacity - total, ratio - 1 - total % ratio);
      const int64_t query = std::min<int64_t>(total, budget.chunk);
      const size_t bytes = hip_sparse_attention_indexer_workspace_size(
          batch, query, total - query, heads, head_size, ratio);
      state->prefill_workspace_bytes =
          std::max(state->prefill_workspace_bytes, bytes);
      ++total;
    }
    return;
  }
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

hipError_t allocateExpertMemory(void **ptr, size_t bytes) {
  const auto previous = hipdnn_ep_budget_category(HIP_BUDGET_EXPERTS);
  const hipError_t err = hipMalloc(ptr, bytes);
  hipdnn_ep_budget_category(previous);
  if (err != hipSuccess)
    (void)hipGetLastError();
  return err;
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

// Bytes of pinned host memory for the expert tables of nodes served by the
// slot cache. The provider option qmoe_expert_ddr_budget_mb sets it and 0
// turns it off; otherwise it is the available physical memory, measured after
// the slot pools are allocated, minus the larger of 4 GiB and a quarter of
// physical memory.
int64_t ddrBudget(RuntimeState *state, bool model_budget) {
  const char *v =
      hipdnn_ep_runtime_get_provider_option(state, "qmoe_expert_ddr_budget_mb");
  if (v && std::strcmp(v, "0") == 0) {
    return 0;
  }
  // On integrated GPUs a second, pinned copy of the expert tables draws
  // from the same memory as the budgeted model. Only use that optional
  // cache when host memory is known to be separate from the GPU's VRAM.
  if (model_budget) {
    int device = -1;
    hipDeviceProp_t props{};
    if (hipGetDevice(&device) != hipSuccess ||
        hipGetDeviceProperties(&props, device) != hipSuccess ||
        props.integrated)
      return 0;
  }
  int64_t budget = optionBytes(state, "qmoe_expert_ddr_budget_mb");
  if (budget <= 0) {
    const int64_t physical = static_cast<int64_t>(physicalMemoryBytes());
    const int64_t keep = std::max<int64_t>(4ll << 30, physical / 4);
    budget = static_cast<int64_t>(availablePhysicalMemoryBytes()) - keep;
  }
  return std::max<int64_t>(budget, 0);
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
      state, state->workspace, state->workspace_size);
  HipBudgetSnapshot budget{};
  if (hipdnn_ep_budget_snapshot(&budget))
    headroom = 0;
  return {requested,
          hipdnn_ep::planWorkspaceGrowth(state->workspace_size, requested,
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
      size_t scratch = shape.peakBytes(small, true);
      if (large != small)
        scratch = std::max(scratch, shape.peakBytes(large, true));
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
  size_t bytes = 0;
  char *seg[kSegments] = {};
  std::vector<int64_t> owner; // slot -> node * num_experts + expert, or -1
  std::vector<int32_t> free_slots;
  // Non-zero while the pool is freed by reclaim: the slot count its rebuild
  // tries first.
  int64_t rebuild_slots = 0;
};

struct Cache;

struct PrepareCtx {
  RuntimeState *state;
  Cache *cache;
  int64_t node;
};

struct Cache {
  // Bind and recovery both mutate the pool map. A launched call retains
  // its pool through routing/prepare/compute, even when it grows scratch.
  std::mutex pool_mutex;
  int locked_pool = -1;
  QMoEScratchShape peak{};
  size_t backed_scratch = 0;
  int device = -1;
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

  // All experts fit: each node uploads its whole tables once and runs
  // without the slot hook, so there is no per-call readback.
  bool resident = false;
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

void freeCache(Cache *c) {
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
    if (p.base)
      hipFree(p.base);
  }
  for (void *base : c->node_base) {
    if (base)
      hipFree(base);
  }
  for (uint8_t *base : c->host_mapped) {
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
}

void destroyCache(RuntimeState *state) {
  if (state->reclaim_idle_experts)
    hipdnn_ep_qmoe_cache_unregister(state);
  if (state->budget_cache_registration) {
    hipdnn_ep_budget_unregister_cache(state->budget_cache_registration);
    state->budget_cache_registration = nullptr;
  }
  if (auto *c = static_cast<Cache *>(state->qmoe_expert_cache))
    freeCache(c);
  state->qmoe_expert_cache = nullptr;
  state->qmoe_expert_cache_destroy = nullptr;
  state->reclaim_idle_experts = nullptr;
}

// Maps and registers node n's table, or returns null with none of it left
// mapped or registered.
uint8_t *pinTable(Cache *c, int64_t n) {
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
    if (c->pin_stop.load(std::memory_order_relaxed) ||
        hipHostRegister(base + off, std::min(kPinPiece, bytes - off),
                        hipHostRegisterDefault) != hipSuccess) {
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
    uint8_t *host = pinTable(c, n);
    if (!host) {
      if (!c->pin_stop.load(std::memory_order_relaxed)) {
        fprintf(stderr,
                "[QMoE offload] pinning stopped at %lld of %lld nodes; the "
                "rest read misses from the file\n",
                (long long)n, (long long)c->host_nodes);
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

// Both first placement and lazy rebuild leave every graph's unbacked
// reservation intact. The model account is authoritative on each allocation.
bool modelCapacity(const HipBudgetSnapshot &account, size_t &available) {
  size_t free = 0, total = 0;
  if (hipMemGetInfo(&free, &total) != hipSuccess || !free)
    return false;
  size_t remaining = account.limit - account.workspace_pending;
  for (size_t bytes : account.used)
    remaining -= bytes;
  available =
      std::min(remaining,
               hipdnn_ep::subtractAtMost(
                   hipdnn_ep::subtractAtMost(free, kExpertCacheDesktopReserve),
                   account.workspace_pending));
  return true;
}

bool allocatePool(Cache &cache, Pool &pool, int64_t slots) {
  const size_t bytes = bytesForSlots(slots, cache.seg_bytes);
  if (allocateExpertMemory(&pool.base, bytes) != hipSuccess) {
    pool.base = nullptr;
    (void)hipGetLastError();
    return false;
  }
  pool.slots = slots;
  pool.bytes = bytes;
  pool.rebuild_slots = 0;
  char *cursor = static_cast<char *>(pool.base);
  for (int j = 0; j < kSegments; ++j) {
    pool.seg[j] = cache.seg_bytes[j] ? cursor : nullptr;
    cursor += alignUp(static_cast<size_t>(slots) * cache.seg_bytes[j]);
  }
  pool.owner.assign(slots, -1);
  pool.free_slots.clear();
  pool.free_slots.reserve(slots);
  for (int32_t i = static_cast<int32_t>(slots); i > 0; --i)
    pool.free_slots.push_back(i - 1);
  return true;
}

void updateHooks(Cache &c, int p) {
  for (int64_t n = 0; n < c.num_nodes; ++n)
    if (c.node_pool[n] == p)
      c.node_hook[n].num_slots = c.pools[p].slots;
}

// Release a whole idle pool and rebuild it on demand. Keep the last pool
// backed so an allocation retry cannot use the slots the next QMoE needs.
uint64_t reclaimPool(void *owner, uint64_t missing, bool cross_session) {
  auto *state = static_cast<RuntimeState *>(owner);
  auto *cache = static_cast<Cache *>(state->qmoe_expert_cache);
  if (!cache)
    return 0;
  auto &c = *cache;
  int device;
  if (hipGetDevice(&device) != hipSuccess || device != c.device)
    return 0;
  std::unique_lock lock(c.pool_mutex, std::try_to_lock);
  if (!lock || c.resident)
    return 0;
  int victim = -1;
  size_t live = 0, reclaimable = 0;
  const size_t minimum = bytesForSlots(c.num_experts, c.seg_bytes);
  for (int p = 0; p < static_cast<int>(c.pools.size()); ++p) {
    auto &candidate = c.pools[p];
    if (!candidate.base)
      continue;
    ++live;
    if (p == c.locked_pool)
      continue;
    reclaimable += candidate.bytes;
    if (victim < 0 || candidate.slots > c.pools[victim].slots)
      victim = p;
  }
  const size_t available =
      hipdnn_ep::subtractAtMost(reclaimable, c.locked_pool < 0 ? minimum : 0);
  if (!missing)
    return available;
  if (victim < 0 || !available)
    return 0;
  // Global reclaim sees the request size, with no account shortfall to query.
  // Treat it as a hint while preserving at least one usable pool.
  missing = std::min<uint64_t>(missing, available);
  Pool &pool = c.pools[victim];
  const size_t oldBytes = pool.bytes;
  int64_t target = pool.slots;
  while (target > c.num_experts &&
         oldBytes - bytesForSlots(target, c.seg_bytes) < missing)
    --target;
  if (live == 1 && c.peak.peakBytes(target, true) > c.backed_scratch)
    return 0;
  // Another session may exchange its compute stream while this runs.
  // A local reclaim must also drain any uploads from a failed prepare.
  const bool synchronized =
      cross_session ? hipDeviceSynchronize() == hipSuccess
                    : (!state->stream ||
                       hipStreamSynchronize(state->stream) == hipSuccess) &&
                          (!c.copy_stream ||
                           hipStreamSynchronize(c.copy_stream) == hipSuccess);
  if (!synchronized)
    return 0;
  if (hipFree(pool.base) != hipSuccess)
    return 0;
  for (auto key : pool.owner)
    if (key >= 0)
      c.key_slot[key] = -1;
  pool.base = nullptr;
  pool.bytes = 0;
  std::fill(std::begin(pool.seg), std::end(pool.seg), nullptr);
  pool.slots = 0;
  pool.owner.clear();
  pool.free_slots.clear();
  if (c.class_lru)
    c.class_lru->discardPool(victim);
  pool.rebuild_slots = target;
  updateHooks(c, victim);
  if (live == 1) {
    if (!allocatePool(c, pool, target) &&
        (target == c.num_experts || !allocatePool(c, pool, c.num_experts)))
      return 0;
    updateHooks(c, victim);
  }
  const size_t freed = oldBytes - pool.bytes;
  RUNTIME_DEBUG_LOG("[QMoE offload] released %zu bytes from pool %d\n", freed,
                    victim);
  return freed;
}

bool rebuildPool(Cache &c, int p) {
  auto &pool = c.pools[p];
  HipBudgetSnapshot account{};
  const bool budgeted = hipdnn_ep_budget_snapshot(&account);
  size_t available = SIZE_MAX;
  if (!budgeted || modelCapacity(account, available)) {
    auto slots = static_cast<int64_t>(
        std::min<size_t>(pool.rebuild_slots, available / c.expert_bytes));
    while (slots >= c.num_experts) {
      if (bytesForSlots(slots, c.seg_bytes) > available ||
          (budgeted && c.peak.peakBytes(slots, true) > c.backed_scratch)) {
        --slots;
        continue;
      }
      if (allocatePool(c, pool, slots)) {
        updateHooks(c, p);
        return true;
      }
      if (slots == c.num_experts)
        break;
      slots = std::max(c.num_experts, slots / 2);
    }
  }
  int target = -1;
  for (int q = 0; q < static_cast<int>(c.pools.size()); ++q)
    if (c.pools[q].base &&
        (target < 0 || c.pools[q].slots > c.pools[target].slots))
      target = q;
  if (target < 0)
    return false;
  for (int &index : c.node_pool)
    if (index == p)
      index = target;
  pool.rebuild_slots = 0;
  updateHooks(c, target);
  return true;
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
        !state->disk_constants[idx].path ||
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
  const int64_t gpu_budget = optionBytes(state, "qmoe_expert_gpu_budget_mb");
  const bool retry_resident = state->qmoe_expert_cache_resident_oom;

  size_t pending_reserve = state->prefill_workspace_reserve_bytes;
  size_t direct_pools = 0;
  size_t direct_workspace = 0;
  if (pending_reserve) {
    for (int i = 0; i < state->num_pool_domains; ++i)
      direct_pools += hipdnn_ep_direct_pool_bytes(state, i);
    direct_workspace = hipdnn_ep_direct_device_bytes(state, state->workspace,
                                                     state->workspace_size);
    pending_reserve = hipdnn_ep::subtractAtMost(pending_reserve, direct_pools);
    pending_reserve =
        hipdnn_ep::subtractAtMost(pending_reserve, direct_workspace);
  }

  HipBudgetSnapshot account{};
  const bool model_budget = hipdnn_ep_budget_snapshot(&account);
  QMoEScratchShape peak = shape;
  if (model_budget)
    peak.tokens = std::max<int64_t>(shape.tokens, account.chunk);
  const size_t resident_scratch = peak.peakBytes(num_experts, false);
  size_t budget_bytes = 0;
  int64_t total = all;
  int64_t n_pools = 0;
  ScratchPlan scratch;
  const auto tryPlan = [&](size_t available, size_t desktop,
                           bool allow_resident) {
    const hipdnn_ep::PrefillWorkspaceBudget budget{
        available, desktop,
        model_budget ? 0 : state->pending_prefill_pool_bytes, pending_reserve};
    budget_bytes = budget.forExperts(0);
    if (allow_resident && !retry_resident && resident_bytes <= budget_bytes) {
      scratch = planScratch(state, resident_scratch,
                            budget.available - resident_bytes);
      c->resident = resident_bytes <= budget.forExperts(scratch.growth.pending);
    }
    return c->resident || planSlotCache(budget, num_nodes, num_experts, all,
                                        c->seg_bytes, c->expert_bytes, peak,
                                        state, &total, &n_pools, &scratch);
  };
  size_t available = 0;
  bool probed_budget = false;
  bool fits;
  if (model_budget) {
    if (!modelCapacity(account, available))
      return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
    size_t used = 0;
    for (size_t bytes : account.used)
      used += bytes;
    const size_t graphPending = account.workspace_pending;
    RUNTIME_DEBUG_LOG(
        "[QMoE model] limit=%zu used=%zu graph_bound=%zu pending=%zu "
        "chunk=%zu context=%zu\n",
        static_cast<size_t>(account.limit), used,
        static_cast<size_t>(account.workspace_floor), graphPending,
        static_cast<size_t>(account.chunk),
        static_cast<size_t>(account.context));
    pending_reserve = 0;
    fits = tryPlan(available, 0, true);
  } else if (gpu_budget > 0 && !retry_resident) {
    available = static_cast<size_t>(gpu_budget);
    fits = tryPlan(available, 0, true);
  } else {
    size_t total_bytes = 0;
    const bool mem_info_ok =
        hipMemGetInfo(&available, &total_bytes) == hipSuccess;
    if (!mem_info_ok)
      fprintf(stderr, "[QMoE offload] hipMemGetInfo failed\n");
    if (gpu_budget > 0)
      available = std::min<size_t>(available, gpu_budget);
    fits = mem_info_ok && available > 0 &&
           tryPlan(available, kExpertCacheDesktopReserve, true);
    if (!fits) {
      size_t upper =
          total_bytes > 0 ? total_bytes : static_cast<size_t>(16ull << 30);
      const size_t physical = physicalMemoryBytes();
      if (physical > kExpertCacheDesktopReserve)
        upper = std::min(upper, physical - kExpertCacheDesktopReserve);
      available = probeContiguousDeviceBytes(upper);
      if (gpu_budget > 0)
        available = std::min<size_t>(available, gpu_budget);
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
  const int scratch_status = hipdnn_ep_state_reserve_workspace(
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
        "pending_reserve=%zu\n",
        state->prefill_workspace_reserve_bytes, direct_pools, direct_workspace,
        pending_reserve);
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
    const auto slots = total / n_pools + (p < total % n_pools ? 1 : 0);
    if (!allocatePool(*c, c->pools[p], slots))
      return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
  }
  c->peak = peak;
  c->backed_scratch = state->workspace_size;
  if (!c->resident && hipGetDevice(&c->device) != hipSuccess)
    return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
  if (!c->resident) {
    c->host_table_bytes = resident_bytes / num_nodes;
    size_t off = 0;
    for (int j = 0; j < kSegments; ++j) {
      c->host_seg_off[j] = off;
      off += alignUp(static_cast<size_t>(num_experts * c->seg_bytes[j]));
    }
    c->host_nodes = std::min<int64_t>(
        num_nodes, ddrBudget(state, model_budget) /
                       static_cast<int64_t>(c->host_table_bytes));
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
        c->pin_thread =
            CreateThread(nullptr, 0, pinThread, c.get(), 0, nullptr);
        started = c->pin_thread != nullptr;
      }
#else
      if (started) {
        c->pin_started =
            pthread_create(&c->pin_thread, nullptr, pinThread, c.get()) == 0;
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
            "[QMoE offload] warning: expert tables need %zu bytes but %zu "
            "bytes are available; serving %lld experts from %lld slots in "
            "%lld pools; %lld of %lld nodes keep their tables in %zu bytes "
            "of pinned host memory, pinned in the background\n",
            resident_bytes, budget_bytes, (long long)all, (long long)total,
            (long long)n_pools, (long long)c->host_nodes, (long long)num_nodes,
            static_cast<size_t>(c->host_nodes) * c->host_table_bytes);
  }

  cache = c.release();
  state->qmoe_expert_cache = cache;
  state->qmoe_expert_cache_destroy = destroyCache;
  if (!model_budget && !cache->resident) {
    state->reclaim_idle_experts = [](void *owner, uint64_t bytes) {
      return reclaimPool(owner, bytes, /*cross_session=*/false);
    };
  }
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
    const auto status = allocateExpertMemory(&c->node_base[node], bytes);
    if (status != hipSuccess) {
      c->node_base[node] = nullptr;
      fprintf(stderr, "[QMoE offload] expert alloc of %zu bytes failed\n",
              bytes);
      return status == hipErrorOutOfMemory ? HIPDNN_EP_ERR_GPU_ALLOC_FAILED
                                           : -1;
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
          hipFree(c->node_base[node]);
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
            hipFree(c->node_base[node]);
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
  // Share the lock with model-wide reclaim while preparing slot uploads.
  std::lock_guard lock(c->pool_mutex);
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
    if (int status = hipdnn_ep_state_ensure_workspace(
            state, state->prefill_workspace_bytes)) {
      fprintf(stderr,
              "[QMoE offload] cannot back the %zu-byte workspace forecast\n",
              state->prefill_workspace_bytes);
      return status;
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
      if (state->reclaim_idle_experts)
        hipdnn_ep_qmoe_cache_register(
            state, c->device, [](void *owner, size_t bytes) -> size_t {
              return reclaimPool(owner, std::max<size_t>(bytes, 1),
                                 /*cross_session=*/true);
            });
    }
  }
  std::unique_lock<std::mutex> guard(c->pool_mutex, std::defer_lock);
  if (!c->resident)
    guard.lock();
  HipBudgetSnapshot account{};
  if (!c->resident && !state->budget_cache_registration &&
      hipdnn_ep_budget_snapshot(&account)) {
    state->budget_cache_registration =
        hipdnn_ep_budget_register_cache(state, [](void *owner, uint64_t bytes) {
          return reclaimPool(owner, bytes, /*cross_session=*/false);
        });
    if (!state->budget_cache_registration)
      return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
  }
  const int registration_status =
      c->num_nodes == num_nodes && c->num_experts == num_experts
          ? registerNode(state, c, node, offload->constants)
          : -1;
  if (registration_status == HIPDNN_EP_ERR_GPU_ALLOC_FAILED) {
    state->qmoe_expert_cache_resident_oom = true;
    destroyCache(state);
    return registration_status;
  }
  if (registration_status != 0) {
    fprintf(stderr,
            "wrap_qmoe: node %lld does not match the expert cache layout\n",
            (long long)node);
    state->qmoe_expert_cache_failed = true;
    return -1;
  }
  if (!c->resident) {
    if (!c->pools[c->node_pool[node]].base &&
        !rebuildPool(*c, c->node_pool[node])) {
      return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
    }
    c->locked_pool = c->node_pool[node];
  }
  for (int j = 0; j < kSegments; ++j) {
    tables[j] = c->resident ? c->node_seg[node][j] : nullptr;
  }
  *hook = c->resident ? nullptr : &c->node_hook[node];
  return 0;
}

void qmoe_expert_cache_release(RuntimeState *state) {
  if (auto *c = static_cast<Cache *>(state->qmoe_expert_cache);
      c && !c->resident) {
    std::lock_guard lock(c->pool_mutex);
    c->locked_pool = -1;
  }
}

namespace {
// Keep the global registry off this cache while its operands are in use.
// Within the model, reclaim can still release any pool outside locked_pool.
struct BusyCache {
  explicit BusyCache(RuntimeState *state) : state(state) {
    HipBudgetSnapshot budget{};
    global = !hipdnn_ep_budget_snapshot(&budget);
    if (global)
      hipdnn_ep_qmoe_cache_set_busy(state, 1);
    state->qmoe_expert_cache_busy = true;
  }
  ~BusyCache() {
    qmoe_expert_cache_release(state);
    state->qmoe_expert_cache_busy = false;
    if (global)
      hipdnn_ep_qmoe_cache_set_busy(state, 0);
  }
  RuntimeState *state;
  bool global;
};
} // namespace

int qmoe_expert_cache_run(RuntimeState *state,
                          const hipdnn_qmoe_offload_t *offload,
                          int64_t num_experts, const QMoEScratchShape &shape,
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
      rc = qmoe_expert_cache_bind(state, offload, num_experts, shape, tables,
                                  &hook);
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
