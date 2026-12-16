/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "qmoe_expert_cache.h"
#include "qmoe_lcnu.h"

#include "../hipdnn_ep_runtime.h"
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
// hip_qmoe_bucket_tokens_ragged keeps a num_experts-entry LDS histogram and
// rejects more than this many experts.
constexpr int64_t kMaxPoolSlots = 1024;
constexpr size_t kAlign = 256;
// Device memory left free when sizing the cache. Besides the transients that
// can release the cache, it backs requests that cannot: the GPU page tables of
// pinned host memory and code objects loaded at a kernel's first launch.
constexpr int64_t kReserveBytes = 1536ll << 20;
constexpr size_t kUploadChunk = 64u << 20;
constexpr int kRingChunks = 4;
constexpr size_t kRingChunkBytes = 8u << 20;
// Pinned host copies are registered in pieces of this size. Registering a
// whole table holds a lock that stalls other threads' host-to-device copies
// for its duration (440 ms for 434 MiB on ROCm 7, against under 1 ms per
// 32 MiB piece), and a copy may not span two registrations.
constexpr size_t kPinPiece = 32u << 20;
constexpr int64_t kDefaultPredictK = 8;
constexpr int64_t kMaxPredictK = 32;
constexpr size_t kPrefetchEvents = 64;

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

// Experts per token guessed for the next node, at most the routing kernel's
// top-k limit. The provider option qmoe_expert_prefetch_k sets it and 0 turns
// guessing off.
int64_t predictK(RuntimeState *state) {
  const char *name = "qmoe_expert_prefetch_k";
  const char *v = hipdnn_ep_runtime_get_provider_option(state, name);
  if (!v || !v[0]) {
    return kDefaultPredictK;
  }
  char *end = nullptr;
  const unsigned long long n = strtoull(v, &end, 10);
  if (end == v || *end != '\0' || n > kMaxPredictK) {
    fprintf(stderr, "[QMoE offload] ignoring malformed %s='%s'\n", name, v);
    return kDefaultPredictK;
  }
  return static_cast<int64_t>(n);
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
  std::vector<int32_t> free_slots;
  std::vector<uint64_t> pf_seq; // last prefetch copy into the slot, 0 if none
};

// Pinned host copies of the nodes' expert tables, each laid out like the
// resident tables. A thread pins them in node order, as many as the DDR budget
// holds, and publishes each in `node`; until then, and past the budget, a
// node's misses read the file. An expert's rows are read from the file on its
// first miss and marked in `filled`, which only the calling thread touches.
struct HostTables {
  int64_t num_nodes = 0;
  int64_t num_experts = 0;
  int64_t seg_bytes[kSegments] = {};
  size_t seg_off[kSegments] = {};
  size_t table_bytes = 0;
  int64_t planned = 0;
  int device = 0;
  std::unique_ptr<std::atomic<uint8_t *>[]> node;
  std::vector<uint8_t> filled;
  std::atomic<bool> stop{false};
  bool started = false;
#ifdef _WIN32
  HANDLE thread = nullptr;
#else
  pthread_t thread{};
#endif
  // Written by the pinning thread, read after it is joined: each node's
  // mapping, set once all of its pieces are registered.
  std::vector<uint8_t *> mapped;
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

// Maps and registers node n's table, or returns null with nothing held.
uint8_t *pinTable(HostTables *h, int64_t n) {
  const size_t bytes = h->table_bytes;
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
    if (h->stop.load() ||
        hipHostRegister(base + off, std::min(kPinPiece, bytes - off),
                        hipHostRegisterDefault) != hipSuccess) {
      while (p-- > 0) {
        (void)hipHostUnregister(base + p * kPinPiece);
      }
      unmapTable(base, bytes);
      return nullptr;
    }
  }
  h->mapped[n] = base;
  return base;
}

void pinTables(HostTables *h) {
  (void)hipSetDevice(h->device);
  for (int64_t n = 0; n < h->planned && !h->stop.load(); ++n) {
    uint8_t *host = pinTable(h, n);
    if (!host) {
      if (!h->stop.load()) {
        fprintf(stderr,
                "[QMoE offload] pinning stopped at %lld of %lld nodes; the "
                "rest read misses from the file\n",
                (long long)n, (long long)h->planned);
      }
      return;
    }
    h->node[n].store(host);
  }
}

#ifdef _WIN32
DWORD WINAPI pinTablesThread(LPVOID arg) {
  pinTables(static_cast<HostTables *>(arg));
  return 0;
}
#else
void *pinTablesThread(void *arg) {
  pinTables(static_cast<HostTables *>(arg));
  return nullptr;
}
#endif

void destroyHost(RuntimeState *state) {
  auto *h = static_cast<HostTables *>(state->qmoe_expert_host);
  if (!h) {
    return;
  }
  h->stop.store(true);
  if (h->started) {
#ifdef _WIN32
    WaitForSingleObject(h->thread, INFINITE);
    CloseHandle(h->thread);
#else
    pthread_join(h->thread, nullptr);
#endif
  }
  for (int64_t n = 0; n < h->num_nodes; ++n) {
    uint8_t *base = h->mapped[n];
    if (!base) {
      continue;
    }
    for (size_t p = 0; p < pieceCount(h->table_bytes); ++p) {
      (void)hipHostUnregister(base + p * kPinPiece);
    }
    unmapTable(base, h->table_bytes);
  }
  delete h;
  state->qmoe_expert_host = nullptr;
  state->qmoe_expert_host_destroy = nullptr;
}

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

  // The state's pinned host copies, or null when the DDR budget holds none.
  HostTables *host = nullptr;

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

  // Guessed experts per token of the next node (0: no guessing) and the
  // guesses of the last prepare for node predict_node. The cache copies those
  // it lacks on copy_stream after the call's kernels, one expert at a time,
  // each followed by an event: copy number q records pf_events[q %
  // kPrefetchEvents] and marks its slot's Pool::pf_seq with q. A prepare makes
  // the state stream wait only for the last copy into a slot it reads or
  // overwrites; the state stream already waits for copies up to pf_waited.
  int64_t predict_k = 0;
  int64_t predict_node = -1;
  int64_t predict_top_k = 0;
  std::vector<int32_t> predicted;
  std::vector<int32_t> guess_count, guess_first, guess_order;
  std::vector<int64_t> pf_owners;
  std::vector<uint8_t> pf_unused;
  std::array<hipEvent_t, kPrefetchEvents> pf_events{};
  uint64_t pf_last = 0;
  uint64_t pf_waited = 0;
};

// The node's pinned copy, once the pinning thread has published it.
uint8_t *hostTables(const Cache *c, int64_t node) {
  return c->host ? c->host->node[node].load() : nullptr;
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
  for (hipEvent_t &event : c->pf_events) {
    if (event) {
      (void)hipEventDestroy(event);
      event = nullptr;
    }
  }
  // The copy stream has drained, so no slot needs a wait.
  c->pf_waited = c->pf_last;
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
  destroyRing(c);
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

// Registry release hook for `owner`, a RuntimeState that is not in a QMoE call;
// may run on another session's thread.
int releaseCache(void *owner) {
  auto *state = static_cast<RuntimeState *>(owner);
  if (!state->qmoe_expert_cache) {
    return 0;
  }
  // The owner's earlier QMoE calls may still read the pools on its stream.
  (void)hipDeviceSynchronize();
  destroyCache(state);
  state->qmoe_expert_cache_released = true;
  return 1;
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

// The state's pinned host copies for `c`'s layout, planned from the DDR budget
// and pinned in the background on first use. A rebuilt cache of the same
// layout reuses them with whatever they already hold.
HostTables *ensureHost(RuntimeState *state, const Cache *c,
                       size_t table_bytes) {
  auto *h = static_cast<HostTables *>(state->qmoe_expert_host);
  if (h && h->num_nodes == c->num_nodes && h->num_experts == c->num_experts &&
      std::memcmp(h->seg_bytes, c->seg_bytes, sizeof(h->seg_bytes)) == 0) {
    return h;
  }
  destroyHost(state);
  const int64_t budget = ddrBudget(state);
  const int64_t planned =
      table_bytes > 0
          ? std::min<int64_t>(c->num_nodes,
                              budget / static_cast<int64_t>(table_bytes))
          : 0;
  int device = 0;
  if (planned <= 0 || hipGetDevice(&device) != hipSuccess) {
    return nullptr;
  }
  h = new HostTables();
  h->num_nodes = c->num_nodes;
  h->num_experts = c->num_experts;
  std::memcpy(h->seg_bytes, c->seg_bytes, sizeof(h->seg_bytes));
  size_t off = 0;
  for (int j = 0; j < kSegments; ++j) {
    h->seg_off[j] = off;
    off += alignUp(static_cast<size_t>(c->num_experts * c->seg_bytes[j]));
  }
  h->table_bytes = table_bytes;
  h->planned = planned;
  h->device = device;
  h->node.reset(new std::atomic<uint8_t *>[c->num_nodes]);
  for (int64_t n = 0; n < c->num_nodes; ++n) {
    h->node[n].store(nullptr);
  }
  h->filled.assign(c->num_nodes * c->num_experts, 0);
  h->mapped.assign(c->num_nodes, nullptr);
  // Pinning runs at a few GB/s, seconds for a large model, so it is kept off
  // the first call; the nodes it has not reached yet read the file.
#ifdef _WIN32
  h->thread = CreateThread(nullptr, 0, pinTablesThread, h, 0, nullptr);
  h->started = h->thread != nullptr;
#else
  h->started = pthread_create(&h->thread, nullptr, pinTablesThread, h) == 0;
#endif
  if (!h->started) {
    fprintf(stderr, "[QMoE offload] pinned copy not started\n");
  }
  state->qmoe_expert_host = h;
  state->qmoe_expert_host_destroy = destroyHost;
  return h;
}

// Null on failure, with `*out_of_memory` set when the device had too little
// free memory, which a later call may find.
Cache *createCache(RuntimeState *state, const int64_t constants[kSegments],
                   int64_t num_nodes, int64_t num_experts,
                   bool *out_of_memory) {
  *out_of_memory = false;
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
  const size_t resident_bytes =
      bytesForSlots(num_experts, c->seg_bytes) * static_cast<size_t>(num_nodes);
  const int64_t configured = optionBytes(state, "qmoe_expert_gpu_budget_mb");
  int64_t budget = configured;
  bool probed_budget = false;
  if (configured > 0 && state->qmoe_expert_cache_released) {
    // The allocation the cache was released for may still be live.
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess &&
        free_bytes > 0) {
      budget = std::min<int64_t>(budget, static_cast<int64_t>(free_bytes) -
                                             kReserveBytes);
    }
  }
  if (configured <= 0) {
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
      budget = static_cast<int64_t>(probed) - kReserveBytes;
      probed_budget = true;
    }
  }
  // A probed budget can exceed what an iGPU carve-out backs, so it only sizes
  // a slot cache and never selects resident tables.
  c->resident = !probed_budget && budget > 0 &&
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
    *out_of_memory = true;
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
      (void)hipGetLastError();
      pool.base = nullptr;
      state->qmoe_expert_cache = c;
      destroyCache(state);
      *out_of_memory = true;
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
    pool.free_slots.reserve(pool.slots);
    pool.pf_seq.assign(pool.slots, 0);
    for (int32_t s = static_cast<int32_t>(pool.slots) - 1; s >= 0; --s) {
      pool.free_slots.push_back(s);
    }
  }
  if (!c->resident) {
    c->host = ensureHost(state, c, resident_bytes / num_nodes);
    c->predict_k = c->host ? predictK(state) : 0;
    const int64_t pinned_nodes = c->host ? c->host->planned : 0;
    // Unconditional: decode through the slot cache is much slower than with
    // resident experts, and nothing else tells the user which one ran.
    fprintf(stderr,
            "[QMoE offload] warning: expert tables need %zu bytes but %lld "
            "bytes are available; serving %lld experts from %lld slots in "
            "%lld pools; %lld of %lld nodes keep their tables in %zu bytes "
            "of pinned host memory, pinned in the background\n",
            resident_bytes, (long long)std::max<int64_t>(budget, 0),
            (long long)all, (long long)total, (long long)n_pools,
            (long long)pinned_nodes, (long long)num_nodes,
            static_cast<size_t>(pinned_nodes) * (resident_bytes / num_nodes));
  }

  state->qmoe_expert_cache = c;
  state->qmoe_expert_cache_destroy = destroyCache;
  int device = 0;
  if (hipGetDevice(&device) == hipSuccess) {
    hipdnn_ep_qmoe_cache_register(state, device, releaseCache);
  }
  return c;
}

constexpr int kOutOfMemory = -2;

// 0 on success; kOutOfMemory when the node's resident tables do not fit, -1
// on a layout or read error.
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
      (void)hipGetLastError();
      c->node_base[node] = nullptr;
      fprintf(stderr, "[QMoE offload] expert alloc of %zu bytes failed\n",
              bytes);
      return kOutOfMemory;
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
          return kOutOfMemory;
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

// Queues the copies of the misses' rows, already in the pinned copy `host`,
// to their slots on `stream`.
int copyMisses(Cache *c, const uint8_t *host, Pool &pool, hipStream_t stream) {
  const HostTables *h = c->host;
  const auto &misses = c->misses;
  const size_t nm = misses.size();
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
              h->seg_off[j] + static_cast<size_t>(misses[m].second) * sb,
              run * sb, stream)) {
        fprintf(stderr, "[QMoE offload] expert upload failed\n");
        return -1;
      }
    }
    m += run;
  }
  return 0;
}

// Pinned rows are written once, before their first copy, and never reused for
// another expert, so in-flight copies need no synchronization.
int loadFromHost(RuntimeState *state, Cache *c, int64_t node, uint8_t *host,
                 Pool &pool, hipStream_t stream) {
  HostTables *h = c->host;
  const int64_t base = node * c->num_experts;
  const auto &misses = c->misses;
  const size_t nm = misses.size();
  for (int j = 0; j < kSegments; ++j) {
    const size_t sb = static_cast<size_t>(c->seg_bytes[j]);
    if (sb == 0) {
      continue;
    }
    const DiskConstant &dc = state->disk_constants[c->node_constants[node][j]];
    uint8_t *table = host + h->seg_off[j];
    for (size_t m = 0; m < nm;) {
      const int32_t e = misses[m].second;
      if (h->filled[base + e]) {
        ++m;
        continue;
      }
      size_t run = 1;
      while (m + run < nm &&
             misses[m + run].second == e + static_cast<int32_t>(run) &&
             !h->filled[base + e + static_cast<int64_t>(run)]) {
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
    h->filled[base + miss.second] = 1;
  }
  return copyMisses(c, host, pool, stream);
}

// Uploads the misses to their slots and makes `stream` wait for them. The host
// waits only to reuse a ring chunk, never for the last uploads.
int loadMisses(RuntimeState *state, Cache *c, int64_t node, Pool &pool,
               hipStream_t stream) {
  // Expert order makes adjacent misses one contiguous read per segment.
  std::sort(c->misses.begin(), c->misses.end(),
            [](const auto &a, const auto &b) { return a.second < b.second; });
  if (uint8_t *host = hostTables(c, node)) {
    return loadFromHost(state, c, node, host, pool, stream);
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
                 int64_t num_tokens, int64_t k, int64_t predict_k,
                 const void *pools_out[6]) {
  RuntimeState *state = ctx->state;
  Cache *c = ctx->cache;
  const int64_t node = ctx->node;
  Pool &pool = c->pools[c->node_pool[node]];
  hipStream_t stream = state->stream;
  const int64_t routes = num_tokens * k;
  const int64_t guesses = num_tokens * predict_k;
  const size_t idx_bytes = static_cast<size_t>(routes) * sizeof(int32_t);
  const size_t read_bytes =
      static_cast<size_t>(routes + guesses) * sizeof(int32_t);

  c->misses.clear();
  c->predict_node = -1;
  // The previous call's slot-id upload may still read host_idx, so it is
  // only replaced after the stream drains.
  if ((read_bytes > c->host_idx_cap &&
       (hipStreamSynchronize(stream) != hipSuccess ||
        growPinned(reinterpret_cast<void **>(&c->host_idx), &c->host_idx_cap,
                   read_bytes) != 0)) ||
      hipMemcpyAsync(c->host_idx, d_expert_indices, read_bytes,
                     hipMemcpyDeviceToHost, stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    fprintf(stderr, "[QMoE offload] expert index readback failed\n");
    return -1;
  }
  if (guesses > 0 && node + 1 < c->num_nodes) {
    c->predicted.assign(c->host_idx + routes, c->host_idx + routes + guesses);
    c->predict_node = node + 1;
    c->predict_top_k = k;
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

  c->eviction->observe(node, k, c->demand);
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

  // A prefetch copy may still be writing a slot this call reads or
  // overwrites; the copy stream is in order, so the last one covers them all.
  uint64_t copied = 0;
  for (int32_t e : c->demand) {
    copied = std::max(copied, pool.pf_seq[c->key_slot[base + e]]);
  }
  if (copied > c->pf_waited) {
    hipEvent_t event = c->pf_events[copied % kPrefetchEvents];
    if (event && hipStreamWaitEvent(stream, event, 0) != hipSuccess) {
      fprintf(stderr, "[QMoE offload] expert prefetch wait failed\n");
      return -1;
    }
    c->pf_waited = copied;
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
// written, so they are released once the uploads it queued have finished;
// only this call fails.
int prepare(void *ctx_ptr, void *d_expert_indices, void *d_order_ids,
            int64_t num_tokens, int64_t k, int64_t predict_k,
            const void *pools_out[6]) {
  auto *ctx = static_cast<PrepareCtx *>(ctx_ptr);
  Cache *c = ctx->cache;
  if (c->upload_failed) {
    return -1;
  }
  const int rc = prepareSlots(ctx, d_expert_indices, d_order_ids, num_tokens, k,
                              predict_k, pools_out);
  if (rc != 0) {
    if (c->copy_stream && hipStreamSynchronize(c->copy_stream) != hipSuccess) {
      fprintf(stderr, "[QMoE offload] expert uploads could not be drained; "
                      "later offloaded calls fail\n");
      c->upload_failed = true;
      return rc;
    }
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

// Copies the guessed experts of node predict_node that the cache lacks, and
// whose rows its pinned copy already holds, into slots of the node's pool on
// the copy stream, after the current call's kernels are queued. The most often
// guessed go first, then by rank, so that the next call, which waits only up
// to the last copy it reads, rarely waits behind a wrong guess. Free slots go
// first, then the eviction policy's victims for the guessed node, never the
// current call's experts, the only slots that queued kernels still read (the
// call's readback drained the state stream), nor guessed experts already
// cached. A guess is only a hint, so failures fall back to loading on demand.
void prefetchNext(Cache *c, int64_t current) {
  const int64_t node = c->predict_node;
  c->predict_node = -1;
  uint8_t *host = node >= 0 ? hostTables(c, node) : nullptr;
  if (!host || ensureRing(c) != 0) {
    return;
  }
  for (hipEvent_t &event : c->pf_events) {
    if (!event &&
        hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess) {
      event = nullptr;
      return;
    }
  }
  Pool &pool = c->pools[c->node_pool[node]];
  const HostTables *h = c->host;
  const int64_t E = c->num_experts;

  auto &count = c->guess_count;
  auto &first = c->guess_first;
  auto &order = c->guess_order;
  count.assign(E, 0);
  first.assign(E, 0);
  order.clear();
  for (size_t i = 0; i < c->predicted.size(); ++i) {
    const int32_t e = c->predicted[i];
    if (e < 0 || e >= E) {
      continue;
    }
    if (count[e]++ == 0) {
      first[e] = static_cast<int32_t>(i);
      order.push_back(e);
    }
  }
  std::stable_sort(order.begin(), order.end(),
                   [&](int32_t a, int32_t b) { return count[a] > count[b]; });

  // Guessed experts to copy, in copy order, and the slots no copy may take.
  size_t wanted = 0;
  auto &owners = c->pf_owners;
  owners = pool.owner;
  for (const int32_t e : order) {
    const int64_t key = node * E + e;
    if (c->key_slot[key] >= 0) {
      owners[c->key_slot[key]] = -1;
    } else if (h->filled[key]) {
      order[wanted++] = e;
    }
  }
  order.resize(wanted);
  if (c->node_pool[current] == c->node_pool[node]) {
    for (int32_t e : c->demand) {
      owners[c->key_slot[current * E + e]] = -1;
    }
  }
  const size_t free_count = std::min(wanted, pool.free_slots.size());
  size_t evictable = 0;
  for (int64_t key : owners) {
    evictable += key >= 0;
  }
  c->pf_unused.assign(E, 0);
  if (!c->eviction->selectVictims(node, c->predict_top_k, owners, c->pf_unused,
                                  std::min(wanted - free_count, evictable),
                                  c->victims)) {
    return;
  }

  size_t victim = 0;
  for (const int32_t e : order) {
    const int64_t key = node * E + e;
    int32_t s;
    if (!pool.free_slots.empty()) {
      s = pool.free_slots.back();
      pool.free_slots.pop_back();
    } else if (victim < c->victims.size()) {
      s = c->victims[victim++];
      c->key_slot[pool.owner[s]] = -1;
    } else {
      break;
    }
    pool.owner[s] = key;
    c->key_slot[key] = s;
    c->misses.assign(1, {s, e});
    const uint64_t seq = c->pf_last + 1;
    if (copyMisses(c, host, pool, c->copy_stream) != 0 ||
        hipEventRecord(c->pf_events[seq % kPrefetchEvents], c->copy_stream) !=
            hipSuccess) {
      // Copies already queued may still land, so the slot is released only
      // after the copy stream drains.
      (void)hipStreamSynchronize(c->copy_stream);
      c->pf_waited = c->pf_last;
      c->key_slot[key] = -1;
      pool.owner[s] = -1;
      pool.free_slots.push_back(s);
      break;
    }
    c->pf_last = seq;
    pool.pf_seq[s] = seq;
  }
  c->misses.clear();
}

// Resolves the expert operands of one offloaded call, creating the cache if
// there is none.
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
                    &out_of_memory);
    if (!c) {
      if (out_of_memory) {
        fprintf(stderr, "[QMoE offload] not enough device memory for the "
                        "expert cache; the next QMoE call tries again\n");
      } else {
        state->qmoe_expert_cache_failed = true;
      }
      return -1;
    }
    if (!c->resident) {
      c->node_ctx.resize(num_nodes);
      c->node_hook.resize(num_nodes);
      for (int64_t n = 0; n < num_nodes; ++n) {
        c->node_ctx[n] = {state, c, n};
        c->node_hook[n] = {c->pools[c->node_pool[n]].slots, prepare,
                           &c->node_ctx[n], nullptr, 0};
      }
    }
  }
  const int registered =
      c->num_nodes != num_nodes || c->num_experts != num_experts
          ? -1
          : registerNode(state, c, node, offload->constants);
  if (registered == kOutOfMemory) {
    // Planned from memory another allocation has since taken; the next call
    // plans the cache around what is free then.
    releaseCache(state);
    fprintf(stderr, "[QMoE offload] not enough device memory for the "
                    "expert cache; the next QMoE call rebuilds it\n");
    return -1;
  }
  if (registered != 0) {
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

} // namespace

int qmoe_expert_cache_run(RuntimeState *state,
                          const hipdnn_qmoe_offload_t *offload,
                          int64_t num_experts,
                          int (*run)(void *ctx, const void *const tables[6],
                                     const QMoEExpertHook *hook),
                          void *ctx) {
  if (!state) {
    fprintf(stderr, "wrap_qmoe: invalid expert offload arguments\n");
    return -1;
  }
  int rc = 0;
  for (int attempt = 0; attempt < 2; ++attempt) {
    const void *tables[kSegments] = {};
    const QMoEExpertHook *hook = nullptr;
    hipdnn_ep_state_set_qmoe_expert_cache_busy(state, true);
    state->workspace_unmet = 0;
    rc = bindExperts(state, offload, num_experts, tables, &hook);
    auto *c = static_cast<Cache *>(state->qmoe_expert_cache);
    QMoEExpertHook guessing;
    if (rc == 0 && hook && offload->next_router_probs && c->predict_k > 0) {
      guessing = *hook;
      guessing.next_router_probs = offload->next_router_probs;
      guessing.predict_k = c->predict_k;
      hook = &guessing;
    }
    if (rc == 0) {
      rc = run(ctx, tables, hook);
    }
    if (rc == 0 && hook) {
      prefetchNext(c, offload->node);
    }
    hipdnn_ep_state_set_qmoe_expert_cache_busy(state, false);
    const size_t unmet = state->workspace_unmet;
    if (rc == 0 || unmet == 0) {
      break;
    }
    if (attempt > 0) {
      fprintf(stderr, "wrap_qmoe: workspace of %zu bytes cannot be allocated\n",
              unmet);
      break;
    }
    // The workspace of a larger shape did not fit beside the cache, which was
    // sized at an earlier call and could not yield while busy. Grow it now,
    // releasing caches only if memory is still short, this state's first; a
    // released cache is rebuilt around the workspace.
    if (hipdnn_ep_state_ensure_workspace(state, unmet) != 0) {
      break;
    }
  }
  return rc;
}
