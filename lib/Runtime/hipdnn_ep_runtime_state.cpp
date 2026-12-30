/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "debug_log.h"
#include "hip/artifact_abi.h"
#include "hip/init_config_abi.h"
#include "hip/timing.h"
#include "hip_cleanup.h"
#include "hipdnn_ep_runtime.h"
#include "oom_retry.h"
#include "op_profile.h"
#include "residency_budget.h"
#include "runtime_state_internal.h"
#include "transient_arena.h"

#if defined(HIPDNN_EP_REAL_RUNTIME)
#include "gqa_autotune.h"
#include "hip_custom_kernels.h"
#endif

#include "model_metadata_generated.h"
#include "morphizen-foundation/file_io.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#if defined(HIPDNN_EP_REAL_RUNTIME)
#include <dxgi1_4.h>
#include <pdh.h>
#include <wchar.h>
#endif
#else
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {
using ProviderOptions = std::unordered_map<std::string, std::string>;

bool range_in_file(int64_t offset, size_t size, uint64_t file_size) {
  return offset >= 0 && size > 0 && static_cast<uint64_t>(offset) < file_size &&
         size <= file_size - static_cast<uint64_t>(offset);
}

// Maps bytes [offset, offset + size) of the file read-only and returns the
// address of `offset`, or nullptr. *view and *view_size are what unmap_file
// takes; the view outlives the closed handles. Only the range is mapped because
// Windows charges page tables for the whole view against the commit limit.
const uint8_t *map_file_range_readonly(const char *path, int64_t offset,
                                       size_t size, void **view,
                                       size_t *view_size) {
  *view = nullptr;
  *view_size = 0;
#ifdef _WIN32
  HANDLE file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    return nullptr;
  }
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  const size_t lead =
      static_cast<size_t>(offset % info.dwAllocationGranularity);
  LARGE_INTEGER file_size;
  if (GetFileSizeEx(file, &file_size) &&
      range_in_file(offset, size, static_cast<uint64_t>(file_size.QuadPart))) {
    HANDLE mapping =
        CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping) {
      ULARGE_INTEGER start;
      start.QuadPart = static_cast<uint64_t>(offset) - lead;
      *view = MapViewOfFile(mapping, FILE_MAP_READ, start.HighPart,
                            start.LowPart, lead + size);
      CloseHandle(mapping);
    }
  }
  CloseHandle(file);
#else
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    return nullptr;
  }
  const size_t lead = static_cast<size_t>(offset % sysconf(_SC_PAGESIZE));
  struct stat st;
  if (fstat(fd, &st) == 0 &&
      range_in_file(offset, size, static_cast<uint64_t>(st.st_size))) {
    void *mapped = mmap(nullptr, lead + size, PROT_READ, MAP_SHARED, fd,
                        static_cast<off_t>(offset - lead));
    *view = mapped == MAP_FAILED ? nullptr : mapped;
  }
  close(fd);
#endif
  if (!*view) {
    return nullptr;
  }
  *view_size = lead + size;
  return static_cast<const uint8_t *>(*view) + lead;
}

// Session transient arena: one device allocation made right after the
// constants blob, before the host application allocates its own long-lived
// buffers (e.g. a KV cache). Pools, workspace and op scratch first grow on the
// first inference; serving them from the arena keeps their placement
// independent of what was allocated in between. Requests that do not fit fall
// back to hipMalloc. See docs/design/pool-allocs-memory-planning.md.
//
// Sizing: provider option transient_arena_mb, else
// HIPDNN_EP_TRANSIENT_ARENA_MB, else kDefaultArenaMiB for sessions with at
// least kArenaMinConstantsMiB of constants (small models reserve nothing). The
// default covers the first-inference transients of a chunked-prefill MoE
// decoder session; larger demands spill to hipMalloc.
constexpr size_t kDefaultArenaMiB = 128;
constexpr size_t kArenaMinConstantsMiB = 256;
constexpr size_t kMaxArenaMiB = 4096;
constexpr double kMiB = 1024.0 * 1024.0;

// Budget from the provider option residency_budget_mb; 0 disables the limit.
// Returns false when it is unset or malformed.
static bool configured_budget_bytes(RuntimeState *state, size_t *bytes) {
  const char *v =
      hipdnn_ep_runtime_get_provider_option(state, "residency_budget_mb");
  if (!v || !v[0]) {
    return false;
  }
  char *end = nullptr;
  const unsigned long long mib = strtoull(v, &end, 10);
  if (v[0] < '0' || v[0] > '9' || *end != '\0' || mib > (1ull << 30)) {
    fprintf(stderr, "[RESIDENCY] ignoring malformed residency_budget_mb='%s'\n",
            v);
    return false;
  }
  *bytes = static_cast<size_t>(mib) << 20;
  return true;
}

struct TransientArena {
  char *base = nullptr;
  // Bytes charged to the device budget for `base`. Kept separate from
  // blocks.size(): the allocator rounds its region down to kAlign, so releasing
  // size() would leak the rounded-off tail every session.
  size_t reserved_bytes = 0;
  hipdnn_ep::TransientArenaAllocator blocks;
  std::unordered_map<void *, size_t> direct_live; // fallback ptr -> bytes
  size_t live = 0, live_hwm = 0;                  // arena + fallback

  void track(const RuntimeState *state, size_t bytes, bool in_arena) {
    live += bytes;
    live_hwm = std::max(live_hwm, live);
    RUNTIME_DEBUG_LOG("[ARENA] alloc state=%p bytes=%zu %s arena_used_mb=%.1f "
                      "live_mb=%.1f hwm_mb=%.1f\n",
                      static_cast<const void *>(state), bytes,
                      in_arena ? "arena" : "fallback", blocks.used() / kMiB,
                      live / kMiB, live_hwm / kMiB);
  }
};

// Returns the arena size in MiB; malformed values keep the default.
size_t transient_arena_mib(RuntimeState *state, size_t constants_bytes) {
  const char *v =
      hipdnn_ep_runtime_get_provider_option(state, "transient_arena_mb");
  const char *source = "provider option transient_arena_mb";
  if (!v || !v[0]) {
    v = getenv("HIPDNN_EP_TRANSIENT_ARENA_MB");
    source = "HIPDNN_EP_TRANSIENT_ARENA_MB";
  }
  const size_t fallback =
      constants_bytes >= (kArenaMinConstantsMiB << 20) ? kDefaultArenaMiB : 0;
  if (!v || !v[0])
    return fallback;
  char *end = nullptr;
  const unsigned long long mib = strtoull(v, &end, 10);
  if (end == v || *end != '\0') {
    fprintf(stderr, "[ARENA] ignoring malformed %s='%s'\n", source, v);
    return fallback;
  }
  return std::min<size_t>(static_cast<size_t>(mib), kMaxArenaMiB);
}

void create_transient_arena(RuntimeState *state, size_t constants_bytes) {
  if (state->transient_arena)
    return;
  const size_t bytes = transient_arena_mib(state, constants_bytes) << 20;
  if (bytes == 0)
    return;
  if (hipdnn_ep_residency_budget_reserve(bytes) != 0) {
    fprintf(stderr,
            "[ARENA] skipping the transient arena: it does not fit in the "
            "device budget. Transient buffers will use hipMalloc.\n");
    return;
  }
  void *p = nullptr;
  if (hipMalloc(&p, bytes) != hipSuccess) {
    (void)hipGetLastError();
    hipdnn_ep_state_release_device_bytes(bytes);
    fprintf(stderr,
            "[ARENA] hipMalloc(%zu) for the transient arena failed; "
            "transient buffers use hipMalloc\n",
            bytes);
    return;
  }
  auto *a = new TransientArena();
  a->base = static_cast<char *>(p);
  a->reserved_bytes = bytes;
  a->blocks.init(bytes);
  state->transient_arena = a;
  RUNTIME_DEBUG_LOG("[ARENA] create state=%p base=%p bytes=%zu\n",
                    static_cast<void *>(state), p, bytes);
}

void destroy_transient_arena(RuntimeState *state) {
  auto *a = static_cast<TransientArena *>(state->transient_arena);
  if (!a)
    return;
  RUNTIME_DEBUG_LOG("[ARENA] state=%p arena_mb=%.1f arena_hwm_mb=%.1f "
                    "transient_hwm_mb=%.1f hits=%zu misses=%zu miss_mb=%.1f\n",
                    static_cast<void *>(state), a->blocks.size() / kMiB,
                    a->blocks.highWaterMark() / kMiB, a->live_hwm / kMiB,
                    a->blocks.hits(), a->blocks.misses(),
                    a->blocks.missBytes() / kMiB);
  HIP_CLEANUP(hipFree(a->base));
  hipdnn_ep_state_release_device_bytes(a->reserved_bytes);
  delete a;
  state->transient_arena = nullptr;
}
} // namespace

#if defined(_WIN32) && defined(HIPDNN_EP_REAL_RUNTIME)
// Sizes of the shared system memory segment and the carve-out of adapter
// `luid`; left alone when unknown.
static void adapter_memory_bytes(const LUID &luid, size_t &shared,
                                 size_t &carve_out) {
  HMODULE dxgi =
      LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!dxgi) {
    return;
  }
  using CreateFactory = HRESULT(WINAPI *)(REFIID, void **);
  auto create = reinterpret_cast<CreateFactory>(
      reinterpret_cast<void *>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
  IDXGIFactory4 *factory = nullptr;
  if (create && SUCCEEDED(create(__uuidof(IDXGIFactory4),
                                 reinterpret_cast<void **>(&factory)))) {
    IDXGIAdapter1 *adapter = nullptr;
    if (SUCCEEDED(
            factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter1),
                                       reinterpret_cast<void **>(&adapter)))) {
      DXGI_ADAPTER_DESC1 desc = {};
      if (SUCCEEDED(adapter->GetDesc1(&desc))) {
        shared = desc.SharedSystemMemory;
        carve_out = desc.DedicatedVideoMemory;
      }
      adapter->Release();
    }
    factory->Release();
  }
  FreeLibrary(dxgi);
}

struct IgpuUsage {
  int64_t shared = 0;
  int64_t carve_out = 0;
};

// Counters on the memory usage of one adapter, across all processes.
// Kept open: loading pdh.dll and opening a query cost tens of milliseconds,
// a sample on an open query microseconds.
struct IgpuUsageQuery {
  HMODULE pdh = nullptr;
  PDH_HQUERY query = nullptr;
  PDH_HCOUNTER shared = nullptr;
  PDH_HCOUNTER carve_out = nullptr;
  PDH_STATUS(WINAPI *collect)(PDH_HQUERY) = nullptr;
  PDH_STATUS(WINAPI *format)
  (PDH_HCOUNTER, DWORD, LPDWORD, PPDH_FMT_COUNTERVALUE) = nullptr;
  PDH_STATUS(WINAPI *close)(PDH_HQUERY) = nullptr;
  // The stream thread and the QMoE pin thread both sample.
  SRWLOCK lock = SRWLOCK_INIT;
};

static IgpuUsageQuery *open_igpu_usage_query(const LUID &luid, unsigned phys) {
  HMODULE pdh =
      LoadLibraryExW(L"pdh.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!pdh) {
    return nullptr;
  }
  using OpenQuery = PDH_STATUS(WINAPI *)(LPCWSTR, DWORD_PTR, PDH_HQUERY *);
  using AddCounter =
      PDH_STATUS(WINAPI *)(PDH_HQUERY, LPCWSTR, DWORD_PTR, PDH_HCOUNTER *);
  auto open = reinterpret_cast<OpenQuery>(
      reinterpret_cast<void *>(GetProcAddress(pdh, "PdhOpenQueryW")));
  auto add = reinterpret_cast<AddCounter>(
      reinterpret_cast<void *>(GetProcAddress(pdh, "PdhAddEnglishCounterW")));
  auto *q = new IgpuUsageQuery();
  q->pdh = pdh;
  q->collect = reinterpret_cast<decltype(q->collect)>(
      reinterpret_cast<void *>(GetProcAddress(pdh, "PdhCollectQueryData")));
  q->format = reinterpret_cast<decltype(q->format)>(reinterpret_cast<void *>(
      GetProcAddress(pdh, "PdhGetFormattedCounterValue")));
  q->close = reinterpret_cast<decltype(q->close)>(
      reinterpret_cast<void *>(GetProcAddress(pdh, "PdhCloseQuery")));
  auto add_usage = [&](const wchar_t *name, PDH_HCOUNTER *counter) {
    wchar_t path[128];
    swprintf(path, 128,
             L"\\GPU Adapter Memory(luid_0x%08lX_0x%08lX_phys_%u)\\%ls Usage",
             static_cast<unsigned long>(luid.HighPart), luid.LowPart, phys,
             name);
    return add(q->query, path, 0, counter) == ERROR_SUCCESS;
  };
  if (!open || !add || !q->collect || !q->format || !q->close ||
      open(nullptr, 0, &q->query) != ERROR_SUCCESS) {
    FreeLibrary(pdh);
    delete q;
    return nullptr;
  }
  if (!add_usage(L"Shared", &q->shared) ||
      !add_usage(L"Dedicated", &q->carve_out)) {
    q->close(q->query);
    FreeLibrary(pdh);
    delete q;
    return nullptr;
  }
  return q;
}

static bool sample_igpu_usage(IgpuUsageQuery *q, IgpuUsage &usage) {
  AcquireSRWLockExclusive(&q->lock);
  PDH_FMT_COUNTERVALUE shared = {};
  PDH_FMT_COUNTERVALUE carve_out = {};
  const bool ok =
      q->collect(q->query) == ERROR_SUCCESS &&
      q->format(q->shared, PDH_FMT_LARGE, nullptr, &shared) == ERROR_SUCCESS &&
      q->format(q->carve_out, PDH_FMT_LARGE, nullptr, &carve_out) ==
          ERROR_SUCCESS;
  ReleaseSRWLockExclusive(&q->lock);
  usage.shared = shared.largeValue;
  usage.carve_out = carve_out.largeValue;
  return ok;
}
#endif

static void close_igpu_usage_query(RuntimeState *state) {
#if defined(_WIN32) && defined(HIPDNN_EP_REAL_RUNTIME)
  if (auto *q = static_cast<IgpuUsageQuery *>(state->igpu_usage_query)) {
    q->close(q->query);
    FreeLibrary(q->pdh);
    delete q;
    state->igpu_usage_query = nullptr;
  }
#else
  (void)state;
#endif
}

int64_t hipdnn_ep_state_igpu_shared_headroom(RuntimeState *state) {
#if defined(_WIN32) && defined(HIPDNN_EP_REAL_RUNTIME)
  if (!state) {
    return -1;
  }
  if (!state->igpu_probed) {
    state->igpu_probed = true;
    int device = 0;
    int integrated = 0;
    char luid_bytes[8] = {};
    unsigned int node_mask = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated,
                              device) != hipSuccess ||
        !integrated) {
      (void)hipGetLastError();
      return -1;
    }
    if (hipDeviceGetLuid(luid_bytes, &node_mask, device) == hipSuccess) {
      LUID luid;
      std::memcpy(&luid, luid_bytes, sizeof(luid));
      unsigned phys = 0;
      while (node_mask > 1 && !(node_mask & 1u)) {
        node_mask >>= 1;
        ++phys;
      }
      adapter_memory_bytes(luid, state->igpu_shared_bytes,
                           state->igpu_carve_out_bytes);
      if (state->igpu_shared_bytes != 0) {
        state->igpu_usage_query = open_igpu_usage_query(luid, phys);
      }
    } else {
      (void)hipGetLastError();
    }
    auto *opened = static_cast<IgpuUsageQuery *>(state->igpu_usage_query);
    IgpuUsage usage;
    if (!opened || !sample_igpu_usage(opened, usage)) {
      fprintf(stderr,
              "[RESIDENCY] shared GPU memory usage is unavailable; allocations "
              "are not checked against it (state=%p)\n",
              static_cast<void *>(state));
    }
  }
  auto *q = static_cast<IgpuUsageQuery *>(state->igpu_usage_query);
  IgpuUsage used;
  if (!q || !sample_igpu_usage(q, used)) {
    return -1;
  }
  return std::max<int64_t>(
      static_cast<int64_t>(state->igpu_shared_bytes) - used.shared, 0);
#else
  (void)state;
  return -1;
#endif
}

// hipMalloc needs more free carve-out than the request to place it there. On a
// Radeon 8060S, 64 MiB more was not enough and 256 MiB was.
constexpr int64_t kIgpuCarveOutSlackBytes = 512ll << 20;

int64_t hipdnn_ep_state_igpu_carve_out_room(RuntimeState *state) {
#if defined(_WIN32) && defined(HIPDNN_EP_REAL_RUNTIME)
  if (!state || state->igpu_spilled) {
    return 0;
  }
  auto *q = static_cast<IgpuUsageQuery *>(state->igpu_usage_query);
  IgpuUsage used;
  if (!q || !sample_igpu_usage(q, used)) {
    return 0;
  }
  return std::max<int64_t>(static_cast<int64_t>(state->igpu_carve_out_bytes) -
                               used.carve_out - kIgpuCarveOutSlackBytes,
                           0);
#else
  (void)state;
  return 0;
#endif
}

// Smaller changes do not stand out from what else moves the usage counters.
constexpr int64_t kIgpuMinTrackedBytes = 64ll << 20;

hipError_t hipdnn_ep_state_igpu_malloc(RuntimeState *state, void **ptr,
                                       size_t bytes) {
#if defined(_WIN32) && defined(HIPDNN_EP_REAL_RUNTIME)
  auto *q = state && static_cast<int64_t>(bytes) >= kIgpuMinTrackedBytes
                ? static_cast<IgpuUsageQuery *>(state->igpu_usage_query)
                : nullptr;
  IgpuUsage before;
  IgpuUsage after;
  const bool sampled = q && sample_igpu_usage(q, before);
  const hipError_t err = hipMalloc(ptr, bytes);
  if (err != hipSuccess || !sampled || !sample_igpu_usage(q, after)) {
    return err;
  }
  // The QMoE pin thread can raise the shared usage at the same time, so an
  // allocation that shows up in the carve-out has not spilled.
  const int64_t size = static_cast<int64_t>(bytes);
  if (after.shared - before.shared < size / 2 ||
      after.carve_out - before.carve_out >= size / 2) {
    return hipSuccess;
  }
  state->igpu_spilled = true;
  const int64_t shared = static_cast<int64_t>(state->igpu_shared_bytes);
  if (!state->qmoe_expert_cache_reclaim ||
      std::max(before.shared + size, after.shared) <= shared) {
    return hipSuccess;
  }
  fprintf(stderr,
          "[RESIDENCY] %zu bytes overfilled the shared GPU memory, which had "
          "%lld left (state=%p). HIP cannot recover from this; restart the "
          "process.\n",
          bytes, (long long)std::max<int64_t>(shared - before.shared, 0),
          static_cast<void *>(state));
  *ptr = nullptr;
  return hipErrorLaunchFailure;
#else
  (void)state;
  return hipMalloc(ptr, bytes);
#endif
}

hipError_t hipdnn_ep_state_igpu_free(RuntimeState *state, void *ptr) {
#if defined(_WIN32) && defined(HIPDNN_EP_REAL_RUNTIME)
  auto *q = state && state->igpu_spilled
                ? static_cast<IgpuUsageQuery *>(state->igpu_usage_query)
                : nullptr;
  IgpuUsage before;
  IgpuUsage after;
  const bool sampled = q && sample_igpu_usage(q, before);
  const hipError_t err = hipFree(ptr);
  if (err == hipSuccess && sampled && sample_igpu_usage(q, after) &&
      before.carve_out - after.carve_out >= kIgpuMinTrackedBytes) {
    state->igpu_spilled = false;
  }
  return err;
#else
  (void)state;
  return hipFree(ptr);
#endif
}

// Headroom an integrated GPU's shared segment keeps for allocations that are
// not charged, such as the tensors ORT allocates. Below the 1 GiB that slot
// planning and pinned copies leave, so ordinary allocations do not reclaim.
constexpr int64_t kIgpuSharedMarginBytes = 512ll << 20;

// -1 unless the state has a slot cache: reclaim can make room there, while
// elsewhere refusing could fail an allocation the carve-out would have served.
static int64_t checked_igpu_headroom(RuntimeState *state) {
  if (!state || !state->qmoe_expert_cache_reclaim) {
    return -1;
  }
  return hipdnn_ep_state_igpu_shared_headroom(state);
}

static size_t reclaim_device_bytes(RuntimeState *state, size_t missing) {
  size_t got = 0;
  // A busy state is excluded from the registry. Its own call can still
  // release an unlocked pool through the existing per-state reclaimer.
  if (state && state->qmoe_expert_cache_busy &&
      state->qmoe_expert_cache_reclaim) {
    got = state->qmoe_expert_cache_reclaim(state, missing);
  }
  if (!got) {
    int device = -1;
    if (hipGetDevice(&device) == hipSuccess)
      got = hipdnn_ep_qmoe_cache_release_one(device, state, missing);
  }
  return got;
}

static void log_device_budget_exhausted(RuntimeState *state, size_t bytes) {
  size_t budget = 0;
  size_t reserved = 0;
  size_t peak = 0;
  size_t rejects = 0;
  hipdnn_ep_residency_budget_stats(&budget, &reserved, &peak, &rejects);
  fprintf(stderr,
          "[RESIDENCY] budget exhausted: %zu bytes requested, %zu of %zu "
          "already reserved (state=%p). Raise residency_budget_mb (0 "
          "disables the limit).\n",
          bytes, reserved, budget, static_cast<void *>(state));
}

// Charges one request to the process budget, and refuses it when it would take
// the margin of an integrated GPU's shared segment and the carve-out has no
// room for it either.
struct DeviceReservation {
  RuntimeState *state;
  size_t bytes;
  int64_t margin = kIgpuSharedMarginBytes;
  bool shared_full = false;
  size_t missing_shared = 0;
  size_t freed = 0;

  int reserve() {
    shared_full = false;
    const int result = hipdnn_ep_residency_budget_reserve(bytes);
    if (result != 0) {
      return result;
    }
    const int64_t headroom = checked_igpu_headroom(state);
    const int64_t shortfall =
        headroom < 0 ? 0 : static_cast<int64_t>(bytes) + margin - headroom;
    if (shortfall <= 0) {
      return 0;
    }
    if (static_cast<int64_t>(bytes) <=
        hipdnn_ep_state_igpu_carve_out_room(state)) {
      RUNTIME_DEBUG_LOG("[RESIDENCY] %zu bytes admitted to the carve-out, "
                        "%lld left in the shared GPU memory (state=%p)\n",
                        bytes, (long long)headroom, static_cast<void *>(state));
      return 0;
    }
    hipdnn_ep_residency_budget_release(bytes);
    shared_full = true;
    // The measured usage can lag behind what was freed, so a shortfall that
    // has not shrunk is not added to the first one.
    missing_shared = std::max(missing_shared, static_cast<size_t>(shortfall));
    return HIPDNN_EP_RESIDENCY_SHORTFALL;
  }

  // Freed bytes only count once the shared usage drops: a pool that sat in the
  // carve-out makes no room in the shared segment, and HIP can keep a freed
  // pool cached until the next one is freed.
  size_t reclaim(size_t missing) {
    if (shared_full) {
      missing = missing_shared > freed ? missing_shared - freed : 0;
    }
    const size_t got = reclaim_device_bytes(state, missing);
    freed += got;
    return got;
  }

  // Once reclaim cannot restore the margin, the request may use it.
  bool give_up_margin() {
    if (!shared_full || margin == 0) {
      return false;
    }
    margin = 0;
    return true;
  }

  void log_exhausted() const {
    if (!shared_full) {
      log_device_budget_exhausted(state, bytes);
      return;
    }
    fprintf(stderr,
            "[RESIDENCY] shared GPU memory exhausted: %zu bytes requested, "
            "%lld left (state=%p)\n",
            bytes, (long long)hipdnn_ep_state_igpu_shared_headroom(state),
            static_cast<void *>(state));
  }
};

bool hipdnn_ep_state_reserve_device_bytes(RuntimeState *state, size_t bytes) {
  if (bytes == 0)
    return true;
  DeviceReservation reservation{state, bytes};
  auto reserve = [&] { return reservation.reserve(); };
  int result = hipdnn_ep::retryOnOom(
      reserve(), static_cast<int>(HIPDNN_EP_RESIDENCY_SHORTFALL), bytes,
      reserve, [&](size_t missing) { return reservation.reclaim(missing); });
  if (result != 0 && reservation.give_up_margin()) {
    result = reserve();
  }
  if (result != 0)
    reservation.log_exhausted();
  return result == 0;
}

void hipdnn_ep_state_release_device_bytes(size_t bytes) {
  if (bytes != 0) {
    hipdnn_ep_residency_budget_release(bytes);
  }
}

// Debug-only counterpart to hipdnn_ep_log_device_memory, printed after a
// session has released everything it held. reserved is the process total, so
// it drops to 0 only after the last session; a non-zero value then means an
// allocation path skipped its release.
static void hipdnn_ep_log_residency_release(const RuntimeState *state) {
  if (!hipdnn_ep_debug_enabled()) {
    return;
  }
  size_t budget_bytes = 0;
  size_t reserved_bytes = 0;
  size_t peak_bytes = 0;
  size_t rejects = 0;
  hipdnn_ep_residency_budget_stats(&budget_bytes, &reserved_bytes, &peak_bytes,
                                   &rejects);
  fprintf(stderr,
          "[RESIDENCY] release state=%p reserved_mb=%.1f peak_mb=%.1f "
          "budget_mb=%.1f rejects=%zu\n",
          static_cast<const void *>(state), reserved_bytes / kMiB,
          peak_bytes / kMiB, budget_bytes / kMiB, rejects);
}

using DeviceCharges = std::unordered_map<void *, size_t>;

// Arena blocks are not charged: the arena is charged whole when it is created.
static hipError_t state_device_alloc(RuntimeState *state, void **ptr,
                                     size_t size, bool may_reclaim) {
  if (!state) {
    return hipMalloc(ptr, size);
  }
  auto *a = static_cast<TransientArena *>(state->transient_arena);
  if (a) {
    if (std::optional<size_t> offset = a->blocks.allocate(size)) {
      *ptr = a->base + *offset;
      a->track(state, a->blocks.blockBytes(*offset), true);
      return hipSuccess;
    }
  }
  DeviceReservation reservation{state, size};
  int reserved = 0;
  auto allocate = [&] {
    reserved = reservation.reserve();
    if (reserved != 0)
      return hipErrorOutOfMemory;
    const auto err = hipdnn_ep_state_igpu_malloc(state, ptr, size);
    if (err != hipSuccess) {
      hipdnn_ep_state_release_device_bytes(size);
      if (err == hipErrorOutOfMemory)
        (void)hipGetLastError();
    }
    return err;
  };
  auto err = hipdnn_ep::retryOnOom(
      allocate(), hipErrorOutOfMemory, size, allocate,
      [&](size_t missing) -> size_t {
        if (reserved == HIPDNN_EP_RESIDENCY_REQUEST_TOO_LARGE)
          return 0;
        return reservation.reclaim(missing);
      },
      may_reclaim);
  if (err == hipErrorOutOfMemory && may_reclaim &&
      reservation.give_up_margin()) {
    err = allocate();
  }
  if (err != hipSuccess) {
    *ptr = nullptr;
    if (reserved != 0 && may_reclaim)
      reservation.log_exhausted();
    return err;
  }
  if (!state->device_charges) {
    state->device_charges = new DeviceCharges();
  }
  (*static_cast<DeviceCharges *>(state->device_charges))[*ptr] = size;
  if (a) {
    a->direct_live[*ptr] = size;
    a->track(state, size, false);
  }
  return err;
}

hipError_t hipdnn_ep_state_device_alloc(RuntimeState *state, void **ptr,
                                        size_t size) {
  return state_device_alloc(state, ptr, size, true);
}

hipError_t hipdnn_ep_state_device_free(RuntimeState *state, void *ptr) {
  if (!ptr) {
    return hipSuccess;
  }
  if (!state) {
    return hipFree(ptr);
  }
  auto *a = static_cast<TransientArena *>(state->transient_arena);
  char *p = static_cast<char *>(ptr);
  if (!a || p < a->base || p >= a->base + a->blocks.size()) {
    if (a) {
      auto d = a->direct_live.find(ptr);
      if (d != a->direct_live.end()) {
        a->live -= d->second;
        a->direct_live.erase(d);
      }
    }
    const hipError_t err = hipFree(ptr);
    if (auto *charges = static_cast<DeviceCharges *>(state->device_charges)) {
      auto c = charges->find(ptr);
      if (c != charges->end()) {
        hipdnn_ep_state_release_device_bytes(c->second);
        charges->erase(c);
      }
    }
    return err;
  }
  // hipFree synchronizes the device; returning a block must too, or the next
  // allocation could hand the region to new work while kernels still use it.
  const hipError_t err = hipDeviceSynchronize();
  const size_t offset = static_cast<size_t>(p - a->base);
  a->live -= a->blocks.blockBytes(offset);
  if (!a->blocks.release(offset))
    fprintf(stderr, "[ARENA] free of %p: not a live arena block\n", ptr);
  return err;
}

namespace {
// Readable slack before and after every memory-pool allocation. The Winograd
// conv kernel (hip/winograd, HIP_WINOGRAD_INPUT_GUARD_BYTES) widens
// its input buffer descriptor by hipdnn::abi::kWinogradInputGuardBytes (16)
// on each side, and its edge vector loads read up to 2 bytes before and 4
// bytes after the input tensor. The compiler only gives it pooled inputs
// (hip-winograd-guard-inputs), so the slack keeps those loads inside
// allocated memory even for a buffer at either end of a pool. Inside the pool
// such a load reads a neighbouring buffer, which is harmless: the kernel masks
// the out-of-bounds columns. 256 bytes keeps the pool base 256-byte aligned.
constexpr size_t kPoolGuard = 256;
static_assert(kPoolGuard >=
                  static_cast<size_t>(hipdnn::abi::kWinogradInputGuardBytes),
              "pool slack must cover the Winograd kernel's input guard bytes");

// Allocates a pool of `size` usable bytes and returns its base, kPoolGuard
// bytes past the start of the device allocation.
hipError_t pool_alloc(RuntimeState *state, void **base, size_t size) {
  void *raw = nullptr;
  const hipError_t err =
      hipdnn_ep_state_device_alloc(state, &raw, size + 2 * kPoolGuard);
  *base = err == hipSuccess ? static_cast<char *>(raw) + kPoolGuard : nullptr;
  return err;
}

// Frees a pool base returned by pool_alloc.
hipError_t pool_free(RuntimeState *state, void *base) {
  if (!base)
    return hipSuccess;
  return hipdnn_ep_state_device_free(state,
                                     static_cast<char *>(base) - kPoolGuard);
}
} // namespace

namespace {
void unmap_file(void *view, size_t size) {
#ifdef _WIN32
  (void)size;
  UnmapViewOfFile(view);
#else
  munmap(view, size);
#endif
}

struct RowCopyTask {
  const uint8_t *const *rows;
  uint8_t *dst;
  size_t row_bytes;
  size_t begin;
  size_t end;
};

// Prefetch issues the slice's reads concurrently so the copy below does not
// fault the rows in one at a time. A null row is written as zeros.
void copy_rows(const RowCopyTask &t) {
#ifdef _WIN32
  std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
  ranges.reserve(t.end - t.begin);
  for (size_t i = t.begin; i < t.end; ++i) {
    if (t.rows[i]) {
      ranges.push_back({const_cast<uint8_t *>(t.rows[i]), t.row_bytes});
    }
  }
  if (!ranges.empty()) {
    PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
  }
#else
  const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
  for (size_t i = t.begin; i < t.end; ++i) {
    if (!t.rows[i]) {
      continue;
    }
    uintptr_t begin = reinterpret_cast<uintptr_t>(t.rows[i]) & ~(page - 1);
    uintptr_t end = reinterpret_cast<uintptr_t>(t.rows[i]) + t.row_bytes;
    madvise(reinterpret_cast<void *>(begin), end - begin, MADV_WILLNEED);
  }
#endif
  for (size_t i = t.begin; i < t.end; ++i) {
    if (t.rows[i]) {
      std::memcpy(t.dst + i * t.row_bytes, t.rows[i], t.row_bytes);
    } else {
      std::memset(t.dst + i * t.row_bytes, 0, t.row_bytes);
    }
  }
}

#ifdef _WIN32
DWORD WINAPI copy_rows_thread(LPVOID arg) {
  copy_rows(*static_cast<const RowCopyTask *>(arg));
  return 0;
}
#else
void *copy_rows_thread(void *arg) {
  copy_rows(*static_cast<const RowCopyTask *>(arg));
  return nullptr;
}
#endif

void gather_rows(const std::vector<const uint8_t *> &rows, size_t row_bytes,
                 uint8_t *dst) {
  constexpr size_t kMaxThreads = 8;
  constexpr size_t kMinBytesPerThread = 4 << 20;
  size_t n = rows.size();
  size_t threads = std::min(
      kMaxThreads, std::max<size_t>(1, n * row_bytes / kMinBytesPerThread));
  std::vector<RowCopyTask> tasks(threads);
  for (size_t t = 0; t < threads; ++t) {
    tasks[t] = {rows.data(), dst, row_bytes, n * t / threads,
                n * (t + 1) / threads};
  }
#ifdef _WIN32
  std::vector<HANDLE> handles;
  for (size_t t = 1; t < threads; ++t) {
    HANDLE h =
        CreateThread(nullptr, 0, copy_rows_thread, &tasks[t], 0, nullptr);
    if (h) {
      handles.push_back(h);
    } else {
      copy_rows(tasks[t]);
    }
  }
  copy_rows(tasks[0]);
  if (!handles.empty()) {
    WaitForMultipleObjects(static_cast<DWORD>(handles.size()), handles.data(),
                           TRUE, INFINITE);
  }
  for (HANDLE h : handles) {
    CloseHandle(h);
  }
#else
  std::vector<pthread_t> handles;
  for (size_t t = 1; t < threads; ++t) {
    pthread_t h;
    if (pthread_create(&h, nullptr, copy_rows_thread, &tasks[t]) == 0) {
      handles.push_back(h);
    } else {
      copy_rows(tasks[t]);
    }
  }
  copy_rows(tasks[0]);
  for (pthread_t h : handles) {
    pthread_join(h, nullptr);
  }
#endif
}
} // namespace

// Forward decl of static helpers defined later in this file.
static int initialize_state_handles(RuntimeState **out_state,
                                    bool kv_mirror_stream, bool own_queue);
static int prepare_constants_array(RuntimeState *state,
                                   const mlir::hip::HipModelMetaInfo *meta);
static size_t
compute_constants_total_size(const mlir::hip::HipModelMetaInfo *meta);
static int hipmalloc_and_fixup(RuntimeState *state,
                               const mlir::hip::HipModelMetaInfo *meta,
                               size_t total_size);
static int bulk_load_constants(RuntimeState *state, morphizen::FileSystem *fs,
                               const char *constants_filename);
static int per_entry_load_constants(RuntimeState *state,
                                    const mlir::hip::HipModelMetaInfo *meta,
                                    morphizen::FileSystem *fs,
                                    const char *constants_filename);

// The provider option kv_mirror=1 asks for the KV mirror's copy stream
// (real/kv_mirror.cpp), which has to be created right after the compute stream.
static bool kv_mirror_requested(const void *config) {
  const auto *c = static_cast<const hipdnn_ep_init_config *>(config);
  if (!c || !c->provider_option_count || !c->provider_option_at)
    return false;
  for (size_t i = 0, n = c->provider_option_count(c->self); i < n; ++i) {
    const char *key = nullptr;
    const char *value = nullptr;
    c->provider_option_at(c->self, i, &key, &value);
    if (key && value && !std::strcmp(key, "kv_mirror") &&
        !std::strcmp(value, "1"))
      return true;
  }
  return false;
}

// A model with disk-resident constants copies them in on a second stream
// (real/qmoe_expert_cache.cpp) while its kernels run, and the compute stream
// waits on that stream's events.
static bool has_disk_resident_constants(const void *metadata_blob,
                                        size_t blob_size) {
  if (!metadata_blob || blob_size == 0)
    return false;
  const auto *constants =
      flatbuffers::GetRoot<mlir::hip::HipModelMetaInfo>(metadata_blob)
          ->constants();
  if (!constants)
    return false;
  for (const auto *constant : *constants)
    if (constant->disk_resident())
      return true;
  return false;
}

int hipdnn_ep_state_init_with_fs(RuntimeState **out_state, void *fs,
                                 const void *metadata_blob, size_t blob_size,
                                 const void *config) {
  auto t0 = timing_now();

  if (!out_state || !fs) {
    fprintf(stderr, "Invalid arguments to hipdnn_ep_state_init_with_fs\n");
    return 1;
  }

  if (int rc = initialize_state_handles(
          out_state, kv_mirror_requested(config),
          has_disk_resident_constants(metadata_blob, blob_size));
      rc != 0) {
    return rc;
  }

  auto *fileSystem = static_cast<morphizen::FileSystem *>(fs);

  // config is borrowed and dies with this call, so copy the options out before
  // anything reads them. Unknown keys are kept for later runtime consumers.
  const auto *init_config = static_cast<const hipdnn_ep_init_config *>(config);
  if (init_config && init_config->provider_option_count &&
      init_config->provider_option_at) {
    const size_t n = init_config->provider_option_count(init_config->self);
    if (n > 0) {
      auto *options = new ProviderOptions();
      options->reserve(n);
      for (size_t i = 0; i < n; ++i) {
        const char *key = nullptr;
        const char *value = nullptr;
        init_config->provider_option_at(init_config->self, i, &key, &value);
        if (key)
          (*options)[key] = value ? value : "";
      }
      (*out_state)->provider_options = options;
    }
  }

  // One budget per process: the ledger keeps the first value it sees and warns
  // on a later disagreement, because two sessions sharing one device must size
  // themselves against the same number. Without one it only accounts.
  size_t budget_bytes = 0;
  if (configured_budget_bytes(*out_state, &budget_bytes)) {
    hipdnn_ep_residency_budget_init(budget_bytes);
  }

#if defined(HIPDNN_EP_REAL_RUNTIME)
  // The GQA autotune table is embedded in custom_kernels_<arch> now, so the
  // policy is created by an exported DLL shim and no longer needs a FileSystem.
  // Kept before the metadata early returns so constant-free models still get
  // lookup-only GQA.
  (*out_state)->gqa_autotune_policy = hip_gqa_autotune_create(
      hipdnn_ep_runtime_get_provider_option(*out_state, "gqa_autotune_mode"));

  // No policy object to hold: MatMulNBits latches its mode process-wide.
  hip_matmul_nbits_autotune_set_mode(hipdnn_ep_runtime_get_provider_option(
      *out_state, "matmul_autotune_mode"));
#endif

  if (!metadata_blob || blob_size == 0) {
    create_transient_arena(*out_state, 0);
    TIMING_LOG("[Session] hipdnn_ep_state_init_with_fs total: %.3fs (no "
               "constants)\n",
               elapsed_since(t0));
    return 0;
  }

  auto *meta = flatbuffers::GetRoot<mlir::hip::HipModelMetaInfo>(metadata_blob);
  auto *constants = meta->constants();
  int64_t count = constants ? (int64_t)constants->size() : 0;
  if (count <= 0) {
    create_transient_arena(*out_state, 0);
    TIMING_LOG("[Session] hipdnn_ep_state_init_with_fs total: %.3fs (no "
               "constants)\n",
               elapsed_since(t0));
    return 0;
  }

  // 1. Pre-allocate the gpu_constants[] pointer array (cheap).
  //    num_constants is set here.
  if (int rc = prepare_constants_array(*out_state, meta); rc != 0) {
    hipdnn_ep_state_cleanup(*out_state);
    *out_state = nullptr;
    return rc;
  }

  // 2. Allocate the VRAM blob and fix up gpu_constants[i].
  size_t total_size = compute_constants_total_size(meta);
  if (int rc = hipmalloc_and_fixup(*out_state, meta, total_size); rc != 0) {
    hipdnn_ep_state_cleanup(*out_state);
    *out_state = nullptr;
    return rc;
  }

  // 3. Dispatch by metadata semantics: if any constant carries a per-entry
  //    source descriptor (Splat / FileRef), do per-tensor upload driven by
  //    the source union. Otherwise fall back to the bulk constants-file path
  //    (used by EPContext export / import and has_mem_addr downgrade).
  bool anyPerEntry = false;
  for (int64_t i = 0; i < count; ++i) {
    if (constants->Get(i)->source_type() != mlir::hip::ConstantSource::NONE) {
      anyPerEntry = true;
      break;
    }
  }
  const char *constants_filename = "constants.bin";
  if (meta->constants_filename())
    constants_filename = meta->constants_filename()->c_str();
  int rc;
  if (anyPerEntry) {
    // Hybrid path also goes through per-entry; MemSource entries open
    // constants_filename through fs to fetch their slice on demand. Pure
    // streaming (only Splat / FileRef) ignores fs/constants_filename.
    rc = per_entry_load_constants(*out_state, meta, fileSystem,
                                  constants_filename);
  } else {
    rc = bulk_load_constants(*out_state, fileSystem, constants_filename);
  }
  if (rc != 0) {
    hipdnn_ep_state_cleanup(*out_state);
    *out_state = nullptr;
    return rc;
  }

  // Marker (gated on HIPDNN_EP_DEBUG=1) of how much VRAM the model's constants
  // occupy -- handy to confirm at a glance the constants blob size loaded for
  // this session.
  RUNTIME_DEBUG_LOG("[CONSTANTS] Loaded constants blob: %zu bytes\n",
                    total_size);

  // After the constants blob, so the weights keep their placement priority.
  create_transient_arena(*out_state, total_size);

  TIMING_LOG("[Session] hipdnn_ep_state_init_with_fs total: %.3fs\n",
             elapsed_since(t0));
  return 0;
}

// Shared initialization that brings up HIP device, stream, and hipBLASLt
// handles in a fresh RuntimeState. On any failure the partially
// initialized state is released and a non-zero error code (matching the
// historical exit codes 1-9) is returned. On success *out_state holds the
// RuntimeState ready for constants_blob allocation; no constant memory has
// been touched yet.
// Places the error flag in host-mapped coherent memory (see
// RuntimeState::host_error_flag). Returns false and leaves the state untouched
// when that is unavailable, so the caller can fall back to device memory.
static bool allocate_host_mapped_error_flag(RuntimeState *state) {
  int *host_flag = nullptr;
  if (hipHostMalloc((void **)&host_flag, sizeof(int),
                    hipHostMallocMapped | hipHostMallocCoherent) !=
      hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  int *device_flag = nullptr;
  if (hipHostGetDevicePointer((void **)&device_flag, host_flag, 0) !=
      hipSuccess) {
    (void)hipGetLastError();
    HIP_CLEANUP(hipHostFree(host_flag));
    return false;
  }
  *(volatile int *)host_flag = 0;
  state->host_error_flag = host_flag;
  state->device_error_flag = device_flag;
  return true;
}

// HIP shares a few hardware queues among a process's streams. A compute
// stream that shares its queue stalls on its waits for another stream's
// events: with QMoE expert prefetch, that halved decode on gfx1201. A
// CU-masked stream gets a queue of its own; the mask enables every compute
// unit, and the stream synchronizes with the null stream like
// hipStreamCreate's.
static hipError_t create_compute_stream(hipStream_t *stream, bool own_queue) {
#if defined(HIPDNN_EP_REAL_RUNTIME)
  int device = 0;
  int units = 0;
  if (own_queue && hipGetDevice(&device) == hipSuccess &&
      hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount,
                            device) == hipSuccess &&
      units > 0) {
    std::vector<uint32_t> mask((units + 31) / 32, 0);
    for (int i = 0; i < units; ++i)
      mask[i / 32] |= 1u << (i % 32);
    if (hipExtStreamCreateWithCUMask(stream, static_cast<uint32_t>(mask.size()),
                                     mask.data()) == hipSuccess)
      return hipSuccess;
    (void)hipGetLastError();
  }
#else
  (void)own_queue;
#endif
  return hipStreamCreate(stream);
}

static int initialize_state_handles(RuntimeState **out_state,
                                    bool kv_mirror_stream, bool own_queue) {
  auto t_prev = timing_now();

  RuntimeState *state = (RuntimeState *)malloc(sizeof(RuntimeState));
  if (!state) {
    fprintf(stderr, "Failed to allocate runtime state\n");
    return 1;
  }

  state->stream = nullptr;
  state->hipblas_handle = nullptr;
  state->gpu_constants_blob = nullptr;
  state->gpu_constants_blob_size = 0;
  state->gpu_constants = nullptr;
  state->num_constants = 0;
  state->disk_constants = nullptr;
  state->disk_gather_staging = nullptr;
  state->disk_gather_staging_size = 0;
  // Per-domain pool arrays start empty; grown on demand (no compile-time cap).
  state->num_pool_domains = 0;
  state->pool_base = nullptr;
  state->pool_size = nullptr;
  state->num_scan_pool_domains = 0;
  state->scan_pool_base = nullptr;
  state->scan_pool_size = nullptr;
  state->scan_pool_active = false;
  state->buffer_offsets = nullptr;
  state->num_buffers = 0;
  state->workspace = nullptr;
  state->workspace_size = 0;
  state->workspace_unmet = 0;
  state->host_scratch_base = nullptr;
  state->host_scratch_size = 0;
  // Start with no output allocator (null context + callback). The EP installs
  // one via hipdnn_ep_set_output_allocator before the first inference_compute,
  // and hipdnn_ep_alloc_output then forwards each graph-output request to it.
  state->output_allocator.self = nullptr;
  state->output_allocator.allocate = nullptr;
  state->transient_arena = nullptr;
  state->device_charges = nullptr;
  state->igpu_probed = false;
  state->igpu_shared_bytes = 0;
  state->igpu_carve_out_bytes = 0;
  state->igpu_spilled = false;
  state->igpu_usage_query = nullptr;
  state->num_declared_pools = 0;
  state->pool_declared = nullptr;
  state->pending_pool_bytes = nullptr;
  state->qmoe_expert_cache = nullptr;
  state->qmoe_expert_cache_destroy = nullptr;
  state->qmoe_expert_cache_failed = false;
  state->qmoe_expert_cache_resident_oom = false;
  state->qmoe_expert_cache_reclaim = nullptr;
  state->qmoe_guess_ready = false;
  state->qmoe_expert_cache_busy = false;
  state->kv_mirror_table = nullptr;
  state->kv_mirror = nullptr;
  state->kv_mirror_destroy = nullptr;
  state->kv_mirror_stream = nullptr;
  state->qmoe_host_scratch = nullptr;
  state->qmoe_host_scratch_size = 0;
  state->qmoe_amd_scratch = nullptr;
  state->qmoe_amd_scratch_size = 0;
  state->qmoe_amd_host_scratch = nullptr;
  state->qmoe_amd_host_scratch_size = 0;
  state->conv_scratch = nullptr;
  state->conv_scratch_size = 0;
  state->qlpnormalization_scratch = nullptr;
  state->qlpnormalization_scratch_size = 0;
  state->prefetch_stream = nullptr;
  for (hipEvent_t &event : state->prefetch_events)
    event = nullptr;
  state->prefetch_event_next = 0;
  state->qsigmoid_scratch = nullptr;
  state->qsigmoid_scratch_size = 0;
  state->q8_block_counters = nullptr;
  state->q8_block_counters_size = 0;
  state->matmul_dp4a_scratch = nullptr;
  state->matmul_dp4a_scratch_size = 0;
  state->matmul_group_scratch = nullptr;
  state->matmul_group_scratch_size = 0;
  state->reduce_scratch = nullptr;
  state->reduce_scratch_size = 0;
  state->la_scratch = nullptr;
  state->la_scratch_size = 0;
  state->paged_attention_scratch = nullptr;
  state->paged_attention_scratch_size = 0;
  state->paged_attention_info_host = nullptr;
  state->paged_attention_info_device = nullptr;
  state->hc_gate_scratch = nullptr;
  state->hc_gate_scratch_size = 0;
  state->gqa_fp32_adapter_scratch = nullptr;
  state->gqa_fp32_adapter_scratch_size = 0;
  state->mla_scratch = nullptr;
  state->mla_scratch_size = 0;
  state->la_mixed_scratch = nullptr;
  state->la_mixed_scratch_size = 0;
  state->la_gate_scratch = nullptr;
  state->la_gate_scratch_size = 0;
  state->kv_seqlens = nullptr;
  state->kv_seqlens_cap = 0;
  state->zp_unpack_cache = nullptr;
  state->op_profile = hipdnn_ep_perf_enabled() ? op_profile_create() : nullptr;
  state->gqa_autotune_policy = nullptr;
  state->provider_options = nullptr;
  state->device_error_flag = nullptr;
  state->defer_completion = false;
  state->host_error_flag = nullptr;
  state->pending_sync = false;
  state->seqlens_k_cached_valid = false;
  state->seqlens_k_cached_val = 0;
  state->seqlens_k_cached_ptr = nullptr;
  state->sai_past_len_cached_valid = false;
  state->sai_past_len_cached_val = 0;
  state->sai_past_len_cached_ptr = nullptr;
  state->loop_iter_cpu_buf = nullptr;
  state->loop_iter_capacity = 0;
  state->loop_iter_dev = nullptr;
  state->loop_cond_host = nullptr;
  state->loop_cond_dev = nullptr;
  state->loop_event = nullptr;
  state->op_states = nullptr;
  state->num_op_states = 0;

  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    fprintf(stderr, "Failed to get HIP device count or no devices available\n");
    free(state);
    return 2;
  }

  // Runs on the caller's current HIP device; the host selects it.

  TIMING_LOG("[Session] HIP device init: %.3fs\n", record_elapsed(t_prev));

  if (create_compute_stream(&state->stream, own_queue) != hipSuccess) {
    fprintf(stderr, "Failed to create HIP stream\n");
    free(state);
    return 6;
  }

  TIMING_LOG("[Session] hipStreamCreate: %.3fs\n", record_elapsed(t_prev));

  if (kv_mirror_stream &&
      hipStreamCreateWithFlags(&state->kv_mirror_stream,
                               hipStreamNonBlocking) != hipSuccess) {
    fprintf(stderr, "Failed to create the KV mirror copy stream\n");
    state->kv_mirror_stream = nullptr;
  }

  // Skip vendor-handle creation when hipBLASLt is disabled: the stubbed
  // hipblasLtCreate would fail and abort session creation even for a model
  // that never dispatches a vendor GEMM. Handle stays null; cleanup is
  // already null-guarded.
#ifndef HIPDNN_EP_DISABLE_VENDOR_BLAS
  if (hipblasLtCreate(&state->hipblas_handle) != HIPBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "Failed to create hipBLASLt handle\n");
    if (state->stream)
      HIP_CLEANUP(hipStreamDestroy(state->stream));
    if (state->kv_mirror_stream)
      HIP_CLEANUP(hipStreamDestroy(state->kv_mirror_stream));
    free(state);
    return 9;
  }
#endif // HIPDNN_EP_DISABLE_VENDOR_BLAS

  TIMING_LOG("[Session] hipBLASLt init: %.3fs\n", record_elapsed(t_prev));

  // Error flag used by kernels for runtime error propagation (e.g., Range
  // delta==0). Prefer host-mapped memory: the per-inference reset and the
  // post-graph read then need no GPU work and no second round trip. Fall back
  // to device memory if it cannot be allocated.
  if (allocate_host_mapped_error_flag(state)) {
    *out_state = state;
    return 0;
  }
  if (hipMalloc((void **)&state->device_error_flag, sizeof(int)) !=
      hipSuccess) {
    fprintf(stderr, "Failed to allocate device error flag\n");
    if (state->hipblas_handle)
      hipblasLtDestroy(state->hipblas_handle);
    if (state->stream)
      HIP_CLEANUP(hipStreamDestroy(state->stream));
    if (state->kv_mirror_stream)
      HIP_CLEANUP(hipStreamDestroy(state->kv_mirror_stream));
    free(state);
    return 10;
  }
  if (hipMemsetAsync(state->device_error_flag, 0, sizeof(int), state->stream) !=
      hipSuccess) {
    fprintf(stderr, "Failed to initialize device error flag\n");
    HIP_CLEANUP(hipFree(state->device_error_flag));
    state->device_error_flag = nullptr;
    if (state->hipblas_handle)
      hipblasLtDestroy(state->hipblas_handle);
    if (state->stream)
      HIP_CLEANUP(hipStreamDestroy(state->stream));
    if (state->kv_mirror_stream)
      HIP_CLEANUP(hipStreamDestroy(state->kv_mirror_stream));
    free(state);
    return 11;
  }

  *out_state = state;
  return 0;
}

// Allocate the gpu_constants[] pointer array (one slot per constant)
// and record num_constants. This is a few KB at most; hipmalloc_and_fixup
// fixes up the slots to point inside the VRAM blob.
static int prepare_constants_array(RuntimeState *state,
                                   const mlir::hip::HipModelMetaInfo *meta) {
  auto *constants = meta ? meta->constants() : nullptr;
  int64_t count = constants ? (int64_t)constants->size() : 0;
  if (count <= 0) {
    return 0;
  }
  state->gpu_constants =
      (void **)calloc(static_cast<size_t>(count), sizeof(void *));
  if (!state->gpu_constants) {
    fprintf(stderr, "Failed to allocate gpu_constants array\n");
    return 1;
  }
  state->num_constants = static_cast<size_t>(count);
  return 0;
}

// Sum of max(end = offset + size) across all constants -- this is the
// size of the single VRAM blob that backs gpu_constants_blob.
static size_t
compute_constants_total_size(const mlir::hip::HipModelMetaInfo *meta) {
  auto *constants = meta ? meta->constants() : nullptr;
  if (!constants)
    return 0;
  size_t total = 0;
  for (int64_t i = 0, n = (int64_t)constants->size(); i < n; ++i) {
    if (constants->Get(i)->disk_resident()) {
      continue;
    }
    size_t end = static_cast<size_t>(constants->Get(i)->offset()) +
                 static_cast<size_t>(constants->Get(i)->size());
    if (end > total)
      total = end;
  }
  return total;
}

// hipMalloc the VRAM blob and fix up gpu_constants[i] to point inside it.
// Caller must have already invoked prepare_constants_array.
static int hipmalloc_and_fixup(RuntimeState *state,
                               const mlir::hip::HipModelMetaInfo *meta,
                               size_t total_size) {
  auto t_prev = timing_now();
  if (!hipdnn_ep_state_reserve_device_bytes(state, total_size)) {
    fprintf(stderr,
            "constants blob (%zu bytes) does not fit in the device "
            "budget\n",
            total_size);
    return 1;
  }
  if (hipMalloc(&state->gpu_constants_blob, total_size) != hipSuccess) {
    hipdnn_ep_state_release_device_bytes(total_size);
    fprintf(stderr, "hipMalloc failed for constants blob (%zu bytes)\n",
            total_size);
    return 1;
  }
  state->gpu_constants_blob_size = total_size;
  TIMING_LOG("[Session] hipMalloc VRAM: %.3fs (%zu bytes)\n",
             record_elapsed(t_prev), total_size);
  auto *constants = meta->constants();
  for (int64_t i = 0, n = (int64_t)constants->size(); i < n; ++i) {
    if (constants->Get(i)->disk_resident()) {
      continue;
    }
    size_t offset = static_cast<size_t>(constants->Get(i)->offset());
    state->gpu_constants[i] =
        static_cast<char *>(state->gpu_constants_blob) + offset;
  }
  return 0;
}

// Load the entire constants file as one blob and hipMemcpy it into the
// pre-allocated gpu_constants_blob. Used when OnnxToHip wrote
// model.constants.bin (non-streaming path: hip-compiler CLI, EPContext
// import, mem-addr downgrade).
static int bulk_load_constants(RuntimeState *state, morphizen::FileSystem *fs,
                               const char *constants_filename) {
  auto t_prev = timing_now();

  auto reader = fs->create_reader_template(constants_filename);
  if (!reader) {
    fprintf(stderr, "Failed to open %s via FileSystem\n", constants_filename);
    return 1;
  }
  size_t total_size = reader->size();

  TIMING_LOG("[Session] open constants file %s: %.3fs (%zu bytes)\n",
             constants_filename, record_elapsed(t_prev), total_size);

  const void *src = reader->mmap();
  void *cpu_buf = nullptr;

  TIMING_LOG("[Session] VRAM path: mmap %s\n",
             src ? "succeeded" : "failed, using fread fallback");

  if (!src) {
    cpu_buf = malloc(total_size);
    if (!cpu_buf) {
      fprintf(stderr, "Failed to allocate staging buffer (%zu bytes)\n",
              total_size);
      return 1;
    }
    size_t bytes_read = reader->fread(cpu_buf, total_size);
    if (bytes_read != total_size) {
      fprintf(stderr, "Short read: got %zu of %zu bytes\n", bytes_read,
              total_size);
      free(cpu_buf);
      return 1;
    }
    src = cpu_buf;
    TIMING_LOG("[Session] fread constants.bin: %.3fs (%zu bytes)\n",
               record_elapsed(t_prev), total_size);
  }

  if (hipMemcpy(state->gpu_constants_blob, src, total_size,
                hipMemcpyHostToDevice) != hipSuccess) {
    fprintf(stderr, "hipMemcpy failed for constants blob\n");
    free(cpu_buf);
    return 1;
  }

  TIMING_LOG("[Session] hipMemcpy H2D bulk: %.3fs (%zu bytes)\n",
             record_elapsed(t_prev), total_size);

  free(cpu_buf); // no-op when mmap was used
  return 0;
}

// Per-process single-slot cache for the external-data file referenced by
// streaming file-ref entries. LLM models typically have one giant
// weights.data shared by all file-ref tensors, so a size-1 cache keeps
// the FILE* open for the entire streaming loop. Different path closes
// old and opens new.
//
// Uses stdio FILE* rather than morphizen::FileSystem because file-ref
// sources (weights.data) are absolute OS paths authored by OnnxToHip
// from ORT's external data info. PassContext's FileSystem only resolves
// in-memory tar / cache entries, which weights.data is not.
struct FrefCache {
  char path[1024];
  std::FILE *fp;
};

static void fref_cache_init(FrefCache *c) {
  c->path[0] = '\0';
  c->fp = nullptr;
}

static void fref_cache_release(FrefCache *c) {
  if (c->fp) {
    std::fclose(c->fp);
    c->fp = nullptr;
  }
}

// Ensure c->fp points at `path` (null-terminated C string; flatbuffer
// String::c_str() is guaranteed null-terminated). Returns true on success.
static bool fref_cache_open(FrefCache *c, const char *path) {
  if (c->fp && std::strcmp(c->path, path) == 0) {
    return true; // same path, reuse
  }
  fref_cache_release(c);
  size_t path_len = std::strlen(path);
  if (path_len + 1 > sizeof(c->path)) {
    fprintf(stderr, "file-ref path too long (%zu bytes)\n", path_len);
    return false;
  }
  memcpy(c->path, path, path_len + 1);
  c->fp = std::fopen(c->path, "rb");
  if (!c->fp) {
    fprintf(stderr, "Failed to open file-ref source: %s\n", c->path);
    return false;
  }
  return true;
}

// Copy `size` bytes at `file_offset` from cached FILE* into `staging`.
static int fref_fetch(FrefCache *c, int64_t file_offset, size_t size,
                      void *staging) {
#ifdef _WIN32
  if (_fseeki64(c->fp, file_offset, SEEK_SET) != 0) {
    fprintf(stderr, "fref_fetch: fseek64 to %lld failed\n",
            (long long)file_offset);
    return 1;
  }
#else
  if (std::fseek(c->fp, (long)file_offset, SEEK_SET) != 0) {
    fprintf(stderr, "fref_fetch: fseek to %lld failed\n",
            (long long)file_offset);
    return 1;
  }
#endif
  size_t got = std::fread(staging, 1, size, c->fp);
  if (got != size) {
    fprintf(stderr, "fref_fetch: short read (got %zu of %zu)\n", got, size);
    return 1;
  }
  return 0;
}

// Lazy reader for the partial mem-addr constants file (hybrid mode). Opened
// through the EP FileSystem on first MemSource entry; if the
// FileSystem can mmap the constants file we keep the base pointer so the case
// becomes a memcpy + hipMemcpy (no extra fread). On non-mmap backends
// we fall back to fread, which still wins because the per-entry staging
// reuse keeps host peak bounded to the largest single tensor.
struct ConstantsFileReaderCache {
  std::unique_ptr<morphizen::FileReader,
                  morphizen::FileSystem::Deleter<morphizen::FileReader>>
      reader; // default-init: null pointer, deleter unused
  const uint8_t *mmap_base = nullptr; // non-null when reader->mmap() succeeded
  size_t total_size = 0;
  uint64_t pos = 0; // read position of `reader` on the non-mmap path
  bool tried_open = false;
};

// Returns true on success (or no-op if already open). On first call
// opens the constants file through fs and tries mmap.
static bool constants_file_cache_open(ConstantsFileReaderCache *c,
                                      morphizen::FileSystem *fs,
                                      const char *constants_filename) {
  if (c->tried_open)
    return c->reader != nullptr;
  c->tried_open = true;
  if (!fs || !constants_filename) {
    fprintf(stderr, "per_entry: MemSource entry but fs / constants_filename "
                    "unavailable\n");
    return false;
  }
  c->reader = fs->create_reader_template(constants_filename);
  if (!c->reader) {
    fprintf(stderr, "per_entry: failed to open partial constants file %s\n",
            constants_filename);
    return false;
  }
  c->total_size = c->reader->size();
  c->mmap_base = static_cast<const uint8_t *>(c->reader->mmap());
  if (!c->mmap_base)
    c->reader->rewind();
  return true;
}

// Copy `size` bytes at `offset` from the partial constants file into
// `staging`.
static int constants_file_fetch(ConstantsFileReaderCache *c, int64_t offset,
                                size_t size, void *staging) {
  if ((uint64_t)offset + size > (uint64_t)c->total_size) {
    fprintf(
        stderr,
        "per_entry: constants-file fetch out of range (offset=%lld size=%zu "
        "total=%zu)\n",
        (long long)offset, size, c->total_size);
    return 1;
  }
  if (c->mmap_base) {
    std::memcpy(staging, c->mmap_base + offset, size);
    return 0;
  }
  // Non-mmap reader: morphizen::FileReader has no seek primitive, so we
  // read-and-discard up to offset. Entries arrive in offset order; skipping
  // from the current position (rewinding only to go backwards) keeps the
  // whole load one linear pass instead of re-reading the prefix per entry.
  if ((uint64_t)offset < c->pos) {
    c->reader->rewind();
    c->pos = 0;
  }
  static constexpr size_t kSkipChunk = 64 * 1024;
  uint8_t skip_buf[kSkipChunk];
  uint64_t remaining_skip = (uint64_t)offset - c->pos;
  while (remaining_skip > 0) {
    size_t toRead = (size_t)std::min<uint64_t>(remaining_skip, kSkipChunk);
    size_t got = c->reader->fread(skip_buf, toRead);
    if (got != toRead) {
      fprintf(stderr,
              "per_entry: constants-file skip short read (got %zu of %zu)\n",
              got, toRead);
      return 1;
    }
    remaining_skip -= toRead;
  }
  size_t got = c->reader->fread(staging, size);
  if (got != size) {
    fprintf(stderr,
            "per_entry: constants-file payload short read (got %zu of %zu)\n",
            got, size);
    return 1;
  }
  c->pos = (uint64_t)offset + size;
  return 0;
}

// Per-entry path: upload constants one tensor at a time driven by the
// ConstantSource union embedded in __metadata_blob. Called when the
// dispatch in hipdnn_ep_state_init_with_fs detected any constant with a
// non-NONE source. gpu_constants_blob is already allocated by
// allocate_constants_blob; this function just fills it tensor-by-tensor
// through a single reusable staging buffer, bounding host memory to the
// largest single tensor.
//
// `fs` and `constants_filename` are only consulted by MemSource
// entries (hybrid path). Pure streaming modules (only Splat / FileRef)
// never open the constants file.
static int per_entry_load_constants(RuntimeState *state,
                                    const mlir::hip::HipModelMetaInfo *meta,
                                    morphizen::FileSystem *fs,
                                    const char *constants_filename) {
  auto t_prev = timing_now();

  auto *constants = meta->constants();
  int64_t count = constants ? (int64_t)constants->size() : 0;

  // Pre-scan for max tensor size -> one-shot staging alloc.
  size_t max_tensor_size = 0;
  bool anyDiskResident = false;
  for (int64_t i = 0; i < count; ++i) {
    if (constants->Get(i)->disk_resident()) {
      anyDiskResident = true;
      continue;
    }
    size_t sz = (size_t)constants->Get(i)->size();
    if (sz > max_tensor_size)
      max_tensor_size = sz;
  }
  if (anyDiskResident) {
    state->disk_constants = static_cast<DiskConstant *>(
        calloc(static_cast<size_t>(count), sizeof(DiskConstant)));
    if (!state->disk_constants) {
      fprintf(stderr, "per_entry: failed to alloc disk constant table\n");
      return 1;
    }
  }
  uint8_t *staging =
      max_tensor_size ? (uint8_t *)malloc(max_tensor_size) : nullptr;
  if (max_tensor_size && !staging) {
    fprintf(stderr, "per_entry: failed to alloc %zu bytes staging\n",
            max_tensor_size);
    return 1;
  }

  TIMING_LOG("[Session] per_entry pre-scan + staging alloc: %.3fs "
             "(max tensor = %zu bytes, count = %lld)\n",
             record_elapsed(t_prev), max_tensor_size, (long long)count);

  FrefCache fcache;
  fref_cache_init(&fcache);

  ConstantsFileReaderCache cfcache; // RAII; default-initialized above

  size_t disk_resident_bytes = 0;
  for (int64_t i = 0; i < count; ++i) {
    auto *c = constants->Get(i);
    size_t sz = (size_t)c->size();

    if (c->disk_resident()) {
      auto *fref = c->source_as_FileRefSource();
      const char *path = fref && fref->path() ? fref->path()->c_str() : "";
      int64_t file_offset = fref ? fref->file_offset() : 0;
      // Reading the last byte makes a missing or truncated source fail here
      // instead of at the first inference.
      uint8_t last_byte;
      if (sz == 0 || file_offset < 0 || !fref_cache_open(&fcache, path) ||
          fref_fetch(&fcache, file_offset + static_cast<int64_t>(sz) - 1, 1,
                     &last_byte) != 0) {
        fprintf(stderr,
                "per_entry: disk-resident entry %lld is not readable from "
                "%s\n",
                (long long)i, path);
        free(staging);
        fref_cache_release(&fcache);
        return 1;
      }
      const size_t path_len = std::strlen(path);
      char *path_copy = static_cast<char *>(malloc(path_len + 1));
      if (!path_copy) {
        free(staging);
        fref_cache_release(&fcache);
        return 1;
      }
      memcpy(path_copy, path, path_len + 1);
      state->disk_constants[i] = {nullptr,   nullptr,   0,
                                  c->size(), path_copy, file_offset};
      disk_resident_bytes += sz;
      continue;
    }

    void *dst = static_cast<char *>(state->gpu_constants_blob) + c->offset();

    switch (c->source_type()) {
    case mlir::hip::ConstantSource::SplatSource: {
      auto *splat = c->source_as_SplatSource();
      auto *eb = splat->elem_bytes();
      size_t elem_size = eb ? eb->size() : 0;
      if (elem_size == 0 || elem_size > 8) {
        fprintf(stderr, "per_entry: entry %lld invalid splat elem_size %zu\n",
                (long long)i, elem_size);
        free(staging);
        fref_cache_release(&fcache);
        return 1;
      }
      const uint8_t *elem_bytes = eb->data();
      for (size_t off = 0; off < sz; off += elem_size) {
        memcpy(staging + off, elem_bytes, elem_size);
      }
      if (hipMemcpy(dst, staging, sz, hipMemcpyHostToDevice) != hipSuccess) {
        fprintf(stderr, "per_entry: hipMemcpy failed for splat entry %lld\n",
                (long long)i);
        free(staging);
        fref_cache_release(&fcache);
        return 1;
      }
      break;
    }
    case mlir::hip::ConstantSource::FileRefSource: {
      auto *fref = c->source_as_FileRefSource();
      const char *path = fref->path() ? fref->path()->c_str() : "";
      int64_t file_offset = fref->file_offset();
      if (!fref_cache_open(&fcache, path)) {
        free(staging);
        fref_cache_release(&fcache);
        return 1;
      }
      if (fref_fetch(&fcache, file_offset, sz, staging) != 0) {
        free(staging);
        fref_cache_release(&fcache);
        return 1;
      }
      if (hipMemcpy(dst, staging, sz, hipMemcpyHostToDevice) != hipSuccess) {
        fprintf(stderr, "per_entry: hipMemcpy failed for file-ref entry %lld\n",
                (long long)i);
        free(staging);
        fref_cache_release(&fcache);
        return 1;
      }
      break;
    }
    case mlir::hip::ConstantSource::MemSource: {
      auto *mem = c->source_as_MemSource();
      int64_t mem_offset = mem->mem_offset();
      if (!constants_file_cache_open(&cfcache, fs, constants_filename)) {
        free(staging);
        fref_cache_release(&fcache);
        return 1;
      }
      if (constants_file_fetch(&cfcache, mem_offset, sz, staging) != 0) {
        free(staging);
        fref_cache_release(&fcache);
        return 1;
      }
      if (hipMemcpy(dst, staging, sz, hipMemcpyHostToDevice) != hipSuccess) {
        fprintf(stderr, "per_entry: hipMemcpy failed for mem entry %lld\n",
                (long long)i);
        free(staging);
        fref_cache_release(&fcache);
        return 1;
      }
      break;
    }
    default:
      // NONE in a per-entry-mode module is invalid: the dispatch only
      // calls us when at least one entry has a source, but every entry
      // with source=NONE has no data anywhere for us to load.
      fprintf(stderr,
              "per_entry: entry %lld has source=NONE in per-entry mode\n",
              (long long)i);
      free(staging);
      fref_cache_release(&fcache);
      return 1;
    }
  }

  TIMING_LOG("[Session] per_entry upload: %.3fs (%lld constants, %zu bytes "
             "left disk-resident)\n",
             record_elapsed(t_prev), (long long)count, disk_resident_bytes);

  free(staging);
  fref_cache_release(&fcache);
  return 0;
}

int hipdnn_ep_state_cleanup(RuntimeState *state) {
  if (!state) {
    fprintf(stderr, "Invalid runtime state in cleanup\n");
    return 0; // Best-effort - don't fail
  }

  // Best-effort cleanup - continue even if operations fail
  // Cleanup in reverse order of initialization (LIFO)

#if defined(HIPDNN_EP_REAL_RUNTIME)
  hip_gqa_autotune_destroy(state->gqa_autotune_policy);
  state->gqa_autotune_policy = nullptr;
#endif
  // Wait out any cross-session reclaim before tearing down the state.
  hipdnn_ep_qmoe_cache_unregister(state);

  // Synchronize stream to ensure all GPU operations complete
  if (state->stream) {
    HIP_CLEANUP(hipStreamSynchronize(state->stream));
  }

  // The copy stream is non-blocking: the compute fence above does not cover
  // deferred mirror reads. Stop the worker before freeing any session buffers.
  if (state->kv_mirror_destroy) {
    state->kv_mirror_destroy(state);
  }
  if (state->kv_mirror_stream) {
    HIP_CLEANUP(hipStreamDestroy(state->kv_mirror_stream));
    state->kv_mirror_stream = nullptr;
  }

  // Free shared workspace (if allocated)
  if (state->workspace) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->workspace));
  }

  // Free the QMoE pinned host mirror (if allocated).
  if (state->qmoe_host_scratch) {
    HIP_CLEANUP(hipHostFree(state->qmoe_host_scratch));
  }

  // Free com.amd qmoe device scratch + pinned host mirror (if allocated)
  if (state->qmoe_amd_scratch) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->qmoe_amd_scratch));
  }
  if (state->qmoe_amd_host_scratch) {
    HIP_CLEANUP(hipHostFree(state->qmoe_amd_host_scratch));
  }

  // Free the convolution workspace pool (if allocated). The stream
  // sync above has drained any in-flight conv that may still be reading it.
  if (state->conv_scratch) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->conv_scratch));
  }

  // Free the QDQ LpNormalization intermediates and scalar parameters.
  if (state->qlpnormalization_scratch) {
    HIP_CLEANUP(
        hipdnn_ep_state_device_free(state, state->qlpnormalization_scratch));
  }

#if defined(HIPDNN_EP_REAL_RUNTIME)
  if (state->prefetch_stream) {
    HIP_CLEANUP(hipStreamSynchronize(state->prefetch_stream));
    for (hipEvent_t &event : state->prefetch_events)
      if (event)
        HIP_CLEANUP(hipEventDestroy(event));
    HIP_CLEANUP(hipStreamDestroy(state->prefetch_stream));
    state->prefetch_stream = nullptr;
  }
#endif

  if (state->qsigmoid_scratch) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->qsigmoid_scratch));
  }

  if (state->q8_block_counters) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->q8_block_counters));
  }

  // Free the W4A8 dp4a matmul_nbits scratch (if allocated).
  if (state->matmul_dp4a_scratch) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->matmul_dp4a_scratch));
  }
  if (state->matmul_group_scratch) {
    HIP_CLEANUP(
        hipdnn_ep_state_device_free(state, state->matmul_group_scratch));
  }
  if (state->reduce_scratch) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->reduce_scratch));
  }

  // Free the linear-attention chunk-parallel prefill scratch (if allocated).
  // The stream sync above has drained any in-flight prefill still reading it.
  if (state->la_scratch) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->la_scratch));
  }

  if (state->paged_attention_scratch) {
    HIP_CLEANUP(
        hipdnn_ep_state_device_free(state, state->paged_attention_scratch));
  }
  if (state->paged_attention_info_host) {
    HIP_CLEANUP(hipHostFree(state->paged_attention_info_host));
  }

  if (state->hc_gate_scratch) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->hc_gate_scratch));
  }

  if (state->gqa_fp32_adapter_scratch) {
    HIP_CLEANUP(
        hipdnn_ep_state_device_free(state, state->gqa_fp32_adapter_scratch));
  }

  if (state->mla_scratch) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->mla_scratch));
  }
  if (state->kv_seqlens) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->kv_seqlens));
  }

  if (state->la_mixed_scratch) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->la_mixed_scratch));
  }

  if (state->la_gate_scratch) {
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->la_gate_scratch));
  }

  // Tear down per-op state slots. Each entry's deletor destroys its concrete
  // type; slots reference nothing in other slots, so order is irrelevant. The
  // stream sync at the top has drained any in-flight op that may read a slot.
  if (state->op_states) {
    for (int i = 0; i < state->num_op_states; ++i) {
      OpState *os = state->op_states[i];
      if (os && os->deletor)
        os->deletor(os);
    }
    free(state->op_states);
    state->op_states = nullptr;
    state->num_op_states = 0;
  }

  // Free ONNX Loop driver host-mapped buffers + reusable sync event (if
  // allocated). The stream sync at the top of cleanup has already drained
  // any in-flight kernel that may have been holding loop_*_dev pointers,
  // so hipHostFree is safe here.
  if (state->loop_event) {
    HIP_CLEANUP(hipEventDestroy(static_cast<hipEvent_t>(state->loop_event)));
  }
  if (state->loop_iter_cpu_buf) {
    HIP_CLEANUP(hipHostFree(state->loop_iter_cpu_buf));
  }
  if (state->loop_iter_dev) {
    HIP_CLEANUP(hipFree(state->loop_iter_dev));
  }
  if (state->loop_cond_host) {
    HIP_CLEANUP(hipHostFree(state->loop_cond_host));
  }

  if (state->host_error_flag) {
    HIP_CLEANUP(hipHostFree(state->host_error_flag));
  } else if (state->device_error_flag) {
    HIP_CLEANUP(hipFree(state->device_error_flag));
  }
  // Free host-mapped scratch buffer (if allocated)
  if (state->host_scratch_base) {
    HIP_CLEANUP(hipHostFree(state->host_scratch_base));
  }

  // Free memory pools (if allocated) — one hipFree per non-null domain — then
  // the per-domain arrays themselves.
  if (state->pool_base) {
    for (int i = 0; i < state->num_pool_domains; ++i) {
      if (state->pool_base[i]) {
        HIP_CLEANUP(pool_free(state, state->pool_base[i]));
      }
    }
    free(state->pool_base);
    state->pool_base = nullptr;
  }
  if (state->pool_size) {
    free(state->pool_size);
    state->pool_size = nullptr;
  }
  state->num_pool_domains = 0;
  free(state->pool_declared);
  state->pool_declared = nullptr;
  state->num_declared_pools = 0;
  if (state->scan_pool_base) {
    for (int i = 0; i < state->num_scan_pool_domains; ++i) {
      if (state->scan_pool_base[i]) {
        HIP_CLEANUP(pool_free(state, state->scan_pool_base[i]));
      }
    }
    free(state->scan_pool_base);
    state->scan_pool_base = nullptr;
  }
  if (state->scan_pool_size) {
    free(state->scan_pool_size);
    state->scan_pool_size = nullptr;
  }
  state->num_scan_pool_domains = 0;
  state->scan_pool_active = false;
  if (state->buffer_offsets) {
    free(state->buffer_offsets);
  }

  if (state->qmoe_expert_cache_destroy) {
    state->qmoe_expert_cache_destroy(state);
  }
  // After the expert cache: its pin thread reads the counter.
  delete state->pending_pool_bytes;
  state->pending_pool_bytes = nullptr;
  destroy_transient_arena(state);

  // Free the single constants blob and the pointer array.
  if (state->gpu_constants_blob) {
    HIP_CLEANUP(hipFree(state->gpu_constants_blob));
    hipdnn_ep_state_release_device_bytes(state->gpu_constants_blob_size);
  }
  if (state->gpu_constants)
    free(state->gpu_constants);
  if (state->disk_constants) {
    for (size_t i = 0; i < state->num_constants; ++i) {
      if (state->disk_constants[i].view) {
        unmap_file(state->disk_constants[i].view,
                   state->disk_constants[i].view_size);
      }
      free(state->disk_constants[i].path);
    }
    free(state->disk_constants);
  }
  if (state->disk_gather_staging) {
    HIP_CLEANUP(hipHostFree(state->disk_gather_staging));
  }

  // (The GQA GEMM descriptor cache is no longer freed here: it moved into each
  // gqa instance's GqaState op-state slot, freed by the slot's deletor in the
  // per-op-state teardown just below.)

  // (The MultiHeadAttention GEMM descriptor cache is no longer freed here: it
  // moved into each multi_head_attention instance's MhaState op-state slot,
  // freed by the slot's deletor in the per-op-state teardown just below.)

  // (The CausalConvWithState descriptor/algo cache is no longer freed here:
  // it moved into each causal_conv_with_state instance's CausalConvState
  // op-state slot, freed by the slot's deletor in the per-op-state teardown
  // just below.)

  // Free the asym zero_points unpack cache (qmoe-owned; matmul_nbits keeps a
  // per-instance cache in its op-state slot).
  if (state->zp_unpack_cache) {
    hipdnn_ep_zp_unpack_cache_destroy(state->zp_unpack_cache);
    state->zp_unpack_cache = nullptr;
  }

  // Free op profiling state
  if (state->op_profile) {
    op_profile_destroy(static_cast<OpProfileState *>(state->op_profile));
    state->op_profile = nullptr;
  }

  delete static_cast<ProviderOptions *>(state->provider_options);
  state->provider_options = nullptr;

  // Destroy hipBLASLt handle
  if (state->hipblas_handle) {
    hipblasLtDestroy(state->hipblas_handle);
  }

  // Destroy HIP stream
  if (state->stream) {
    // Stop ABI-fixed helpers (memrefCopy) from reading this stream after it is
    // destroyed. begin_compute re-publishes the stream each forward pass, so
    // this only matters for a stray call after teardown -- but it keeps the
    // per-thread slot from dangling on a freed hipStream_t.
    if (hipdnn_ep_get_current_stream() == static_cast<void *>(state->stream)) {
      hipdnn_ep_set_current_stream(nullptr);
    }
    HIP_CLEANUP(hipStreamDestroy(state->stream));
  }

  delete static_cast<DeviceCharges *>(state->device_charges);
  state->device_charges = nullptr;
  close_igpu_usage_query(state);

  // Free the context struct itself
  hipdnn_ep_log_residency_release(state);
  free(state);

  return 0; // Best-effort cleanup always returns success
}

void *hipdnn_ep_constant_get(RuntimeState *state, int64_t index) {
  if (!state || index < 0 || (size_t)index >= state->num_constants) {
    fprintf(stderr, "hipdnn_ep_constant_get: invalid state or index %lld\n",
            (long long)index);
    return nullptr;
  }
  return state->gpu_constants[index];
}

static int ensure_disk_gather_staging(RuntimeState *state, size_t size) {
  if (size <= state->disk_gather_staging_size) {
    return 0;
  }
  if (state->disk_gather_staging) {
    HIP_CLEANUP(hipHostFree(state->disk_gather_staging));
    state->disk_gather_staging = nullptr;
    state->disk_gather_staging_size = 0;
  }
  if (hipHostMalloc(&state->disk_gather_staging, size, hipHostMallocDefault) !=
      hipSuccess) {
    fprintf(stderr, "disk-resident gather: hipHostMalloc(%zu) failed\n", size);
    state->disk_gather_staging = nullptr;
    return 1;
  }
  state->disk_gather_staging_size = size;
  return 0;
}

int hipdnn_ep_disk_constant_gather_rows(RuntimeState *state,
                                        int64_t constant_index,
                                        const void *indices,
                                        int64_t num_indices,
                                        int64_t index_bytes, int64_t num_rows,
                                        int64_t row_bytes, void *dst) {
  if (!state || !state->disk_constants || constant_index < 0 ||
      (size_t)constant_index >= state->num_constants || !indices || !dst ||
      (index_bytes != 4 && index_bytes != 8)) {
    fprintf(stderr, "disk-resident gather: invalid arguments (index=%lld)\n",
            (long long)constant_index);
    return -1;
  }
  DiskConstant &table = state->disk_constants[constant_index];
  if (!table.path || num_rows <= 0 || row_bytes <= 0 ||
      row_bytes * num_rows != table.size) {
    fprintf(stderr,
            "disk-resident gather: constant %lld is not a disk-resident table "
            "of %lld rows x %lld bytes\n",
            (long long)constant_index, (long long)num_rows,
            (long long)row_bytes);
    return -1;
  }
  if (!table.data) {
    table.data = map_file_range_readonly(table.path, table.file_offset,
                                         static_cast<size_t>(table.size),
                                         &table.view, &table.view_size);
    if (!table.data) {
      fprintf(stderr,
              "disk-resident gather: failed to map constant %lld from %s\n",
              (long long)constant_index, table.path);
      return -1;
    }
  }

  const size_t indices_size = (size_t)(num_indices * index_bytes);
  const size_t indices_region = (indices_size + 63) & ~size_t(63);
  const size_t rows_size = (size_t)(num_indices * row_bytes);
  if (ensure_disk_gather_staging(state, indices_region + rows_size) != 0) {
    return -1;
  }
  auto *host_indices = static_cast<uint8_t *>(state->disk_gather_staging);
  uint8_t *host_rows = host_indices + indices_region;

  if (hipMemcpyAsync(host_indices, indices, indices_size, hipMemcpyDeviceToHost,
                     state->stream) != hipSuccess ||
      hipStreamSynchronize(state->stream) != hipSuccess) {
    fprintf(stderr, "disk-resident gather: indices readback failed\n");
    return -1;
  }

  std::vector<const uint8_t *> rows((size_t)num_indices);
  for (int64_t k = 0; k < num_indices; ++k) {
    int64_t row = index_bytes == 8
                      ? reinterpret_cast<const int64_t *>(host_indices)[k]
                      : reinterpret_cast<const int32_t *>(host_indices)[k];
    if (row < 0) {
      row += num_rows;
    }
    rows[(size_t)k] = row < 0 || row >= num_rows
                          ? nullptr
                          : table.data + (size_t)row * (size_t)row_bytes;
  }
  gather_rows(rows, (size_t)row_bytes, host_rows);

  if (hipMemcpyAsync(dst, host_rows, rows_size, hipMemcpyHostToDevice,
                     state->stream) != hipSuccess ||
      hipStreamSynchronize(state->stream) != hipSuccess) {
    fprintf(stderr, "disk-resident gather: row upload failed\n");
    return -1;
  }
  return 0;
}

HIPDNN_EP_RT_EXPORT void *hipdnn_ep_runtime_exchange_stream(RuntimeState *state,
                                                            void *stream) {
  if (!state)
    return nullptr;
  auto previous = state->stream;
  state->stream = static_cast<hipStream_t>(stream);
  return static_cast<void *>(previous);
}

void *hipdnn_ep_state_get_stream(RuntimeState *state) {
  return state ? static_cast<void *>(state->stream) : nullptr;
}

void *hipdnn_ep_state_get_hipblas_handle(RuntimeState *state) {
  return state ? static_cast<void *>(state->hipblas_handle) : nullptr;
}

void *hipdnn_ep_state_get_op_profile(RuntimeState *state) {
  return state ? state->op_profile : nullptr;
}

const char *hipdnn_ep_runtime_get_provider_option(RuntimeState *state,
                                                  const char *key) {
  if (!state || !key || !state->provider_options)
    return nullptr;
  const auto *options =
      static_cast<const ProviderOptions *>(state->provider_options);
  const auto it = options->find(key);
  return it == options->end() ? nullptr : it->second.c_str();
}

// Per-Compute() cache invalidation hook. Today this only resets the GQA
// seqlens_k cache; future per-forward-pass caches should be cleared here
// as well so the EP-side hook stays a single call.
//
// __declspec(dllexport) matches the convention in real/test_hip_from_dll.cpp
// and guarantees the symbol survives LLVM optimization in the runtime.bc
// merged with the per-model bitcode, where LlvmIrJit's lookup_raw resolves
// it from the JITDylib's symbol table.
extern "C"
#ifdef _WIN32
    __declspec(dllexport)
#endif
        void hipdnn_ep_runtime_begin_compute(RuntimeState *state) {
  if (!state) {
    return;
  }
  state->seqlens_k_cached_valid = false;
  state->seqlens_k_cached_ptr = nullptr;
  state->sai_past_len_cached_valid = false;
  state->sai_past_len_cached_ptr = nullptr;
  // Publish the session stream for ABI-fixed helpers (memrefCopy) that run
  // before/within main_graph and otherwise default to stream 0.
  hipdnn_ep_set_current_stream(static_cast<void *>(state->stream));
}

extern "C"
#ifdef _WIN32
    __declspec(dllexport)
#endif
        int hipdnn_ep_state_defer_completion(RuntimeState *state) {
  if (!state || state->defer_completion)
    return -1;
  state->defer_completion = true;
  return 0;
}

extern "C"
#ifdef _WIN32
    __declspec(dllexport)
#endif
        int hipdnn_ep_state_finish_completion(RuntimeState *state) {
  if (!state || !state->defer_completion)
    return -1;
  state->defer_completion = false;
  if (hipStreamSynchronize(state->stream) != hipSuccess)
    return -1;
  state->pending_sync = false;
  if (state->host_error_flag)
    return *static_cast<volatile int *>(state->host_error_flag);
  return hipdnn_ep_state_read_and_clear_error_flag(state);
}

// Per-op profile flush hook. Moved out of hipdnn_ep_stream_sync (which is on
// the inference_compute hot path) so the resolve + map + fprintf cost lands
// AFTER the EP closes its wall_ms timing window. Same dllexport contract as
// begin_compute above so dlsym/GetProcAddress can find it; symbol is
// optional from the EP's perspective (older DLLs no-op).
//
// Body intentionally minimal: op_profile_resolve_and_print itself is a no-op
// when the pending queue is empty or the state pointer is null, so callers
// don't need to gate on HIPDNN_EP_PERF.
extern "C"
#ifdef _WIN32
    __declspec(dllexport)
#endif
        void hipdnn_ep_runtime_flush_op_profile(RuntimeState *state) {
  if (!state) {
    return;
  }
  op_profile_resolve_and_print(
      static_cast<OpProfileState *>(state->op_profile));
}

// Outer (whole-scope) CPU timing sink for the EP. Same dllexport/optional
// contract as the two hooks above. `cpu_ms` is a steady_clock measurement from
// the EP side (see the header contract); op_profile_add_cpu records it as a
// CPU-only row so the resolve/print step can surface the bubble against the
// per-op CPU rows. No-op when perf is disabled (state->op_profile is null).
extern "C"
#ifdef _WIN32
    __declspec(dllexport)
#endif
        void hipdnn_ep_runtime_add_cpu_profile(RuntimeState *state,
                                               const char *name,
                                               double cpu_start_us,
                                               double cpu_ms) {
  if (!state || !name) {
    return;
  }
  op_profile_add_cpu_total(static_cast<OpProfileState *>(state->op_profile),
                           name, cpu_start_us, cpu_ms);
}

//===----------------------------------------------------------------------===//
// Memory Pooling Support
//===----------------------------------------------------------------------===//

// Grow the per-domain pool arrays so that index [needed_count - 1] is valid.
// New slots are zero-filled (null base, size 0) so they behave exactly like the
// fresh inline entries the fixed-size array used to provide. Mirrors the
// grow-on-demand contract of the individual pools: never shrinks, and at steady
// state (every domain already seen) this is a no-op. Returns false on OOM,
// leaving the existing arrays intact. realloc-move is safe — callers re-derive
// pool_base[domain_id] from state on every access, never caching element ptrs.
static bool ensure_pool_domains(RuntimeState *state, int needed_count) {
  if (needed_count <= state->num_pool_domains) {
    return true;
  }
  auto *new_base = static_cast<void **>(
      realloc(state->pool_base, sizeof(void *) * needed_count));
  if (!new_base) {
    fprintf(stderr, "Failed to grow pool_base array to %d domains\n",
            needed_count);
    return false;
  }
  state->pool_base = new_base;
  auto *new_size = static_cast<size_t *>(
      realloc(state->pool_size, sizeof(size_t) * needed_count));
  if (!new_size) {
    // pool_base already grew; leaving it larger than num_pool_domains is safe
    // because num_pool_domains (updated below) still bounds every loop.
    fprintf(stderr, "Failed to grow pool_size array to %d domains\n",
            needed_count);
    return false;
  }
  state->pool_size = new_size;
  for (int i = state->num_pool_domains; i < needed_count; ++i) {
    state->pool_base[i] = nullptr;
    state->pool_size[i] = 0;
  }
  state->num_pool_domains = needed_count;
  return true;
}

static void update_pending_pool_bytes(RuntimeState *state) {
  // In a Scan body the pool arrays are the body's own, which has no
  // declarations.
  if (!state->pending_pool_bytes || state->scan_pool_active) {
    return;
  }
  size_t pending = 0;
  for (int i = 0; i < state->num_declared_pools; ++i) {
    const size_t held = i < state->num_pool_domains && state->pool_base[i]
                            ? state->pool_size[i]
                            : 0;
    if (state->pool_declared[i] > held) {
      pending += state->pool_declared[i] - held + 2 * kPoolGuard;
    }
  }
  state->pending_pool_bytes->store(pending, std::memory_order_release);
}

size_t hipdnn_ep_state_pending_pool_bytes(const RuntimeState *state) {
  return state->pending_pool_bytes
             ? state->pending_pool_bytes->load(std::memory_order_acquire)
             : 0;
}

static size_t sum_live_pools(void **base, const size_t *sizes, int n) {
  size_t total = 0;
  if (!base || !sizes || n <= 0) {
    return 0;
  }
  for (int i = 0; i < n; ++i) {
    if (base[i]) {
      total += sizes[i];
    }
  }
  return total;
}

static size_t sum_disk_constant_bytes(const RuntimeState *state) {
  if (!state->disk_constants) {
    return 0;
  }
  size_t total = 0;
  for (size_t i = 0; i < state->num_constants; ++i) {
    const int64_t sz = state->disk_constants[i].size;
    if (sz > 0) {
      total += static_cast<size_t>(sz);
    }
  }
  return total;
}

static size_t arena_capacity_bytes(const RuntimeState *state) {
  const auto *arena =
      static_cast<const TransientArena *>(state->transient_arena);
  return arena ? arena->blocks.size() : 0;
}

static size_t arena_direct_bytes(const RuntimeState *state) {
  const auto *arena =
      static_cast<const TransientArena *>(state->transient_arena);
  size_t total = 0;
  if (arena) {
    for (const auto &kv : arena->direct_live) {
      total += kv.second;
    }
  }
  return total;
}

extern "C" {

void hipdnn_ep_log_device_memory(RuntimeState *state) {
  if (!hipdnn_ep_debug_enabled() || !state) {
    return;
  }
  const size_t constants = state->gpu_constants_blob_size;
  const size_t arena = arena_capacity_bytes(state);
  const size_t pools =
      sum_live_pools(state->pool_base, state->pool_size,
                     state->num_pool_domains) +
      sum_live_pools(state->scan_pool_base, state->scan_pool_size,
                     state->num_scan_pool_domains);
  const size_t caches =
      state->workspace_size + state->qmoe_amd_scratch_size +
      state->conv_scratch_size + state->qlpnormalization_scratch_size +
      state->qsigmoid_scratch_size + state->matmul_dp4a_scratch_size +
      state->matmul_group_scratch_size + state->reduce_scratch_size +
      state->la_scratch_size + state->paged_attention_scratch_size +
      state->gqa_fp32_adapter_scratch_size;
  const size_t disk = sum_disk_constant_bytes(state);
  const size_t pinned_host =
      state->host_scratch_size + state->disk_gather_staging_size +
      state->qmoe_host_scratch_size + state->qmoe_amd_host_scratch_size;
  // With an arena, pools and caches are carved from it or tracked in
  // direct_live; adding them again would double count.
  const size_t device = state->transient_arena
                            ? constants + arena + arena_direct_bytes(state)
                            : constants + pools + caches;

  char mem_info[64] = "";
#if defined(HIPDNN_EP_REAL_RUNTIME)
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
    snprintf(mem_info, sizeof(mem_info), " free_mb=%.1f total_mb=%.1f",
             free_bytes / kMiB, total_bytes / kMiB);
  } else {
    (void)hipGetLastError();
  }
#endif
  size_t budget_bytes = 0;
  size_t reserved_bytes = 0;
  size_t peak_bytes = 0;
  size_t rejects = 0;
  hipdnn_ep_residency_budget_stats(&budget_bytes, &reserved_bytes, &peak_bytes,
                                   &rejects);
  fprintf(stderr,
          "[RESIDENCY] state=%p device_mb=%.1f constants_mb=%.1f "
          "arena_mb=%.1f pools_mb=%.1f caches_mb=%.1f disk_mb=%.1f "
          "pinned_host_mb=%.1f%s budget_mb=%.1f reserved_mb=%.1f peak_mb=%.1f "
          "rejects=%zu\n",
          static_cast<const void *>(state), device / kMiB, constants / kMiB,
          arena / kMiB, pools / kMiB, caches / kMiB, disk / kMiB,
          pinned_host / kMiB, mem_info, budget_bytes / kMiB,
          reserved_bytes / kMiB, peak_bytes / kMiB, rejects);
}

int hipdnn_ep_pool_init(RuntimeState *state, size_t pool_size,
                        const size_t *buffer_offsets, size_t num_buffers) {
  if (!state) {
    fprintf(stderr, "Invalid state parameter to hipdnn_ep_pool_init\n");
    return 1;
  }

  // Ensure domain 0's array slot exists before we write it. Lazy domains 1..N
  // grow their slots on first hipdnn_ep_get_pool_base call.
  if (!ensure_pool_domains(state, 1)) {
    return 1;
  }

  // Eagerly size domain 0's pool from the static metadata baked at compile
  // time. Multi-domain functions leave domains 1..N empty here; those are grown
  // on first hip.get_pool call (lazy init).
  if (pool_size > 0) {
    if (pool_alloc(state, &state->pool_base[0], pool_size) != hipSuccess) {
      fprintf(stderr, "Failed to allocate memory pool of size %zu bytes\n",
              pool_size);
      return 2; // Pool allocation failed
    }
  } else {
    state->pool_base[0] = nullptr;
  }

  // Store pool metadata
  state->pool_size[0] = pool_size;
  state->num_buffers = num_buffers;

  // Copy buffer offsets array
  if (num_buffers > 0 && buffer_offsets) {
    state->buffer_offsets = (size_t *)malloc(sizeof(size_t) * num_buffers);
    if (!state->buffer_offsets) {
      fprintf(stderr, "Failed to allocate buffer offsets array\n");
      if (state->pool_base[0]) {
        HIP_CLEANUP(pool_free(state, state->pool_base[0]));
        state->pool_base[0] = nullptr;
      }
      return 1; // Allocation failed
    }
    memcpy(state->buffer_offsets, buffer_offsets, sizeof(size_t) * num_buffers);
  } else {
    state->buffer_offsets = nullptr;
  }

  return 0; // Success
}

void *hipdnn_ep_get_buffer_from_pool(RuntimeState *state, size_t index) {
  // Static buffers always live in domain 0 (the legacy single-pool case).
  // Multi-domain functions only use the dynamic hip.get_pool path; this entry
  // is kept for the eager-static-offset path.
  // pool_base is a lazily-allocated heap array (null until pool_init or the
  // first ensure_pool_domains). Check the array pointer and that domain 0 has
  // a slot BEFORE indexing [0] — otherwise calling this before pool_init (or
  // on a pool_size==0 model whose arrays were never grown) is a null deref.
  if (!state || !state->pool_base || state->num_pool_domains < 1 ||
      !state->pool_base[0]) {
    fprintf(stderr, "Invalid state or pool not initialized\n");
    return nullptr;
  }

  if (index >= state->num_buffers) {
    fprintf(stderr, "Buffer index %zu out of range (num_buffers = %zu)\n",
            index, state->num_buffers);
    return nullptr;
  }

  char *pool_ptr = static_cast<char *>(state->pool_base[0]);
  size_t offset = state->buffer_offsets[index];
  return pool_ptr + offset;
}

void *hipdnn_ep_get_pool_base(RuntimeState *state, int domain_id,
                              size_t needed_size) {
  if (!state) {
    fprintf(stderr, "Invalid state parameter to hipdnn_ep_get_pool_base\n");
    return nullptr;
  }
  if (domain_id < 0) {
    fprintf(stderr,
            "hipdnn_ep_get_pool_base: negative domain_id %d — this is a "
            "compiler bug (hip-pool-allocs assigns domain ids starting at 0)\n",
            domain_id);
    return nullptr;
  }
  // Grow the per-domain arrays the first time this domain_id is seen. There is
  // no compile-time cap: the array grows to whatever the compiled function's
  // hip.get_pool ids require, which is a cold-path event on the first
  // inference.
  if (!ensure_pool_domains(state, domain_id + 1)) {
    return nullptr;
  }
  // Zero-byte pool requests arise when a dynamic temp has no elements (e.g.
  // embedding NonZero count=0 → transpose/scatter scratch). hipMalloc(0) is
  // invalid and an unallocated domain slot is nullptr, which poisons every
  // memref.view built from that pool base. Reserve one byte so views always
  // get a non-null alignedPtr; no kernel reads it when num_elements==0.
  if (needed_size == 0)
    needed_size = 1;
  // Grow-on-demand, per domain: when dynamic shapes produce larger
  // intermediates than the current allocation for this domain, reallocate
  // its pool. Pools never shrink, and other domains are untouched —
  // growing domain N is independent of domain M.
  if (needed_size > state->pool_size[domain_id]) {
    // Sync the stream before freeing: the previous inference may have
    // dispatched async kernels that still hold pointers into THIS domain's
    // pool. hipFree on an in-flight buffer is undefined behavior. Other
    // domains' in-flight pointers are unaffected since their backing memory
    // is independent — but we still need a single stream sync because all
    // domains share the runtime's compute stream. Grow events are rare so
    // the cost is amortized.
    if (state->pool_base[domain_id]) {
      if (state->stream)
        HIP_CLEANUP(hipStreamSynchronize(state->stream));
      RUNTIME_DEBUG_LOG(
          "hipdnn_ep_get_pool_base: growing pool[%d] %zu -> %zu bytes "
          "(rare; first time this large input shape was seen)\n",
          domain_id, state->pool_size[domain_id], needed_size);
      // Pending again before the old pool is freed, so the QMoE pin thread
      // does not take its bytes.
      void *old_base = state->pool_base[domain_id];
      state->pool_base[domain_id] = nullptr;
      update_pending_pool_bytes(state);
      HIP_CLEANUP(pool_free(state, old_base));
    }
    void *new_base = nullptr;
    if (pool_alloc(state, &new_base, needed_size) != hipSuccess) {
      fprintf(stderr,
              "hipdnn_ep_get_pool_base: allocation failed for pool[%d] grow "
              "(%zu -> %zu bytes)\n",
              domain_id, state->pool_size[domain_id], needed_size);
      state->pool_base[domain_id] = nullptr;
      state->pool_size[domain_id] = 0;
      return nullptr;
    }
    state->pool_base[domain_id] = new_base;
    state->pool_size[domain_id] = needed_size;
    update_pending_pool_bytes(state);
  }
  return state->pool_base[domain_id];
}

void hipdnn_ep_declare_pool_bound(RuntimeState *state, int domain_id,
                                  int64_t bytes) {
  if (!state || domain_id < 0) {
    fprintf(stderr, "Invalid parameters to hipdnn_ep_declare_pool_bound\n");
    return;
  }
  if (!state->pending_pool_bytes) {
    state->pending_pool_bytes = new std::atomic<size_t>(0);
  }
  if (domain_id >= state->num_declared_pools) {
    auto *grown = static_cast<size_t *>(
        realloc(state->pool_declared, sizeof(size_t) * (domain_id + 1)));
    if (!grown) {
      fprintf(stderr, "Failed to grow pool_declared array to %d domains\n",
              domain_id + 1);
      return;
    }
    std::fill(grown + state->num_declared_pools, grown + domain_id + 1, 0);
    state->pool_declared = grown;
    state->num_declared_pools = domain_id + 1;
  }
  state->pool_declared[domain_id] =
      static_cast<size_t>(std::max<int64_t>(bytes, 0));
  update_pending_pool_bytes(state);
  RUNTIME_DEBUG_LOG("[POOL] declare state=%p pool[%d] bound=%lld pending=%zu\n",
                    static_cast<void *>(state), domain_id, (long long)bytes,
                    hipdnn_ep_state_pending_pool_bytes(state));
}

void *hipdnn_ep_get_host_scratch_base(RuntimeState *state, size_t needed_size) {
  if (!state) {
    fprintf(stderr,
            "Invalid state parameter to hipdnn_ep_get_host_scratch_base\n");
    return nullptr;
  }
  // Mirrors hipdnn_ep_get_pool_base growth semantics for the host-mapped
  // scratch buffer that backs hip.get_host_scratch. One allocation per
  // function for all tiny host-fed scalars routed away from the GPU pool by
  // hip-materialize-host-scalars; grown only when shape changes increase the
  // total demand; never shrinks. hipHostMalloc(hipHostMallocMapped) memory is
  // host-writable AND GPU-readable via the device pointer mapping, so the
  // same pointer can be stored into from host code and then read by
  // subsequent GPU kernels.
  if (needed_size > state->host_scratch_size) {
    if (state->host_scratch_base) {
      if (state->stream)
        HIP_CLEANUP(hipStreamSynchronize(state->stream));
      fprintf(stderr,
              "hipdnn_ep_get_host_scratch_base: growing host scratch "
              "%zu -> %zu bytes (rare; first time this large)\n",
              state->host_scratch_size, needed_size);
      fflush(stderr);
      HIP_CLEANUP(hipHostFree(state->host_scratch_base));
    }
    void *new_base = nullptr;
    if (hipHostMalloc(&new_base, needed_size, hipHostMallocMapped) !=
        hipSuccess) {
      fprintf(stderr,
              "hipdnn_ep_get_host_scratch_base: hipHostMalloc failed "
              "(%zu -> %zu bytes)\n",
              state->host_scratch_size, needed_size);
      state->host_scratch_base = nullptr;
      state->host_scratch_size = 0;
      return nullptr;
    }
    state->host_scratch_base = new_base;
    state->host_scratch_size = needed_size;
  }
  return state->host_scratch_base;
}

//===----------------------------------------------------------------------===//
// Shared Workspace Support
//===----------------------------------------------------------------------===//

void *hipdnn_ep_state_get_workspace(RuntimeState *state) {
  return state ? state->workspace : nullptr;
}

size_t hipdnn_ep_state_get_workspace_size(RuntimeState *state) {
  return state ? state->workspace_size : 0;
}

static hipError_t grow_scratch(RuntimeState *state, void *&scratch,
                               size_t &capacity, size_t needed_size,
                               bool may_reclaim) {
  // Amortize growth for callers that need a little more scratch each step.
  size_t alloc_size = std::max(needed_size, capacity + capacity / 2);
  auto release_old = [&] {
    if (!scratch)
      return;
    if (state->stream)
      HIP_CLEANUP(hipStreamSynchronize(state->stream));
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, scratch));
    scratch = nullptr;
    capacity = 0;
  };

  // Required growth can reuse the old buffer's capacity. An optional probe
  // keeps the old buffer if it can't allocate a replacement.
  if (may_reclaim)
    release_old();
  void *replacement = nullptr;
  // The growth headroom is optional, so only the exact size may release an
  // expert pool.
  hipError_t err = state_device_alloc(state, &replacement, alloc_size,
                                      may_reclaim && alloc_size == needed_size);
  if (err == hipErrorOutOfMemory && alloc_size > needed_size) {
    alloc_size = needed_size;
    err = state_device_alloc(state, &replacement, alloc_size, may_reclaim);
  }
  if (err == hipSuccess) {
    release_old();
    scratch = replacement;
    capacity = alloc_size;
  }
  return err;
}

static int ensure_workspace(RuntimeState *state, size_t needed_size,
                            bool may_reclaim) {
  if (!state)
    return -1;
  if (state->workspace_size >= needed_size)
    return 0;

  const auto err = grow_scratch(state, state->workspace, state->workspace_size,
                                needed_size, may_reclaim);
  if (err != hipSuccess) {
    if (!may_reclaim)
      return -1;
    state->workspace_unmet = err == hipErrorOutOfMemory ? needed_size : 0;
    // wrap_qmoe can retry after releasing the active pool's operands.
    if (!state->qmoe_expert_cache_busy || !state->workspace_unmet)
      fprintf(
          stderr,
          "hipdnn_ep_state_ensure_workspace: allocation failed for %zu bytes\n",
          needed_size);
    return -1;
  }

  state->workspace_unmet = 0;
  RUNTIME_DEBUG_LOG(
      "[workspace] Allocated shared workspace: %zu bytes (requested %zu)\n",
      state->workspace_size, needed_size);
  return 0;
}

int hipdnn_ep_state_ensure_workspace(RuntimeState *state, size_t needed_size) {
  return ensure_workspace(state, needed_size, true);
}

int hipdnn_ep_state_try_workspace(RuntimeState *state, size_t needed_size) {
  return ensure_workspace(state, needed_size, false);
}

// Pinned host mirror used for the small (k * sizeof(int32_t) + k * elem_size)
// readback of expert routing decisions per qmoe call. hipHostMalloc'd once,
// reused; no sync on grow because grow only fires when a larger num_tokens*k
// is seen and growth is rare relative to call frequency.
void *hipdnn_ep_state_get_qmoe_host_scratch(RuntimeState *state) {
  return state ? state->qmoe_host_scratch : nullptr;
}

int hipdnn_ep_state_ensure_qmoe_host_scratch(RuntimeState *state,
                                             size_t needed_size) {
  if (!state)
    return -1;
  if (needed_size == 0)
    return 0;
  if (state->qmoe_host_scratch_size >= needed_size)
    return 0;

  size_t alloc_size = needed_size;
  if (state->qmoe_host_scratch_size > 0) {
    size_t grown =
        state->qmoe_host_scratch_size + state->qmoe_host_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->qmoe_host_scratch) {
    // Sync first: any in-flight hipMemcpyAsync(D2H) targeting this pinned
    // buffer must complete before we free it. Cheap relative to alloc.
    if (state->stream) {
      HIP_CLEANUP(hipStreamSynchronize(state->stream));
    }
    HIP_CLEANUP(hipHostFree(state->qmoe_host_scratch));
    state->qmoe_host_scratch = nullptr;
    state->qmoe_host_scratch_size = 0;
  }

  if (hipHostMalloc(&state->qmoe_host_scratch, alloc_size,
                    hipHostMallocDefault) != hipSuccess) {
    fprintf(stderr,
            "hipdnn_ep_state_ensure_qmoe_host_scratch: hipHostMalloc failed "
            "for %zu bytes\n",
            alloc_size);
    return -1;
  }
  state->qmoe_host_scratch_size = alloc_size;
  return 0;
}

//===----------------------------------------------------------------------===//
// com.amd QMoE (LatentMoE) scratch -- independent of the shared workspace.
//===----------------------------------------------------------------------===//

void *hipdnn_ep_state_get_qmoe_amd_scratch(RuntimeState *state) {
  return state ? state->qmoe_amd_scratch : nullptr;
}

int hipdnn_ep_state_ensure_qmoe_amd_scratch(RuntimeState *state,
                                            size_t needed_size) {
  if (!state)
    return -1;
  if (needed_size == 0)
    return 0;
  if (state->qmoe_amd_scratch_size >= needed_size)
    return 0;

  size_t alloc_size = needed_size;
  if (state->qmoe_amd_scratch_size > 0) {
    size_t grown =
        state->qmoe_amd_scratch_size + state->qmoe_amd_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->qmoe_amd_scratch) {
    if (state->stream) {
      HIP_CLEANUP(hipStreamSynchronize(state->stream));
    }
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->qmoe_amd_scratch));
    state->qmoe_amd_scratch = nullptr;
    state->qmoe_amd_scratch_size = 0;
  }

  if (hipdnn_ep_state_device_alloc(state, &state->qmoe_amd_scratch,
                                   alloc_size) != hipSuccess) {
    fprintf(stderr,
            "hipdnn_ep_state_ensure_qmoe_amd_scratch: hipMalloc failed for "
            "%zu bytes\n",
            alloc_size);
    return -1;
  }
  state->qmoe_amd_scratch_size = alloc_size;
  return 0;
}

void *hipdnn_ep_state_get_qmoe_amd_host_scratch(RuntimeState *state) {
  return state ? state->qmoe_amd_host_scratch : nullptr;
}

int hipdnn_ep_state_ensure_qmoe_amd_host_scratch(RuntimeState *state,
                                                 size_t needed_size) {
  if (!state)
    return -1;
  if (needed_size == 0)
    return 0;
  if (state->qmoe_amd_host_scratch_size >= needed_size)
    return 0;

  size_t alloc_size = needed_size;
  if (state->qmoe_amd_host_scratch_size > 0) {
    size_t grown = state->qmoe_amd_host_scratch_size +
                   state->qmoe_amd_host_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->qmoe_amd_host_scratch) {
    if (state->stream) {
      HIP_CLEANUP(hipStreamSynchronize(state->stream));
    }
    HIP_CLEANUP(hipHostFree(state->qmoe_amd_host_scratch));
    state->qmoe_amd_host_scratch = nullptr;
    state->qmoe_amd_host_scratch_size = 0;
  }

  if (hipHostMalloc(&state->qmoe_amd_host_scratch, alloc_size,
                    hipHostMallocDefault) != hipSuccess) {
    fprintf(stderr,
            "hipdnn_ep_state_ensure_qmoe_amd_host_scratch: hipHostMalloc "
            "failed for %zu bytes\n",
            alloc_size);
    return -1;
  }
  state->qmoe_amd_host_scratch_size = alloc_size;
  return 0;
}

// Convolution workspace pool: the split-K partial sums of hip_conv (see
// real/conv.cpp). Same grow-on-demand policy as the shared workspace.
// Single-buffer reuse is safe because the stream is serialised.
void *hipdnn_ep_state_get_conv_scratch(RuntimeState *state) {
  return state ? state->conv_scratch : nullptr;
}

int hipdnn_ep_state_ensure_conv_scratch(RuntimeState *state,
                                        size_t needed_size) {
  if (!state)
    return -1;
  if (needed_size == 0)
    return 0;
  if (state->conv_scratch_size >= needed_size)
    return 0;

  // 1.5x growth amortisation mirrors the shared workspace.
  size_t alloc_size = needed_size;
  if (state->conv_scratch_size > 0) {
    size_t grown = state->conv_scratch_size + state->conv_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->conv_scratch) {
    // Drain any in-flight conv that may still be reading the old workspace
    // before we free it. Growth is rare (only on first call per new shape)
    // so the sync cost is amortised away.
    if (state->stream) {
      hipStreamSynchronize(state->stream);
    }
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->conv_scratch));
    state->conv_scratch = nullptr;
    state->conv_scratch_size = 0;
  }

  if (hipdnn_ep_state_device_alloc(state, &state->conv_scratch, alloc_size) !=
      hipSuccess) {
    fprintf(stderr,
            "hipdnn_ep_state_ensure_conv_scratch: hipMalloc failed for %zu "
            "bytes\n",
            alloc_size);
    return -1;
  }
  state->conv_scratch_size = alloc_size;
  return 0;
}

void *hipdnn_ep_state_get_qlpnormalization_scratch(RuntimeState *state) {
  return state ? state->qlpnormalization_scratch : nullptr;
}

int hipdnn_ep_state_ensure_qlpnormalization_scratch(RuntimeState *state,
                                                    size_t needed_size) {
  if (!state)
    return -1;
  if (needed_size == 0)
    return 0;
  if (state->qlpnormalization_scratch_size >= needed_size)
    return 0;

  size_t alloc_size = needed_size;
  if (state->qlpnormalization_scratch_size > 0) {
    size_t grown = state->qlpnormalization_scratch_size +
                   state->qlpnormalization_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->qlpnormalization_scratch) {
    if (state->stream) {
      HIP_CLEANUP(hipStreamSynchronize(state->stream));
    }
    HIP_CLEANUP(
        hipdnn_ep_state_device_free(state, state->qlpnormalization_scratch));
    state->qlpnormalization_scratch = nullptr;
    state->qlpnormalization_scratch_size = 0;
  }

  if (hipdnn_ep_state_device_alloc(state, &state->qlpnormalization_scratch,
                                   alloc_size) != hipSuccess) {
    fprintf(stderr,
            "hipdnn_ep_state_ensure_qlpnormalization_scratch: hipMalloc "
            "failed for %zu bytes\n",
            alloc_size);
    return -1;
  }
  state->qlpnormalization_scratch_size = alloc_size;
  return 0;
}

void *hipdnn_ep_state_get_qsigmoid_scratch(RuntimeState *state) {
  return state ? state->qsigmoid_scratch : nullptr;
}

int hipdnn_ep_state_ensure_qsigmoid_scratch(RuntimeState *state,
                                            size_t needed_size) {
  if (!state)
    return -1;
  if (needed_size == 0)
    return 0;
  if (state->qsigmoid_scratch_size >= needed_size)
    return 0;

  size_t alloc_size = needed_size;
  if (state->qsigmoid_scratch_size > 0) {
    size_t grown =
        state->qsigmoid_scratch_size + state->qsigmoid_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->qsigmoid_scratch) {
    if (state->stream) {
      hipStreamSynchronize(state->stream);
    }
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->qsigmoid_scratch));
    state->qsigmoid_scratch = nullptr;
    state->qsigmoid_scratch_size = 0;
  }

  if (hipdnn_ep_state_device_alloc(state, &state->qsigmoid_scratch,
                                   alloc_size) != hipSuccess) {
    fprintf(stderr,
            "hipdnn_ep_state_ensure_qsigmoid_scratch: hipMalloc failed for "
            "%zu bytes\n",
            alloc_size);
    return -1;
  }
  state->qsigmoid_scratch_size = alloc_size;
  return 0;
}

unsigned *hipdnn_ep_state_get_q8_block_counters(RuntimeState *state,
                                                size_t count) {
  if (!state || count == 0)
    return nullptr;
  const size_t needed = count * sizeof(unsigned);
  if (state->q8_block_counters_size < needed) {
    size_t alloc_size = needed;
    const size_t grown =
        state->q8_block_counters_size + state->q8_block_counters_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
    if (state->q8_block_counters) {
      if (state->stream)
        hipStreamSynchronize(state->stream);
      HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->q8_block_counters));
      state->q8_block_counters = nullptr;
      state->q8_block_counters_size = 0;
    }
    if (hipdnn_ep_state_device_alloc(state, &state->q8_block_counters,
                                     alloc_size) != hipSuccess) {
      fprintf(stderr,
              "hipdnn_ep_state_get_q8_block_counters: hipMalloc "
              "failed for %zu bytes\n",
              alloc_size);
      return nullptr;
    }
    // Zero on the stream, ahead of the kernels that count in them.
    if (hipMemsetAsync(state->q8_block_counters, 0, alloc_size,
                       state->stream) != hipSuccess) {
      HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->q8_block_counters));
      state->q8_block_counters = nullptr;
      return nullptr;
    }
    state->q8_block_counters_size = alloc_size;
  }
  return static_cast<unsigned *>(state->q8_block_counters);
}

void *hipdnn_ep_state_get_matmul_dp4a_scratch(RuntimeState *state) {
  return state ? state->matmul_dp4a_scratch : nullptr;
}

int hipdnn_ep_state_prefetch(RuntimeState *state, const void *data,
                             size_t bytes) {
#if !defined(HIPDNN_EP_REAL_RUNTIME) || !defined(HIPDNN_EP_BUILD_GGML)
  (void)state, (void)data, (void)bytes;
  return 0;
#else
  if (!state || !state->stream || !data || bytes == 0)
    return 0;
  if (!state->prefetch_stream) {
    if (hipStreamCreateWithFlags(&state->prefetch_stream,
                                 hipStreamNonBlocking) != hipSuccess) {
      state->prefetch_stream = nullptr;
      return -1;
    }
    for (hipEvent_t &event : state->prefetch_events)
      if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess)
        return -1;
  }
  // After everything before it on the state's stream; nothing waits on it.
  hipEvent_t event = state->prefetch_events[state->prefetch_event_next];
  state->prefetch_event_next =
      (state->prefetch_event_next + 1) %
      static_cast<int>(std::size(state->prefetch_events));
  if (hipEventRecord(event, state->stream) != hipSuccess ||
      hipStreamWaitEvent(state->prefetch_stream, event, 0) != hipSuccess)
    return -1;
  // A workgroup a compute unit (an arbitrary count if the device's is not
  // known: the prefetch reads the same bytes either way).
  constexpr int kDefaultWorkgroups = 40;
  static const int workgroups = [] {
    hipDeviceProp_t props;
    int device = 0;
    return hipGetDevice(&device) == hipSuccess &&
                   hipGetDeviceProperties(&props, device) == hipSuccess
               ? props.multiProcessorCount
               : kDefaultWorkgroups;
  }();
  return hip_prefetch_bytes(state->prefetch_stream, data, bytes, workgroups);
#endif
}

int hipdnn_ep_state_ensure_matmul_dp4a_scratch(RuntimeState *state,
                                               size_t needed_size) {
  if (!state)
    return -1;
  if (needed_size == 0)
    return 0;
  if (state->matmul_dp4a_scratch_size >= needed_size)
    return 0;

  // 1.5x growth amortisation mirrors conv_scratch.
  size_t alloc_size = needed_size;
  if (state->matmul_dp4a_scratch_size > 0) {
    size_t grown =
        state->matmul_dp4a_scratch_size + state->matmul_dp4a_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->matmul_dp4a_scratch) {
    // Drain any in-flight dp4a gemv that may still be reading the old buffer
    // before we free it. Growth is rare (only when a larger K is first seen).
    if (state->stream) {
      hipStreamSynchronize(state->stream);
    }
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->matmul_dp4a_scratch));
    state->matmul_dp4a_scratch = nullptr;
    state->matmul_dp4a_scratch_size = 0;
  }

  if (hipdnn_ep_state_device_alloc(state, &state->matmul_dp4a_scratch,
                                   alloc_size) != hipSuccess) {
    fprintf(stderr,
            "hipdnn_ep_state_ensure_matmul_dp4a_scratch: hipMalloc failed for "
            "%zu bytes\n",
            alloc_size);
    return -1;
  }
  state->matmul_dp4a_scratch_size = alloc_size;
  return 0;
}

void *hipdnn_ep_state_get_matmul_group_scratch(RuntimeState *state) {
  return state ? state->matmul_group_scratch : nullptr;
}

int hipdnn_ep_state_ensure_matmul_group_scratch(RuntimeState *state,
                                                size_t needed_size,
                                                bool may_reclaim) {
  if (!state)
    return -1;
  if (needed_size == 0 || state->matmul_group_scratch_size >= needed_size)
    return 0;

  if (grow_scratch(state, state->matmul_group_scratch,
                   state->matmul_group_scratch_size, needed_size,
                   may_reclaim) != hipSuccess) {
    if (may_reclaim)
      fprintf(stderr,
              "hipdnn_ep_state_ensure_matmul_group_scratch: allocation "
              "failed for %zu bytes\n",
              needed_size);
    return -1;
  }
  return 0;
}

void *hipdnn_ep_state_get_reduce_scratch(RuntimeState *state) {
  return state ? state->reduce_scratch : nullptr;
}

int hipdnn_ep_state_ensure_reduce_scratch(RuntimeState *state,
                                          size_t needed_size) {
  if (!state)
    return -1;
  if (needed_size == 0 || state->reduce_scratch_size >= needed_size)
    return 0;

  size_t alloc_size = needed_size;
  if (state->reduce_scratch_size > 0) {
    size_t grown = state->reduce_scratch_size + state->reduce_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->reduce_scratch) {
    // An earlier reduce may still be reading the old buffer.
    if (state->stream) {
      hipStreamSynchronize(state->stream);
    }
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->reduce_scratch));
    state->reduce_scratch = nullptr;
    state->reduce_scratch_size = 0;
  }

  if (hipdnn_ep_state_device_alloc(state, &state->reduce_scratch, alloc_size) !=
      hipSuccess) {
    fprintf(stderr,
            "hipdnn_ep_state_ensure_reduce_scratch: device alloc failed for "
            "%zu bytes\n",
            alloc_size);
    return -1;
  }
  state->reduce_scratch_size = alloc_size;
  return 0;
}

// Linear-attention chunk-parallel prefill scratch pool. Same grow-on-demand /
// never-shrink policy as conv_scratch, freed in cleanup. Holds
// the per-(head,chunk) Uloc/W/rlast/alast tiles + chunk-start states for one
// window of the prefill, plus the cross-window state carry; the prefill reuses
// it window by window. Single-buffer reuse across LA layers is safe because the
// stream is serialised: the three prefill passes fully consume it before the
// next launch.
void *hipdnn_ep_state_get_la_scratch(RuntimeState *state) {
  return state ? state->la_scratch : nullptr;
}

int hipdnn_ep_state_ensure_la_scratch(RuntimeState *state, size_t needed_size) {
  if (!state)
    return -1;
  if (needed_size == 0)
    return 0;
  if (state->la_scratch_size >= needed_size)
    return 0;

  // 1.5x growth amortisation mirrors conv_scratch.
  size_t alloc_size = needed_size;
  if (state->la_scratch_size > 0) {
    size_t grown = state->la_scratch_size + state->la_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->la_scratch) {
    // Drain any in-flight prefill still reading the old buffer before freeing.
    // Growth is rare (only when a longer sequence is first seen).
    if (state->stream) {
      hipStreamSynchronize(state->stream);
    }
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->la_scratch));
    state->la_scratch = nullptr;
    state->la_scratch_size = 0;
  }

  if (hipdnn_ep_state_device_alloc(state, &state->la_scratch, alloc_size) !=
      hipSuccess) {
    fprintf(stderr,
            "hipdnn_ep_state_ensure_la_scratch: hipMalloc failed for %zu "
            "bytes\n",
            alloc_size);
    return -1;
  }
  state->la_scratch_size = alloc_size;
  return 0;
}

// Per-session gate buffer for wrap_matmul_nbits_hc_pre_mix when it runs the
// unfused MatMulNBits + pre_mix pair (decode, or a shape the fused kernel does
// not take). Same never-shrink policy as la_scratch, freed in cleanup; one
// buffer serves every call because the stream is serialised.
void *hipdnn_ep_state_get_hc_gate_scratch(RuntimeState *state) {
  return state ? state->hc_gate_scratch : nullptr;
}

int hipdnn_ep_state_ensure_hc_gate_scratch(RuntimeState *state,
                                           size_t needed_size) {
  if (!state)
    return -1;
  if (needed_size == 0 || state->hc_gate_scratch_size >= needed_size)
    return 0;

  size_t alloc_size = needed_size;
  if (state->hc_gate_scratch_size > 0) {
    size_t grown =
        state->hc_gate_scratch_size + state->hc_gate_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->hc_gate_scratch) {
    // A queued pre_mix may still read the old buffer.
    if (state->stream) {
      hipStreamSynchronize(state->stream);
    }
    HIP_CLEANUP(hipdnn_ep_state_device_free(state, state->hc_gate_scratch));
    state->hc_gate_scratch = nullptr;
    state->hc_gate_scratch_size = 0;
  }

  if (hipdnn_ep_state_device_alloc(state, &state->hc_gate_scratch,
                                   alloc_size) != hipSuccess) {
    fprintf(stderr,
            "hipdnn_ep_state_ensure_hc_gate_scratch: hipMalloc failed for %zu "
            "bytes\n",
            alloc_size);
    return -1;
  }
  state->hc_gate_scratch_size = alloc_size;
  return 0;
}

void *hipdnn_ep_state_get_paged_attention_scratch(RuntimeState *state) {
  return state ? state->paged_attention_scratch : nullptr;
}

void *hipdnn_ep_state_get_paged_attention_info_host(RuntimeState *state) {
  return state ? state->paged_attention_info_host : nullptr;
}

void *hipdnn_ep_state_get_paged_attention_info_device(RuntimeState *state) {
  return state ? state->paged_attention_info_device : nullptr;
}

int hipdnn_ep_state_ensure_paged_attention_scratch(RuntimeState *state,
                                                   size_t needed_size) {
  if (!state)
    return -1;
  if (needed_size == 0)
    return 0;
  if (!state->paged_attention_info_host) {
    void *host = nullptr;
    void *device = nullptr;
    // This opaque runtime file is also compiled without the real kernel
    // headers in the mock build. Reserve one aligned cache line for the POD.
    if (hipHostMalloc(&host, 64, hipHostMallocMapped) != hipSuccess)
      return -1;
    if (hipHostGetDevicePointer(&device, host, 0) != hipSuccess) {
      HIP_CLEANUP(hipHostFree(host));
      return -1;
    }
    state->paged_attention_info_host = host;
    state->paged_attention_info_device = device;
  }
  if (state->paged_attention_scratch_size >= needed_size)
    return 0;

  size_t alloc_size = needed_size;
  if (state->paged_attention_scratch_size > 0) {
    size_t grown = state->paged_attention_scratch_size +
                   state->paged_attention_scratch_size / 2;
    if (grown > alloc_size)
      alloc_size = grown;
  }

  if (state->paged_attention_scratch) {
    // An earlier launch may still be reading the old buffer.
    if (state->stream) {
      hipStreamSynchronize(state->stream);
    }
    HIP_CLEANUP(
        hipdnn_ep_state_device_free(state, state->paged_attention_scratch));
    state->paged_attention_scratch = nullptr;
    state->paged_attention_scratch_size = 0;
  }

  if (hipdnn_ep_state_device_alloc(state, &state->paged_attention_scratch,
                                   alloc_size) != hipSuccess) {
    fprintf(stderr,
            "hipdnn_ep_state_ensure_paged_attention_scratch: allocation failed "
            "for %zu bytes\n",
            alloc_size);
    return -1;
  }
  state->paged_attention_scratch_size = alloc_size;
  return 0;
}

void *hipdnn_ep_state_get_error_flag_device_ptr(RuntimeState *state) {
  return state ? static_cast<void *>(state->device_error_flag) : nullptr;
}

int hipdnn_ep_state_reset_error_flag(RuntimeState *state) {
  if (!state || !state->device_error_flag || !state->stream) {
    fprintf(stderr, "hipdnn_ep_state_reset_error_flag: invalid state\n");
    return -1;
  }
  if (state->host_error_flag) {
    // Called before this inference queues any kernel. The previous inference
    // normally ended with a completed stream sync: the generated code syncs
    // before it reads the flag and, when the inference fails, drains the
    // stream before returning. If that sync did not complete, kernels of the
    // previous inference may still be queued and could set the flag after the
    // host clears it, so drain the stream first.
    if (state->pending_sync &&
        hipStreamSynchronize(state->stream) != hipSuccess)
      return -1;
    state->pending_sync = true;
    *(volatile int *)state->host_error_flag = 0;
    return 0;
  }
  hipError_t err =
      hipMemsetAsync(state->device_error_flag, 0, sizeof(int), state->stream);
  return (err == hipSuccess) ? 0 : -1;
}

int hipdnn_ep_state_set_error_flag(RuntimeState *state, int code) {
  if (code == 0)
    return 0;
  if (!state || !state->device_error_flag || !state->stream) {
    fprintf(stderr, "hipdnn_ep_state_set_error_flag: invalid state\n");
    return -1;
  }
  if (state->host_error_flag) {
    // Drain first so no in-flight kernel can overwrite the code afterwards.
    if (hipStreamSynchronize(state->stream) != hipSuccess)
      return -1;
    *(volatile int *)state->host_error_flag = code;
    return 0;
  }
  // Same stream as the post-graph read. Synchronize before returning so the
  // stack source is not read after this call, and so the flag is visible even
  // if the caller returns without launching another kernel.
  hipError_t err = hipMemcpyAsync(state->device_error_flag, &code, sizeof(code),
                                  hipMemcpyHostToDevice, state->stream);
  if (err != hipSuccess)
    return -1;
  err = hipStreamSynchronize(state->stream);
  return (err == hipSuccess) ? 0 : -1;
}

int hipdnn_ep_state_read_and_clear_error_flag(RuntimeState *state) {
  if (!state || !state->device_error_flag || !state->stream) {
    fprintf(stderr,
            "hipdnn_ep_state_read_and_clear_error_flag: invalid state\n");
    return -1;
  }
  if (state->defer_completion)
    return 0;

  int host_error = 0;
  if (state->host_error_flag) {
    // The generated code calls hipdnn_ep_stream_sync right before this, so
    // the sync below finds an idle stream; it only covers work queued in
    // between. A set flag is left set, as on the device-memory path.
    if (hipStreamSynchronize(state->stream) != hipSuccess)
      return -1;
    return *(volatile int *)state->host_error_flag;
  }
  hipError_t err =
      hipMemcpyAsync(&host_error, state->device_error_flag, sizeof(int),
                     hipMemcpyDeviceToHost, state->stream);
  if (err != hipSuccess)
    return -1;
  err = hipStreamSynchronize(state->stream);
  if (err != hipSuccess)
    return -1;
  if (host_error != 0)
    return host_error;

  err = hipMemsetAsync(state->device_error_flag, 0, sizeof(int), state->stream);
  return (err == hipSuccess) ? 0 : -1;
}

} // extern "C"
