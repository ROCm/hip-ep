/*
 * Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

// HIP GPU allocator + data transfer implementation for the MorphiZen EP.
// Only compiled when morphizen_ENABLE_HIP_GPU_ALLOCATOR=ON (the build system
// will additionally link the HIP runtime in that case). Without the flag the
// factory keeps returning the legacy "CreateAllocator should not be called"
// status and stays a CPU-only EP, so existing users that do not use the AMD
// HIP-based GPU backend (hipdnn-ep) are not affected.

#include "./api-ptrs.hpp"
#include "hip/model_budget.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

struct ihipStream_t;

namespace morphizen {

// Fixed size-class boundaries (bytes). A request of N bytes is served from the
// first class whose capacity is >= N, and the buffer is allocated at the full
// class capacity so any later request mapping to the same class can reuse it.
// Requests larger than the last class (> 16 MB) do not use this table; they go
// through the capacity-keyed large pool described on HipGpuAllocator.
//
// The class boundaries are generated at compile time in four tiers, with the
// tier edges de-duplicated where they meet:
//   [128 B, 1 KB] : powers of two                   -> 128, 256, 512, 1024
//   (1 KB, 1 MB]  : 4 steps per octave (3 inserts)  ->
//   base*{1, 1.25, 1.5, 1.75} (1 MB, 4 MB]  : 16 steps per octave (15 inserts)
//   -> base*{1 + k/16} (4 MB, 16 MB] : 32 steps per octave (31 inserts) ->
//   base*{1 + k/32}
// This gives fine granularity for the small/medium transients a model churns
// every Run while keeping the total class count modest.
namespace detail {

// Compile-time-built table of size classes. Capacity (256) is comfortably
// above the ~140 classes the four tiers below actually produce; `count` is the
// number of valid leading entries in `data`.
struct SizeClassTable {
  size_t data[256];
  size_t count;
  // De-duplicating append (tier edges 1 KB and 1 MB are produced twice). A
  // constexpr member function is used instead of a local lambda because
  // defining a lambda variable inside a constexpr function is not allowed
  // before C++23.
  constexpr void Add(size_t v) {
    if (count == 0 || data[count - 1] != v) {
      data[count++] = v;
    }
  }
};

constexpr SizeClassTable BuildSizeClasses() {
  SizeClassTable t{};
  t.count = 0;
  constexpr size_t kKB = 1024;
  constexpr size_t kMB = 1024 * 1024;
  // Tier 1: 128 B .. 1 KB, doubling.
  for (size_t v = 128; v <= kKB; v *= 2) {
    t.Add(v);
  }
  // Tier 2: 1 KB .. 1 MB, quarter steps within each octave (3 inserts/octave).
  for (size_t base = kKB; base < kMB; base *= 2) {
    for (size_t k = 0; k < 4; ++k) {
      t.Add(base + base * k / 4);
    }
  }
  t.Add(kMB);
  // Tier 3: 1 MB .. 4 MB, sixteenth steps per octave (15 inserts/octave).
  for (size_t base = kMB; base < 4 * kMB; base *= 2) {
    for (size_t k = 0; k < 16; ++k) {
      t.Add(base + base * k / 16);
    }
  }
  t.Add(4 * kMB);
  // Tier4: 4 MB .. 16 MB, thirty-second steps per octave (31 inserts/octave).
  for (size_t base = 4 * kMB; base < 16 * kMB; base *= 2) {
    for (size_t k = 0; k < 32; ++k) {
      t.Add(base + base * k / 32);
    }
  }
  t.Add(16 * kMB);
  return t;
}

inline constexpr SizeClassTable kSizeClassTable = BuildSizeClasses();

} // namespace detail

inline constexpr const size_t *kSizeClasses = detail::kSizeClassTable.data;
inline constexpr size_t kNumSizeClasses = detail::kSizeClassTable.count;

// HIP device ordinal the EP runs on, resolved by the host's "hip_device"
// plugin (symbol "select_hip_device"). `luids` and `ordinals` name the devices
// ORT selected for the EP, by LUID or by HIP ordinal; the host fixes the device
// on the first call that names any. Returns -1 when the host registers no such
// plugin.
int SelectHipDevice(const uint64_t *luids = nullptr, size_t luid_count = 0,
                    const int *ordinals = nullptr,
                    size_t ordinal_count = 0) noexcept;

// Asks the host's "hip_device" plugin (symbol "require_hip_device") to run on
// HIP device `ordinal`. Returns 0 on success, 1 when HIP has no such device,
// 2 when the process already runs on another device, -1 when the host
// registers no such plugin. `locked` receives the device the process runs on,
// or -1.
int RequireHipDevice(int ordinal, int *locked) noexcept;

// hipHostMalloc(Mapped|Coherent) backed OrtAllocator. The factory keeps one
// instance per (device memory type, device id) (typically one DEFAULT GPU
// info and one HOST_ACCESSIBLE info — both currently route to the same
// mapped pinned allocator, since AMD APU iGPU shares physical memory with
// the host) and shares it across sessions.
struct HipGpuAllocator : OrtAllocator {
  // memory_info ownership stays with the factory. Allocations go to
  // SelectHipDevice(); without a host plugin they fall back to the
  // OrtMemoryInfo's device id. A host EP such as the AMD GPU umbrella numbers
  // its memory infos by DXGI adapter, which need not match the HIP ordinal.
  HipGpuAllocator(
      const OrtMemoryInfo *memory_info, const OrtApi &api,
      std::shared_ptr<hipdnn_ep::device_budget::ModelBudget> budget = {});
  bool sessionOwned() const { return budget_ != nullptr; }
  // Frees every pinned buffer this allocator ever handed out (both the
  // currently-free pool entries and any still checked out). Runs when the
  // owning factory is released.
  ~HipGpuAllocator();

private:
  std::shared_ptr<hipdnn_ep::device_budget::ModelBudget> budget_;
  const OrtApi &api_;
  void *AllocateForBudget(size_t size, uint32_t category);
  static void *ORT_API_CALL AllocImpl(OrtAllocator *this_, size_t size);
  static void ORT_API_CALL FreeImpl(OrtAllocator *this_, void *p);
  static const OrtMemoryInfo *ORT_API_CALL InfoImpl(const OrtAllocator *this_);
  static void *ORT_API_CALL ReserveImpl(OrtAllocator *this_, size_t size);

  // All six expect pool_mutex_ held. The first three append buffers the
  // caller must hand to the driver after releasing it.
  void DropOutgrown(size_t size, bool grown, std::vector<void *> &out);
  void TrimLarge(std::vector<void *> &out);
  void DrainLarge(std::vector<void *> &out);
  void NoteLargeCheckedOut(void *ptr, size_t requested, bool grown);
  bool ReplacesLiveBuffer(size_t size) const;
  bool ReplacedByLiveBuffer(size_t requested) const;

  // Fixed size-class caching allocator. hipHostMalloc is a heavyweight
  // (page-pinning) call: ORT re-allocates the per-Run input device-copy
  // buffers and (allocator mode) the graph-output buffers on EVERY inference,
  // so without caching the EP pays dozens of hipHostMalloc + hipHostFree per
  // Compute (the dominant non-compute cost on small fixed-shape graphs).
  //
  // A request is rounded up to one of kSizeClasses and served from that
  // class's free list; the buffer is allocated at the full class capacity, so
  // every buffer within a class is interchangeable and any later request
  // mapping to the same class reuses it (100% hit rate after warmup, with at
  // most a few distinct class sizes regardless of how many dynamic shapes the
  // model sees). Pooled (<= 16 MB) buffers are never returned to the driver in
  // Free; they are released wholesale in the destructor — matching the
  // project's "grow-on-demand, never shrink, free at cleanup" memory
  // contract.
  //
  // Requests above 16 MB bypass the classes: each is allocated at exactly its
  // size and returned to the driver on Free. The exception is a tensor that is
  // re-created a little longer on every inference, such as a KV cache run with
  // past_present_share_buffer=false, where no two steps ask for the same size
  // and every step would page-pin a fresh buffer. A request slightly larger
  // than a buffer still checked out is taken as that pattern and allocated
  // with growth headroom. Only such buffers, and the buffers they replaced,
  // are kept on Free, keyed by capacity, and a request takes the smallest one
  // that covers it. Tensors that keep their size, such as a shared
  // past/present KV buffer, never qualify and are released on Free as without
  // the pool.
  //
  // The first version of a growing tensor, such as the KV cache a new
  // generator prefills, has nothing to grow from. Allocated exactly, it could
  // not serve the step after its successor replaces it, and that step would
  // page-pin a second set. Once a grown buffer has been reused, every large
  // request is therefore allocated with the headroom, including those of
  // tensors that keep their size.
  //
  // A kept buffer is released as soon as nothing can reuse it: when a request
  // outgrows its capacity or jumps past it, and all at once when none of the
  // grown buffers is checked out any more. The allocator can outlive the
  // session that grew them (a caller may share one allocator across models),
  // so retention is tied to the tensors rather than to the allocator's
  // lifetime. TrimLarge additionally ages out capacities that stop being asked
  // for while others are still cycling, and a driver allocation failure
  // drains the pool and retries.
  //
  // Reuse needs no per-handout stream sync: ORT only calls Free after Run
  // returns, and allocator-mode inference_compute ends with a full
  // hipdnn_ep_stream_sync, so any GPU work touching a freed buffer has
  // already drained before it can be handed back out.
  std::mutex pool_mutex_;
  // Index i holds reusable buffers each exactly kSizeClasses[i] bytes.
  std::array<std::vector<void *>, kNumSizeClasses> free_lists_;
  // Every pointer hipHostMalloc'd by this allocator that is still outstanding
  // -> its allocated byte size (the rounded-up class capacity for pooled
  // buffers, the exact size for large ones). Pooled buffers stay tracked for
  // the allocator's lifetime (Free only moves them onto a free list) so the
  // destructor can release them; a large buffer is erased from this map in
  // FreeImpl when it is freed back to the driver.
  std::unordered_map<void *, size_t> ptr_to_size_;

  // Large pool. Ordered so a request can find the smallest capacity that fits
  // it with one lower_bound; empty buckets are erased.
  struct LargeBucket {
    std::vector<void *> free;
    // large_ops_ at the last hit or free here; read as an age by TrimLarge.
    uint64_t last_used = 0;
  };
  std::map<size_t, LargeBucket> large_free_;
  // Checked-out large buffers. `grown` marks a buffer handed to a request that
  // replaced a live buffer a little smaller than itself, whether allocated
  // with headroom or reused from the pool. Those are pooled on Free, as is a
  // buffer that a live one has replaced; every other large buffer goes
  // straight back to the driver.
  struct LargeLive {
    size_t requested;
    bool grown;
  };
  std::unordered_map<void *, LargeLive> large_live_;
  // Requested size -> number of checked-out large buffers holding it.
  std::map<size_t, size_t> live_requested_;
  size_t grown_live_count_ = 0;
  // Set by the first pool hit for a grown request, which a tensor growing
  // step by step produces and a tensor that keeps its size never does.
  bool grown_reused_ = false;
  // Ticked on every large alloc and free, so bucket age tracks pool activity
  // rather than wall time (an idle session must not lose its working set).
  uint64_t large_ops_ = 0;
  // Reset whenever the pool drains, so TrimLarge's slack follows the current
  // working set rather than the largest one this allocator ever served.
  size_t peak_live_count_ = 0;

  // SelectHipDevice(), else memory_info_device_id_. -1 leaves the current HIP
  // device alone.
  int DeviceId() const noexcept;

  const OrtMemoryInfo *memory_info_;
  // -1 means "couldn't read it from memory_info" (e.g. degenerate / fake
  // OrtMemoryInfo).
  int memory_info_device_id_;
  // DEFAULT memory comes from hipMalloc (not host-dereferenceable) unless
  // MORPHIZEN_DEFAULT_HIPMALLOC=0; HOST_ACCESSIBLE stays hipHostMalloc.
  bool device_only_;
};

// hipMemcpy / hipMemcpyAsync based OrtDataTransferImpl. A single shared
// instance lives in the factory for the whole process lifetime.
struct HipDataTransferImpl : OrtDataTransferImpl {
  explicit HipDataTransferImpl(const OrtApi &ort_api_in);
  ~HipDataTransferImpl();

  HipDataTransferImpl(const HipDataTransferImpl &) = delete;
  HipDataTransferImpl &operator=(const HipDataTransferImpl &) = delete;

private:
  static bool CanCopyImpl(const OrtDataTransferImpl *this_ptr,
                          const OrtMemoryDevice *src_memory_device,
                          const OrtMemoryDevice *dst_memory_device) noexcept;

  static OrtStatus *CopyTensorsImpl(OrtDataTransferImpl *this_ptr,
                                    const OrtValue **src_tensors,
                                    OrtValue **dst_tensors,
                                    OrtSyncStream **streams,
                                    size_t num_tensors) noexcept;

  static void ReleaseImpl(OrtDataTransferImpl *this_ptr) noexcept;

  // Copies device memory into a pageable host buffer through the pinned
  // staging buffer below and stores the hipError_t in *hip_error. Returns
  // false without issuing a copy when the staging buffer cannot be grown, so
  // the caller falls back to a direct copy.
  bool CopyToPageableHost(void *dst, const void *src, size_t bytes,
                          ihipStream_t *hip_stream, int *hip_error) noexcept;

  const OrtApi &ort_api;
  const OrtEpApi &ep_api;

  // Pinned bounce buffer for GPU -> pageable CPU copies (e.g. the logits a
  // generation loop reads back every step), grown on demand and reused.
  std::mutex staging_mutex_;
  void *staging_ = nullptr;
  size_t staging_bytes_ = 0;
};

} // namespace morphizen
