/*
 * Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// HIP-runtime backed implementation of OrtAllocator and OrtDataTransferImpl
// for the MorphiZen EP. Mirrors onnxruntime's NvTensorRtRtx EP factory
// (nv_provider_factory.cc, NvTrtRtxOrtAllocator / NvTrtRtxDataTransferImpl)
// translated to the HIP runtime API.

#include "./morphizen-hip-gpu-allocator.hpp"

#include "./ort-api-version.hpp"
#include "hip/device_memory_allocator.h"
#include "hip/runtime_status_abi.h"
#include "morphizen-utils/morphizen_plugin.hpp"
#include <glog/logging.h>
#include <hip/hip_runtime.h>

// ORT_API_MANUAL_INIT must be set before <onnxruntime_cxx_api.h> to match
// the rest of morphizen, which initializes the Ort::api global manually
// via Ort::InitApi() in ort-bridge.cpp at DLL load. Without this define
// the C++ wrapper's GetApi() would compile against an internal default
// initializer and link-mismatch with main.cpp.obj (LNK2038 on
// ORT_API_MANUAL_INIT enabled vs disabled).
#define ORT_API_MANUAL_INIT 1
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef MORPHIZEN_QMOE_CACHE_REGISTRY
#include "oom_retry.h"

// hip-ep's process-wide QMoE expert cache registry (lib/Runtime).
extern "C" size_t hipdnn_ep_qmoe_cache_release_one(int device, void *preferred,
                                                   size_t bytes);
#endif

namespace morphizen {

namespace {

// Convert a non-success hipError_t into an OrtStatus*. The caller owns the
// returned status (must release via ort_api.ReleaseStatus).
inline OrtStatus *MakeHipStatus(const OrtApi &api, hipError_t err,
                                const char *what) {
  std::string msg = std::string("[MorphiZen HIP] ") + what +
                    " failed: " + hipGetErrorString(err) + " (" +
                    std::to_string(static_cast<int>(err)) + ")";
  return api.CreateStatus(ORT_FAIL, msg.c_str());
}

// Lightweight RAII helper to set the active HIP device for the duration of
// a single allocator call. We can't rely on the per-thread hipSetDevice
// state because ORT calls allocators and data transfers from threads the EP
// never set a device on. -1 means "leave the current HIP device alone".
struct ScopedDevice {
  explicit ScopedDevice(int device_id) {
    if (device_id >= 0) {
      (void)hipSetDevice(device_id);
    }
  }
};

// Read the device id off an OrtMemoryInfo, returning -1 on null / on any
// underlying ORT error. We swallow the (rare) error path because this is
// invoked from the allocator constructor and we'd rather degrade to "use
// whatever HIP device the caller had selected" than throw across the EP
// factory ABI boundary. Real production callers go through
// MorphiZenEpFactory::CreateMemoryInfo_V2, which always sets a valid id.
// Map a request (or an allocated buffer's size) to a fixed size class. Returns
// the index into kSizeClasses of the first class whose capacity is >= size, or
// -1 when size exceeds the largest class (a "large" buffer handled best-fit).
// Because pooled buffers are allocated at exactly their class capacity, calling
// this on an allocated buffer's stored size recovers the class it belongs to.
int SizeClassIndex(size_t size) noexcept {
  for (int i = 0; i < static_cast<int>(kNumSizeClasses); ++i) {
    if (size <= kSizeClasses[i]) {
      return i;
    }
  }
  return -1;
}

constexpr size_t kPageSize = 4096;

// Larger GPU -> pageable CPU copies go straight to the driver instead of
// pinning a bounce buffer of their size for the rest of the process.
constexpr size_t kMaxPinnedStagingBytes = size_t{64} << 20;

// Whether HIP allocated `ptr` as device memory, whatever its OrtMemoryInfo
// says. onnxruntime-genai wraps slices of a device tensor with a CPU memory
// info when it runs a vision model image by image. HIP does not track pageable
// host memory, so a failed query means "not device memory".
bool IsHipDeviceMemory(const void *ptr) noexcept {
  unsigned int memory_type = 0;
  if (hipPointerGetAttribute(&memory_type, HIP_POINTER_ATTRIBUTE_MEMORY_TYPE,
                             const_cast<void *>(ptr)) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  return memory_type == static_cast<unsigned int>(hipMemoryTypeDevice);
}

// Capacity for a large request that is growing. The 1/32 headroom is the
// reuse span: a KV tensor that is 64 MiB at a 16 K context grows 4096 bytes
// per token, so one capacity covers the next 512 tokens. It matches the
// finest size-class step, so a grown buffer wastes no larger a fraction than
// a pooled one.
constexpr size_t LargeCapacity(size_t size) noexcept {
  const size_t want = size + size / 32;
  return (want + kPageSize - 1) / kPageSize * kPageSize;
}

// Checked at compile time because returning less than the request would
// overflow the buffer.
constexpr bool LargeCapacityHolds() {
  for (size_t n = 16ull << 20; n <= 16ull << 30; n += n / 8) {
    const size_t c = LargeCapacity(n);
    if (c < n + n / 32 || c > n + n / 32 + kPageSize) {
      return false;
    }
  }
  return true;
}
static_assert(LargeCapacityHolds(),
              "LargeCapacity must cover the request with its growth headroom "
              "and waste at most one page beyond it");
static_assert(LargeCapacity(64ull << 20) - (64ull << 20) >= 512 * 4096,
              "one capacity must span 512 tokens of a KV tensor that is "
              "64 MiB at a 16 K context");

// Hand a batch of buffers back to the driver with pool_mutex_ released:
// hipHostFree unpins pages and is as heavyweight as the hipHostMalloc that
// pinned them, so holding the lock would serialize every other allocation
// behind it.
void ReleaseToDriver(const std::vector<void *> &buffers, int device_id,
                     bool device_only) {
  if (buffers.empty()) {
    return;
  }
  ScopedDevice _(device_id);
  for (void *p : buffers) {
    (void)(device_only ? hipFree(p) : hipHostFree(p));
  }
}

hipError_t DriverAlloc(void **ptr, size_t size, bool device_only) {
  return device_only
             ? hipMalloc(ptr, size)
             : hipHostMalloc(ptr, size,
                             hipHostMallocMapped | hipHostMallocCoherent);
}

bool UseDeviceOnly(const OrtMemoryInfo *memory_info) noexcept {
  if (memory_info == nullptr) {
    return false;
  }
  const char *env = std::getenv("MORPHIZEN_DEFAULT_HIPMALLOC");
  if (env != nullptr && std::strcmp(env, "0") == 0) {
    return false;
  }
  try {
    return Ort::ConstMemoryInfo(memory_info).GetDeviceMemoryType() ==
           OrtDeviceMemoryType_DEFAULT;
  } catch (const Ort::Exception &) {
    return false;
  }
}

int TryGetDeviceId(const OrtMemoryInfo *memory_info) noexcept {
  if (memory_info == nullptr) {
    return -1;
  }
  try {
    // Ort::ConstMemoryInfo is an Unowned wrapper around the raw pointer
    // (see onnxruntime_cxx_api.h: ConstMemoryInfo =
    // MemoryInfoImpl<Unowned<...>>). Construction is free; GetDeviceId calls
    // OrtApi::MemoryInfoGetId and ThrowOnError-routes a failure status into
    // Ort::Exception. Ort::api was wired up by Ort::InitApi() in ort-bridge.cpp
    // at DLL load.
    return Ort::ConstMemoryInfo(memory_info).GetDeviceId();
  } catch (const Ort::Exception &) {
    return -1;
  }
}

} // namespace

int SelectHipDevice(const uint64_t *luids, size_t luid_count,
                    const int *ordinals, size_t ordinal_count) noexcept {
  using select_fn = int (*)(const uint64_t *, size_t, const int *, size_t);
  // Plugin::get's store is not thread-safe; look the hook up once.
  static const select_fn select = []() -> select_fn {
    Plugin *plugin = Plugin::get("hip_device");
    return plugin ? plugin->get_method<int, const uint64_t *, size_t,
                                       const int *, size_t>("select_hip_device")
                  : nullptr;
  }();
  return select ? select(luids, luid_count, ordinals, ordinal_count) : -1;
}

int RequireHipDevice(int ordinal, int *locked) noexcept {
  using require_fn = int (*)(int, int *);
  static const require_fn require = []() -> require_fn {
    Plugin *plugin = Plugin::get("hip_device");
    return plugin ? plugin->get_method<int, int, int *>("require_hip_device")
                  : nullptr;
  }();
  if (require == nullptr) {
    if (locked != nullptr) {
      *locked = -1;
    }
    return -1;
  }
  return require(ordinal, locked);
}

// =============== HipGpuAllocator ===============

HipGpuAllocator::HipGpuAllocator(
    const OrtMemoryInfo *memory_info, const OrtApi &api,
    std::shared_ptr<hipdnn_ep::device_budget::ModelBudget> budget)
    : OrtAllocator{}, budget_(std::move(budget)), api_(api),
      memory_info_{memory_info},
      memory_info_device_id_{TryGetDeviceId(memory_info)},
      device_only_{UseDeviceOnly(memory_info)} {
  version = NegotiatedOrtApiVersion();
  Alloc = AllocImpl;
  Free = FreeImpl;
  Info = InfoImpl;
  Reserve = ReserveImpl;
  if (budget_ && device_only_) {
    GetStats = [](const OrtAllocator *allocator,
                  OrtKeyValuePairs **out) noexcept -> OrtStatus * {
      auto &self = *static_cast<const HipGpuAllocator *>(allocator);
      HipBudgetSnapshot s{};
      if (!hipdnn_ep::device_budget::snapshot(self.budget_->id(), &s))
        return self.api_.CreateStatus(ORT_FAIL, "HIP budget unavailable");
      uint64_t used = 0;
      for (auto n : s.used)
        used += n;
      self.api_.CreateKeyValuePairs(out);
      auto add = [&](const char *key, uint64_t value) {
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%llu",
                      (unsigned long long)value);
        self.api_.AddKeyValuePair(*out, key, buffer);
      };
      add("Limit", s.limit);
      add("InUse", used);
      add("MaxInUse", s.peak);
      return nullptr;
    };
  }
}

int HipGpuAllocator::DeviceId() const noexcept {
  if (budget_)
    return budget_->device();
  const int selected = SelectHipDevice();
  return selected >= 0 ? selected : memory_info_device_id_;
}

// A capacity the model has just grown past cannot serve this request or any
// later one, so its idle buffers are dead weight. A tensor growing step by
// step retires the capacities within 1/16 below it, twice the reuse
// tolerance, without reaching a smaller tensor still cycling. A request that
// continues no live buffer, such as a KV cache extended by a multi-token
// append, has jumped past every smaller capacity at once; were one of them
// still cycling, dropping it costs a single re-pin.
void HipGpuAllocator::DropOutgrown(size_t size, bool grown,
                                   std::vector<void *> &out) {
  auto it = large_free_.lower_bound(grown ? size - size / 16 : 0);
  while (it != large_free_.end() && it->first < size) {
    for (void *ptr : it->second.free) {
      ptr_to_size_.erase(ptr);
      out.push_back(ptr);
    }
    it = large_free_.erase(it);
  }
}

// Release capacities nothing is cycling through any more. An active bucket is
// touched once per free and once per hit for every buffer in circulation, so
// four times the peak live count is two turnarounds of slack: a cycling bucket
// never ages out, a one-off capacity goes stale within a couple of inferences.
void HipGpuAllocator::TrimLarge(std::vector<void *> &out) {
  const uint64_t slack =
      4 * static_cast<uint64_t>(std::max<size_t>(peak_live_count_, 1));
  if (large_ops_ <= slack) {
    return;
  }
  const uint64_t cutoff = large_ops_ - slack;
  for (auto it = large_free_.begin(); it != large_free_.end();) {
    if (it->second.last_used >= cutoff) {
      ++it;
      continue;
    }
    for (void *ptr : it->second.free) {
      ptr_to_size_.erase(ptr);
      out.push_back(ptr);
    }
    it = large_free_.erase(it);
  }
}

// Maintained on the pool-hit path too, not just on driver allocations.
void HipGpuAllocator::NoteLargeCheckedOut(void *ptr, size_t requested,
                                          bool grown) {
  large_live_[ptr] = LargeLive{requested, grown};
  ++live_requested_[requested];
  if (grown) {
    ++grown_live_count_;
  }
  peak_live_count_ = std::max(peak_live_count_, large_live_.size());
}

// A tensor that is re-created one step longer each inference, such as a KV
// cache without a shared past/present buffer, is requested while its previous
// version is still checked out and a sliver smaller: at most 1/64, which is a
// 256-token append at a 16 K context. Equal sizes do not count, so a set of
// same-shaped tensors allocated together never qualifies.
bool HipGpuAllocator::ReplacesLiveBuffer(size_t size) const {
  auto it = live_requested_.lower_bound(size - size / 64);
  return it != live_requested_.end() && it->first < size;
}

// The converse, for a buffer being freed: some checked-out request replaced
// it. Its headroom can serve that tensor's next version.
bool HipGpuAllocator::ReplacedByLiveBuffer(size_t requested) const {
  auto it = live_requested_.upper_bound(requested);
  return it != live_requested_.end() && it->first - it->first / 64 <= requested;
}

void HipGpuAllocator::DrainLarge(std::vector<void *> &out) {
  for (auto &entry : large_free_) {
    for (void *ptr : entry.second.free) {
      ptr_to_size_.erase(ptr);
      out.push_back(ptr);
    }
  }
  large_free_.clear();
}

void *HipGpuAllocator::AllocateForBudget(size_t size, uint32_t category) {
  if (size == 0)
    return nullptr;
  hipdnn_ep::device_budget::ScopedAccount scope(budget_->id(), category,
                                                budget_->graph());
  if (!scope.entered())
    return nullptr;
  // Do not retain freed blocks in a pool shared with other models.
  ScopedDevice device(DeviceId());
  void *ptr = nullptr;
  return hipdnn_ep::device_budget::allocate(&ptr, size) == hipSuccess ? ptr
                                                                      : nullptr;
}

void *ORT_API_CALL HipGpuAllocator::AllocImpl(OrtAllocator *this_,
                                              size_t size) {
  if (size == 0) {
    return nullptr;
  }
  auto *self = static_cast<HipGpuAllocator *>(this_);
  if (self->device_only_ && self->budget_)
    return self->AllocateForBudget(size, HIP_BUDGET_WORKSPACE);

  const int cls = SizeClassIndex(size);
  // Bytes to allocate on a miss: the class capacity for a pooled request, and
  // for a large one either the exact size or a grown capacity depending on
  // whether it replaces a live buffer or a grown buffer has been reused.
  size_t alloc_size = (cls >= 0) ? kSizeClasses[cls] : size;
  bool grown = false;
  std::vector<void *> stale;

  // Fast path: reuse a buffer with no driver call. A size class holds buffers
  // all at the class capacity, so any of them fits. A large request takes the
  // smallest retained capacity that covers it, provided that capacity is no
  // larger than a grown allocation for this request would get: a buffer is
  // then reusable by every request from the size it was grown for up to its
  // capacity, and never by a much smaller one.
  {
    std::lock_guard<std::mutex> lk(self->pool_mutex_);
    if (cls >= 0) {
      auto &fl = self->free_lists_[cls];
      if (!fl.empty()) {
        void *ptr = fl.back();
        fl.pop_back();
        return ptr;
      }
    } else {
      ++self->large_ops_;
      auto it = self->large_free_.lower_bound(size);
      if (it != self->large_free_.end() && it->first <= LargeCapacity(size)) {
        void *ptr = it->second.free.back();
        it->second.free.pop_back();
        it->second.last_used = self->large_ops_;
        // A request that does not grow from a live buffer may still fit, but
        // it does not count as grown, so it cannot keep the pool alive after
        // the growing tensors are gone.
        grown = self->ReplacesLiveBuffer(size);
        self->grown_reused_ |= grown;
        self->NoteLargeCheckedOut(ptr, size, grown);
        if (it->second.free.empty()) {
          self->large_free_.erase(it);
        }
        return ptr;
      }
      grown = self->ReplacesLiveBuffer(size);
      if (grown || self->grown_reused_) {
        alloc_size = LargeCapacity(size);
      }
      self->DropOutgrown(size, grown, stale);
      // Here rather than in FreeImpl so that path keeps a single exit and
      // cannot drop a buffer from ptr_to_size_ without unpinning it.
      self->TrimLarge(stale);
    }
  }
  const int device = self->DeviceId();
  ReleaseToDriver(stale, device, self->device_only_);

  ScopedDevice _(device);

  // DEFAULT memory is device-only: OGA's AMDGPU GpuMemory reaches it solely
  // through CopyTensors. HOST_ACCESSIBLE memory must stay host-mapped since
  // OGA's PinnedMemory aliases p_cpu_ = p_device_.
  void *ptr = nullptr;
  auto allocate = [&] {
    return DriverAlloc(&ptr, alloc_size, self->device_only_);
  };
  hipError_t err = allocate();
  if (err == hipErrorOutOfMemory) {
    // Try returning idle buffers to the driver before reclaiming expert pools.
    std::vector<void *> drained;
    {
      std::lock_guard<std::mutex> lk(self->pool_mutex_);
      self->DrainLarge(drained);
      if (self->device_only_) {
        for (auto &list : self->free_lists_) {
          for (void *buffer : list) {
            drained.push_back(buffer);
            self->ptr_to_size_.erase(buffer);
          }
          list.clear();
        }
      }
    }
    if (!drained.empty()) {
      (void)hipGetLastError();
      ReleaseToDriver(drained, device, self->device_only_);
      err = allocate();
    }
    // A grown capacity's headroom is optional; the request itself may fit.
    if (err == hipErrorOutOfMemory && alloc_size > size && cls < 0) {
      (void)hipGetLastError();
      alloc_size = size;
      err = allocate();
    }
  }
#ifdef MORPHIZEN_QMOE_CACHE_REGISTRY
  int cache_device = -1;
  if (err == hipErrorOutOfMemory && self->device_only_ &&
      hipGetDevice(&cache_device) == hipSuccess) {
    err = hipdnn_ep::retryOnOom(err, hipErrorOutOfMemory, alloc_size, allocate,
                                [cache_device](size_t missing) {
                                  (void)hipGetLastError();
                                  return hipdnn_ep_qmoe_cache_release_one(
                                      cache_device, nullptr, missing);
                                });
  }
#endif
  if (err != hipSuccess) {
    LOG(ERROR) << "[MorphiZen HIP] "
               << (self->device_only_ ? "hipMalloc" : "hipHostMalloc")
               << " failed for " << alloc_size << " bytes (device " << device
               << "): " << hipGetErrorString(err);
    return nullptr;
  }
  {
    std::lock_guard<std::mutex> lk(self->pool_mutex_);
    self->ptr_to_size_[ptr] = alloc_size;
    if (cls < 0) {
      self->NoteLargeCheckedOut(ptr, size, grown);
    }
  }
  return ptr;
}

void ORT_API_CALL HipGpuAllocator::FreeImpl(OrtAllocator *this_, void *p) {
  if (p == nullptr) {
    return;
  }
  auto *self = static_cast<HipGpuAllocator *>(this_);
  if (self->device_only_ && self->budget_) {
    ScopedDevice device(self->DeviceId());
    (void)hipdnn_ep::device_budget::free(p);
    return;
  }
  // Only ever holds p: this path never evicts.
  std::vector<void *> to_release;
  {
    std::lock_guard<std::mutex> lk(self->pool_mutex_);
    auto it = self->ptr_to_size_.find(p);
    if (it == self->ptr_to_size_.end()) {
      // Defensive: a pointer we never handed out. Release rather than leak.
      to_release.push_back(p);
    } else if (const int cls = SizeClassIndex(it->second); cls >= 0) {
      // Pooled small/medium buffer (<= 16 MB): return to its free list for
      // reuse; do NOT release to the driver here. Stays tracked in
      // ptr_to_size_ so the destructor can release it. Safe to reuse without
      // a stream sync: see the pool comment in the header.
      self->free_lists_[cls].push_back(p);
    } else {
      const size_t capacity = it->second;
      ++self->large_ops_;
      bool keep = false;
      if (auto live = self->large_live_.find(p);
          live != self->large_live_.end()) {
        const bool grown = live->second.grown;
        keep = grown || self->ReplacedByLiveBuffer(live->second.requested);
        auto req = self->live_requested_.find(live->second.requested);
        if (--req->second == 0) {
          self->live_requested_.erase(req);
        }
        self->large_live_.erase(live);
        if (grown) {
          --self->grown_live_count_;
        }
      }

      if (!keep || self->grown_live_count_ == 0) {
        self->ptr_to_size_.erase(it);
        to_release.push_back(p);
      } else {
        auto &bucket = self->large_free_[capacity];
        bucket.free.push_back(p);
        bucket.last_used = self->large_ops_;
      }
      if (self->grown_live_count_ == 0 && !self->large_free_.empty()) {
        // No grown buffer is checked out: the growing tensors were released or
        // replaced by ones that did not grow from them, so nothing will ask
        // for these capacities again.
        self->DrainLarge(to_release);
        self->peak_live_count_ = self->large_live_.size();
      }
    }
  }
  ReleaseToDriver(to_release, self->DeviceId(), self->device_only_);
}

HipGpuAllocator::~HipGpuAllocator() {
  // Release every pinned buffer the pool ever allocated. By teardown ORT has
  // freed all outstanding tensors (they are back on free_lists_), but we walk
  // ptr_to_size_ rather than free_lists_ so any still-checked-out buffer is
  // also released instead of leaked.
  std::lock_guard<std::mutex> lk(pool_mutex_);
  if (ptr_to_size_.empty()) {
    return;
  }
  const int device = DeviceId();
  ScopedDevice _(device);
  for (const auto &kv : ptr_to_size_) {
    hipError_t err = device_only_ ? hipFree(kv.first) : hipHostFree(kv.first);
    if (err != hipSuccess) {
      LOG(WARNING) << "[MorphiZen HIP] driver free failed (device " << device
                   << "): " << hipGetErrorString(err);
    }
  }
  for (auto &fl : free_lists_) {
    fl.clear();
  }
  large_free_.clear();
  ptr_to_size_.clear();
}

const OrtMemoryInfo *ORT_API_CALL
HipGpuAllocator::InfoImpl(const OrtAllocator *this_) {
  return static_cast<const HipGpuAllocator *>(this_)->memory_info_;
}

void *ORT_API_CALL HipGpuAllocator::ReserveImpl(OrtAllocator *this_,
                                                size_t size) {
  auto *self = static_cast<HipGpuAllocator *>(this_);
  // Initializers and application-owned tensors share the account but
  // cannot consume the workspace reserved for this graph.
  if (self->device_only_ && self->budget_)
    return self->AllocateForBudget(size, HIP_BUDGET_FIXED);
  return AllocImpl(this_, size);
}

// =============== HipDataTransferImpl ===============

HipDataTransferImpl::HipDataTransferImpl(const OrtApi &ort_api_in)
    : ort_api{ort_api_in}, ep_api{*ort_api_in.GetEpApi()} {
  ort_version_supported = NegotiatedOrtApiVersion();
  CanCopy = CanCopyImpl;
  CopyTensors = CopyTensorsImpl;
  Release = ReleaseImpl;
}

HipDataTransferImpl::~HipDataTransferImpl() {
  if (staging_) {
    (void)hipHostFree(staging_);
  }
}

bool HipDataTransferImpl::CopyToPageableHost(void *dst, const void *src,
                                             size_t bytes,
                                             ihipStream_t *hip_stream,
                                             int *hip_error) noexcept {
  std::lock_guard<std::mutex> lk(staging_mutex_);
  if (bytes > staging_bytes_) {
    void *grown = nullptr;
    if (hipHostMalloc(&grown, bytes, hipHostMallocDefault) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
    if (staging_) {
      (void)hipHostFree(staging_);
    }
    staging_ = grown;
    staging_bytes_ = bytes;
  }
  hipError_t err =
      hipMemcpyAsync(staging_, src, bytes, hipMemcpyDeviceToHost, hip_stream);
  if (err == hipSuccess) {
    err = hipStreamSynchronize(hip_stream);
  }
  if (err == hipSuccess) {
    std::memcpy(dst, staging_, bytes);
  }
  *hip_error = static_cast<int>(err);
  return true;
}

bool HipDataTransferImpl::CanCopyImpl(
    const OrtDataTransferImpl *this_ptr,
    const OrtMemoryDevice *src_memory_device,
    const OrtMemoryDevice *dst_memory_device) noexcept {
  const auto &impl = *static_cast<const HipDataTransferImpl *>(this_ptr);

  OrtMemoryInfoDeviceType src_type =
      impl.ep_api.MemoryDevice_GetDeviceType(src_memory_device);
  OrtMemoryInfoDeviceType dst_type =
      impl.ep_api.MemoryDevice_GetDeviceType(dst_memory_device);

  // We only support copies that involve our GPU; any GPU vendor != AMD on
  // either side means another EP should handle it. AMD GPUs (discrete and
  // integrated/APU) report PCI vendor id 0x1002 (== OrtDevice::VendorIds::AMD),
  // matching MorphiZenEpFactory::vendor_id_. (0x1022 is the AuthenticAMD
  // CPU/NPU vendor id and is not used here.)
  constexpr uint32_t kAmdGpuVendorId = 0x1002;
  uint32_t src_vendor_id =
      impl.ep_api.MemoryDevice_GetVendorId(src_memory_device);
  uint32_t dst_vendor_id =
      impl.ep_api.MemoryDevice_GetVendorId(dst_memory_device);

  if ((src_type == OrtMemoryInfoDeviceType_GPU &&
       src_vendor_id != kAmdGpuVendorId) ||
      (dst_type == OrtMemoryInfoDeviceType_GPU &&
       dst_vendor_id != kAmdGpuVendorId)) {
    return false;
  }

  return (src_type == OrtMemoryInfoDeviceType_GPU &&
          dst_type == OrtMemoryInfoDeviceType_GPU) ||
         (src_type == OrtMemoryInfoDeviceType_GPU &&
          dst_type == OrtMemoryInfoDeviceType_CPU) ||
         (src_type == OrtMemoryInfoDeviceType_CPU &&
          dst_type == OrtMemoryInfoDeviceType_GPU);
}

OrtStatus *HipDataTransferImpl::CopyTensorsImpl(OrtDataTransferImpl *this_ptr,
                                                const OrtValue **src_tensors,
                                                OrtValue **dst_tensors,
                                                OrtSyncStream **streams,
                                                size_t num_tensors) noexcept {
  auto &impl = *static_cast<HipDataTransferImpl *>(this_ptr);
  bool need_stream_sync = false;
  // The null-stream sync below targets the current device.
  ScopedDevice _(SelectHipDevice());

  for (size_t idx = 0; idx < num_tensors; ++idx) {
    const OrtValue *src_tensor = src_tensors[idx];
    OrtValue *dst_tensor = dst_tensors[idx];
    OrtSyncStream *stream = streams ? streams[idx] : nullptr;

    const OrtMemoryDevice *src_device =
        impl.ep_api.Value_GetMemoryDevice(src_tensor);
    const OrtMemoryDevice *dst_device =
        impl.ep_api.Value_GetMemoryDevice(dst_tensor);

    size_t bytes = 0;
    if (auto *st = impl.ort_api.GetTensorSizeInBytes(src_tensor, &bytes)) {
      return st;
    }

    const void *src_data = nullptr;
    void *dst_data = nullptr;
    if (auto *st = impl.ort_api.GetTensorData(src_tensor, &src_data)) {
      return st;
    }
    if (auto *st = impl.ort_api.GetTensorMutableData(dst_tensor, &dst_data)) {
      return st;
    }

    OrtMemoryInfoDeviceType src_type =
        impl.ep_api.MemoryDevice_GetDeviceType(src_device);
    OrtMemoryInfoDeviceType dst_type =
        impl.ep_api.MemoryDevice_GetDeviceType(dst_device);
    OrtDeviceMemoryType src_mem_type =
        impl.ep_api.MemoryDevice_GetMemoryType(src_device);
    OrtDeviceMemoryType dst_mem_type =
        impl.ep_api.MemoryDevice_GetMemoryType(dst_device);

    const bool src_is_gpu_default = src_type == OrtMemoryInfoDeviceType_GPU &&
                                    src_mem_type == OrtDeviceMemoryType_DEFAULT;
    const bool dst_is_gpu_default = dst_type == OrtMemoryInfoDeviceType_GPU &&
                                    dst_mem_type == OrtDeviceMemoryType_DEFAULT;

    // ORT can construct a nonempty tensor when its allocator returns null.
    // Report the unavailable GPU buffer before trying to copy through it.
    if (bytes != 0 && ((src_is_gpu_default && src_data == nullptr) ||
                       (dst_is_gpu_default && dst_data == nullptr))) {
      if (need_stream_sync)
        (void)hipStreamSynchronize(nullptr);
      const auto message = "[MorphiZen HIP] GPU tensor allocation failed with "
                           "code: " +
                           std::to_string(HIPDNN_EP_ERR_GPU_ALLOC_FAILED);
      return impl.ort_api.CreateStatus(ORT_FAIL, message.c_str());
    }

    hipStream_t hip_stream = nullptr;
    if (stream) {
      hip_stream =
          static_cast<hipStream_t>(impl.ort_api.SyncStream_GetHandle(stream));
    }

    hipError_t err = hipSuccess;

    if (dst_is_gpu_default) {
      if (src_is_gpu_default) {
        if (dst_data != src_data) {
          if (hip_stream) {
            err = hipMemcpyAsync(dst_data, src_data, bytes,
                                 hipMemcpyDeviceToDevice, hip_stream);
          } else {
            err = hipMemcpy(dst_data, src_data, bytes, hipMemcpyDeviceToDevice);
            // hipMemcpy D2D is not host-synchronous; force a sync below.
            need_stream_sync = true;
          }
        }
      } else {
        // CPU (pinned or pageable) -> GPU
        if (hip_stream) {
          err = hipMemcpyAsync(dst_data, src_data, bytes, hipMemcpyHostToDevice,
                               hip_stream);
        } else {
          err = hipMemcpy(dst_data, src_data, bytes, hipMemcpyHostToDevice);
          if (src_mem_type != OrtDeviceMemoryType_HOST_ACCESSIBLE) {
            // Pageable host -> device may still have a pending DMA after
            // return.
            need_stream_sync = true;
          }
        }
      }
    } else if (src_is_gpu_default) {
      // GPU -> CPU (always blocking). The driver stages a pageable
      // destination through its own bounce buffers, which costs far more per
      // copy than a DMA into a reusable pinned buffer plus a host memcpy.
      // The host memcpy faults on device memory, so a destination mislabelled
      // as CPU must take the driver copy, which resolves the real address.
      const bool dst_is_device = IsHipDeviceMemory(dst_data);
      int staged_err = hipSuccess;
      if (!dst_is_device &&
          dst_mem_type != OrtDeviceMemoryType_HOST_ACCESSIBLE &&
          bytes <= kMaxPinnedStagingBytes &&
          impl.CopyToPageableHost(dst_data, src_data, bytes, hip_stream,
                                  &staged_err)) {
        err = static_cast<hipError_t>(staged_err);
      } else if (hip_stream) {
        err = hipMemcpyAsync(dst_data, src_data, bytes, hipMemcpyDeviceToHost,
                             hip_stream);
      } else {
        err = hipMemcpy(dst_data, src_data, bytes, hipMemcpyDeviceToHost);
      }
      // The driver blocks for a pageable destination but not for a device one.
      if (dst_is_device && err == hipSuccess) {
        err = hipStreamSynchronize(hip_stream);
      }
    } else {
      // CPU/host-accessible <-> CPU/host-accessible: plain memcpy.
      //
      // The hipStreamSynchronize below is intentional and serializes the
      // stream, but is necessary, not a performance bug:
      //
      //   * src_mem_type == HOST_ACCESSIBLE means the source buffer is our
      //     hipHostMalloc(Mapped|Coherent) memory, which the GPU may have
      //     written to via an earlier hipMemcpyAsync H2D / kernel that was
      //     queued on `hip_stream`. Since that write is async, the host
      //     memcpy here would otherwise race the in-flight GPU write and
      //     read stale data — sync forces all prior `hip_stream` work to
      //     drain before we touch the buffer from CPU.
      //
      //   * The other branches (D2D, H2D, D2H above) don't need this
      //     because they all submit further work onto `hip_stream`, so
      //     ORT's own stream-ordering contract handles the dependency.
      //
      //   * We only sync when src is HOST_ACCESSIBLE. A pure CPU->CPU copy
      //     (src_mem_type == DEFAULT cpu, no stream involvement) skips
      //     the sync to avoid a spurious GPU pipeline stall.
      //
      // If a future ORT API gives us a per-OrtValue "ready event" we can
      // replace this with a hipStreamWaitEvent + drop the full-stream
      // sync; until then the correctness/perf trade-off favors sync.
      if (dst_data != src_data) {
        if (hip_stream && src_mem_type == OrtDeviceMemoryType_HOST_ACCESSIBLE) {
          err = hipStreamSynchronize(hip_stream);
          if (err != hipSuccess) {
            return MakeHipStatus(impl.ort_api, err, "hipStreamSynchronize");
          }
        }
        std::memcpy(dst_data, src_data, bytes);
      }
    }

    if (err != hipSuccess) {
      return MakeHipStatus(impl.ort_api, err, "hipMemcpy*");
    }
  }

  if (need_stream_sync) {
    hipError_t err = hipStreamSynchronize(nullptr);
    if (err != hipSuccess) {
      return MakeHipStatus(impl.ort_api, err, "hipStreamSynchronize(nullptr)");
    }
  }

  return nullptr;
}

void HipDataTransferImpl::ReleaseImpl(
    OrtDataTransferImpl * /*this_ptr*/) noexcept {
  // The factory owns the single shared instance; nothing to release here.
}

} // namespace morphizen
