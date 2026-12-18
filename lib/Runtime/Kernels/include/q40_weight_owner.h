/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include "hip_custom_kernels.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <mutex>

namespace hipdnn {

// An explicit registration is a lifetime, not a pointer cache. The caller must
// have finished all raw readers, own writable device storage, and certify that
// every future reader uses these views. Destroy before freeing/reloading raw.
class Q40WeightOwner {
 public:
  enum class State { Raw, Converting, Prepared, Failed };
  struct Registration {
    void* base;
    size_t capacity;
    int64_t n, k;
    uint64_t generation;
    bool writable_device;
    bool exclusive_readers;
  };
  explicit Q40WeightOwner(Registration registration) : r_(registration) {}
  Q40WeightOwner(const Q40WeightOwner&) = delete;
  Q40WeightOwner& operator=(const Q40WeightOwner&) = delete;
  ~Q40WeightOwner() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (last_) {
      (void)hipEventSynchronize(last_);
      (void)hipEventDestroy(last_);
    }
    if (snapshot_) (void)hipFree(snapshot_);
  }
  State state() const { std::lock_guard<std::mutex> lock(mutex_); return state_; }
  void* b() const { return r_.base; }
  void* scales() const { return static_cast<unsigned char*>(r_.base) + layout_.b_bytes; }
  uint64_t generation() const { return r_.generation; }
  size_t temporary_bytes() const { return snapshot_ ? layout_.src_bytes : 0; }
  unsigned initializations() const { return initializations_; }
  unsigned setup_allocations() const { return allocations_; }
  unsigned setup_frees() const { return frees_; }

  // Explicit initialization: capacity/layout/ownership failures do no device
  // work. Allocation/event creation happens once, outside steady execution.
  int validate() {
    if (!r_.base || !r_.writable_device || !r_.exclusive_readers || !r_.generation)
      return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
    const int rc = hip_matmul_nbits_prepack_query(
        HIP_MATMUL_NBITS_SRC_GGML_Q4_0, r_.n, r_.k, &layout_);
    if (rc) return rc;
    if (!layout_.src_bytes || (reinterpret_cast<uintptr_t>(r_.base) & 3) ||
        reinterpret_cast<uintptr_t>(r_.base) > UINTPTR_MAX - layout_.src_bytes)
      return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
    if (r_.capacity < layout_.src_bytes ||
        layout_.b_bytes > layout_.src_bytes ||
        layout_.scales_bytes != layout_.src_bytes - layout_.b_bytes)
      return HIP_MATMUL_NBITS_PREPACK_BUFFER_TOO_SMALL;
    hipPointerAttribute_t attributes{};
    void* allocation = nullptr; size_t allocation_bytes = 0;
    if (hipPointerGetAttributes(&attributes,r_.base) != hipSuccess ||
        attributes.type != hipMemoryTypeDevice ||
        hipMemGetAddressRange(&allocation,&allocation_bytes,r_.base) != hipSuccess)
      return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
    const uintptr_t begin = reinterpret_cast<uintptr_t>(allocation);
    const uintptr_t current = reinterpret_cast<uintptr_t>(r_.base);
    if (current < begin || current-begin > allocation_bytes ||
        r_.capacity > allocation_bytes-(current-begin))
      return HIP_MATMUL_NBITS_PREPACK_BUFFER_TOO_SMALL;
    return 0;
  }

  int run(hipStream_t stream, uint64_t generation, int64_t m,
          const void* a, void* y) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (generation != r_.generation || state_ == State::Failed)
      return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
    if (state_ == State::Prepared) {
      if (!a || !y || m <= 0 || m > INT32_MAX ||
          uint64_t(m) > SIZE_MAX / 2 / uint64_t(r_.k) ||
          uint64_t(m) > SIZE_MAX / 2 / uint64_t(r_.n))
        return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
      const size_t a_bytes = size_t(m) * size_t(r_.k) * 2;
      const size_t y_bytes = size_t(m) * size_t(r_.n) * 2;
      auto overlaps = [](const void* p, size_t pn, const void* q, size_t qn) {
        const uintptr_t x = reinterpret_cast<uintptr_t>(p);
        const uintptr_t z = reinterpret_cast<uintptr_t>(q);
        return x > UINTPTR_MAX - pn || z > UINTPTR_MAX - qn ||
               (x < z + qn && z < x + pn);
      };
      if (overlaps(a, a_bytes, r_.base, layout_.src_bytes) ||
          overlaps(y, y_bytes, r_.base, layout_.src_bytes) ||
          overlaps(a, a_bytes, y, y_bytes))
        return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
      // Serialize weight use across graphs/streams, so teardown and a future
      // caller-authorized reload cannot race any reader. A/Y remain caller's.
      if (hipStreamWaitEvent(stream, last_, 0) != hipSuccess)
        return HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
      const int rc = hip_matmul_nbits(stream, a, b(), scales(), nullptr, nullptr,
          y, m, r_.n, r_.k, 1, 4, 32, 2, 0, nullptr, nullptr);
      if (rc) {
        state_ = State::Failed;
        (void)hipStreamSynchronize(stream);
        return rc;
      }
      if (hipEventRecord(last_, stream) != hipSuccess) {
        state_ = State::Failed;
        (void)hipStreamSynchronize(stream);
        return HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
      }
      return 0;
    }
    int rc = validate();
    if (rc) return rc;
    // The separated kernel needs disjoint input/output. Snapshot the RAW
    // allocation once, decode back into its original storage, then compute.
    // Validate A/Y before any setup or destructive writes.
    if (!a || !y || m <= 0 || m > INT32_MAX ||
        uint64_t(m) > SIZE_MAX / 2 / uint64_t(r_.k) ||
        uint64_t(m) > SIZE_MAX / 2 / uint64_t(r_.n))
      return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
    const size_t a_bytes = size_t(m) * size_t(r_.k) * 2;
    const size_t y_bytes = size_t(m) * size_t(r_.n) * 2;
    auto overlaps = [](const void* p, size_t pn, const void* q, size_t qn) {
      const uintptr_t x = reinterpret_cast<uintptr_t>(p);
      const uintptr_t z = reinterpret_cast<uintptr_t>(q);
      return x > UINTPTR_MAX - pn || z > UINTPTR_MAX - qn ||
             (x < z + qn && z < x + pn);
    };
    if (overlaps(a, a_bytes, r_.base, layout_.src_bytes) ||
        overlaps(y, y_bytes, r_.base, layout_.src_bytes) ||
        overlaps(a, a_bytes, y, y_bytes))
      return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
    if (hipEventCreateWithFlags(&last_, hipEventDisableTiming) != hipSuccess)
      return HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
    if (hipMalloc(&snapshot_, layout_.src_bytes) != hipSuccess) {
      (void)hipEventDestroy(last_); last_ = nullptr;
      return HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
    }
    ++allocations_; state_ = State::Converting;
    if (hipMemcpyAsync(snapshot_, r_.base, layout_.src_bytes,
                       hipMemcpyDeviceToDevice, stream) != hipSuccess) {
      state_ = State::Failed;
      (void)hipStreamSynchronize(stream);
      releaseSnapshot();
      return HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
    }
    // Same-stream copy protects ALL source readers, including multiple M
    // workgroups. No workgroup reads the now writable original allocation.
    rc = hip_matmul_nbits_prepack(stream,
        HIP_MATMUL_NBITS_SRC_GGML_Q4_0, r_.n, r_.k,
        snapshot_, layout_.src_bytes, b(), layout_.b_bytes, scales(),
        layout_.scales_bytes, nullptr, 0);
    if (!rc)
      rc = hip_matmul_nbits(stream, a, b(), scales(), nullptr, nullptr,
          y, m, r_.n, r_.k, 1, 4, 32, 2, 0, nullptr, nullptr);
    const hipError_t completed = hipStreamSynchronize(stream);
    if (completed != hipSuccess) {
      state_ = State::Failed; releaseSnapshot();
      return HIP_MATMUL_NBITS_PREPACK_HIP_ERROR; // fatal: never raw fallback
    }
    if (rc) {
      // Only a healthy synchronized device can establish rollback. Never
      // publish partially prepared bytes as Q4_0 after an unverified failure.
      if (hipMemcpy(r_.base, snapshot_, layout_.src_bytes,
                    hipMemcpyDeviceToDevice) != hipSuccess)
        state_ = State::Failed;
      else state_ = State::Raw;
      releaseSnapshot();
      (void)hipEventDestroy(last_); last_ = nullptr;
      return rc;
    }
    if (hipEventRecord(last_, stream) != hipSuccess ||
        hipEventSynchronize(last_) != hipSuccess) {
      state_ = State::Failed; releaseSnapshot();
      return HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
    }
    releaseSnapshot();
    if (snapshot_) { state_ = State::Failed; return HIP_MATMUL_NBITS_PREPACK_HIP_ERROR; }
    ++initializations_; state_ = State::Prepared;
    return 0;
  }
 private:
  void releaseSnapshot() {
    if (snapshot_) {
      if (hipFree(snapshot_) == hipSuccess) {
        snapshot_ = nullptr; ++frees_;
      } else {
        // Retain failed-release ownership for teardown. A RAW retry must not
        // overwrite this pointer with another allocation.
        state_ = State::Failed;
      }
    }
  }
  Registration r_;
  hip_matmul_nbits_prepack_layout_t layout_{};
  mutable std::mutex mutex_;
  State state_ = State::Raw;
  void* snapshot_ = nullptr;
  hipEvent_t last_ = nullptr;
  unsigned initializations_ = 0, allocations_ = 0, frees_ = 0;
};
} // namespace hipdnn
