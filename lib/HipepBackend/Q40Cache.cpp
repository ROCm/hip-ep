/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include <hip/hip_runtime.h>

#include "Q40Cache.h"
#include "hip_custom_kernels.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>

namespace hipep_backend {
namespace {

// The unchanged MatMulNBits host launcher has shared transpose scratch.
// Order adapted calls on the device; the host does not wait at steady state.
struct SubmissionOrder {
  explicit SubmissionOrder(int d) : device(d) {}
  ~SubmissionOrder() {
    if (event) {
      (void)hipSetDevice(device);
      (void)hipEventSynchronize(event);
      (void)hipEventDestroy(event);
    }
  }
  int device;
  std::mutex mutex;
  hipEvent_t event = nullptr;
  hipStream_t stream = nullptr;
  bool pending = false;
};

std::shared_ptr<SubmissionOrder> submissionOrder(int device) {
  static std::mutex mutex;
  static std::map<int, std::weak_ptr<SubmissionOrder>> orders;
  std::lock_guard<std::mutex> lock(mutex);
  auto value = orders[device].lock();
  if (!value) {
    value = std::make_shared<SubmissionOrder>(device);
    orders[device] = value;
  }
  return value;
}

struct Allocation {
  void *data = nullptr;
  size_t bytes = 0;
  std::unique_ptr<Allocation> retained;
  ~Allocation() {
    if (data)
      (void)hipFree(data);
  }
};

int reserve(std::unique_ptr<Allocation> &buffer, size_t bytes) {
  if (buffer && bytes <= buffer->bytes)
    return 0;
  auto next = std::make_unique<Allocation>();
  if (hipMalloc(&next->data, bytes) != hipSuccess)
    return -4;
  next->bytes = bytes;
  if (buffer && hipFree(buffer->data) != hipSuccess) {
    next->retained = std::move(buffer);
    buffer = std::move(next);
    return -4;
  }
  if (buffer)
    buffer->data = nullptr;
  buffer = std::move(next);
  return 0;
}

bool logging() {
  const char *value = std::getenv("HIPEP_BACKEND_LOG");
  return value && *value && std::strcmp(value, "0") != 0;
}
} // namespace

struct Q40Cache::Impl {
  struct Weight {
    std::unique_ptr<Allocation> storage;
    size_t b_bytes = 0;
    bool reuse_logged = false;
    size_t preparation_id = 0;
    bool prepared = false;
  };
  using Key = std::tuple<uintptr_t, int64_t, int64_t>;
  explicit Impl(int d) : device(d), order(submissionOrder(d)) {}
  ~Impl() {
    std::lock_guard<std::mutex> lock(order->mutex);
    if (weights.empty())
      return;
    (void)hipSetDevice(device);
    if (order->pending)
      (void)hipEventSynchronize(order->event);
    weights.clear();
  }

  int device;
  std::shared_ptr<SubmissionOrder> order;
  std::map<Key, Weight> weights;
  Stats counters;
  bool failed = false;

  int reserveWeight(const void *raw, int64_t n, int64_t k) {
    if (!raw)
      return -1;
    hip_matmul_nbits_prepack_layout_t layout{};
    const int query = hip_matmul_nbits_prepack_query(
        HIP_MATMUL_NBITS_SRC_GGML_Q4_0, n, k, &layout);
    if (query)
      return query;
    std::lock_guard<std::mutex> lock(order->mutex);
    if (failed || hipSetDevice(device) != hipSuccess)
      return -4;
    Weight &weight = weights[Key{reinterpret_cast<uintptr_t>(raw), n, k}];
    const int result =
        reserve(weight.storage, layout.b_bytes + layout.scales_bytes);
    if (result)
      failed = true;
    return result;
  }

  int run(void *runtime, int32_t slot, hipStream_t stream,
          const void *activation, const void *raw, void *output, int64_t m,
          int64_t n, int64_t k, hipdnn_ggml_q40_dispatch dispatch) {
    if (!runtime || slot < 0 || !dispatch || !activation || !raw || !output ||
        m <= 0 || n <= 0 || k <= 0 || m > INT32_MAX || n > INT32_MAX ||
        k > INT32_MAX || uint64_t(m) > SIZE_MAX / 2 / uint64_t(k) ||
        uint64_t(m) > SIZE_MAX / 2 / uint64_t(n))
      return -1;
    hip_matmul_nbits_prepack_layout_t layout{};
    const int query = hip_matmul_nbits_prepack_query(
        HIP_MATMUL_NBITS_SRC_GGML_Q4_0, n, k, &layout);
    if (query)
      return query;
    std::lock_guard<std::mutex> lock(order->mutex);
    if (failed || hipSetDevice(device) != hipSuccess)
      return -4;
    if (!order->event &&
        hipEventCreateWithFlags(&order->event, hipEventDisableTiming) !=
            hipSuccess)
      return -4;
    auto error = [&]() {
      failed = true;
      (void)hipStreamSynchronize(stream);
      return -4;
    };
    if (order->pending && stream != order->stream &&
        hipStreamWaitEvent(stream, order->event, 0) != hipSuccess)
      return error();
    // M is deliberately absent: prefill and decode reuse the same weight.
    const Key key{reinterpret_cast<uintptr_t>(raw), n, k};
    Weight &weight = weights.try_emplace(key).first->second;
    const bool preparing = !weight.prepared;
    if (preparing) {
      if (reserve(weight.storage, layout.b_bytes + layout.scales_bytes))
        return error();
      weight.b_bytes = layout.b_bytes;
      auto *scales =
          static_cast<unsigned char *>(weight.storage->data) + weight.b_bytes;
      if (hip_matmul_nbits_prepack(stream, HIP_MATMUL_NBITS_SRC_GGML_Q4_0, n, k,
                                   raw, layout.src_bytes, weight.storage->data,
                                   layout.b_bytes, scales, layout.scales_bytes,
                                   nullptr, 0))
        return error();
      weight.preparation_id = ++counters.preparations;
      weight.prepared = true;
      counters.replacement_bytes += weight.storage->bytes;
      ++counters.weights;
    } else {
      ++counters.reuses;
    }
    const void *b = weight.storage->data;
    const void *scales = static_cast<const unsigned char *>(b) + weight.b_bytes;
    if (dispatch(runtime, slot, activation, b, scales, output, m, n, k))
      return error();
    if (hipEventRecord(order->event, stream) != hipSuccess)
      return error();
    order->stream = stream;
    order->pending = true;
    if (logging() && (preparing || !weight.reuse_logged)) {
      std::fprintf(stderr,
                   "hipep_q40 route=matmul_nbits M=%lld N=%lld K=%lld "
                   "weight=%p preparation_id=%zu total_preparations=%zu "
                   "cache=%s\n",
                   (long long)m, (long long)n, (long long)k, raw,
                   weight.preparation_id, counters.preparations,
                   preparing ? "prepared" : "reuse");
      if (!preparing)
        weight.reuse_logged = true;
    }
    return 0;
  }
};

Q40Cache::Q40Cache(int device) : impl_(std::make_unique<Impl>(device)) {}
Q40Cache::~Q40Cache() = default;
hipdnn_ggml_q40_runner Q40Cache::runner() { return {this, &Q40Cache::invoke}; }
int Q40Cache::reserveWeight(const void *raw, int64_t n, int64_t k) {
  try {
    return impl_->reserveWeight(raw, n, k);
  } catch (...) {
    std::lock_guard<std::mutex> lock(impl_->order->mutex);
    impl_->failed = true;
    return -4;
  }
}
Q40Cache::Stats Q40Cache::stats() const {
  std::lock_guard<std::mutex> lock(impl_->order->mutex);
  return impl_->counters;
}
int Q40Cache::invoke(void *owner, void *runtime, int32_t slot, void *stream,
                     const void *activation, const void *raw, void *output,
                     int64_t m, int64_t n, int64_t k,
                     hipdnn_ggml_q40_dispatch dispatch) {
  if (!owner)
    return -1;
  auto &cache = *static_cast<Q40Cache *>(owner);
  try {
    return cache.impl_->run(runtime, slot, static_cast<hipStream_t>(stream),
                            activation, raw, output, m, n, k, dispatch);
  } catch (...) {
    std::lock_guard<std::mutex> lock(cache.impl_->order->mutex);
    (void)hipStreamSynchronize(static_cast<hipStream_t>(stream));
    cache.impl_->failed = true;
    return -4;
  }
}

} // namespace hipep_backend
