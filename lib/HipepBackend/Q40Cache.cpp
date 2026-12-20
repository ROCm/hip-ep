/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include <hip/hip_runtime.h>

#include "Q40Cache.h"
#include "hip/kquant_abi.h"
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
  };
  using Key = std::tuple<uintptr_t, int64_t, int64_t>;
  explicit Impl(int d) : device(d), order(submissionOrder(d)) {}
  // Q8_0 / Q4_K weights: the format is part of the identity. A weight the
  // cache declined (`native`) keeps no storage and is not tried again.
  struct FormatWeight {
    std::unique_ptr<Allocation> storage;
    size_t b_bytes = 0;
    size_t scales_offset = 0;
    size_t affine_offset = 0;
    bool native = false;
    bool reuse_logged = false;
    bool decline_logged = false;
  };
  using FormatKey = std::tuple<int64_t, uintptr_t, int64_t, int64_t>;
  ~Impl() {
    std::lock_guard<std::mutex> lock(order->mutex);
    if (weights.empty() && formatted.empty() && !a && !y && !asum)
      return;
    (void)hipSetDevice(device);
    if (order->pending)
      (void)hipEventSynchronize(order->event);
    weights.clear();
    formatted.clear();
    a.reset();
    y.reset();
    asum.reset();
  }

  int device;
  std::shared_ptr<SubmissionOrder> order;
  std::map<Key, Weight> weights;
  std::map<FormatKey, FormatWeight> formatted;
  size_t formatted_prepared = 0;
  std::unique_ptr<Allocation> a, y, asum;
  Stats counters;
  bool failed = false;

  int run(hipStream_t stream, const float *activation, const void *raw,
          float *output, int64_t m, int64_t n, int64_t k) {
    if (!activation || !raw || !output || m <= 0 || n <= 0 || k <= 0 ||
        m > INT32_MAX || n > INT32_MAX || k > INT32_MAX ||
        uint64_t(m) > SIZE_MAX / 2 / uint64_t(k) ||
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
    const size_t a_bytes = size_t(m) * size_t(k) * 2;
    const size_t y_bytes = size_t(m) * size_t(n) * 2;
    // Only a shape growth waits on the host before replacing cast scratch.
    if ((!a || a_bytes > a->bytes || !y || y_bytes > y->bytes) &&
        order->pending && hipEventSynchronize(order->event) != hipSuccess)
      return error();
    if (reserve(a, a_bytes) || reserve(y, y_bytes))
      return error();

    // M is deliberately absent: prefill and decode reuse the same weight.
    const Key key{reinterpret_cast<uintptr_t>(raw), n, k};
    auto [it, inserted] = weights.try_emplace(key);
    Weight &weight = it->second;
    if (!weight.storage) {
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
      ++counters.preparations;
      counters.replacement_bytes += weight.storage->bytes;
      counters.weights = weights.size() + formatted_prepared;
    } else {
      ++counters.reuses;
    }
    const void *b = weight.storage->data;
    const void *scales = static_cast<const unsigned char *>(b) + weight.b_bytes;
    if (hip_cast(stream, activation, a->data, m * k, HIP_DTYPE_FLOAT32,
                 HIP_DTYPE_FLOAT16) ||
        hip_matmul_nbits(stream, a->data, b, scales, nullptr, nullptr, y->data,
                         m, n, k, 1, 4, 32, 2, 0, nullptr, nullptr) ||
        hip_cast(stream, y->data, output, m * n, HIP_DTYPE_FLOAT16,
                 HIP_DTYPE_FLOAT32))
      return error();
    if (hipEventRecord(order->event, stream) != hipSuccess)
      return error();
    order->stream = stream;
    order->pending = true;
    if (logging() && (inserted || !weight.reuse_logged)) {
      std::fprintf(stderr,
                   "hipep_q40 route=matmul_nbits M=%lld N=%lld K=%lld "
                   "prepare_count=1 cache=%s\n",
                   (long long)m, (long long)n, (long long)k,
                   inserted ? "prepared" : "reuse");
      if (!inserted)
        weight.reuse_logged = true;
    }
    return 0;
  }

  /* Q8_0 -> bits=8 and Q4_K -> bits=4 + affine records. Unlike Q4_0, a weight
   * this path cannot take (shape, source alignment, storage) is declined: it
   * returns HIP_GGML_PREPARED_DECLINED having enqueued nothing, and the
   * runtime computes the product on its unchanged native path. A failure
   * after work was enqueued stops the cache, as for Q4_0. */
  int runFormat(hipStream_t stream, int64_t format, const float *activation,
                const void *raw, float *output, int64_t m, int64_t n,
                int64_t k) {
    const bool q4k = format == HIP_KQUANT_FORMAT_Q4_K;
    if (format != HIP_KQUANT_FORMAT_Q8_0 && !q4k)
      return HIP_GGML_PREPARED_DECLINED;
    const int source =
        q4k ? HIP_MATMUL_NBITS_SRC_GGML_Q4_K : HIP_MATMUL_NBITS_SRC_GGML_Q8_0;
    const char *name = q4k ? "q4_k" : "q8_0";
    if (!activation || !raw || !output || m <= 0 || n <= 0 || k <= 0)
      return -1;
    // hip_matmul_nbits takes int extents.
    if (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX ||
        uint64_t(m) > SIZE_MAX / 4 / uint64_t(k) ||
        uint64_t(m) > SIZE_MAX / 2 / uint64_t(n))
      return HIP_GGML_PREPARED_DECLINED;
    std::lock_guard<std::mutex> lock(order->mutex);
    if (failed || hipSetDevice(device) != hipSuccess)
      return -4;
    const FormatKey key{format, reinterpret_cast<uintptr_t>(raw), n, k};
    auto [it, inserted] = formatted.try_emplace(key);
    FormatWeight &weight = it->second;
    // `remember`: this weight stays native for the cache's lifetime, so a
    // refused conversion is never retried. Logged once per weight.
    auto decline = [&](const char *reason, bool remember) {
      if (remember) {
        weight.native = true;
        weight.storage.reset();
      }
      ++counters.declines;
      if (logging() && !weight.decline_logged) {
        weight.decline_logged = true;
        std::fprintf(stderr,
                     "hipep_ggml_prepared format=%s route=native N=%lld "
                     "K=%lld cache=declined reason=%s\n",
                     name, (long long)n, (long long)k, reason);
      }
      return HIP_GGML_PREPARED_DECLINED;
    };
    if (weight.native)
      return decline("remembered", true);
    hip_matmul_nbits_prepack_layout_t layout{};
    size_t affine_bytes = 0;
    if (hip_matmul_nbits_prepack_query(source, n, k, &layout) ||
        hip_matmul_nbits_prepack_affine_bytes(source, n, k, &affine_bytes) ||
        layout.zp_elem_size != 0)
      return decline("unsupported_shape", true);
    // The converters read whole dwords: Q4_K needs its natural 4-byte block
    // alignment, Q8_0 its 2-byte one.
    if (reinterpret_cast<uintptr_t>(raw) & (q4k ? 3u : 1u))
      return decline("source_alignment", true);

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
    const size_t a_bytes = size_t(m) * size_t(k) * 2;
    const size_t y_bytes = size_t(m) * size_t(n) * 2;
    const size_t s_bytes = q4k ? size_t(m) * size_t(k / 32) * 4 : 0;
    const bool grow = !a || a_bytes > a->bytes || !y || y_bytes > y->bytes ||
                      (q4k && (!asum || s_bytes > asum->bytes));
    // Only a shape growth waits on the host before replacing cast scratch.
    if (grow && order->pending &&
        hipEventSynchronize(order->event) != hipSuccess)
      return error();
    // reserve() keeps the old buffer when a new one cannot be had, so a
    // declined call leaves the scratch as it was.
    if (reserve(a, a_bytes) || reserve(y, y_bytes) ||
        (q4k && reserve(asum, s_bytes)))
      return decline("scratch", false);

    if (!weight.storage) {
      const auto align16 = [](size_t v) { return (v + 15) & ~size_t(15); };
      const size_t scales_offset = align16(layout.b_bytes);
      const size_t affine_offset = align16(scales_offset + layout.scales_bytes);
      const size_t total = affine_bytes ? affine_offset + affine_bytes
                                        : scales_offset + layout.scales_bytes;
      if (reserve(weight.storage, total))
        return decline("allocation", true);
      weight.b_bytes = layout.b_bytes;
      weight.scales_offset = scales_offset;
      weight.affine_offset = affine_offset;
      auto *base = static_cast<unsigned char *>(weight.storage->data);
      const int status = hip_matmul_nbits_prepack_ex(
          stream, source, n, k, raw, layout.src_bytes, base, layout.b_bytes,
          base + scales_offset, layout.scales_bytes, nullptr, 0,
          affine_bytes ? base + affine_offset : nullptr, affine_bytes);
      if (status == HIP_MATMUL_NBITS_PREPACK_HIP_ERROR)
        return error();
      if (status != HIP_MATMUL_NBITS_PREPACK_SUCCESS) // nothing launched
        return decline("prepack_refused", true);
      ++formatted_prepared;
      ++counters.preparations;
      counters.replacement_bytes += weight.storage->bytes;
      counters.weights = weights.size() + formatted_prepared;
    } else {
      ++counters.reuses;
    }
    const auto *base = static_cast<const unsigned char *>(weight.storage->data);
    const void *b = base;
    const void *scales = base + weight.scales_offset;
    if (q4k) {
      if (hip_matmul_nbits_affine_prologue(stream, activation, a->data,
                                           static_cast<float *>(asum->data), m,
                                           k) ||
          hip_matmul_nbits(stream, a->data, b, scales, nullptr, nullptr,
                           y->data, m, n, k, 1, 4, 32, 2, 0, nullptr,
                           nullptr) ||
          hip_matmul_nbits_affine_epilogue(
              stream, HIP_MATMUL_NBITS_SRC_GGML_Q4_K, y->data, b,
              base + weight.affine_offset, activation,
              static_cast<const float *>(asum->data), output, m, n, k))
        return error();
    } else {
      if (hip_cast(stream, activation, a->data, m * k, HIP_DTYPE_FLOAT32,
                   HIP_DTYPE_FLOAT16) ||
          hip_matmul_nbits(stream, a->data, b, scales, nullptr, nullptr,
                           y->data, m, n, k, 1, 8, 32, 2, 0, nullptr,
                           nullptr) ||
          hip_cast(stream, y->data, output, m * n, HIP_DTYPE_FLOAT16,
                   HIP_DTYPE_FLOAT32))
        return error();
    }
    if (hipEventRecord(order->event, stream) != hipSuccess)
      return error();
    order->stream = stream;
    order->pending = true;
    if (logging() && (inserted || !weight.reuse_logged)) {
      std::fprintf(stderr,
                   "hipep_ggml_prepared format=%s route=%s M=%lld N=%lld "
                   "K=%lld prepare_count=1 cache=%s\n",
                   name, q4k ? "matmul_nbits_u4_affine" : "matmul_nbits_u8",
                   (long long)m, (long long)n, (long long)k,
                   inserted ? "prepared" : "reuse");
      if (!inserted)
        weight.reuse_logged = true;
    }
    return 0;
  }
};

Q40Cache::Q40Cache(int device) : impl_(std::make_unique<Impl>(device)) {}
Q40Cache::~Q40Cache() = default;
hipdnn_ggml_q40_runner Q40Cache::runner() {
  return {this, &Q40Cache::invoke, &Q40Cache::invokeFormat};
}
Q40Cache::Stats Q40Cache::stats() const {
  std::lock_guard<std::mutex> lock(impl_->order->mutex);
  return impl_->counters;
}
int Q40Cache::invoke(void *owner, void *stream, const float *activation,
                     const void *raw, float *output, int64_t m, int64_t n,
                     int64_t k) {
  if (!owner)
    return -1;
  auto &cache = *static_cast<Q40Cache *>(owner);
  try {
    return cache.impl_->run(static_cast<hipStream_t>(stream), activation, raw,
                            output, m, n, k);
  } catch (...) {
    std::lock_guard<std::mutex> lock(cache.impl_->order->mutex);
    (void)hipStreamSynchronize(static_cast<hipStream_t>(stream));
    cache.impl_->failed = true;
    return -4;
  }
}

int Q40Cache::invokeFormat(void *owner, void *stream, int64_t format,
                           const float *activation, const void *raw,
                           float *output, int64_t m, int64_t n, int64_t k) {
  if (!owner)
    return -1;
  auto &cache = *static_cast<Q40Cache *>(owner);
  try {
    return cache.impl_->runFormat(static_cast<hipStream_t>(stream), format,
                                  activation, raw, output, m, n, k);
  } catch (...) {
    std::lock_guard<std::mutex> lock(cache.impl_->order->mutex);
    (void)hipStreamSynchronize(static_cast<hipStream_t>(stream));
    cache.impl_->failed = true;
    return -4;
  }
}

} // namespace hipep_backend
