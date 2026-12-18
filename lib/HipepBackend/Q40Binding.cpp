/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hipep_backend.h"
#include "q40_weight_owner.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

struct hipep_backend_q40 {
  struct Workspace {
    struct Allocation {
      void *data = nullptr;
      size_t bytes = 0;
      std::unique_ptr<Allocation> retained;
      ~Allocation() {
        if (data)
          (void)hipFree(data);
      }
    };
    std::unique_ptr<Allocation> allocation;
    void *data() const { return allocation ? allocation->data : nullptr; }
    size_t bytes() const { return allocation ? allocation->bytes : 0; }
    int reserve(size_t size) {
      if (size <= bytes())
        return 0;
      auto next = std::make_unique<Allocation>();
      if (hipMalloc(&next->data, size) != hipSuccess)
        return -4;
      next->bytes = size;
      if (allocation && hipFree(allocation->data) != hipSuccess) {
        next->retained = std::move(allocation);
        allocation = std::move(next);
        return -4;
      }
      if (allocation)
        allocation->data = nullptr;
      allocation = std::move(next);
      return 0;
    }
  };
  struct Weight {
    hipep_backend_q40_registration registration;
    hipdnn::Q40WeightOwner owner;
    hipStream_t last_stream = nullptr;
    bool reuse_logged = false;
    explicit Weight(hipep_backend_q40_registration r)
        : registration(r),
          owner({r.data, r.capacity, r.n, r.k, r.generation,
                 r.writable_device != 0, r.complete_reader_set != 0}) {}
    ~Weight() { (void)hipStreamSynchronize(last_stream); }
  };
  int device;
  bool supported = false;
  bool failed = false;
  std::mutex mutex;
  std::map<const void *, std::unique_ptr<Weight>> weights;
  Workspace a, y;
  ~hipep_backend_q40() {
    (void)hipSetDevice(device);
    for (auto &[base, w] : weights)
      (void)hipStreamSynchronize(w->last_stream);
  }
};
namespace {
// The unchanged ordinary kernel wrapper owns process-wide cast/transpose
// scratch. Keep adapted calls from separate registries ordered through their
// completion rather than racing that shared legacy workspace.
std::mutex backend_compute_mutex;
bool dense(const hipep_backend_tensor_desc &t, int type, int64_t x, int64_t z) {
  const uint64_t element = type == 0 ? 4 : type == 1 ? 2 : 18;
  if (x <= 0 || z <= 0 || t.type != type || t.ne[0] != x || t.ne[1] != z ||
      t.ne[2] != 1 || t.ne[3] != 1 || t.view_src != -1 || t.view_offs != 0)
    return false;
  if (type == 2 && x % 32)
    return false;
  const uint64_t row = uint64_t(x) / (type == 2 ? 32 : 1) * element;
  return t.nb[0] == element && t.nb[1] == row && t.nb[2] == row * uint64_t(z) &&
         t.nb[3] == t.nb[2];
}
bool overlaps(const void *a, size_t na, const void *b, size_t nb) {
  const uintptr_t x = reinterpret_cast<uintptr_t>(a),
                  y = reinterpret_cast<uintptr_t>(b);
  return x > UINTPTR_MAX - na || y > UINTPTR_MAX - nb ||
         (x < y + nb && y < x + na);
}
} // namespace
extern "C" {
int hipep_backend_q40_abi_version(void) { return HIPEP_Q40_ABI_VERSION; }
hipep_backend_q40 *hipep_backend_q40_open(int device) {
  if (hipSetDevice(device) != hipSuccess)
    return nullptr;
  try {
    auto *p = new hipep_backend_q40;
    p->device = device;
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, device) != hipSuccess) {
      delete p;
      return nullptr;
    }
    // Other devices keep the existing raw GGML path until qualified.
    p->supported = std::strncmp(properties.gcnArchName, "gfx1151", 7) == 0;
    return p;
  } catch (...) {
    return nullptr;
  }
}
int hipep_backend_q40_register(hipep_backend_q40 *r,
                               const hipep_backend_q40_registration *in) {
  if (!r || !in)
    return -1;
  std::lock_guard<std::mutex> lock(r->mutex);
  if (hipSetDevice(r->device) != hipSuccess)
    return -4;
  if (!r->supported || !in->complete_reader_set)
    return -2;
  if (r->failed)
    return -4;
  if (in->max_m <= 0 || in->n <= 0 || in->k <= 0 || in->n > INT32_MAX ||
      in->k > INT32_MAX || in->max_m > INT32_MAX ||
      uint64_t(in->max_m) > SIZE_MAX / 4 / uint64_t(in->k) ||
      uint64_t(in->max_m) > SIZE_MAX / 4 / uint64_t(in->n))
    return -1;
  auto previous = r->weights.find(in->data);
  if (previous != r->weights.end()) {
    auto &old = previous->second->registration;
    if (old.generation != in->generation || old.n != in->n || old.k != in->k ||
        old.capacity != in->capacity || !in->writable_device)
      return -1;
    try {
      if (r->a.reserve(size_t(in->max_m) * size_t(in->k) * 2) ||
          r->y.reserve(size_t(in->max_m) * size_t(in->n) * 2)) {
        r->failed = true;
        return -4;
      }
      if (in->max_m > old.max_m)
        old.max_m = in->max_m;
      return 0;
    } catch (...) {
      r->failed = true;
      return -4;
    }
  }
  for (auto &[base, w] : r->weights)
    if (overlaps(in->data, in->capacity, base, w->registration.capacity))
      return -1;
  try {
    auto w = std::make_unique<hipep_backend_q40::Weight>(*in);
    int rc = w->owner.validate();
    if (rc)
      return rc;
    hipPointerAttribute_t attributes{};
    if (hipPointerGetAttributes(&attributes, in->data) != hipSuccess ||
        attributes.type != hipMemoryTypeDevice ||
        attributes.device != r->device)
      return -1;
    void *allocation = nullptr;
    size_t allocation_bytes = 0;
    if (hipMemGetAddressRange(&allocation, &allocation_bytes, in->data) !=
        hipSuccess)
      return -1;
    const uintptr_t base = reinterpret_cast<uintptr_t>(allocation),
                    p = reinterpret_cast<uintptr_t>(in->data);
    if (p < base || p - base > allocation_bytes ||
        in->capacity > allocation_bytes - (p - base))
      return -3;
    // Calls are serialized; a registry shares its largest cast workspace.
    if (r->a.reserve(size_t(in->max_m) * size_t(in->k) * 2) ||
        r->y.reserve(size_t(in->max_m) * size_t(in->n) * 2)) {
      r->failed = true;
      return -4;
    }
    r->weights.emplace(in->data, std::move(w));
    return 0;
  } catch (...) {
    return -4;
  }
}
int hipep_backend_q40_get_stats(hipep_backend_q40 *r, const void *data,
                                hipep_backend_q40_stats *out) {
  if (!r || !out)
    return -1;
  std::lock_guard<std::mutex> lock(r->mutex);
  auto found = r->weights.find(data);
  if (found == r->weights.end())
    return -1;
  auto &w = *found->second;
  *out = {w.owner.initializations(),
          w.owner.setup_allocations(),
          w.owner.setup_frees(),
          w.owner.temporary_bytes(),
          r->a.bytes(),
          r->y.bytes()};
  return 0;
}
int hipep_backend_q40_prepared(hipep_backend_q40 *r, const void *data) {
  if (!r)
    return 0;
  std::lock_guard<std::mutex> lock(r->mutex);
  for (auto &[base, w] : r->weights)
    if (overlaps(data, 1, base, w->registration.capacity))
      return w->owner.state() != hipdnn::Q40WeightOwner::State::Raw;
  return 0;
}
int hipep_backend_q40_run(hipep_backend_q40 *r,
                          const hipep_backend_split_desc *graph,
                          void *const *data, void *stream) {
  if (!r || !graph || !data || !graph->tensors || graph->n_tensors == 0 ||
      graph->tensor_size != sizeof(hipep_backend_tensor_desc) ||
      graph->abi != HIPEP_BACKEND_ABI_VERSION)
    return -1;
  std::lock_guard<std::mutex> lock(r->mutex);
  if (hipSetDevice(r->device) != hipSuccess || r->failed)
    return -4;
  bool prepared = false;
  for (size_t i = 0; i < graph->n_tensors; ++i)
    for (auto &[base, w] : r->weights)
      if (data[i] && overlaps(data[i], 1, base, w->registration.capacity) &&
          w->owner.state() != hipdnn::Q40WeightOwner::State::Raw)
        prepared = true;
  const int unsupported = prepared ? -1 : -2;
  struct Node {
    hipep_backend_q40::Weight *w;
    size_t a, y;
    int64_t m;
    int at, yt;
  };
  std::vector<Node> nodes;
  for (size_t i = 0; i < graph->n_tensors; ++i) {
    const auto &out = graph->tensors[i];
    if (!out.in_split)
      continue;
    if (!out.op || std::strcmp(out.op, "MUL_MAT") != 0 || out.src[0] < 0 ||
        out.src[1] < 0 || size_t(out.src[0]) >= i || size_t(out.src[1]) >= i)
      return unsupported;
    const size_t wi = size_t(out.src[0]), ai = size_t(out.src[1]);
    auto found = r->weights.find(data[wi]);
    if (found == r->weights.end())
      return unsupported;
    auto *w = found->second.get();
    const auto &reg = w->registration;
    const auto &weight = graph->tensors[wi];
    const auto &a = graph->tensors[ai];
    const int64_t m = a.ne[1];
    if (m <= 0 || m > reg.max_m)
      return unsupported;
    if (!dense(weight, 2, reg.k, reg.n) || (a.type != 0 && a.type != 1) ||
        (out.type != 0 && out.type != 1) || !dense(a, a.type, reg.k, m) ||
        !dense(out, out.type, reg.n, m) || !data[ai] || !data[i])
      return unsupported;
    // Validate all original aliases before any first-use destructive write.
    for (auto &[base, other] : r->weights)
      if (overlaps(data[ai], size_t(m) * size_t(reg.k) * (a.type == 0 ? 4 : 2),
                   base, other->registration.capacity) ||
          overlaps(data[i], size_t(m) * size_t(reg.n) * (out.type == 0 ? 4 : 2),
                   base, other->registration.capacity))
        return -1;
    if (overlaps(data[ai], size_t(m) * size_t(reg.k) * (a.type == 0 ? 4 : 2),
                 data[i], size_t(m) * size_t(reg.n) * (out.type == 0 ? 4 : 2)))
      return -1;
    nodes.push_back({w, ai, i, m, a.type, out.type});
  }
  if (nodes.empty())
    return unsupported;
  std::lock_guard<std::mutex> compute_lock(backend_compute_mutex);
  auto hip_stream = static_cast<hipStream_t>(stream);
  // Complete all external earlier raw readers before the first snapshot. The
  // shared lifetime registration contract excludes untracked simultaneous
  // users.
  if (hipStreamSynchronize(hip_stream) != hipSuccess)
    return -4;
  for (auto node : nodes) {
    auto &w = *node.w;
    w.last_stream = hip_stream;
    const void *a = data[node.a];
    void *y = data[node.y];
    if (node.at == 0) {
      if (hip_cast(stream, a, r->a.data(), node.m * w.registration.k,
                   HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16))
        return -4;
      a = r->a.data();
    }
    if (node.yt == 0)
      y = r->y.data();
    const auto before = w.owner.initializations();
    const int rc =
        w.owner.run(hip_stream, w.registration.generation, node.m, a, y);
    if (rc)
      return rc;
    const char *log = std::getenv("HIPEP_BACKEND_LOG");
    if (log && *log && std::strcmp(log, "0") != 0 &&
        (before != w.owner.initializations() || !w.reuse_logged)) {
      std::fprintf(stderr,
                   "hipep_q40 route=separated M=%lld K=%lld N=%lld "
                   "prepare_count=%u cache=%s\n",
                   (long long)node.m, (long long)w.registration.k,
                   (long long)w.registration.n, w.owner.initializations(),
                   before ? "reuse" : "prepared");
      if (before)
        w.reuse_logged = true;
    }
    if (node.yt == 0 &&
        hip_cast(stream, y, data[node.y], node.m * w.registration.n,
                 HIP_DTYPE_FLOAT16, HIP_DTYPE_FLOAT32))
      return -4;
    if (hipStreamSynchronize(hip_stream) != hipSuccess)
      return -4;
  }
  return 0;
}
int hipep_backend_q40_release(hipep_backend_q40 *r, const void *data,
                              uint64_t generation) {
  if (!r)
    return -1;
  std::lock_guard<std::mutex> lock(r->mutex);
  auto w = r->weights.find(data);
  if (w == r->weights.end() || w->second->registration.generation != generation)
    return -1;
  if (hipSetDevice(r->device) != hipSuccess ||
      hipStreamSynchronize(w->second->last_stream) != hipSuccess)
    return -4;
  r->weights.erase(w);
  return 0;
}
void hipep_backend_q40_close(hipep_backend_q40 *r) {
  if (r)
    (void)hipSetDevice(r->device);
  delete r;
}
}
