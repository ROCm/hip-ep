/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "ut_paged_runtime.h"
#include "hipdnn_ep_runtime.h"
#include "op_profile.h"
#include <stdexcept>
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <string>

struct UtPagedRuntime {
  hipStream_t stream{};
  int32_t *error{};
  void *scratch{};
  size_t capacity{};
  void *info_host{};
  void *info_device{};
};
static UtPagedRuntime *context(RuntimeState *p) {
  return reinterpret_cast<UtPagedRuntime *>(p);
}
static void checked(hipError_t rc) {
  if (rc != hipSuccess)
    throw std::runtime_error(hipGetErrorString(rc));
}
UtPagedRuntime *utPagedRuntimeCreate() {
  auto p = std::make_unique<UtPagedRuntime>();
  checked(hipStreamCreate(&p->stream));
  try {
    checked(hipMalloc(&p->error, sizeof(int32_t)));
    checked(hipMemsetAsync(p->error, 0, sizeof(int32_t), p->stream));
    return p.release();
  } catch (...) {
    utPagedRuntimeDestroy(p.release());
    throw;
  }
}
void utPagedRuntimeDestroy(UtPagedRuntime *p) {
  if (!p)
    return;
  checked(hipStreamSynchronize(p->stream));
  if (p->scratch)
    checked(hipFree(p->scratch));
  if (p->info_host)
    checked(hipHostFree(p->info_host));
  if (p->error)
    checked(hipFree(p->error));
  checked(hipStreamDestroy(p->stream));
  delete p;
}
void *utPagedRuntimeStream(UtPagedRuntime *p) { return p->stream; }
int utPagedRuntimeStatus(UtPagedRuntime *p) {
  int32_t status = 0;
  checked(hipMemcpyAsync(&status, p->error, sizeof(status),
                         hipMemcpyDeviceToHost, p->stream));
  checked(hipStreamSynchronize(p->stream));
  return status;
}
static int enqueueRuntime(UtPagedRuntime *p, const hip_paged_attention_f16_desc &d,
                       void *key_output, void *value_output) {
  const int rc = wrap_paged_attention_generic(
      reinterpret_cast<RuntimeState *>(p), const_cast<void *>(d.q),
      const_cast<void *>(d.k_new), const_cast<void *>(d.v_new), d.k_pool, d.v_pool,
      const_cast<int32_t *>(d.cum), const_cast<int32_t *>(d.past_seqlens),
      const_cast<int32_t *>(d.block_table), const_cast<void *>(d.cos_cache),
      const_cast<void *>(d.sin_cache), d.o, key_output ? key_output : d.k_pool,
      value_output ? value_output : d.v_pool, d.num_heads, d.kv_num_heads,
      d.do_rotary, d.rotary_interleaved, d.local_window_size, d.scale, d.tokens,
      int64_t(d.num_heads) * d.head_dim, 2, d.batch, d.num_pages, d.page_size,
      d.head_dim, d.table_columns);
  return rc;
}
int utPagedRuntimeCall(UtPagedRuntime *p, const hip_paged_attention_f16_desc &d,
                       void *key_output, void *value_output) {
  const int rc=enqueueRuntime(p,d,key_output,value_output);
  // Explicit completed-consumer boundary, identical to the peer comparison.
  if (!rc) checked(hipStreamSynchronize(p->stream));
  return rc;
}
void utPagedRuntimeSetStatus(UtPagedRuntime *p, int status) {
  hipdnn_ep_state_set_error_flag(reinterpret_cast<RuntimeState *>(p), status);
}
extern "C" void *hipdnn_ep_state_get_stream(RuntimeState *p) {
  return context(p)->stream;
}
extern "C" void *hipdnn_ep_state_get_paged_attention_info_host(RuntimeState *p) {
  return context(p)->info_host;
}
extern "C" void *hipdnn_ep_state_get_paged_attention_info_device(RuntimeState *p) {
  return context(p)->info_device;
}
extern "C" void *hipdnn_ep_state_get_error_flag_device_ptr(RuntimeState *p) {
  return context(p)->error;
}
extern "C" int hipdnn_ep_state_set_error_flag(RuntimeState *p, int value) {
  checked(hipMemcpyAsync(context(p)->error, &value, sizeof(value),
                         hipMemcpyHostToDevice, context(p)->stream));
  checked(hipStreamSynchronize(context(p)->stream));
  return 0;
}
extern "C" int hipdnn_ep_state_ensure_paged_attention_scratch(RuntimeState *s,
                                                            size_t bytes) {
  auto p = context(s);
  if (bytes && !p->info_host) {
    checked(hipHostMalloc(&p->info_host, 64, hipHostMallocMapped));
    checked(hipHostGetDevicePointer(&p->info_device, p->info_host, 0));
  }
  if (p->capacity < bytes) {
    checked(hipStreamSynchronize(p->stream));
    if (p->scratch)
      checked(hipFree(p->scratch));
    p->scratch = nullptr;
    p->capacity = 0;
    checked(hipMalloc(&p->scratch, bytes));
    p->capacity = bytes;
  }
  return 0;
}
extern "C" void *hipdnn_ep_state_get_paged_attention_scratch(RuntimeState *p) {
  return context(p)->scratch;
}

extern "C" void *hipdnn_ep_state_reserve_paged_attention_scratch(
    RuntimeState *p, size_t bytes) {
  return hipdnn_ep_state_ensure_paged_attention_scratch(p, bytes)
             ? nullptr
             : context(p)->scratch;
}

extern "C" void hipdnn_ep_state_record_execution_status(RuntimeState *, int) {}

extern "C" void *hipdnn_ep_state_get_op_profile(RuntimeState *) { return nullptr; }
extern "C" int hipdnn_ep_roctx_enabled() { return 0; }
extern "C" int hipdnn_ep_roctx_range_push(const char *) { return -1; }
extern "C" void hipdnn_ep_roctx_range_pop() {}
void op_profile_ensure_epoch(OpProfileState *, hipStream_t) {}
int op_profile_acquire_marker(OpProfileState *) { return 0; }
hipEvent_t op_profile_get_marker_event(OpProfileState *, int) { return nullptr; }
bool op_profile_is_active(OpProfileState *) { return false; }
void op_profile_add_pending(OpProfileState *, const std::string &,
                            const std::string &, int, double, int64_t, double,
                            int) {}

namespace {
template <typename Call>
void verifyCacheOutputs(UtPagedRuntime *p, const hip_paged_attention_f16_desc &d,
                        int expected, Call call) {
  if (!d.tokens) return;
  const size_t bytes = size_t(d.num_pages) * d.page_size * d.kv_num_heads * d.head_dim * 2;
  const size_t output_bytes = size_t(d.tokens) * d.num_heads * d.head_dim * 2;
  auto download = [&](const void *source, size_t count) {
    std::vector<unsigned char> data(count);
    checked(hipMemcpyAsync(data.data(), source, count, hipMemcpyDeviceToHost, p->stream));
    checked(hipStreamSynchronize(p->stream));
    return data;
  };
  const auto input_key = download(d.k_pool, bytes), input_value = download(d.v_pool, bytes);
  void *key_out = nullptr, *value_out = nullptr;
  try {
    checked(hipMalloc(&key_out, bytes)); checked(hipMalloc(&value_out, bytes));
    checked(hipMemsetAsync(key_out, 0xa5, bytes, p->stream));
    checked(hipMemsetAsync(value_out, 0xa5, bytes, p->stream));
    utPagedRuntimeSetStatus(p, 0);
    const int rc = call(key_out, value_out, nullptr, false);
    const int status = utPagedRuntimeStatus(p);
    if ((rc ? rc : status) != expected)
      throw std::runtime_error("runtime distinct-cache error mismatch");
    const auto result_key = download(key_out, bytes), result_value = download(value_out, bytes);
    if (expected) {
      if (!std::all_of(result_key.begin(), result_key.end(), [](unsigned char x) { return x == 0xa5; }) ||
          !std::all_of(result_value.begin(), result_value.end(), [](unsigned char x) { return x == 0xa5; }))
        throw std::runtime_error("rejected runtime wrote distinct cache outputs");
    } else if (result_key != input_key || result_value != input_value) {
      // The preceding successful in-place call already appended these same
      // tokens. An independent output must preserve every untouched byte too.
      throw std::runtime_error("runtime distinct cache differs from complete updated input");
    }
    if (download(d.k_pool, bytes) != input_key || download(d.v_pool, bytes) != input_value)
      throw std::runtime_error("runtime distinct outputs modified cache inputs");
    const auto output_before = download(d.o, output_bytes);
    if (!expected) {
      for (void *aliased_output : {d.k_pool, d.v_pool}) {
        utPagedRuntimeSetStatus(p, 0);
        const int alias_rc = call(key_out, value_out, aliased_output, false);
        const int alias_status = utPagedRuntimeStatus(p);
        if ((!alias_rc && !alias_status) || download(d.k_pool, bytes) != input_key ||
            download(d.v_pool, bytes) != input_value || download(key_out, bytes) != result_key ||
            download(value_out, bytes) != result_value || download(d.o, output_bytes) != output_before)
          throw std::runtime_error("runtime O aliases a readonly cache input with distinct outputs");
      }
    }
    for (bool cold : {false, true}) for (bool aliased : {false, true}) {
      utPagedRuntimeSetStatus(p, 81);
      const int prior_rc = call(aliased ? nullptr : key_out, aliased ? nullptr : value_out, nullptr, cold);
      if ((!expected && prior_rc && prior_rc != 81) || utPagedRuntimeStatus(p) != 81 ||
          download(d.o, output_bytes) != output_before ||
          download(d.k_pool, bytes) != input_key || download(d.v_pool, bytes) != input_value ||
          download(key_out, bytes) != result_key || download(value_out, bytes) != result_value)
        throw std::runtime_error("runtime did not preserve prior error and output bytes");
    }
    utPagedRuntimeSetStatus(p, 0);
    checked(hipFree(key_out)); key_out = nullptr;
    checked(hipFree(value_out)); value_out = nullptr;
    std::puts("RUNTIME_CACHE_BINDING PASS distinct-whole-cache input-readonly prior-error-cold-and-hot-aliased-and-distinct");
  } catch (...) {
    (void)hipStreamSynchronize(p->stream);
    if (key_out) (void)hipFree(key_out);
    if (value_out) (void)hipFree(value_out);
    throw;
  }
}
} // namespace
void utPagedRuntimeCheckCacheBindings(UtPagedRuntime *p, const hip_paged_attention_f16_desc &d, int expected) {
  verifyCacheOutputs(p, d, expected, [&](void *key, void *value, void *output, bool cold) {
    auto checked_desc = d;
    if (output) checked_desc.o = output;
    if (cold) checked_desc.scale = d.scale == 0.75f ? 0.875f : 0.75f;
    return utPagedRuntimeCall(p, checked_desc, key, value);
  });
}

const char *utPagedRuntimeSource() {
  const char *source=hip_paged_attention_runtime_last_source();
  if (!source) throw std::runtime_error("runtime selection source unavailable");
  return source;
}
void utPagedRuntimeLogKey(const char *shape) {
  const char *key=hip_paged_attention_runtime_last_key();
  if (!key) throw std::runtime_error("runtime key unavailable after successful call");
  std::printf("UT_RUNTIME_KEY {\"shape\":\"%s\",\"key\":\"%s\",\"source\":\"%s\"}\n",
              shape,key,utPagedRuntimeSource());
}

namespace {
// Host FP16 helpers for the class-reuse check (IEEE binary16, RNE).
uint16_t toHalf(float f) {
  uint32_t x; std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = int32_t((x >> 23) & 0xff) - 127 + 15;
  uint32_t mant = x & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant |= 0x800000u;
    const uint32_t shift = uint32_t(14 - exp);
    uint32_t half = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1), mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1))) ++half;
    return uint16_t(sign | half);
  }
  uint32_t half = (uint32_t(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1))) ++half;
  return uint16_t(sign | (half >= 0x7c00u ? 0x7c00u : half));
}
float fromHalf(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1f, mant = h & 0x3ffu, x;
  if (!exp) {
    if (!mant) x = sign;
    else { exp = 127 - 15 + 1; while (!(mant & 0x400u)) { mant <<= 1; --exp; } x = sign | (exp << 23) | ((mant & 0x3ffu) << 13); }
  } else if (exp == 31) x = sign | 0x7f800000u | (mant << 13);
  else x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  float f; std::memcpy(&f, &x, 4); return f;
}
} // namespace

void utPagedRuntimeCheckClassReuse() {
  constexpr int H = 8, G = 2, D = 128, S = 16, prompt = 40, steps = 300, pages = 24;
  constexpr int total = prompt + steps;
  static_assert((total + S - 1) / S <= pages, "trajectory must fit the table");
  std::mt19937 rng(1204);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<uint16_t> q(size_t(prompt) * H * D), k(size_t(total) * G * D), v(k.size());
  for (auto *values : {&q, &k, &v})
    for (auto &x : *values) x = toHalf(dist(rng));
  std::vector<int32_t> table(pages), cum, past;
  for (int i = 0; i < pages; ++i) table[i] = pages - 1 - i;
  for (int i = 0; i <= steps; ++i) {
    cum.push_back(0); cum.push_back(i ? 1 : prompt); past.push_back(i ? prompt + i - 1 : 0);
  }
  std::unique_ptr<UtPagedRuntime, decltype(&utPagedRuntimeDestroy)> p(utPagedRuntimeCreate(), &utPagedRuntimeDestroy);
  std::vector<void *> owned;
  auto upload = [&](const void *data, size_t bytes) {
    void *ptr = nullptr;
    checked(hipMalloc(&ptr, bytes));
    owned.push_back(ptr);
    if (data) checked(hipMemcpy(ptr, data, bytes, hipMemcpyHostToDevice));
    else checked(hipMemset(ptr, 0, bytes));
    return ptr;
  };
  try {
    const size_t pool_bytes = size_t(pages) * S * G * D * 2;
    auto *dq = upload(q.data(), q.size() * 2), *dk = upload(k.data(), k.size() * 2), *dv = upload(v.data(), v.size() * 2);
    auto *kp = upload(nullptr, pool_bytes), *vp = upload(nullptr, pool_bytes), *out = upload(nullptr, q.size() * 2);
    auto *dt = upload(table.data(), table.size() * 4), *dc = upload(cum.data(), cum.size() * 4), *dp = upload(past.data(), past.size() * 4);
    auto call = [&](int i) {
      hip_paged_attention_f16_desc d{};
      d.q = dq; d.k_new = static_cast<uint16_t *>(dk) + size_t(past[i]) * G * D;
      d.v_new = static_cast<uint16_t *>(dv) + size_t(past[i]) * G * D;
      d.k_pool = kp; d.v_pool = vp; d.o = out; d.block_table = static_cast<int32_t *>(dt);
      d.cum = static_cast<int32_t *>(dc) + 2 * i; d.past_seqlens = static_cast<int32_t *>(dp) + i;
      d.batch = 1; d.tokens = cum[2 * i + 1]; d.num_heads = H; d.kv_num_heads = G; d.head_dim = D;
      d.num_pages = pages; d.page_size = S; d.table_columns = pages; d.local_window_size = -1;
      if (utPagedRuntimeCall(p.get(), d) || utPagedRuntimeStatus(p.get()))
        throw std::runtime_error("class reuse: runtime call failed");
      return std::string(utPagedRuntimeSource());
    };
    auto tuned = [](const std::string &source) {
      return source.size() >= 26 && source.compare(source.size() - 26, 26, "->autotune:runtime-prepare") == 0;
    };
    // Five classes: prefill, then decode max_kv in (32,64], (64,128], (128,256], (256,512].
    constexpr int kClasses = 5;
    int first = 0, second = 0, reused = 0, async = 0;
    for (int pass = 0; pass < 2; ++pass)
      for (int i = 0; i <= steps; ++i) {
        const auto source = call(i);
        int &count = pass ? second : first;
        count += tuned(source);
        reused += source.find("->runtime-capacity-steady") != std::string::npos;
        async += source.find("->autotune:runtime-class-async") != std::string::npos;
        if (count > kClasses)
          throw std::runtime_error("class reuse: online tuning repeated within a length class (pass " +
                                   std::to_string(pass) + ", call " + std::to_string(i) + ", source " + source + ")");
      }
    // Event-completed snapshots preserve class reuse across actual length changes.
    if (first != kClasses || second != 0 || reused < steps - kClasses || async != 0)
      throw std::runtime_error("class reuse: unexpected tuning/reuse counts");
    // Last decode output against an FP64-accumulated CPU reference.
    std::vector<uint16_t> got(size_t(H) * D);
    checked(hipMemcpy(got.data(), out, got.size() * 2, hipMemcpyDeviceToHost));
    double err = 0, norm = 0;
    const float scale = 1.0f / std::sqrt(float(D));
    for (int h = 0; h < H; ++h) {
      const int g = h / (H / G);
      std::vector<double> score(total);
      double peak = -INFINITY;
      for (int t = 0; t < total; ++t) {
        double dot = 0;
        for (int d = 0; d < D; ++d)
          dot += double(fromHalf(q[size_t(h) * D + d])) * fromHalf(k[(size_t(t) * G + g) * D + d]);
        score[t] = dot * scale; peak = std::max(peak, score[t]);
      }
      double sum = 0;
      for (auto &s : score) { s = std::exp(s - peak); sum += s; }
      for (int d = 0; d < D; ++d) {
        double ref = 0;
        for (int t = 0; t < total; ++t) ref += score[t] * fromHalf(v[(size_t(t) * G + g) * D + d]);
        ref /= sum;
        const double diff = fromHalf(got[size_t(h) * D + d]) - ref;
        err += diff * diff; norm += ref * ref;
      }
    }
    const double rel = std::sqrt(err / norm);
    if (!(rel < 2e-2)) throw std::runtime_error("class reuse: decode output CPU reference FAIL");
    std::vector<uint16_t> kpool(pool_bytes / 2), vpool(pool_bytes / 2);
    checked(hipMemcpy(kpool.data(), kp, pool_bytes, hipMemcpyDeviceToHost));
    checked(hipMemcpy(vpool.data(), vp, pool_bytes, hipMemcpyDeviceToHost));
    for (int t = 0; t < total; ++t) {
      const size_t at = (size_t(table[t / S]) * S + t % S) * G * D;
      if (std::memcmp(&kpool[at], &k[size_t(t) * G * D], size_t(G) * D * 2) ||
          std::memcmp(&vpool[at], &v[size_t(t) * G * D], size_t(G) * D * 2))
        throw std::runtime_error("class reuse: appended cache bytes differ");
    }
    // Invalid dynamic metadata is rejected from the completed summary before
    // any cache/output write. The wrapper latches it for the following call.
    {
      std::vector<uint16_t> out_before(size_t(H) * D);
      checked(hipMemcpy(out_before.data(), out, out_before.size() * 2, hipMemcpyDeviceToHost));
      const int32_t bad_past = -1;
      auto *bad = upload(&bad_past, 4);
      hip_paged_attention_f16_desc d{};
      d.q = dq; d.k_new = dk; d.v_new = dv; d.k_pool = kp; d.v_pool = vp; d.o = out;
      d.block_table = static_cast<int32_t *>(dt); d.cum = static_cast<int32_t *>(dc) + 2 * steps;
      d.past_seqlens = static_cast<int32_t *>(bad); d.batch = 1; d.tokens = 1; d.num_heads = H;
      d.kv_num_heads = G; d.head_dim = D; d.num_pages = pages; d.page_size = S; d.table_columns = pages;
      d.local_window_size = -1;
      const int bad_rc = utPagedRuntimeCall(p.get(), d);
      const char* rejected_source = hip_paged_attention_runtime_last_source();
      const std::string bad_source = rejected_source ? rejected_source : "";
      const int bad_status = utPagedRuntimeStatus(p.get());
      const int next_rc = utPagedRuntimeCall(p.get(), d);
      std::vector<uint16_t> out_after(out_before.size()), kafter(kpool.size()), vafter(vpool.size());
      checked(hipMemcpy(out_after.data(), out, out_after.size() * 2, hipMemcpyDeviceToHost));
      checked(hipMemcpy(kafter.data(), kp, pool_bytes, hipMemcpyDeviceToHost));
      checked(hipMemcpy(vafter.data(), vp, pool_bytes, hipMemcpyDeviceToHost));
      if (bad_rc != 0 || bad_source.find("->runtime-capacity-steady")==std::string::npos ||
          bad_status != HIP_PAGED_ATTENTION_BAD_PAST || (next_rc != 0 && next_rc != HIP_PAGED_ATTENTION_BAD_PAST) ||
          out_after != out_before || kafter != kpool || vafter != vpool)
        throw std::runtime_error("class reuse: current GPU invalid metadata was not guarded (rc " +
                                 std::to_string(bad_rc) + ", status " + std::to_string(bad_status) +
                                 ", next " + std::to_string(next_rc) + ", source " + bad_source + ")");
      utPagedRuntimeSetStatus(p.get(), 0);
    }
    for (void *ptr : owned) checked(hipFree(ptr));
    owned.clear();
    std::printf("RUNTIME_CLASS_REUSE PASS calls=%d distinct_lengths=%d tuned_first_pass=%d tuned_second_pass=%d class_reuse=%d asynchronous=%d relL2=%.3g event_snapshot_current_invalid_guard=PASS\n",
                2 * (steps + 1), steps + 1, first, second, reused, async, rel);
  } catch (...) {
    (void)hipDeviceSynchronize();
    for (void *ptr : owned) (void)hipFree(ptr);
    throw;
  }
}

// This check deliberately queues calls without the completed-consumer sync.
// It exercises event-not-ready ownership, same-static-shape ragged phase flips,
// independent streams, length jumps and GPU errors following warm hits.
void utPagedRuntimeCheckSnapshots() {
  constexpr int H=8,G=2,D=128,S=16,M=17,P=2*M,T=2;
  std::vector<void*> owned;
  auto alloc=[&](size_t bytes){void* p=nullptr;checked(hipMalloc(&p,bytes));owned.push_back(p);return p;};
  auto upload=[&](const void* data,size_t bytes){auto p=alloc(bytes);checked(hipMemcpy(p,data,bytes,hipMemcpyHostToDevice));return p;};
  std::unique_ptr<UtPagedRuntime,decltype(&utPagedRuntimeDestroy)> a(utPagedRuntimeCreate(),&utPagedRuntimeDestroy);
  std::unique_ptr<UtPagedRuntime,decltype(&utPagedRuntimeDestroy)> b(utPagedRuntimeCreate(),&utPagedRuntimeDestroy);
  try {
    const std::vector<uint16_t> q(T*H*D,toHalf(.125f)),k(T*G*D,toHalf(.5f)),v(T*G*D,toHalf(2.f));
    const auto dq=upload(q.data(),q.size()*2),dk=upload(k.data(),k.size()*2),dv=upload(v.data(),v.size()*2);
    std::vector<int32_t> table(2*M);for(int i=0;i<2*M;++i)table[i]=2*M-1-i;
    auto dt=upload(table.data(),table.size()*4);
    std::vector<int32_t> metadata;
    for(int n=0;n<32;++n) {
      const int lengths[]={7,63,127,255};const int past=lengths[(n/2)%4];
      for(int x:{0,n%2?2:1,2,past,past})metadata.push_back(x);
    }
    auto dm=static_cast<int32_t*>(upload(metadata.data(),metadata.size()*4));
    const size_t pool_elems=size_t(P)*S*G*D,out_elems=size_t(T)*H*D;
    std::vector<uint16_t> pool(pool_elems,toHalf(1.f)),values(pool_elems,toHalf(2.f));
    struct Fixture {void* kp;void* vp;void* out;std::vector<uint16_t> expected;};
    auto fixture=[&](){Fixture f;f.kp=alloc((pool_elems+16)*2);f.vp=alloc((pool_elems+16)*2);f.out=alloc((out_elems+16)*2);
      checked(hipMemset(f.kp,0xa5,(pool_elems+16)*2));checked(hipMemset(f.vp,0xa5,(pool_elems+16)*2));checked(hipMemset(f.out,0xa5,(out_elems+16)*2));
      checked(hipMemcpy(static_cast<uint16_t*>(f.kp)+8,pool.data(),pool_elems*2,hipMemcpyHostToDevice));
      checked(hipMemcpy(static_cast<uint16_t*>(f.vp)+8,values.data(),pool_elems*2,hipMemcpyHostToDevice));f.expected=pool;return f;};
    auto fa=fixture(),fb=fixture();
    auto desc=[&](Fixture& f,int n){hip_paged_attention_f16_desc d{};
      d.q=dq;d.k_new=dk;d.v_new=dv;d.k_pool=static_cast<uint16_t*>(f.kp)+8;d.v_pool=static_cast<uint16_t*>(f.vp)+8;d.o=static_cast<uint16_t*>(f.out)+8;
      d.cum=dm+5*n;d.past_seqlens=dm+5*n+3;d.block_table=static_cast<int32_t*>(dt);
      d.batch=2;d.tokens=T;d.num_heads=H;d.kv_num_heads=G;d.head_dim=D;d.num_pages=P;d.page_size=S;d.table_columns=M;d.local_window_size=-1;return d;};
    auto expected=[&](Fixture& f,int n){for(int request=0;request<2;++request) {
      const int begin=metadata[5*n+request],end=metadata[5*n+request+1],past=metadata[5*n+3+request];
      for(int t=begin;t<end;++t){const int pos=past+t-begin,page=table[request*M+pos/S];
        const size_t at=(size_t(page)*S+pos%S)*G*D;
        std::fill(f.expected.begin()+at,f.expected.begin()+at+G*D,toHalf(.5f));}
    }};
    // Preparation is completed before the asynchronous sequence, for both streams.
    for(auto pair:{std::pair<UtPagedRuntime*,Fixture*>(a.get(),&fa),{b.get(),&fb}}) {
      auto d=desc(*pair.second,0);if(utPagedRuntimeCall(pair.first,d)||utPagedRuntimeStatus(pair.first))throw std::runtime_error("snapshot warm preparation failed");expected(*pair.second,0);
    }
    for(int n=1;n<32;++n)for(auto pair:{std::pair<UtPagedRuntime*,Fixture*>(a.get(),&fa),{b.get(),&fb}}) {
      auto d=desc(*pair.second,n);if(enqueueRuntime(pair.first,d,nullptr,nullptr))throw std::runtime_error("snapshot queued call failed");expected(*pair.second,n);
    }
    auto download=[&](void* ptr,size_t count){std::vector<uint16_t> x(count);checked(hipMemcpy(x.data(),ptr,count*2,hipMemcpyDeviceToHost));return x;};
    for(auto pair:{std::pair<UtPagedRuntime*,Fixture*>(a.get(),&fa),{b.get(),&fb}}) {
      if(utPagedRuntimeStatus(pair.first))throw std::runtime_error("snapshot queued status failed");
      auto& f=*pair.second;auto kp=download(f.kp,pool_elems+16),vp=download(f.vp,pool_elems+16),out=download(f.out,out_elems+16);
      if(!std::equal(f.expected.begin(),f.expected.end(),kp.begin()+8)||!std::equal(values.begin(),values.end(),vp.begin()+8))throw std::runtime_error("snapshot queued cache mismatch");
      for(size_t i=0;i<out_elems;++i)if(std::abs(fromHalf(out[i+8])-2.f)>2e-3)throw std::runtime_error("snapshot ragged phase numeric mismatch");
      for(auto* raw:{&kp,&vp,&out})for(size_t i=0;i<8;++i)if((*raw)[i]!=0xa5a5||(*raw)[raw->size()-1-i]!=0xa5a5)throw std::runtime_error("snapshot buffer guard changed");
      auto d=desc(f,31);const int32_t bad[]={-1,0};auto dp=static_cast<int32_t*>(upload(bad,8));d.past_seqlens=dp;
      const int rc=enqueueRuntime(pair.first,d,nullptr,nullptr);if(rc&&rc!=HIP_PAGED_ATTENTION_BAD_PAST)throw std::runtime_error("snapshot bad metadata return");
      if(utPagedRuntimeStatus(pair.first)!=HIP_PAGED_ATTENTION_BAD_PAST||download(f.kp,pool_elems+16)!=kp||download(f.vp,pool_elems+16)!=vp||download(f.out,out_elems+16)!=out)throw std::runtime_error("snapshot warm error changed buffers");
      d=desc(f,0);const int sticky=enqueueRuntime(pair.first,d,nullptr,nullptr);
      if((sticky&&sticky!=HIP_PAGED_ATTENTION_BAD_PAST)||utPagedRuntimeStatus(pair.first)!=HIP_PAGED_ATTENTION_BAD_PAST||download(f.kp,pool_elems+16)!=kp||download(f.out,out_elems+16)!=out)throw std::runtime_error("snapshot sticky error changed buffers");
      utPagedRuntimeSetStatus(pair.first,0);
    }
    for(int i=0;i<270;++i) {
      auto d=desc(fa,0);d.scale=.25f+.001f*i;
      if(utPagedRuntimeCall(a.get(),d)||utPagedRuntimeStatus(a.get()))throw std::runtime_error("snapshot eviction call failed");
      const std::string source=utPagedRuntimeSource();
      const auto label=source.find("->runtime-capacity-steady");
      if(label!=std::string::npos && source.find("->runtime-capacity-steady",label+1)!=std::string::npos)
        throw std::runtime_error("snapshot class reuse grew diagnostic source");
    }
    auto evicted=desc(fa,0);
    if(utPagedRuntimeCall(a.get(),evicted)||utPagedRuntimeStatus(a.get())||std::string(utPagedRuntimeSource()).find("runtime-capacity-steady")!=std::string::npos)
      throw std::runtime_error("snapshot eviction did not prepare safely");
    a.reset();b.reset();for(void* p:owned)checked(hipFree(p));owned.clear();
    std::puts("RUNTIME_SNAPSHOTS PASS streams=2 queued_calls=62 eviction_keys=270 ragged_phases=decode,prefill maxkv=8,9,64,65,128,129,256,257 current_error=PASS sticky=PASS caches=PASS numeric=PASS guards=PASS");
  } catch(...) { (void)hipDeviceSynchronize();a.reset();b.reset();for(void* p:owned)(void)hipFree(p);throw; }
}
