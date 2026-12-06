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
int utPagedRuntimeCall(UtPagedRuntime *p, const hip_paged_attention_f16_desc &d,
                       void *key_output, void *value_output) {
  const int rc = wrap_paged_attention(
      reinterpret_cast<RuntimeState *>(p), const_cast<void *>(d.q),
      const_cast<void *>(d.k_new), const_cast<void *>(d.v_new), d.k_pool, d.v_pool,
      const_cast<int32_t *>(d.cum), const_cast<int32_t *>(d.past_seqlens),
      const_cast<int32_t *>(d.block_table), const_cast<void *>(d.cos_cache),
      const_cast<void *>(d.sin_cache), d.o, key_output ? key_output : d.k_pool,
      value_output ? value_output : d.v_pool, d.num_heads, d.kv_num_heads,
      d.do_rotary, d.rotary_interleaved, d.local_window_size, d.scale, d.tokens,
      int64_t(d.num_heads) * d.head_dim, 2, d.batch, d.num_pages, d.page_size,
      d.head_dim, d.table_columns);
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


extern "C" void *hipdnn_ep_state_get_op_profile(RuntimeState *) { return nullptr; }
extern "C" int hipdnn_ep_roctx_enabled() { return 0; }
extern "C" int hipdnn_ep_roctx_range_push(const char *) { return -1; }
extern "C" void hipdnn_ep_roctx_range_pop() {}
void op_profile_ensure_epoch(OpProfileState *, hipStream_t) {}
int op_profile_acquire_marker(OpProfileState *) { return 0; }
hipEvent_t op_profile_get_marker_event(OpProfileState *, int) { return nullptr; }
bool op_profile_is_active(OpProfileState *) { return false; }
void op_profile_add_pending(OpProfileState *, const std::string &,
                            const std::string &, int, double, int64_t, double) {}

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
        reused += source.find("->autotune:runtime-class") != std::string::npos;
        async += source.find("->autotune:runtime-class-async") != std::string::npos;
        if (count > kClasses)
          throw std::runtime_error("class reuse: online tuning repeated within a length class (pass " +
                                   std::to_string(pass) + ", call " + std::to_string(i) + ", source " + source + ")");
      }
    // Each synchronized selection seeds the single-request hint, so steady
    // decode within a class launches without a metadata readback.
    if (first < 1 || second > first || reused < steps - kClasses || async < steps)
      throw std::runtime_error("class reuse: unexpected tuning/reuse/asynchronous counts");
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
    // Invalid metadata on the asynchronous hinted path: the device validator
    // must latch the status before any write, and the next call must observe
    // it synchronously from the summary instead of launching again.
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
      const std::string bad_source = utPagedRuntimeSource();
      const int bad_status = utPagedRuntimeStatus(p.get());
      const int next_rc = utPagedRuntimeCall(p.get(), d);
      std::vector<uint16_t> out_after(out_before.size()), kafter(kpool.size()), vafter(vpool.size());
      checked(hipMemcpy(out_after.data(), out, out_after.size() * 2, hipMemcpyDeviceToHost));
      checked(hipMemcpy(kafter.data(), kp, pool_bytes, hipMemcpyDeviceToHost));
      checked(hipMemcpy(vafter.data(), vp, pool_bytes, hipMemcpyDeviceToHost));
      if (bad_rc || bad_source.find("->autotune:runtime-class-async") == std::string::npos ||
          bad_status != HIP_PAGED_ATTENTION_BAD_PAST || next_rc != HIP_PAGED_ATTENTION_BAD_PAST ||
          out_after != out_before || kafter != kpool || vafter != vpool)
        throw std::runtime_error("class reuse: asynchronous invalid metadata was not guarded (rc " +
                                 std::to_string(bad_rc) + ", status " + std::to_string(bad_status) +
                                 ", next " + std::to_string(next_rc) + ", source " + bad_source + ")");
      utPagedRuntimeSetStatus(p.get(), 0);
    }
    for (void *ptr : owned) checked(hipFree(ptr));
    owned.clear();
    std::printf("RUNTIME_CLASS_REUSE PASS calls=%d distinct_lengths=%d tuned_first_pass=%d tuned_second_pass=%d class_reuse=%d asynchronous=%d relL2=%.3g async_invalid_guard=PASS\n",
                2 * (steps + 1), steps + 1, first, second, reused, async, rel);
  } catch (...) {
    (void)hipDeviceSynchronize();
    for (void *ptr : owned) (void)hipFree(ptr);
    throw;
  }
}
