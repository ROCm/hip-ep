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
int utPagedMropeRuntimeCall(UtPagedRuntime *p,
    const hip_paged_attention_mrope_f16_desc &m, void *key_output, void *value_output) {
  const auto &d = m.page;
  const int rc = wrap_paged_attention_mrope_v3(
      reinterpret_cast<RuntimeState *>(p), const_cast<float *>(m.q),
      const_cast<float *>(m.k_new), const_cast<void *>(d.v_new), d.k_pool, d.v_pool,
      const_cast<int32_t *>(d.cum), const_cast<int32_t *>(d.past_seqlens),
      const_cast<int32_t *>(d.block_table), const_cast<float *>(m.cos_cache),
      const_cast<float *>(m.sin_cache), const_cast<int64_t *>(m.position_ids), d.o,
      key_output ? key_output : d.k_pool, value_output ? value_output : d.v_pool,
      d.num_heads, d.kv_num_heads, d.local_window_size, d.scale, d.tokens,
      int64_t(d.num_heads) * d.head_dim, d.batch, d.num_pages, d.page_size,
      d.head_dim, d.table_columns, m.max_position, m.rotary_dim,
      m.section_t, m.section_h, m.section_w, m.mrope_layout, m.rotary_scale);
  if (!rc) checked(hipStreamSynchronize(p->stream));
  return rc;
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
void utPagedRuntimeCheckCacheBindings(UtPagedRuntime *p, const hip_paged_attention_mrope_f16_desc &d, int expected) {
  verifyCacheOutputs(p, d.page, expected, [&](void *key, void *value, void *output, bool cold) {
    auto checked_desc = d;
    if (output) checked_desc.page.o = output;
    if (cold) checked_desc.page.scale = d.page.scale == 0.75f ? 0.875f : 0.75f;
    return utPagedMropeRuntimeCall(p, checked_desc, key, value);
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
