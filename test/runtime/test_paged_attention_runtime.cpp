/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Executes the real Page runtime wrapper against explicit CPU boundary stubs.
// Checks host validation, sticky errors and forwarding; never runs GPU math,
// an ONNX graph or a model. Native kernel correctness has separate HIP UTs.
#include "Kernels/hip/autotune/paged_attention/paged_attention_runtime_key.h"
#include "hip_custom_kernels.h"
#include "hipdnn_ep_runtime.h"
#include "op_profile.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
int failures = 0;
#define CHECK(c)                                                               \
  do {                                                                         \
    if (!(c)) {                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);        \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

struct Capture {
  int streamGets = 0, copies = 0, syncs = 0, queries = 0;
  int allocations = 0, launches = 0, prepares = 0;
  int compiledCalls = 0, compiledMropeCalls = 0;
  int mropeQueries = 0, mropeLaunches = 0, mropePrepares = 0;
  int hostErrors = 0, nativeReturn = 0, nativeStatus = 0;
  bool copyFails = false, lookupHit = true;
  std::string lookupKey;
  hip_paged_attention_f16_desc desc{};
  hip_paged_attention_mrope_f16_desc mrope{};
};
Capture cap;
int32_t sessionError = 0;
int stateToken = 0, streamToken = 0;
alignas(256) std::array<unsigned char, 512> scratch{};

struct Fixture {
  // Small sentinels suffice for host-only validation: the native boundary
  // records the descriptor without reading or computing tensor elements.
  std::array<uint16_t, 8> q{}, k{}, v{}, kp{}, vp{}, output{};
  std::array<int32_t, 3> cum{{0, 1, 2}}, metadata{{1, 1, 0}};
  std::array<int32_t, 2> past{{0, 0}}, table{{0, 1}};
  std::array<float, 8> mq{}, mk{}, cos{}, sin{};
  std::array<int64_t, 6> positions{{5, 2, 17, 11, 3, 0}};
  int64_t tokens = 2, outputTokens = 2, valuePageSize = 256;
  bool data = true, withMetadata = true;
  int64_t window = -1, doRotary = 0, dimension = 256;
  Fixture() {
    q.fill(0x1111);
    k.fill(0x2222);
    v.fill(0x3333);
    kp.fill(0x4444);
    vp.fill(0x5555);
    output.fill(0x6666);
  }
  RuntimeState *state() {
    return reinterpret_cast<RuntimeState *>(&stateToken);
  }

  int compiledCall() {
    return wrap_paged_attention(
        state(), q.data(), k.data(), v.data(), kp.data(), vp.data(), cum.data(),
        past.data(), table.data(), nullptr, nullptr, output.data(), kp.data(),
        vp.data(), 24, 4, doRotary, 0, window, 0.0625f, tokens, 24 * dimension,
        2, 2, 2, 256, dimension, 1);
  }

  bool unchanged() const {
    for (size_t i = 0; i < q.size(); ++i)
      if (q[i] != 0x1111 || k[i] != 0x2222 || v[i] != 0x3333 ||
          kp[i] != 0x4444 || vp[i] != 0x5555 || output[i] != 0x6666)
        return false;
    return true;
  }
};

void reset() {
  cap = Capture{};
  sessionError = 0;
  scratch.fill(0);
}

} // namespace

extern "C" void *hipdnn_ep_state_get_stream(RuntimeState *) {
  ++cap.streamGets;
  return &streamToken;
}
extern "C" void *hipdnn_ep_state_get_error_flag_device_ptr(RuntimeState *) {
  return &sessionError;
}
extern "C" int hipdnn_ep_state_set_error_flag(RuntimeState *, int code) {
  ++cap.hostErrors;
  sessionError = code;
  return 0;
}
extern "C" int hipdnn_ep_state_ensure_paged_attention_scratch(RuntimeState *,
                                                              size_t) {
  ++cap.allocations;
  return 0;
}
extern "C" void *hipdnn_ep_state_get_paged_attention_scratch(RuntimeState *) {
  return scratch.data();
}

extern "C" void *hipdnn_ep_state_get_op_profile(RuntimeState *) {
  return nullptr;
}
extern "C" int hipdnn_ep_roctx_enabled() { return 0; }
extern "C" int hipdnn_ep_roctx_range_push(const char *) { return -1; }
extern "C" void hipdnn_ep_roctx_range_pop() {}
extern "C" hipError_t hipEventRecord(hipEvent_t, hipStream_t) {
  return hipSuccess;
}
extern "C" hipError_t hipMemcpyAsync(void *dst, const void *src, size_t n, int,
                                     hipStream_t) {
  ++cap.copies;
  if (cap.copyFails)
    return 1;
  std::memcpy(dst, src, n);
  return hipSuccess;
}
extern "C" hipError_t hipStreamSynchronize(hipStream_t) {
  ++cap.syncs;
  return hipSuccess;
}
void op_profile_ensure_epoch(OpProfileState *, hipStream_t) {}
int op_profile_acquire_marker(OpProfileState *) { return 0; }
hipEvent_t op_profile_get_marker_event(OpProfileState *, int) {
  return nullptr;
}
bool op_profile_is_active(OpProfileState *) { return false; }
void op_profile_add_pending(OpProfileState *, const std::string &,
                            const std::string &, int, double, int64_t, double) {
}
extern "C" void *hipdnn_ep_state_get_paged_attention_info_host(RuntimeState *) {
  static hip_paged_attention_runtime_info info{};
  return &info;
}
extern "C" void *
hipdnn_ep_state_get_paged_attention_info_device(RuntimeState *state) {
  return hipdnn_ep_state_get_paged_attention_info_host(state);
}
extern "C" size_t hip_paged_attention_scratch_bytes(int64_t, int64_t, int64_t,
                                                    int64_t, int64_t, int64_t,
                                                    int64_t) {
  return scratch.size();
}
extern "C" int hip_paged_attention_latch_status(void *, int32_t *status,
                                                int code) {
  if (!*status)
    *status = code;
  ++cap.hostErrors;
  return 0;
}
extern "C" int hip_paged_attention_f16_runtime(
    void *, const hip_paged_attention_f16_desc *desc, void *, size_t,
    hip_paged_attention_runtime_info *, hip_paged_attention_runtime_info *,
    int32_t *status, const void *key_source, const void *value_source) {
  ++cap.compiledCalls;
  cap.desc = *desc;
  if (*status)
    return *status;
  if (cap.nativeStatus)
    *status = cap.nativeStatus;
  const size_t bytes = size_t(desc->num_pages) * desc->page_size *
                       desc->kv_num_heads * desc->head_dim * 2;
  const int copied = hip_paged_attention_copy_cache_checked(
      nullptr, key_source, value_source, desc->k_pool, desc->v_pool, bytes,
      status);
  return copied ? copied : cap.nativeReturn;
}
extern "C" int hip_paged_attention_copy_cache_checked(
    void *, const void *key, const void *value, void *key_out, void *value_out,
    size_t bytes, int32_t *status) {
  if (*status)
    return 0;
  if (key != key_out) {
    ++cap.copies;
    std::memcpy(key_out, key, bytes);
  }
  if (value != value_out) {
    ++cap.copies;
    std::memcpy(value_out, value, bytes);
  }
  return 0;
}
extern "C" int hip_paged_attention_mrope_f16_runtime_workspace_size(
    const hip_paged_attention_mrope_f16_desc *, size_t *bytes) {
  ++cap.mropeQueries;
  *bytes = scratch.size();
  return 0;
}
extern "C" int hip_paged_attention_mrope_f16_runtime(
    void *, const hip_paged_attention_mrope_f16_desc *desc, void *, size_t,
    hip_paged_attention_runtime_info *, hip_paged_attention_runtime_info *,
    int32_t *status, const void *key_source, const void *value_source) {
  ++cap.compiledMropeCalls;
  cap.mrope = *desc;
  if (*status)
    return *status;
  if (cap.nativeStatus)
    *status = cap.nativeStatus;
  const auto &d = desc->page;
  const size_t bytes =
      size_t(d.num_pages) * d.page_size * d.kv_num_heads * d.head_dim * 2;
  const int copied = hip_paged_attention_copy_cache_checked(
      nullptr, key_source, value_source, d.k_pool, d.v_pool, bytes, status);
  return copied ? copied : cap.nativeReturn;
}
static void testCompiledMropeBoundary() {
  for (int64_t window : {-1, 0, 8})
    for (int64_t layout : {0, 1}) {
      reset();
      Fixture f;
      auto call = [&](int64_t section_h) {
        return wrap_paged_attention_mrope_v3(
            f.state(), f.mq.data(), f.mk.data(), f.v.data(), f.kp.data(),
            f.vp.data(), f.cum.data(), f.past.data(), f.table.data(),
            f.cos.data(), f.sin.data(), f.positions.data(), f.output.data(),
            f.kp.data(), f.vp.data(), 24, 4, window, 0.0625f, 2, 24 * 128, 2, 2,
            256, 128, 1, 32, 64, 11, section_h, 10, layout, 0.5f);
      };
      CHECK(call(11) == 0);
      CHECK(cap.compiledMropeCalls == 1 && cap.syncs == 0 && cap.copies == 0);
      CHECK(cap.mrope.q == f.mq.data() &&
            cap.mrope.position_ids == f.positions.data());
      CHECK(cap.mrope.page.local_window_size == window &&
            cap.mrope.mrope_layout == layout);
      CHECK(cap.mrope.rotary_dim == 64 && cap.mrope.rotary_scale == 0.5f);
      CHECK(f.unchanged());
      reset();
      CHECK(call(12) == HIP_PAGED_ATTENTION_INVALID_ARGUMENT);
      CHECK(cap.compiledMropeCalls == 0 &&
            sessionError == HIP_PAGED_ATTENTION_INVALID_ARGUMENT);
      reset();
      sessionError = 81;
      CHECK(call(11) == 81);
      CHECK(sessionError == 81 && f.unchanged());
    }
}
static void testCompiledPageBoundary() {
  reset();
  Fixture f;
  CHECK(f.compiledCall() == 0);
  CHECK(cap.compiledCalls == 1 && cap.desc.q == f.q.data());
  CHECK(cap.desc.k_pool == f.kp.data() && cap.desc.cum == f.cum.data());
  CHECK(sessionError == 0 && f.unchanged());
  reset();
  f.doRotary = 1;
  CHECK(f.compiledCall() == HIP_PAGED_ATTENTION_UNSUPPORTED);
  CHECK(cap.compiledCalls == 0 &&
        sessionError == HIP_PAGED_ATTENTION_UNSUPPORTED);
  CHECK(f.unchanged());
  reset();
  f.doRotary = 0;
  f.dimension = 128;
  f.window = 8;
  CHECK(f.compiledCall() == 0);
  CHECK(cap.compiledCalls == 1 && cap.desc.local_window_size == 8);
  reset();
  sessionError = 71;
  CHECK(f.compiledCall() == 71);
  CHECK(sessionError == 71 && f.unchanged());
  reset();
  cap.nativeStatus = HIP_PAGED_ATTENTION_BAD_PAGE;
  CHECK(f.compiledCall() ==
        0); // Submission, not a fabricated synchronous GPU verdict.
  CHECK(sessionError == HIP_PAGED_ATTENTION_BAD_PAGE && f.unchanged());
}
static void testCompiledCacheOutputBinding() {
  reset();
  std::array<uint16_t, 64> q{}, k{}, v{}, kp{}, vp{}, output{}, ko{}, vo{};
  kp.fill(7);
  vp.fill(9);
  std::array<int32_t, 2> cum{{0, 1}};
  std::array<int32_t, 1> past{{0}}, table{{0}};
  RuntimeState *state = reinterpret_cast<RuntimeState *>(&stateToken);
  CHECK(wrap_paged_attention(state, q.data(), k.data(), v.data(), kp.data(),
                             vp.data(), cum.data(), past.data(), table.data(),
                             nullptr, nullptr, output.data(), ko.data(),
                             vo.data(), 1, 1, 0, 0, -1, 0, 1, 64, 2, 1, 1, 1,
                             64, 1) == 0);
  CHECK(ko == kp && vo == vp && cap.desc.k_pool == ko.data() &&
        cap.desc.v_pool == vo.data());
  for (int prior : {0, 71}) {
    reset();
    sessionError = prior;
    cap.nativeStatus = HIP_PAGED_ATTENTION_BAD_PAGE;
    ko.fill(17);
    vo.fill(19);
    const auto old_ko = ko, old_vo = vo;
    CHECK(wrap_paged_attention(state, q.data(), k.data(), v.data(), kp.data(),
                               vp.data(), cum.data(), past.data(), table.data(),
                               nullptr, nullptr, output.data(), ko.data(),
                               vo.data(), 1, 1, 0, 0, -1, 0, 1, 64, 2, 1, 1, 1,
                               64, 1) == (prior ? prior : 0));
    CHECK(ko == old_ko && vo == old_vo && cap.copies == 0);
    CHECK(sessionError == (prior ? prior : HIP_PAGED_ATTENTION_BAD_PAGE));
  }
  reset();
  CHECK(wrap_paged_attention(state, q.data(), k.data(), v.data(), kp.data(),
                             vp.data(), cum.data(), past.data(), table.data(),
                             nullptr, nullptr, output.data(), kp.data() + 1,
                             vo.data(), 1, 1, 0, 0, -1, 0, 1, 64, 2, 1, 1, 1,
                             64, 1) != 0);
  CHECK(cap.compiledCalls == 0 && kp[0] == 7 && vp[0] == 9 &&
        sessionError != 0);
}
static void testRuntimeLutKey() {
  hip_paged_attention_f16_desc d{};
  d.phase = HIP_PAGED_ATTENTION_PREFILL;
  d.batch = 3;
  d.tokens = 20;
  d.num_heads = 6;
  d.kv_num_heads = 1;
  d.num_pages = 64;
  d.page_size = 17;
  d.table_columns = 8;
  d.local_window_size = -1;
  hip_paged_attention_runtime_info info{0, 17, 35, 19};
  char key[768], explicit_key[768];
  const int dimensions[] = {64, 96, 128, 256};
  const char *scales[] = {"0.125", "0.102062", "0.0883883", "0.0625"};
  for (int i = 0; i < 4; ++i) {
    d.head_dim = dimensions[i];
    d.scale = 0;
    CHECK(
        hipdnn_ep::pagedRuntimeKey(key, sizeof(key), d, info, nullptr, false));
    CHECK(std::string(key).find(std::string("_scale") + scales[i] + "_") !=
          std::string::npos);
    d.scale = 1.0f / std::sqrt(float(d.head_dim));
    CHECK(hipdnn_ep::pagedRuntimeKey(explicit_key, sizeof(explicit_key), d,
                                     info, nullptr, false));
    CHECK(std::strcmp(key, explicit_key) == 0);
  }
  d.head_dim = 128;
  d.scale = 0;
  hip_paged_attention_mrope_f16_desc m{};
  m.rotary_dim = 64;
  m.section_t = 11;
  m.section_h = 11;
  m.section_w = 10;
  m.mrope_layout = 1;
  m.rotary_scale = 0.5f;
  m.max_position = 4096;
  CHECK(hipdnn_ep::pagedRuntimeKey(key, sizeof(key), d, info, &m, false));
  CHECK(std::strcmp(
            key,
            "prefill_model_b3_t20_h6_g1_d128_p64_s17_cols8_qbound0_kvbound0_"
            "lower0_maxq17_maxkv35_window-1_rotary0_scale0.0883883_maxpos0_"
            "modelookup_mrope_r64_t11_h11_w10_layout1_scale0.5_rows4096") == 0);
  CHECK(!hipdnn_ep::pagedRuntimeKey(key, 8, d, info, &m, false));
}
int main() {
  testRuntimeLutKey();
  testCompiledPageBoundary();
  testCompiledMropeBoundary();
  testCompiledCacheOutputBinding();
  if (failures)
    return 1;
  std::puts(
      "Page runtime CPU contract: ALL PASS (compiled boundary; no GPU math)");
  return 0;
}
extern "C" const char *hip_paged_attention_runtime_last_key() {
  return nullptr;
}
