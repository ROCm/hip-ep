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

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>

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
  int compiledCalls = 0;
  int hostErrors = 0, nativeReturn = 0, nativeStatus = 0;
  bool latchFails = false;
  bool copyFails = false, lookupHit = true;
  std::string lookupKey;
  hip_paged_attention_f16_desc desc{};
};
Capture cap;
int32_t sessionError = 0;
int stateToken = 0, streamToken = 0;
alignas(256) std::array<unsigned char, 512> scratch{};

struct Fixture {
  // Small sentinels suffice for host-only validation: the native boundary
  // records the descriptor without reading or computing tensor elements.
  std::array<uint16_t, 8> q{}, k{}, v{}, output{};
  std::array<uint16_t, 2 * 4 * 256> kp{}, vp{};
  std::array<int32_t, 3> cum{{0, 1, 2}}, metadata{{1, 1, 0}};
  std::array<int32_t, 2> past{{0, 0}}, table{{0, 1}};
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
    return wrap_paged_attention_generic(
        state(), q.data(), k.data(), v.data(), kp.data(), vp.data(), cum.data(),
        past.data(), table.data(), nullptr, nullptr, output.data(), kp.data(),
        vp.data(), 24, 4, doRotary, 0, window, 0.0625f, tokens, 24 * dimension,
        2, 2, 2, 1, dimension, 1);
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
extern "C" void hipdnn_ep_state_record_execution_status(RuntimeState *, int) {}
extern "C" int hipdnn_ep_state_ensure_paged_attention_scratch(RuntimeState *,
                                                              size_t) {
  ++cap.allocations;
  return 0;
}
extern "C" void *hipdnn_ep_state_get_paged_attention_scratch(RuntimeState *) {
  return scratch.data();
}
extern "C" void *hipdnn_ep_state_reserve_paged_attention_scratch(RuntimeState *,
                                                                 size_t) {
  ++cap.allocations;
  return nullptr;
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
extern "C" hipError_t hipMemsetAsync(void *dst, int value, size_t bytes,
                                     hipStream_t) {
  std::memset(dst, value, bytes);
  return hipSuccess;
}
extern "C" const char *hipGetErrorString(hipError_t) {
  return "stub HIP error";
}

extern "C" int wrap_hipblasLtMatmul(RuntimeState *, int, const void *,
                                    const void *, void *, int64_t, int64_t,
                                    int64_t, int64_t, int64_t, int64_t, int64_t,
                                    int64_t) {
  std::abort();
}
extern "C" int hip_paged_attention_separate(void *, const void *, const void *,
                                            const void *, void *, void *,
                                            const int32_t *, const int32_t *,
                                            const int32_t *, void *, int64_t,
                                            int64_t, int64_t, int64_t, int64_t,
                                            int64_t, int64_t, float, void *,
                                            int64_t, void *) {
  std::abort();
}
extern "C" int
hip_paged_attention_fp16(void *stream, const void *, void *key, void *value,
                         const int32_t *, const int32_t *, const int32_t *,
                         const void *, const void *, void *, int64_t, int64_t,
                         int64_t, int64_t blocks, int64_t pageSize, int64_t,
                         int64_t kvHeads, int64_t, float, void *status,
                         const void *keySource, const void *valueSource) {
  ++cap.launches;
  return hip_paged_attention_copy_cache_checked(
      stream, keySource, valueSource, key, value,
      size_t(blocks) * pageSize * kvHeads * 64 * sizeof(uint16_t),
      static_cast<int32_t *>(status));
}
extern "C" int hip_paged_attention_bf16_strided(
    void *, const void *, const void *, const void *, void *, void *,
    const int32_t *, const int32_t *, const int32_t *, const void *,
    const void *, const void *, const void *, void *, void *, int, int, int,
    int, int, int, int, int, int, int, int, float, float, void *) {
  std::abort();
}
extern "C" int hip_paged_int8_append(void *, const float *, const float *,
                                     int8_t *, int8_t *, const int32_t *,
                                     const int32_t *, const int32_t *,
                                     const float *, const float *, int, int,
                                     int, int, int, int, int *, int) {
  std::abort();
}
extern "C" int hip_paged_int8_decode(void *, const float *, const int8_t *,
                                     const int8_t *, const int32_t *,
                                     const int32_t *, const int32_t *,
                                     const float *, const float *, float *,
                                     float *, int, int, int, float, const int *,
                                     int, int *) {
  std::abort();
}
extern "C" int hip_paged_int8_pack_query(void *, const float *, float *, int,
                                         int, int, int *) {
  std::abort();
}
extern "C" int hip_paged_int8_pack_cache(void *, const int8_t *, const int8_t *,
                                         const int32_t *, const float *,
                                         const float *, float *, float *, int,
                                         int, int, int, int *, int) {
  std::abort();
}
extern "C" int hip_paged_int8_softmax(void *, float *, float *, int, int, int,
                                      int, int, int, float, int *) {
  std::abort();
}
extern "C" int hip_paged_int8_merge(void *, const float *, float *,
                                    const float *, float *, int, int, int, int,
                                    int, int *) {
  std::abort();
}
void op_profile_ensure_epoch(OpProfileState *, hipStream_t) {}
int op_profile_acquire_marker(OpProfileState *) { return 0; }
hipEvent_t op_profile_get_marker_event(OpProfileState *, int) {
  return nullptr;
}
bool op_profile_is_active(OpProfileState *) { return false; }
void op_profile_add_pending(OpProfileState *, const std::string &,
                            const std::string &, int, double, int64_t, double,
                            int) {}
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
  if (cap.latchFails)
    return HIP_PAGED_ATTENTION_HIP_ERROR;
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
  cap.latchFails = true;
  CHECK(f.compiledCall() == HIPDNN_EP_ERR_DEVICE_EXECUTION_FAILED);
  CHECK(cap.compiledCalls == 0 && sessionError == 0 && f.unchanged());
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
  CHECK(wrap_paged_attention_generic(
            state, q.data(), k.data(), v.data(), kp.data(), vp.data(),
            cum.data(), past.data(), table.data(), nullptr, nullptr,
            output.data(), ko.data(), vo.data(), 1, 1, 0, 0, -1, 0, 1, 64, 2, 1,
            1, 1, 64, 1) == 0);
  CHECK(ko == kp && vo == vp && cap.desc.k_pool == ko.data() &&
        cap.desc.v_pool == vo.data());
  for (int prior : {0, 71}) {
    reset();
    sessionError = prior;
    cap.nativeStatus = HIP_PAGED_ATTENTION_BAD_PAGE;
    ko.fill(17);
    vo.fill(19);
    const auto old_ko = ko, old_vo = vo;
    CHECK(wrap_paged_attention_generic(
              state, q.data(), k.data(), v.data(), kp.data(), vp.data(),
              cum.data(), past.data(), table.data(), nullptr, nullptr,
              output.data(), ko.data(), vo.data(), 1, 1, 0, 0, -1, 0, 1, 64, 2,
              1, 1, 1, 64, 1) == (prior ? prior : 0));
    CHECK(ko == old_ko && vo == old_vo && cap.copies == 0);
    CHECK(sessionError == (prior ? prior : HIP_PAGED_ATTENTION_BAD_PAGE));
  }
  reset();
  CHECK(wrap_paged_attention_generic(
            state, q.data(), k.data(), v.data(), kp.data(), vp.data(),
            cum.data(), past.data(), table.data(), nullptr, nullptr,
            output.data(), kp.data() + 1, vo.data(), 1, 1, 0, 0, -1, 0, 1, 64,
            2, 1, 1, 1, 64, 1) != 0);
  CHECK(cap.compiledCalls == 0 && kp[0] == 7 && vp[0] == 9 &&
        sessionError != 0);
  for (bool overlapOutput : {false, true}) {
    reset();
    std::array<uint16_t, 128> cache{};
    auto *value = overlapOutput ? vp.data() : cache.data() + 1;
    auto *keyOut = overlapOutput ? vp.data() + 1 : ko.data();
    CHECK(wrap_paged_attention_generic(
              state, q.data(), k.data(), v.data(), cache.data(), value,
              cum.data(), past.data(), table.data(), nullptr, nullptr,
              output.data(), keyOut, vo.data(), 1, 1, 0, 0, -1, 0, 1, 64, 2, 1,
              1, 1, 64, 1) == HIP_PAGED_ATTENTION_INVALID_ARGUMENT);
    CHECK(cap.allocations == 0 && cap.compiledCalls == 0 && cap.copies == 0);
  }
}
static void testPackedCacheOutputBinding() {
  reset();
  Fixture fixture;
  std::array<uint16_t, 16 * 64> key{}, value{}, keyOut{}, valueOut{};
  key.fill(7);
  value.fill(9);
  auto call = [&](void *destination) {
    return wrap_paged_attention(
        fixture.state(), fixture.q.data(), key.data(), value.data(),
        fixture.cum.data(), fixture.past.data(), fixture.table.data(),
        fixture.k.data(), fixture.v.data(), fixture.output.data(), destination,
        valueOut.data(), 2, 2, 1, 1, 16, 1, 1, 16, 3, 2, 1, 16, 16, 0);
  };
  CHECK(call(keyOut.data()) == 0);
  CHECK(cap.launches == 1 && cap.copies == 2 && keyOut == key &&
        valueOut == value);
  reset();
  CHECK(call(value.data() + 1) != 0);
  CHECK(cap.launches == 0 && cap.copies == 0 && value[0] == 9);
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
  char capacityKey[768];
  CHECK(hipdnn_ep::pagedRuntimeCapacityKey(capacityKey, sizeof(capacityKey), d,
                                           nullptr, false));
  CHECK(std::string(capacityKey).find("_qupper") != std::string::npos);
  CHECK(std::string(capacityKey).find("_kvlimit") != std::string::npos);
  CHECK(std::string(capacityKey).find("_maxkv") == std::string::npos);
  CHECK(std::string(capacityKey).find("_maxq") == std::string::npos);
}
// Online-tuning reuse classes for CI-shaped growing contexts: chunk-512
// prefill then 127 single-token decode steps (Qwen3.8-27B Page geometry and
// CI runner pools). Exact keys are one per call and overflow the 256-entry
// runtime cache at 64K; tuning classes must stay few, separate decode from
// prefill, and never alias an exact LUT key.
static void testRuntimeTuningClassKey() {
  struct Run {
    int prompt, pool;
  };
  const Run runs[] = {
      {2388, 21}, {18397, 84}, {34917, 150}, {67957, 282}, {262144, 1025}};
  for (const auto &run : runs) {
    std::set<std::string> exact, classes, decode_classes;
    auto add = [&](int queries, int post) {
      hip_paged_attention_f16_desc d{};
      d.phase = queries <= 1 ? HIP_PAGED_ATTENTION_DECODE
                             : HIP_PAGED_ATTENTION_PREFILL;
      d.batch = 1;
      d.tokens = queries;
      d.num_heads = 24;
      d.kv_num_heads = 4;
      d.head_dim = 256;
      d.num_pages = run.pool;
      d.page_size = 256;
      d.table_columns = run.pool;
      d.local_window_size = -1;
      const hip_paged_attention_runtime_info info{0, queries, post, post};
      char key[768], tuning[768];
      CHECK(hipdnn_ep::pagedRuntimeKey(key, sizeof(key), d, info, nullptr,
                                       false));
      CHECK(hipdnn_ep::pagedRuntimeTuningKey(tuning, sizeof(tuning), d, info,
                                             nullptr, false));
      CHECK(std::strstr(tuning, "_kvclass") && !std::strstr(tuning, "_maxkv"));
      exact.insert(key);
      classes.insert(tuning);
      if (queries <= 1)
        decode_classes.insert(tuning);
    };
    for (int start = 0; start < run.prompt; start += 512)
      add(std::min(512, run.prompt - start), std::min(run.prompt, start + 512));
    for (int step = 1; step <= 127; ++step)
      add(1, run.prompt + step);
    for (const auto &k : classes)
      CHECK(!exact.count(k));
    CHECK(decode_classes.size() <= 2);
    CHECK(classes.size() <=
          size_t(hipdnn_ep::pagedRuntimeKvClass(run.prompt + 127)) + 4);
    CHECK(classes.size() < 256);
    if (run.prompt >= 67957)
      CHECK(exact.size() > 256);
  }
  CHECK(hipdnn_ep::pagedRuntimeKvClass(1) == 0);
  CHECK(hipdnn_ep::pagedRuntimeKvClass(65536) == 16);
  CHECK(hipdnn_ep::pagedRuntimeKvClass(65537) == 17);
  CHECK(hipdnn_ep::pagedRuntimeKvClass(131072) == 17);
  CHECK(hipdnn_ep::pagedRuntimeKvClass(INT32_MAX) == 31);
  // Every non-length descriptor field still separates tuning classes.
  hip_paged_attention_f16_desc base{};
  base.phase = HIP_PAGED_ATTENTION_PREFILL;
  base.batch = 2;
  base.tokens = 512;
  base.num_heads = 24;
  base.kv_num_heads = 4;
  base.head_dim = 256;
  base.num_pages = 282;
  base.page_size = 256;
  base.table_columns = 141;
  base.local_window_size = -1;
  const hip_paged_attention_runtime_info info{0, 512, 40000, 30000};
  char reference[768], other[768];
  CHECK(hipdnn_ep::pagedRuntimeTuningKey(reference, sizeof(reference), base,
                                         info, nullptr, false));
  auto differs = [&](hip_paged_attention_f16_desc d,
                     hip_paged_attention_runtime_info i,
                     const hip_paged_attention_mrope_f16_desc *m, bool online) {
    CHECK(hipdnn_ep::pagedRuntimeTuningKey(other, sizeof(other), d, i, m,
                                           online));
    return std::strcmp(reference, other) != 0;
  };
  auto mutate = [&](auto change) {
    auto d = base;
    change(d);
    return differs(d, info, nullptr, false);
  };
  CHECK(mutate([](auto &d) { d.phase = HIP_PAGED_ATTENTION_DECODE; }));
  CHECK(mutate([](auto &d) { d.batch = 3; }));
  CHECK(mutate([](auto &d) { d.tokens = 373; }));
  CHECK(mutate([](auto &d) { d.num_heads = 32; }));
  CHECK(mutate([](auto &d) { d.kv_num_heads = 8; }));
  CHECK(mutate([](auto &d) { d.head_dim = 128; }));
  CHECK(mutate([](auto &d) { d.num_pages = 283; }));
  CHECK(mutate([](auto &d) { d.page_size = 128; }));
  CHECK(mutate([](auto &d) { d.table_columns = 142; }));
  CHECK(mutate([](auto &d) { d.local_window_size = 4096; }));
  CHECK(mutate([](auto &d) { d.scale = 0.5f; }));
  CHECK(differs(base, info, nullptr, true));
  hip_paged_attention_runtime_info shorter = info;
  shorter.max_queries = 256;
  CHECK(differs(base, shorter, nullptr, false));
  shorter = info;
  shorter.max_kv = 65537;
  CHECK(differs(base, shorter, nullptr, false));
  shorter = info;
  shorter.max_kv = 32769;
  shorter.min_kv = 1;
  CHECK(!differs(base, shorter, nullptr, false));
  hip_paged_attention_mrope_f16_desc m{};
  m.rotary_dim = 64;
  m.section_t = 11;
  m.section_h = 11;
  m.section_w = 10;
  m.mrope_layout = 1;
  m.rotary_scale = 0.5f;
  m.max_position = 4096;
  CHECK(differs(base, info, &m, false));
  CHECK(std::strstr(other, "_mrope_r64_t11_h11_w10_layout1_scale0.5_rows4096"));
}
void testGenericRuntimeCacheCapacity() {
  hip_paged_attention_f16_desc d{};
  d.phase = HIP_PAGED_ATTENTION_DECODE;
  d.batch = 1;
  d.tokens = 1;
  d.num_heads = 8;
  d.kv_num_heads = 2;
  d.head_dim = 80; // Generic compatibility geometry.
  d.num_pages = 4096;
  d.page_size = 32;
  d.table_columns = 4096;
  d.local_window_size = -1;
  constexpr size_t limit = 256;
  std::map<std::string, int> cache;
  std::set<std::string> observed;
  char key[768];
  for (int length = 1; length <= 1024; ++length) {
    const hip_paged_attention_runtime_info info{0, 1, length, length};
    CHECK(
        hipdnn_ep::pagedRuntimeKey(key, sizeof(key), d, info, nullptr, false));
    observed.insert(key);
    auto entry =
        hipdnn_ep::detail::pagedRuntimeCacheEntry<limit>(cache, key, length);
    CHECK(entry->second == length);
    CHECK(cache.size() <= limit);
  }
  CHECK(observed.size() == 1024);
  CHECK(cache.size() == limit);
  const auto snapshot = cache;
  for (int hit = 0; hit < 8; ++hit) {
    auto entry =
        hipdnn_ep::detail::pagedRuntimeCacheEntry<limit>(cache, key, -1);
    CHECK(entry->second == 1024);
    CHECK(cache == snapshot); // A hit must neither evict nor replace a value.
  }
  std::map<std::string, int> singleton;
  hipdnn_ep::detail::pagedRuntimeCacheEntry<1>(singleton, "a", 1);
  hipdnn_ep::detail::pagedRuntimeCacheEntry<1>(singleton, "b", 2);
  CHECK(singleton.size() == 1 && singleton.count("b") == 1);
}

int main() {
  testGenericRuntimeCacheCapacity();
  testRuntimeLutKey();
  testRuntimeTuningClassKey();
  testCompiledPageBoundary();
  testCompiledCacheOutputBinding();
  testPackedCacheOutputBinding();
  if (failures)
    return 1;
  std::puts(
      "Page runtime CPU contract: ALL PASS (compiled boundary; no GPU math)");
  return 0;
}
extern "C" const char *hip_paged_attention_runtime_last_key() {
  return nullptr;
}
