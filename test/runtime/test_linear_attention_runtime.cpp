/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runs the real wrap_linear_attention against CPU stand-ins for its kernels and
// for the KV mirror hook. Every execution path must publish the recurrent state
// exactly once, after all batch rows and token blocks are final, and must not
// publish it when a kernel fails. Checks routing, not GPU arithmetic.
#include "hip_custom_kernels.h"
#include "hipdnn_ep_runtime.h"
#include "op_profile.h"
#include "real/kv_mirror.h"
#include "runtime_state_internal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
int failures = 0;
#define CHECK(c)                                                               \
  do {                                                                         \
    if (!(c)) {                                                                \
      std::fprintf(stderr, "FAIL %s:%d [%s]: %s\n", __FILE__, __LINE__,        \
                   current, #c);                                               \
      ++failures;                                                              \
    }                                                                          \
  } while (0)
const char *current = "";

constexpr int64_t kHeads = 2, kDk = 2, kDv = 2;
constexpr int64_t kRowState = kHeads * kDk * kDv;
constexpr int64_t kGatedDelta = 3;
constexpr float kPast = 5.0f;
// Above the burst limit, and three blocks of the mixed-type fallback.
constexpr int64_t kLongPrompt = 2100;

// The stand-in recurrence adds one to every state element per token, so a
// finished state is past + seq_len in every batch row.
struct Fake {
  int burst_result = 0;
  int fail_prefill_at = 0; // 1-based call that fails; 0 = none
  int bursts = 0;
  int prefills = 0;
  int published = 0;
  const void *published_ptr = nullptr; // first publication
  std::vector<float> published_state;  // its contents at that moment
};
Fake fake;
size_t state_elems = 0;
int stream_token = 0, blas_token = 0;

void advance_state(const void *past, void *present, int64_t batch,
                   int64_t tokens) {
  const auto *in = static_cast<const float *>(past);
  auto *out = static_cast<float *>(present);
  for (int64_t i = 0; i < batch * kRowState; ++i)
    out[i] = (in ? in[i] : 0.0f) + static_cast<float>(tokens);
}

struct Case {
  const char *name;
  int64_t io_type;
  bool gated;
  int64_t batch;
  int64_t seq_len;
};

struct Outcome {
  int status;
  bool published_whole_state; // the hook got the base of present_state
};

Outcome run(const Case &c) {
  current = c.name;
  state_elems = static_cast<size_t>(c.batch * kRowState);
  const size_t tokens = static_cast<size_t>(c.batch * c.seq_len);
  // Sized for fp32, which also covers the 16-bit types.
  std::vector<float> query(tokens * kHeads * kDk), key(tokens * kHeads * kDk),
      value(tokens * kHeads * kDv), output(tokens * kHeads * kDv),
      decay(tokens * kHeads), beta(tokens * kHeads);
  std::vector<float> past(state_elems, kPast), present(state_elems, -1.0f);
  const float gate[kHeads] = {1.0f, 1.0f};

  auto *state = new RuntimeState();
  const int status = wrap_linear_attention(
      state, query.data(), key.data(), value.data(), past.data(), decay.data(),
      beta.data(), output.data(), present.data(), kHeads, kHeads, kHeads,
      /*decay_per_key_dim=*/0, /*beta_per_head=*/1, /*scale=*/0.0f,
      /*chunk_size=*/0, kGatedDelta, c.batch, c.seq_len, kDk, kDv, c.io_type,
      HIPDNN_EP_DATATYPE_FLOAT, c.gated ? gate : nullptr,
      c.gated ? gate : nullptr, /*beta_sigmoid=*/c.gated ? 1 : 0);
  std::free(state->la_mixed_scratch);
  std::free(state->la_gate_scratch);
  delete state;
  return {status, fake.published_ptr == present.data()};
}

void testPublishesFinalStateOnce(const Case &c) {
  fake = Fake{};
  const Outcome r = run(c);
  CHECK(r.status == 0);
  CHECK(fake.published == 1);
  CHECK(r.published_whole_state);
  const float want = kPast + static_cast<float>(c.seq_len);
  bool final_everywhere = fake.published_state.size() == state_elems;
  for (float v : fake.published_state)
    final_everywhere = final_everywhere && v == want;
  CHECK(final_everywhere);
  // The case took the path it names.
  const bool is_burst = c.seq_len <= 16;
  CHECK((fake.bursts == 1) == is_burst);
  CHECK((fake.prefills > 0) == !is_burst);
}

void testFailureIsNotPublished(const Case &c, int burst_result,
                               int fail_prefill_at) {
  fake = Fake{};
  fake.burst_result = burst_result;
  fake.fail_prefill_at = fail_prefill_at;
  CHECK(run(c).status != 0);
  CHECK(fake.published == 0);
}
} // namespace

// KV mirror hook: records what a successful layer publishes.
int hipdnn_ep_kv_mirror_after_layer(RuntimeState *, int status,
                                    const void *first, const void *) {
  if (status)
    return status;
  if (++fake.published == 1) {
    const auto *p = static_cast<const float *>(first);
    fake.published_ptr = first;
    fake.published_state.assign(p, p + state_elems);
  }
  return 0;
}

// Kernels.
int hip_linear_attention_burst(void *, const void *, const void *, const void *,
                               const void *, const void *, const void *past,
                               void *present, void *, int64_t batch,
                               int64_t seq_len, int64_t, int64_t, int64_t,
                               int64_t, int64_t, float, int64_t, int64_t,
                               int64_t, int64_t, int64_t, const float *,
                               const float *, int64_t) {
  ++fake.bursts;
  if (fake.burst_result == 0)
    advance_state(past, present, batch, seq_len);
  return fake.burst_result;
}
int hip_linear_attention_prefill_chunked(void *, const void *, const void *,
                                         const void *, const void *,
                                         const void *, void *state, void *,
                                         int64_t batch, int64_t seq_len,
                                         int64_t, int64_t, int64_t, int64_t,
                                         int64_t, float, int64_t, int64_t,
                                         int64_t, int64_t, void *, size_t) {
  if (++fake.prefills == fake.fail_prefill_at)
    return -1;
  advance_state(state, state, batch, seq_len);
  return 0;
}
size_t hip_linear_attention_prefill_scratch_bytes(int, int, int, int, int,
                                                  int64_t) {
  return 0;
}
int hip_linear_attention_decode(void *, const void *, const void *,
                                const void *, const void *, const void *,
                                void *, void *, int64_t, int64_t, int64_t,
                                int64_t, int64_t, int64_t, int64_t, float,
                                int64_t, int64_t, int64_t, int64_t) {
  return -1; // No case takes the per-token loop.
}
int hip_linear_attention_gate_prep(void *, const void *, const float *,
                                   const float *, float *, int64_t, int64_t,
                                   const void *, void *, int64_t, int64_t) {
  return 0;
}
int hip_strided_copy(void *, void *dst, const void *src, int64_t elem_size, int,
                     const int64_t *, const int64_t *, const int64_t *,
                     int64_t row_elems, int64_t outer_total) {
  std::memcpy(dst, src,
              static_cast<size_t>(row_elems * outer_total * elem_size));
  return 0;
}
int wrap_cast(RuntimeState *, void *, void *, int64_t, int64_t, int64_t) {
  return 0;
}

// Runtime state and HIP.
void *hipdnn_ep_state_get_stream(RuntimeState *) { return &stream_token; }
void *hipdnn_ep_state_get_hipblas_handle(RuntimeState *) { return &blas_token; }
int hipdnn_ep_state_ensure_la_scratch(RuntimeState *, size_t) { return 0; }
void *hipdnn_ep_state_get_la_scratch(RuntimeState *) { return nullptr; }
hipError_t hipdnn_ep_state_device_alloc(RuntimeState *, void **ptr,
                                        size_t size) {
  *ptr = std::malloc(size);
  return *ptr ? hipSuccess : hipErrorOutOfMemory;
}
hipError_t hipdnn_ep_state_device_free(RuntimeState *, void *ptr) {
  std::free(ptr);
  return hipSuccess;
}
hipError_t hipMemsetAsync(void *dst, int value, size_t size, hipStream_t) {
  std::memset(dst, value, size);
  return hipSuccess;
}
const char *hipGetErrorString(hipError_t) { return "stand-in"; }

// Profiling is off.
void *hipdnn_ep_state_get_op_profile(RuntimeState *) { return nullptr; }
int hipdnn_ep_roctx_enabled() { return 0; }
int hipdnn_ep_roctx_range_push(const char *) { return -1; }
void hipdnn_ep_roctx_range_pop() {}
hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
void op_profile_ensure_epoch(OpProfileState *, hipStream_t) {}
int op_profile_acquire_marker(OpProfileState *) { return 0; }
hipEvent_t op_profile_get_marker_event(OpProfileState *, int) {
  return nullptr;
}
bool op_profile_is_active(OpProfileState *) { return false; }
void op_profile_add_pending(OpProfileState *, const std::string &,
                            const std::string &, int, double, int64_t, double) {
}

int main() {
  const int64_t f32 = HIPDNN_EP_DATATYPE_FLOAT;
  const int64_t f16 = HIPDNN_EP_DATATYPE_HALF;
  const Case same_burst = {"same-type burst", f32, false, 1, 4};
  const Case same_long = {"same-type prefill", f32, false, 1, kLongPrompt};
  const Case mixed_burst = {"mixed burst", f16, false, 1, 16};
  const Case gated_burst = {"gated burst", f16, true, 1, 16};
  const Case mixed_long = {"mixed fallback", f16, false, 1, kLongPrompt};
  const Case gated_long = {"gated fallback", f16, true, 1, kLongPrompt};
  const Case mixed_batch = {"mixed fallback, 2 rows", f16, false, 2, 32};
  const Case gated_batch = {"gated fallback, 2 rows", f16, true, 2,
                            kLongPrompt};

  for (const Case &c : {same_burst, same_long, mixed_burst, gated_burst,
                        mixed_long, gated_long, mixed_batch, gated_batch})
    testPublishesFinalStateOnce(c);

  for (const Case &c : {same_burst, mixed_burst, gated_burst})
    testFailureIsNotPublished(c, /*burst_result=*/-1, /*fail_prefill_at=*/0);
  // The second block or row fails after the first one succeeded.
  for (const Case &c : {mixed_long, gated_long, mixed_batch, gated_batch})
    testFailureIsNotPublished(c, /*burst_result=*/0, /*fail_prefill_at=*/2);

  if (failures) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::puts("wrap_linear_attention state publication: ALL PASS");
  return 0;
}
