/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Real wrap_conv against counted CPU boundary stubs. No GPU arithmetic.
// Checks the fp16 1x1 route to the custom dense GEMM: the GEMM request it
// issues, when it keeps hip_conv, and that the LUT query is cached per op.
#include "hip_custom_kernels.h"
#include "hipdnn_ep_runtime.h"
#include "op_profile.h"
#include "op_state.h"

#include <array>
#include <cstdint>
#include <cstdio>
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

struct Gemm {
  int m = 0, n = 0, k = 0, ta = -1, tb = -1, in = -1, out = -1;
  int crows = 0, ccols = 0, batches = 0, ag = 0, bg = 0;
  float alpha = 0, beta = -1;
  int64_t sa = -1, sb = -1, sc = -1, sy = -1;
  const void *a = nullptr, *b = nullptr, *c = nullptr;
  void *y = nullptr;
};
struct Capture {
  int convs = 0, queries = 0, launches = 0;
  int selected = 1, launchStatus = 0;
  int queryM = 0, queryN = 0, queryK = 0, queryBatches = 0, queryRowBias = -1;
  Gemm gemm;
} cap;
int stateToken = 0, streamToken = 0;
alignas(64) std::array<unsigned char, 4096> scratch{};
alignas(64) std::array<uint16_t, 1024> x{}, w{}, bias{}, y{};
OpState *opState = nullptr;

RuntimeState *state() { return reinterpret_cast<RuntimeState *>(&stateToken); }

void reset() {
  int saved = cap.selected;
  cap = Capture{};
  cap.selected = saved;
}

// N=2, Cin=16, Cout=8 over a 4x2 map unless the arguments change it.
int conv(int64_t dtype = HIPDNN_EP_DATATYPE_HALF, int64_t k = 1, int64_t s = 1,
         int64_t p = 0, int64_t group = 1, const void *in = x.data(),
         const void *b = bias.data(), int64_t N = 2) {
  const int64_t out0 = (4 + 2 * p - k) / s + 1, out1 = (2 + 2 * p - k) / s + 1;
  return wrap_conv(state(), 0, in, w.data(), b, y.data(), dtype, 2, N, 16, 8, 4,
                   2, 1, out0, out1, 1, k, k, 1, s, s, 1, p, p, 0, 1, 1, 1,
                   group);
}
} // namespace

extern "C" void *hipdnn_ep_state_get_stream(RuntimeState *) {
  return &streamToken;
}
extern "C" void *hipdnn_ep_state_get_workspace(RuntimeState *) {
  return scratch.data();
}
extern "C" int hipdnn_ep_state_ensure_workspace(RuntimeState *, size_t) {
  return 0;
}
extern "C" void *hipdnn_ep_state_get_conv_scratch(RuntimeState *) {
  return scratch.data();
}
extern "C" int hipdnn_ep_state_ensure_conv_scratch(RuntimeState *, size_t) {
  return 0;
}
extern "C" void *hipdnn_ep_op_state_get(RuntimeState *, int slot) {
  return slot == 0 ? opState : nullptr;
}
void hipdnn_ep_op_state_set(RuntimeState *, int32_t, OpState *value) {
  if (opState)
    opState->deletor(opState);
  opState = value;
}
extern "C" int8_t hipdnn_ep_op_state_construct_conv(RuntimeState *state,
                                                    int32_t slot);
extern "C" void *hipdnn_ep_state_get_op_profile(RuntimeState *) {
  return nullptr;
}
extern "C" int hipdnn_ep_roctx_enabled() { return 0; }
extern "C" int hipdnn_ep_roctx_range_push(const char *) { return -1; }
extern "C" void hipdnn_ep_roctx_range_pop() {}
extern "C" void hipdnn_ep_roctx_mark(const char *) {}
extern "C" hipError_t hipEventRecord(hipEvent_t, hipStream_t) {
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

extern "C" int hip_conv(void *, const void *, const void *, const void *,
                        void *, int, int, int64_t, int64_t, int64_t, int64_t,
                        int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                        int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                        int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                        hip_conv_workspace_fn, void *) {
  ++cap.convs;
  return 0;
}
extern "C" int hip_gemm_general_selected(int m, int n, int k, int, int, int,
                                         int batches, int row_bias) {
  ++cap.queries;
  cap.queryM = m;
  cap.queryN = n;
  cap.queryK = k;
  cap.queryBatches = batches;
  cap.queryRowBias = row_bias;
  return cap.selected;
}
extern "C" int hip_gemm_workspace_size(int, int, int, int, int, int, int, int,
                                       int, int, size_t *bytes) {
  *bytes = 64;
  return 0;
}
extern "C" int hip_gemm_strided_batched(void *, const void *a, const void *b,
                                        const void *c, void *y, int m, int n,
                                        int k, float alpha, float beta, int ta,
                                        int tb, int in, int out, int crows,
                                        int ccols, int batches, int64_t sa,
                                        int64_t sb, int64_t sc, int64_t sy,
                                        int ag, int bg, void *, size_t) {
  ++cap.launches;
  cap.gemm = Gemm{m,  n,     k,    ta, tb, in, out, crows, ccols, batches, ag,
                  bg, alpha, beta, sa, sb, sc, sy,  a,     b,     c,       y};
  return cap.launchStatus;
}

static void testEligibleRunsAsGemm() {
  reset();
  CHECK(conv() == 0);
  CHECK(cap.convs == 0 && cap.launches == 1 && cap.queries == 1);
  CHECK(cap.queryM == 8 && cap.queryN == 8 && cap.queryK == 16 &&
        cap.queryBatches == 2 && cap.queryRowBias == 1);
  const Gemm &g = cap.gemm;
  // Y[n][Cout][P] = W[Cout][Cin] * X[n][Cin][P] + bias[Cout].
  CHECK(g.m == 8 && g.n == 8 && g.k == 16 && g.ta == 0 && g.tb == 0);
  CHECK(g.in == 0 && g.out == 0 && g.alpha == 1.0f && g.beta == 1.0f);
  CHECK(g.a == w.data() && g.b == x.data() && g.c == bias.data() &&
        g.y == y.data());
  CHECK(g.crows == 8 && g.ccols == 1 && g.batches == 2 && g.ag == 1 &&
        g.bg == 1);
  CHECK(g.sa == 0 && g.sb == 16 * 8 && g.sc == 0 && g.sy == 8 * 8);

  reset();
  CHECK(conv(HIPDNN_EP_DATATYPE_HALF, 1, 1, 0, 1, x.data(), nullptr) == 0);
  CHECK(cap.launches == 1 && cap.queries == 0);
  CHECK(cap.gemm.c == nullptr && cap.gemm.beta == 0.0f);
}

static void testQueryIsCachedPerBatch() {
  reset();
  CHECK(conv() == 0 && conv() == 0);
  CHECK(cap.queries == 0 && cap.launches == 2);
  CHECK(conv(HIPDNN_EP_DATATYPE_HALF, 1, 1, 0, 1, x.data(), bias.data(), 1) ==
        0);
  CHECK(cap.queries == 1 && cap.queryBatches == 1);
}

static void testKeepsHipConv() {
  // Not a plain GEMM: 3x3, stride 2, padding, groups, fp32.
  reset();
  CHECK(conv(HIPDNN_EP_DATATYPE_HALF, 3, 1, 1) == 0);
  CHECK(conv(HIPDNN_EP_DATATYPE_HALF, 1, 2, 0) == 0);
  CHECK(conv(HIPDNN_EP_DATATYPE_HALF, 1, 1, 1) == 0);
  CHECK(conv(HIPDNN_EP_DATATYPE_HALF, 1, 1, 0, 2) == 0);
  CHECK(conv(HIPDNN_EP_DATATYPE_FLOAT) == 0);
  CHECK(cap.convs == 5 && cap.launches == 0);
  // The general kernels read 16-byte chunks of X.
  reset();
  CHECK(conv(HIPDNN_EP_DATATYPE_HALF, 1, 1, 0, 1,
             reinterpret_cast<const unsigned char *>(x.data()) + 2) == 0);
  CHECK(cap.convs == 1 && cap.launches == 0);
  // No exact LUT point.
  cap.selected = 0;
  hipdnn_ep_op_state_construct_conv(state(), 0);
  reset();
  CHECK(conv() == 0 && conv() == 0);
  CHECK(cap.convs == 2 && cap.launches == 0 && cap.queries == 1);
  cap.selected = 1;
  hipdnn_ep_op_state_construct_conv(state(), 0);
}

static void testGemmFailureFallsBackToHipConv() {
  reset();
  cap.launchStatus = -1;
  CHECK(conv() == 0);
  CHECK(cap.launches == 1 && cap.convs == 1);
}

int main() {
  hipdnn_ep_op_state_construct_conv(state(), 0);
  testEligibleRunsAsGemm();
  testQueryIsCachedPerBatch();
  testKeepsHipConv();
  testGemmFailureFallsBackToHipConv();
  if (failures)
    return 1;
  std::printf("conv runtime tests passed\n");
  return 0;
}
