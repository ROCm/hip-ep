/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Real dense wrappers against counted CPU boundary stubs. No GPU arithmetic.
#include "hip_custom_kernels.h"
#include "hipdnn_ep_runtime.h"
#include "op_profile.h"
#include "op_state.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <limits>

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
  int queries = 0, allocations = 0, copies = 0, launches = 0, flags = 0;
  int queryStatus = 0, allocationStatus = 0, copyStatus = 0, launchStatus = 0;
  int flagStatus = 0, error = 0, failAt = 1;
  size_t workspaceBytes = 64;
  int inputCode = -1, outputCode = -1, batches = 0;
} cap;
int stateToken = 0, streamToken = 0;
alignas(64) std::array<unsigned char, 4096> scratch{};
std::array<float, 128> a{}, b{}, y{};
RuntimeState *state() { return reinterpret_cast<RuntimeState *>(&stateToken); }
void reset() {
  cap = Capture{};
  y.fill(13.0f);
}
void checkFailure(int status, int expected, int launches) {
  CHECK(status == expected);
  CHECK(cap.error == expected && cap.flags == 1);
  CHECK(cap.launches == launches);
}
int gemm(int outputCode = 0, const void *bias = nullptr, float beta = 0) {
  return wrap_gemm_typed(state(), 0, a.data(), b.data(), bias, y.data(), 2, 3,
                         4, 1, beta, 0, 0, 0, 1, 3, outputCode);
}
int matmul(bool typed = true) {
  if (typed)
    return wrap_matmul_typed(state(), 0, a.data(), b.data(), y.data(), 2, 3, 4,
                             1, 2, 0, 0, 0, 1);
  return wrap_hipblasLtMatmul(state(), 0, a.data(), b.data(), y.data(), 2, 3, 4,
                              1, 2, 0, 0, 0);
}
int broadcast(bool uniform, bool typed = true) {
  const int64_t ad[] = {2, 1}, bd[] = {1, 3};
  const int64_t one[] = {2};
  if (typed)
    return wrap_matmul_broadcast_typed(state(), 0, a.data(), b.data(), y.data(),
                                       2, 3, 4, 2, 0, 0, uniform ? 1 : 2,
                                       uniform ? one : ad, uniform ? 1 : 2,
                                       uniform ? one : bd, 1);
  return wrap_matmul_broadcast(state(), 0, a.data(), b.data(), y.data(), 2, 3,
                               4, 2, 0, 0, uniform ? 1 : 2, uniform ? one : ad,
                               uniform ? 1 : 2, uniform ? one : bd);
}
} // namespace

extern "C" void *hipdnn_ep_state_get_stream(RuntimeState *) {
  return &streamToken;
}
extern "C" void *hipdnn_ep_state_get_workspace(RuntimeState *) {
  return scratch.data();
}
extern "C" int hipdnn_ep_state_ensure_workspace(RuntimeState *, size_t) {
  ++cap.allocations;
  return cap.allocationStatus;
}
extern "C" int hipdnn_ep_state_set_error_flag(RuntimeState *, int code) {
  ++cap.flags;
  if (!cap.flagStatus)
    cap.error = code;
  return cap.flagStatus;
}
void hipdnn_ep_op_state_set(RuntimeState *, int32_t, OpState *value) {
  if (value)
    value->deletor(value);
}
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
extern "C" hipError_t hipMemcpyAsync(void *dst, const void *src, size_t bytes,
                                     int, hipStream_t) {
  ++cap.copies;
  if (cap.copyStatus)
    return cap.copyStatus;
  std::memcpy(dst, src, bytes);
  return hipSuccess;
}
extern "C" int hip_gemm_workspace_size(int, int, int, int, int, int, int, int,
                                       int, int, size_t *bytes) {
  ++cap.queries;
  *bytes = cap.workspaceBytes;
  return cap.queryStatus;
}
extern "C" int hip_gemm_strided_batched(void *, const void *, const void *,
                                        const void *, void *, int, int, int,
                                        float, float, int, int, int input,
                                        int output, int, int, int batches,
                                        int64_t, int64_t, int64_t, int64_t, int,
                                        int, void *, size_t) {
  ++cap.launches;
  cap.inputCode = input;
  cap.outputCode = output;
  cap.batches = batches;
  return cap.launches >= cap.failAt ? cap.launchStatus : 0;
}

// I32 is not part of dense GEMM; satisfy the other symbol in matmul.cpp.
extern "C" int hip_matmul_i32(void *, const void *, const void *, void *,
                              int64_t, int64_t, int64_t, int64_t, int64_t) {
  return 0;
}

// matmul.cpp's bf16 copy of a constant f32 weight
// (hipdnn_ep_matmul_narrowed_weight, wrap_dense_weight_matmul) is not dense
// GEMM: no slot holds a state here, and its HIP calls fail if ever reached.
extern "C" void *hipdnn_ep_op_state_get(RuntimeState *, int) { return nullptr; }
extern "C" hipError_t hipPointerGetAttribute(void *, int, void *) { return 1; }
extern "C" hipError_t hipGetLastError() { return hipSuccess; }
extern "C" hipError_t hipMalloc(void **, size_t) { return 1; }
extern "C" hipError_t hipFree(void *) { return hipSuccess; }
extern "C" hipError_t hipMemsetAsync(void *, int, size_t, hipStream_t) {
  return 1;
}
extern "C" hipError_t hipStreamSynchronize(hipStream_t) { return 1; }
// wrap_hipblasLtMatmul's fp32 one-row GEMV (main #1667): recorded only; no
// case here is an fp32 row, so dense GEMM routing is what these tests check.
int gemvCalls = 0;
extern "C" int hip_gemv_f32_kn(void *, const void *, const void *, void *,
                               int64_t, int64_t) {
  ++gemvCalls;
  return 0;
}

static void testSuccessDoesNotTouchErrorFlag() {
  reset();
  CHECK(gemm() == 0);
  CHECK(cap.flags == 0 && cap.launches == 1);
  CHECK(cap.inputCode == 0 && cap.outputCode == 0);
  reset();
  cap.error = 97;
  CHECK(gemm() == 0);
  CHECK(cap.flags == 0 && cap.error == 97);
  reset();
  CHECK(matmul() == 0);
  CHECK(cap.flags == 0 && cap.inputCode == 0 && cap.outputCode == 1);
  reset();
  CHECK(broadcast(true) == 0);
  CHECK(cap.flags == 0 && cap.launches == 1 && cap.batches == 2);
  reset();
  CHECK(broadcast(false) == 0);
  CHECK(cap.flags == 0 && cap.launches == 6);
}

static void testGemmFailuresAreReported() {
  reset();
  checkFailure(gemm(7), -1, 0);
  reset();
  cap.queryStatus = -1;
  checkFailure(gemm(), -1, 0);
  CHECK(cap.allocations == 0);
  reset();
  cap.allocationStatus = -1;
  checkFailure(gemm(), -1, 0);
  reset();
  cap.copyStatus = 31;
  checkFailure(gemm(0, y.data(), 1), 31, 0);
  CHECK(cap.copies == 1);
  reset();
  cap.workspaceBytes = std::numeric_limits<size_t>::max();
  checkFailure(gemm(0, y.data(), 1), -1, 0);
  CHECK(cap.allocations == 0);
  for (int status : {-1, 71}) {
    reset();
    cap.launchStatus = status;
    checkFailure(gemm(), status, 1);
    reset();
    cap.launchStatus = status;
    checkFailure(gemm(1), status, 1);
    reset();
    cap.launchStatus = status;
    checkFailure(wrap_gemm(state(), 0, a.data(), b.data(), nullptr, y.data(), 2,
                           3, 4, 1, 0, 0, 0, 0, 1, 3),
                 status, 1);
  }
}

static void testMatmulFailuresAreReportedAndStopBatchLoop() {
  reset();
  checkFailure(wrap_matmul_typed(state(), 0, a.data(), b.data(), y.data(), 2, 3,
                                 4, 1, 2, 0, 0, 0, 7),
               -1, 0);
  reset();
  cap.queryStatus = -1;
  checkFailure(matmul(), -1, 0);
  reset();
  cap.allocationStatus = -1;
  checkFailure(matmul(), -1, 0);
  for (int status : {-1, 73}) {
    reset();
    cap.launchStatus = status;
    checkFailure(matmul(), status, 1);
    reset();
    cap.launchStatus = status;
    checkFailure(matmul(false), status, 1);
    reset();
    cap.launchStatus = status;
    checkFailure(broadcast(true), status, 1);
    reset();
    cap.launchStatus = status;
    cap.failAt = 2;
    checkFailure(broadcast(false), status, 2);
    reset();
    cap.launchStatus = status;
    cap.failAt = 2;
    checkFailure(broadcast(false, false), status, 2);
  }
  reset();
  cap.launchStatus = 79;
  cap.failAt = 2;
  checkFailure(wrap_matmul_typed(state(), 0, a.data(), b.data(), y.data(), 3, 8,
                                 4, 1, 2, 0, 0, 0, 0),
               79, 2);
}

static void testBroadcastValidationAndWorkspaceFailures() {
  const int64_t ad[] = {2}, bd[] = {3};
  reset();
  checkFailure(wrap_matmul_broadcast_typed(state(), 0, a.data(), b.data(),
                                           y.data(), 2, 3, 4, 2, 0, 0, 1, ad, 1,
                                           bd, 1),
               -1, 0);
  reset();
  cap.queryStatus = -1;
  checkFailure(broadcast(false), -1, 0);
  reset();
  cap.allocationStatus = -1;
  checkFailure(broadcast(true), -1, 0);
}

static void testOriginalStatusSurvivesFlagReportingFailure() {
  reset();
  cap.launchStatus = 83;
  cap.flagStatus = -1;
  CHECK(gemm() == 83 && cap.flags == 1);
}

static void testNullStateAndEmptyWork() {
  reset();
  CHECK(wrap_gemm(state(), 0, a.data(), b.data(), nullptr, y.data(), 0, 3, 4, 1,
                  0, 0, 0, 0, 1, 3) == 0);
  CHECK(cap.flags == 0);
  reset();
  CHECK(wrap_gemm(nullptr, 0, a.data(), b.data(), nullptr, y.data(), 2, 3, 4, 1,
                  0, 0, 0, 0, 1, 3) == -1);
  CHECK(cap.flags == 0 && cap.launches == 0);
  reset();
  CHECK(wrap_matmul_typed(nullptr, 0, a.data(), b.data(), y.data(), 2, 3, 4, 1,
                          2, 0, 0, 0, 1) == -1);
  CHECK(cap.flags == 0 && cap.launches == 0);
}

int main() {
  testSuccessDoesNotTouchErrorFlag();
  testGemmFailuresAreReported();
  testMatmulFailuresAreReportedAndStopBatchLoop();
  testBroadcastValidationAndWorkspaceFailures();
  testOriginalStatusSurvivesFlagReportingFailure();
  testNullStateAndEmptyWork();
  if (failures)
    return 1;
  std::puts("dense GEMM runtime CPU error contract: ALL PASS (no GPU math)");
  return 0;
}
