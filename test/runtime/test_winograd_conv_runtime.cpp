/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Executes the real wrap_winograd_conv_f32 against CPU stubs for the device
// memory and the kernel library: the arguments the kernel gets, the filter
// store built once per op state and freed with it, and every failure in the
// error flag (the generated code drops the returned status).
#include "hip_custom_kernels.h"
#include "hipdnn_ep_runtime.h"
#include "op_profile.h"
#include "op_state.h"
#include "runtime_state_internal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
  int allocs = 0, frees = 0, transforms = 0, convs = 0;
  size_t allocBytes = 0;
  int errorFlag = 0;
  const void *x = nullptr, *store = nullptr, *bias = nullptr,
             *residual = nullptr;
  int64_t n = 0, c = 0, h = 0, w = 0, k = 0;
  int act = -1, sizeRows = -1, storeRows = -1, convRows = -1;
  float alpha = 0, scale = 0, alpha2 = 0;
};
Capture cap;
// What the stubs return.
bool allocFails = false;
int transformStatus = 0, convStatus = 0;

int stateToken = 0, streamToken = 0;
OpState *slot = nullptr;
RuntimeState *state() { return reinterpret_cast<RuntimeState *>(&stateToken); }
float x[4], weights[4], bias[4], residual[4], y[4];

void dropState() {
  if (slot)
    slot->deletor(slot);
  slot = nullptr;
}
void fresh() {
  dropState();
  cap = Capture{};
  allocFails = false;
  transformStatus = convStatus = 0;
}
int run(const void *b, const void *r, int64_t act, double alpha, double scale,
        int64_t postAct, double postAlpha) {
  return wrap_winograd_conv_f32(state(), 0, x, weights, b, r, y, 1, 16, 6, 10,
                                33, act, alpha, scale, postAct, postAlpha);
}
} // namespace

extern "C" int8_t hipdnn_ep_op_state_construct_winograd_conv(RuntimeState *,
                                                             int32_t);
extern "C" void *hipdnn_ep_op_state_get(RuntimeState *, int) { return slot; }
void hipdnn_ep_op_state_set(RuntimeState *, int32_t, OpState *value) {
  slot = value;
}
extern "C" void *hipdnn_ep_state_get_stream(RuntimeState *) {
  return &streamToken;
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
void op_profile_ensure_epoch(OpProfileState *, hipStream_t) {}
int op_profile_acquire_marker(OpProfileState *) { return 0; }
hipEvent_t op_profile_get_marker_event(OpProfileState *, int) {
  return nullptr;
}
bool op_profile_is_active(OpProfileState *) { return false; }
void op_profile_add_pending(OpProfileState *, const std::string &,
                            const std::string &, int, double, int64_t, double) {
}

int hipdnn_ep_state_set_error_flag(RuntimeState *, int code) {
  cap.errorFlag = code;
  return 0;
}
hipError_t hipdnn_ep_state_device_alloc(RuntimeState *, void **p,
                                        size_t bytes) {
  if (allocFails)
    return hipErrorOutOfMemory;
  ++cap.allocs;
  cap.allocBytes = bytes;
  *p = std::malloc(1);
  return hipSuccess;
}
hipError_t hipdnn_ep_state_device_free(RuntimeState *, void *p) {
  ++cap.frees;
  std::free(p);
  return hipSuccess;
}
// The size depends on the block rows, as in the kernel library, where a store
// of other rows can be too small.
extern "C" int64_t hip_winograd_f23_store_bytes_f32(int64_t K, int64_t C,
                                                    int k_rows) {
  cap.sizeRows = k_rows;
  const int64_t rows = k_rows ? k_rows : 48;
  return 64 * ((K + rows - 1) / rows * rows) * C;
}
extern "C" int hip_winograd_f23_weight_transform_f32(void *, const void *,
                                                     void *, int64_t, int64_t,
                                                     int k_rows) {
  ++cap.transforms;
  cap.storeRows = k_rows;
  return transformStatus;
}
extern "C" int hip_winograd_f23_conv_f32(
    void *, const void *in, const void *store, const void *b, const void *r,
    void *, int64_t N, int64_t C, int64_t H, int64_t W, int64_t K, int act,
    float alpha, float scale, float alpha2, int k_rows, int) {
  ++cap.convs;
  cap.x = in;
  cap.store = store;
  cap.bias = b;
  cap.residual = r;
  cap.n = N;
  cap.c = C;
  cap.h = H;
  cap.w = W;
  cap.k = K;
  cap.act = act;
  cap.alpha = alpha;
  cap.scale = scale;
  cap.alpha2 = alpha2;
  cap.convRows = k_rows;
  return convStatus;
}
// The fp16 entries that the same file calls.
extern "C" int hip_winograd_f23_weight_transform_f16(void *, const void *,
                                                     void *, int64_t, int64_t,
                                                     int) {
  return -1;
}
extern "C" int hip_winograd_f23_conv_f16(void *, const void *, const void *,
                                         const void *, const void *, void *,
                                         int64_t, int64_t, int64_t, int64_t,
                                         int64_t, int, int, int, int, float,
                                         float, float, int) {
  return -1;
}

static void construct() {
  CHECK(hipdnn_ep_op_state_construct_winograd_conv(state(), 0) == 0);
}

static void testArgumentsAndStoreOnce() {
  fresh();
  construct();
  CHECK(run(bias, nullptr, 1, 0.25, 1.0, 0, 0.0) == 0);
  CHECK(cap.x == x && cap.bias == bias && cap.residual == nullptr);
  CHECK(cap.n == 1 && cap.c == 16 && cap.h == 6 && cap.w == 10 && cap.k == 33);
  CHECK(cap.act == 1 && cap.alpha == 0.25f && cap.scale == 1.0f);
  // No activation after the residual is slope 1.
  CHECK(cap.alpha2 == 1.0f);
  // The size, the store and the conv must use the same block shape.
  CHECK(cap.sizeRows == cap.convRows && cap.storeRows == cap.convRows);
  CHECK(cap.allocBytes == static_cast<size_t>(hip_winograd_f23_store_bytes_f32(
                              33, 16, cap.convRows)));
  const void *store = cap.store;

  CHECK(run(nullptr, residual, 0, 0.0, 0.5, 1, 0.125) == 0);
  CHECK(cap.bias == nullptr && cap.residual == residual);
  CHECK(cap.act == 0 && cap.scale == 0.5f && cap.alpha2 == 0.125f);
  CHECK(cap.store == store);
  CHECK(cap.allocs == 1 && cap.transforms == 1 && cap.convs == 2);
  CHECK(cap.errorFlag == 0);

  dropState();
  CHECK(cap.frees == 1);
}

static void testFailuresReachTheErrorFlag() {
  fresh(); // no op state in the slot
  CHECK(run(bias, nullptr, 0, 0.0, 1.0, 0, 0.0) == -1);
  CHECK(cap.errorFlag == -1 && cap.convs == 0);

  fresh();
  construct();
  allocFails = true;
  CHECK(run(bias, nullptr, 0, 0.0, 1.0, 0, 0.0) != 0);
  CHECK(cap.errorFlag != 0 && cap.convs == 0);

  // A failed transform frees the store, and the next call builds it again.
  fresh();
  construct();
  transformStatus = -3;
  CHECK(run(bias, nullptr, 0, 0.0, 1.0, 0, 0.0) == -3);
  CHECK(cap.errorFlag == -3 && cap.frees == 1 && cap.convs == 0);
  transformStatus = 0;
  CHECK(run(bias, nullptr, 0, 0.0, 1.0, 0, 0.0) == 0);
  CHECK(cap.transforms == 2 && cap.convs == 1);

  fresh();
  construct();
  convStatus = -2;
  CHECK(run(bias, nullptr, 0, 0.0, 1.0, 0, 0.0) == -2);
  CHECK(cap.errorFlag == -2);

  fresh();
  construct();
  CHECK(wrap_winograd_conv_f32(state(), 0, nullptr, weights, nullptr, nullptr,
                               y, 1, 16, 6, 10, 33, 0, 0.0, 1.0, 0, 0.0) == -1);
  CHECK(cap.errorFlag == -1 && cap.allocs == 0);
}

int main() {
  testArgumentsAndStoreOnce();
  testFailuresReachTheErrorFlag();
  fresh();
  if (failures)
    return 1;
  std::puts("wrap_winograd_conv_f32 CPU contract: ALL PASS (no GPU math)");
  return 0;
}
