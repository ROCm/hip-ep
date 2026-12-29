/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Executes the real wrap_floor against CPU stubs for the device copy and the
// float kernel. ONNX Floor has no integer type, so test/numeric cannot reach
// the integer path; this checks it directly: an integer floor is a bit-exact
// copy (negative values included), skipped when input aliases output.
#include "hip_custom_kernels.h"
#include "hipdnn_ep_runtime.h"
#include "op_profile.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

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
  int copies = 0, floorKernels = 0;
  size_t copyBytes = 0;
  int floorDtype = -1;
  bool copyFails = false;
};
Capture cap;
int stateToken = 0, streamToken = 0;

RuntimeState *state() { return reinterpret_cast<RuntimeState *>(&stateToken); }

template <typename T>
int runFloor(std::vector<T> &in, std::vector<T> &out, int64_t dtype) {
  cap = Capture{};
  return wrap_floor(state(), in.data(), out.data(),
                    static_cast<int64_t>(in.size()), dtype);
}
} // namespace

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

int wrap_hipMemcpyAsync(RuntimeState *, void *dst, const void *src,
                        size_t bytes) {
  ++cap.copies;
  cap.copyBytes = bytes;
  if (cap.copyFails)
    return -1;
  std::memcpy(dst, src, bytes);
  return 0;
}
extern "C" int hip_elementwise_floor(void *, const void *, void *, int64_t,
                                     int hip_dtype) {
  ++cap.floorKernels;
  cap.floorDtype = hip_dtype;
  return 0;
}

static void testIntegerIsBitExactCopy() {
  std::vector<int32_t> in32 = {-7, -1, 0, 1, 7, INT32_MIN, INT32_MAX};
  std::vector<int32_t> out32(in32.size(), 99);
  CHECK(runFloor(in32, out32, HIPDNN_EP_DATATYPE_INT32) == 0);
  CHECK(out32 == in32);
  CHECK(cap.copies == 1 && cap.copyBytes == in32.size() * 4);
  CHECK(cap.floorKernels == 0);

  std::vector<int64_t> in64 = {-9, -2, 0, 3, INT64_MIN, INT64_MAX};
  std::vector<int64_t> out64(in64.size(), 99);
  CHECK(runFloor(in64, out64, HIPDNN_EP_DATATYPE_INT64) == 0);
  CHECK(out64 == in64);
  CHECK(cap.copies == 1 && cap.copyBytes == in64.size() * 8);

  const int64_t others[] = {HIPDNN_EP_DATATYPE_INT8, HIPDNN_EP_DATATYPE_UINT8,
                            HIPDNN_EP_DATATYPE_INT16,
                            HIPDNN_EP_DATATYPE_UINT16};
  for (int64_t dtype : others) {
    std::vector<uint8_t> in(16, 0xA5), out(16, 0);
    cap = Capture{};
    CHECK(wrap_floor(state(), in.data(), out.data(),
                     static_cast<int64_t>(16 / hipdnn_ep_datatype_size(dtype)),
                     dtype) == 0);
    CHECK(cap.copies == 1 && cap.copyBytes == 16);
    CHECK(out == in);
  }
}

static void testIntegerAliasIsNoOp() {
  std::vector<int64_t> data = {-3, 4};
  cap = Capture{};
  CHECK(wrap_floor(state(), data.data(), data.data(), 2,
                   HIPDNN_EP_DATATYPE_INT64) == 0);
  CHECK(cap.copies == 0 && cap.floorKernels == 0);
}

static void testIntegerCopyFailurePropagates() {
  std::vector<int32_t> in = {1, 2}, out(2);
  cap = Capture{};
  cap.copyFails = true;
  CHECK(wrap_floor(state(), in.data(), out.data(), 2,
                   HIPDNN_EP_DATATYPE_INT32) == -1);
}

static void testFloatUsesKernel() {
  std::vector<float> in(4, -1.5f), out(4);
  CHECK(runFloor(in, out, HIPDNN_EP_DATATYPE_FLOAT) == 0);
  CHECK(cap.floorKernels == 1 && cap.floorDtype == HIP_DTYPE_FLOAT32);
  CHECK(cap.copies == 0);

  std::vector<uint16_t> h(4), ho(4);
  CHECK(runFloor(h, ho, HIPDNN_EP_DATATYPE_HALF) == 0);
  CHECK(cap.floorKernels == 1 && cap.floorDtype == HIP_DTYPE_FLOAT16);
}

static void testRejectsUnsupportedAndBadArguments() {
  std::vector<uint16_t> in(4), out(4);
  CHECK(runFloor(in, out, HIPDNN_EP_DATATYPE_BFLOAT16) == -1);
  CHECK(cap.copies == 0 && cap.floorKernels == 0);

  cap = Capture{};
  CHECK(wrap_floor(state(), nullptr, out.data(), 4, HIPDNN_EP_DATATYPE_INT32) ==
        -1);
  CHECK(wrap_floor(state(), in.data(), out.data(), 0,
                   HIPDNN_EP_DATATYPE_INT32) == 0);
  CHECK(cap.copies == 0 && cap.floorKernels == 0);
}

int main() {
  testIntegerIsBitExactCopy();
  testIntegerAliasIsNoOp();
  testIntegerCopyFailurePropagates();
  testFloatUsesKernel();
  testRejectsUnsupportedAndBadArguments();
  if (failures)
    return 1;
  std::puts("wrap_floor CPU contract: ALL PASS (integer copy; no GPU math)");
  return 0;
}
