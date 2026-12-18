/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// On-device test of the packed-matmul launcher (lib/Loom/Runtime/
// packed_matmul.cpp) with a hand-built image: two dispatches of probe kernels
// (packed_matmul_probe.hip), a host grid function that selects one by M, and
// a one-value table. Checks dispatch selection, argument routing (tables,
// activation, weights, output, host scalars), the session stream, the
// device checks, and that inputs are left unchanged. Needs a GPU; plain main.
//
// The launcher is compiled into this test with minimal implementations of
// the runtime-state functions it calls.

#include "PackedDeviceProfile.h"
#include "packed_matmul_image.h"
#include "packed_matmul_test_runtime.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using packed_test::errorFlag;

namespace {

using namespace hip::packed;

int failures = 0;
void expect(bool ok, const std::string &what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

#define HIP_OK(call)                                                           \
  do {                                                                         \
    if ((call) != hipSuccess) {                                                \
      std::fprintf(stderr, "HIP error at %s:%d\n", __FILE__, __LINE__);        \
      std::exit(2);                                                            \
    }                                                                          \
  } while (0)

constexpr uint32_t N = 70, K = 4;
constexpr uint32_t kTag = 7;

// Results: [small x, y, z, large x, y, z, N, K, tag]. M < 4 selects
// probe_small, larger M probe_large.
int32_t grid(const int64_t *inputs, size_t count, uint64_t *out,
             size_t capacity) {
  if (count != 1 || capacity != 9)
    return 1;
  const uint64_t m = static_cast<uint64_t>(inputs[0]);
  const uint64_t x = (N + 63) / 64;
  const bool small = m < 4;
  uint64_t values[9] = {small ? x : 0, m, 1, small ? 0 : x, m, 1, N, K, kTag};
  std::memcpy(out, values, sizeof(values));
  return 0;
}

std::vector<uint64_t> buildImage(const std::vector<uint8_t> &code,
                                 const std::string &processor,
                                 uint32_t computeUnits, int64_t &size) {
  flatbuffers::FlatBufferBuilder b;
  auto dispatch = [&](const char *entry, uint32_t gridResult) {
    std::vector<flatbuffers::Offset<Argument>> args{
        CreateArgument(b, ArgumentSource::Tables, 0, UINT64_MAX),
        CreateArgument(b, ArgumentSource::Activation, 0, UINT64_MAX),
        CreateArgument(b, ArgumentSource::Weights, 0, UINT64_MAX),
        CreateArgument(b, ArgumentSource::Output, 0, UINT64_MAX),
        CreateArgument(b, ArgumentSource::HostIndex, 6, 0),
        CreateArgument(b, ArgumentSource::HostIndex, 7, 0),
        CreateArgument(b, ArgumentSource::HostIndex, 8, 0)};
    std::vector<uint32_t> workgroup{64, 1, 1};
    return CreateDispatch(b, b.CreateString(entry), b.CreateVector(code),
                          gridResult, b.CreateVector(workgroup),
                          b.CreateVector(args));
  };
  std::vector<flatbuffers::Offset<Dispatch>> dispatches{
      dispatch("probe_small", 0), dispatch("probe_large", 3)};
  float table = 0.5f;
  std::vector<uint8_t> tables(sizeof(table));
  std::memcpy(tables.data(), &table, sizeof(table));
  auto image =
      CreateImage(b, 1, b.CreateString(processor), computeUnits, N, K, N, 4, 9,
                  b.CreateVector(tables), b.CreateVector(dispatches));
  FinishImageBuffer(b, image);
  std::vector<uint64_t> words((b.GetSize() + 7) / 8);
  std::memcpy(words.data(), b.GetBufferPointer(), b.GetSize());
  size = static_cast<int64_t>(b.GetSize());
  return words;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s probe-directory\n", argv[0]);
    return 2;
  }
  // No GPU is a skip; any other HIP error fails the test.
  int devices = 0;
  const hipError_t counted = hipGetDeviceCount(&devices);
  if (counted != hipSuccess && counted != hipErrorNoDevice) {
    std::fprintf(stderr, "HIP initialization failed: %s\n",
                 hipGetErrorString(counted));
    return 2;
  }
  if (counted == hipErrorNoDevice || devices == 0) {
    std::printf("skipped: no HIP device\n");
    return 77;
  }
  int device = 0;
  HIP_OK(hipSetDevice(device));
  hipDeviceProp_t props{};
  HIP_OK(hipGetDeviceProperties(&props, device));
  std::string processor(props.gcnArchName,
                        std::strcspn(props.gcnArchName, ":"));
  // <directory>/<processor>.hsaco, built for each processor Loom targets.
  std::ifstream in(std::string(argv[1]) + "/" + processor + ".hsaco",
                   std::ios::binary);
  if (!in) {
    std::printf("skipped: no probe code object for %s\n", processor.c_str());
    return 77;
  }
  std::vector<uint8_t> code((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
  auto profile = hip::runtime::queryPackedDeviceProfile(device);
  if (profile.error) {
    profile.reportError(device);
    return 2;
  }
  HIP_OK(hipStreamCreate(&packed_test::stream));

  auto *state = static_cast<RuntimeState *>(calloc(1, sizeof(RuntimeState)));
  int64_t size = 0;
  auto image = buildImage(code, processor, profile.computeUnits, size);

  // The probe kernels read a[r * K] as the row value and use the weight byte.
  for (int64_t m : {1, 3, 4, 9}) {
    std::vector<float> a(m * K), y(m * N, -1.0f);
    std::vector<uint8_t> w(N);
    for (int64_t r = 0; r < m; ++r)
      a[r * K] = 10.0f * (r + 1);
    for (uint32_t c = 0; c < N; ++c)
      w[c] = static_cast<uint8_t>(c);
    void *da, *dw, *dy;
    HIP_OK(hipMalloc(&da, a.size() * 4));
    HIP_OK(hipMalloc(&dw, w.size()));
    HIP_OK(hipMalloc(&dy, y.size() * 4));
    HIP_OK(hipMemcpy(da, a.data(), a.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dy, y.data(), y.size() * 4, hipMemcpyHostToDevice));

    hipdnn_ep_op_state_construct_packed_matmul(state, 0);
    int32_t status =
        wrap_packed_matmul(state, 0, image.data(), size,
                           reinterpret_cast<void *>(&grid), da, dw, dy, m, m);
    HIP_OK(hipStreamSynchronize(packed_test::stream));
    expect(status == 0, "launch succeeds at M=" + std::to_string(m));
    HIP_OK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    std::vector<float> a2(a.size());
    std::vector<uint8_t> w2(w.size());
    HIP_OK(hipMemcpy(a2.data(), da, a2.size() * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(w2.data(), dw, w2.size(), hipMemcpyDeviceToHost));
    expect(a2 == a && w2 == w, "inputs unchanged at M=" + std::to_string(m));
    const float offset = m < 4 ? 0.0f : 1000.0f;
    bool exact = true;
    for (int64_t r = 0; r < m; ++r)
      for (uint32_t c = 0; c < N; ++c)
        exact &= y[r * N + c] == 0.5f + a[r * K] + c + kTag + offset;
    expect(exact, std::string(m < 4 ? "probe_small" : "probe_large") +
                      " output at M=" + std::to_string(m));
    HIP_OK(hipFree(da));
    HIP_OK(hipFree(dw));
    HIP_OK(hipFree(dy));
  }

  // No rows: success without a launch or an error flag.
  {
    errorFlag = 0;
    hipdnn_ep_op_state_construct_packed_matmul(state, 2);
    int32_t status = wrap_packed_matmul(state, 2, image.data(), size,
                                        reinterpret_cast<void *>(&grid),
                                        nullptr, nullptr, nullptr, 0, 0);
    expect(status == 0 && errorFlag == 0, "M=0 is a no-op");
  }

  // A device mismatch is refused, sets the error flag, and launches nothing.
  {
    int64_t badSize = 0;
    auto bad = buildImage(code, processor, profile.computeUnits + 1, badSize);
    std::vector<float> y(N, -1.0f);
    std::vector<float> a(K, 1.0f);
    std::vector<uint8_t> w(N, 1);
    void *da, *dw, *dy;
    HIP_OK(hipMalloc(&da, a.size() * 4));
    HIP_OK(hipMalloc(&dw, w.size()));
    HIP_OK(hipMalloc(&dy, y.size() * 4));
    HIP_OK(hipMemcpy(da, a.data(), a.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dy, y.data(), y.size() * 4, hipMemcpyHostToDevice));
    errorFlag = 0;
    hipdnn_ep_op_state_construct_packed_matmul(state, 1);
    int32_t status =
        wrap_packed_matmul(state, 1, bad.data(), badSize,
                           reinterpret_cast<void *>(&grid), da, dw, dy, 1, 1);
    HIP_OK(hipStreamSynchronize(packed_test::stream));
    HIP_OK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    expect(status != 0 && errorFlag != 0, "compute-unit mismatch refused");
    expect(y == std::vector<float>(N, -1.0f), "refused image writes nothing");
    HIP_OK(hipFree(da));
    HIP_OK(hipFree(dw));
    HIP_OK(hipFree(dy));
  }

  packed_test::releaseSlots();
  free(state);
  HIP_OK(hipStreamDestroy(packed_test::stream));
  if (failures)
    return EXIT_FAILURE;
  std::printf("packed matmul launch checks passed\n");
  return EXIT_SUCCESS;
}
