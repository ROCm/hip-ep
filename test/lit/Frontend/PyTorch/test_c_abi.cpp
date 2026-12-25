/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Exercises the hipep_pytorch C ABI end to end on a GPU: compile, descriptor
// queries, execution on a caller stream, outputs that alias inputs, and
// argument validation. The Torch graphs are identities because the frontend
// lowers only signatures and constants at this point, so a kernel launch is
// covered by a HIP-dialect graph.

#include <hip/hip_runtime_api.h>

#include "hip-c/pytorch_backend.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int failures = 0;

#define EXPECT(cond)                                                           \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "%s:%d: expectation failed: %s (%s)\n", __FILE__,   \
                   __LINE__, #cond, hipep_pytorch_last_error());               \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

static const char *kIdentity = R"(
module {
  func.func @main(%arg0: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    return %arg0 : !torch.vtensor<[2,3],f32>
  }
}
)";

static const char *kTwoOutputs = R"(
module {
  func.func @main(%arg0: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) {
    return %arg0, %arg0 : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>
  }
}
)";

static const char *kUnsupported = R"(
module {
  func.func @main(%arg0: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %0 = torch.aten.expm1 %arg0 : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    return %0 : !torch.vtensor<[2,3],f32>
  }
}
)";

static const char *kMatMul = R"(
module {
  func.func @main_graph(%ctx: !hip.context, %a: tensor<2x3xf32>, %b: tensor<3x2xf32>) -> tensor<2x2xf32> {
    %init = tensor.empty() : tensor<2x2xf32>
    %0 = hip.matmul(%ctx) ins(%a, %b : tensor<2x3xf32>, tensor<3x2xf32>) outs(%init : tensor<2x2xf32>) : tensor<2x2xf32>
    return %0 : tensor<2x2xf32>
  }
}
)";

static hipep_pytorch_executable *compile(const char *text, int32_t expected) {
  hipep_pytorch_executable *executable = nullptr;
  const int32_t status = hipep_pytorch_compile_mlir(text, std::strlen(text), 0,
                                                    nullptr, &executable);
  EXPECT(status == expected);
  return executable;
}

static void *deviceBuffer(const std::vector<float> &host) {
  void *device = nullptr;
  EXPECT(hipMalloc(&device, host.size() * sizeof(float)) == hipSuccess);
  EXPECT(hipMemcpy(device, host.data(), host.size() * sizeof(float),
                   hipMemcpyHostToDevice) == hipSuccess);
  return device;
}

static std::vector<float> readBack(void *device, size_t count) {
  std::vector<float> host(count, -1.f);
  EXPECT(hipMemcpy(host.data(), device, count * sizeof(float),
                   hipMemcpyDeviceToHost) == hipSuccess);
  return host;
}

// A rejected device must not be locked as the process's HIP device, or the
// following valid request would conflict with it.
static void testRejectedDeviceDoesNotLock(int devices) {
  hipep_pytorch_executable *none = nullptr;
  EXPECT(hipep_pytorch_compile_mlir(kIdentity, std::strlen(kIdentity), devices,
                                    nullptr,
                                    &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  if (devices > 1) {
    EXPECT(hipep_pytorch_compile_mlir(kIdentity, std::strlen(kIdentity), 1,
                                      nullptr,
                                      &none) == HIPEP_PYTORCH_UNSUPPORTED);
    EXPECT(none == nullptr);
  }
  hipep_pytorch_release_graph(compile(kIdentity, HIPEP_PYTORCH_OK));
}

static void testDescriptors() {
  hipep_pytorch_executable *executable = compile(kIdentity, HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  EXPECT(hipep_pytorch_input_count(executable) == 1);
  EXPECT(hipep_pytorch_output_count(executable) == 1);
  EXPECT(hipep_pytorch_input_count(nullptr) == 0);
  EXPECT(hipep_pytorch_output_count(nullptr) == 0);
  hipep_pytorch_tensor_desc desc{};
  EXPECT(hipep_pytorch_get_input_desc(executable, 0, &desc) ==
         HIPEP_PYTORCH_OK);
  EXPECT(desc.dtype == HIPEP_PYTORCH_FLOAT32 && desc.rank == 2);
  EXPECT(desc.sizes[0] == 2 && desc.sizes[1] == 3);
  EXPECT(desc.strides[0] == 3 && desc.strides[1] == 1);
  EXPECT(hipep_pytorch_get_output_desc(executable, 0, &desc) ==
         HIPEP_PYTORCH_OK);
  EXPECT(desc.rank == 2 && desc.sizes[1] == 3);
  EXPECT(hipep_pytorch_get_input_desc(executable, 1, &desc) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_get_output_desc(nullptr, 0, &desc) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  hipep_pytorch_release_graph(executable);
}

// Runs the identity graph on a non-blocking stream whose producer is still in
// flight. The input upload is queued behind a long memset on that stream and
// nothing synchronizes before run_graph, so a graph that ignored the caller's
// stream (and used its own) would read the input before it was written.
static void runOrderedOnStream(hipep_pytorch_executable *executable,
                               hipStream_t stream, void *busy, size_t busyBytes,
                               void *in, void *out,
                               const std::vector<float> &input) {
  const size_t bytes = input.size() * sizeof(float);
  float *hostIn = nullptr;
  float *hostOut = nullptr;
  EXPECT(hipHostMalloc(reinterpret_cast<void **>(&hostIn), bytes) ==
         hipSuccess);
  EXPECT(hipHostMalloc(reinterpret_cast<void **>(&hostOut), bytes) ==
         hipSuccess);
  if (!hostIn || !hostOut) {
    (void)hipHostFree(hostIn);
    (void)hipHostFree(hostOut);
    return;
  }
  std::memcpy(hostIn, input.data(), bytes);
  std::memset(hostOut, 0, bytes);
  void *const inputs[] = {in};
  void *const outputs[] = {out};
  EXPECT(hipMemsetAsync(out, 0, bytes, stream) == hipSuccess);
  EXPECT(hipMemsetAsync(busy, 1, busyBytes, stream) == hipSuccess);
  EXPECT(hipMemcpyAsync(in, hostIn, bytes, hipMemcpyHostToDevice, stream) ==
         hipSuccess);
  EXPECT(hipep_pytorch_run_graph(executable, inputs, 1, outputs, 1, stream) ==
         HIPEP_PYTORCH_OK);
  EXPECT(hipMemcpyAsync(hostOut, out, bytes, hipMemcpyDeviceToHost, stream) ==
         hipSuccess);
  EXPECT(hipStreamSynchronize(stream) == hipSuccess);
  EXPECT(std::memcmp(hostOut, input.data(), bytes) == 0);
  (void)hipHostFree(hostIn);
  (void)hipHostFree(hostOut);
}

static void testRunOnCallerStream() {
  hipep_pytorch_executable *executable = compile(kIdentity, HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  const std::vector<float> input = {1, 2, 3, 4, 5, 6};
  const size_t busyBytes = size_t(256) << 20;
  void *busy = nullptr;
  EXPECT(hipMalloc(&busy, busyBytes) == hipSuccess);
  void *in = deviceBuffer(std::vector<float>(6, 0.f));
  void *out = deviceBuffer(std::vector<float>(6, 0.f));
  hipStream_t stream = nullptr;
  EXPECT(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
  // Run twice: the second run reuses the executable after its stream was
  // exchanged and restored.
  for (int run = 0; run < 2; ++run)
    runOrderedOnStream(executable, stream, busy, busyBytes, in, out, input);

  // The default stream, selected with null.
  runOrderedOnStream(executable, nullptr, busy, busyBytes, in, out, input);
  (void)hipStreamDestroy(stream);
  (void)hipFree(busy);
  (void)hipFree(in);
  (void)hipFree(out);
  hipep_pytorch_release_graph(executable);
}

static void testKernelOnDefaultStream() {
  hipep_pytorch_executable *executable = compile(kMatMul, HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  void *a = deviceBuffer({1, 2, 3, 4, 5, 6});
  void *b = deviceBuffer({1, 0, 0, 1, 1, 1});
  void *out = deviceBuffer(std::vector<float>(4, 0.f));
  void *const inputs[] = {a, b};
  void *const outputs[] = {out};
  EXPECT(hipep_pytorch_run_graph(executable, inputs, 2, outputs, 1, nullptr) ==
         HIPEP_PYTORCH_OK);
  EXPECT(readBack(out, 4) == std::vector<float>({4, 5, 10, 11}));
  (void)hipFree(a);
  (void)hipFree(b);
  (void)hipFree(out);
  hipep_pytorch_release_graph(executable);
}

static void testAliasedOutput() {
  hipep_pytorch_executable *executable = compile(kIdentity, HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  const std::vector<float> input = {6, 5, 4, 3, 2, 1};
  void *buffer = deviceBuffer(input);
  void *const inputs[] = {buffer};
  void *const outputs[] = {buffer};
  EXPECT(hipep_pytorch_run_graph(executable, inputs, 1, outputs, 1, nullptr) ==
         HIPEP_PYTORCH_OK);
  EXPECT(readBack(buffer, 6) == input);
  (void)hipFree(buffer);
  hipep_pytorch_release_graph(executable);
}

static void testTwoOutputs() {
  hipep_pytorch_executable *executable = compile(kTwoOutputs, HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  const std::vector<float> input = {1, 2, 3, 4, 5, 6};
  void *in = deviceBuffer(input);
  void *a = deviceBuffer(std::vector<float>(6, 0.f));
  void *b = deviceBuffer(std::vector<float>(6, 0.f));
  void *const inputs[] = {in};
  void *const outputs[] = {a, b};
  EXPECT(hipep_pytorch_input_count(executable) == 1);
  EXPECT(hipep_pytorch_output_count(executable) == 2);
  EXPECT(hipep_pytorch_run_graph(executable, inputs, 1, outputs, 2, nullptr) ==
         HIPEP_PYTORCH_OK);
  EXPECT(readBack(a, 6) == input);
  EXPECT(readBack(b, 6) == input);
  // Outputs may not overlap each other.
  void *const same[] = {a, a};
  EXPECT(hipep_pytorch_run_graph(executable, inputs, 1, same, 2, nullptr) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  (void)hipFree(in);
  (void)hipFree(a);
  (void)hipFree(b);
  hipep_pytorch_release_graph(executable);
}

static void testCompileOptions() {
  // Rejected before the device is selected, so no graph is compiled.
  for (const char *options :
       {"{", "{\"unknown\": 1}", "{\"skip_constant_data\": true}",
        "{\"output_mode\": \"NATIVE\"}", "{\"opt_level\": 4}"}) {
    hipep_pytorch_executable *none = nullptr;
    EXPECT(hipep_pytorch_compile_mlir(kIdentity, std::strlen(kIdentity), 0,
                                      options,
                                      &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
    EXPECT(none == nullptr);
  }
  for (const char *options :
       {"", "{}", "{\"opt_level\": 0, \"verbose\": false}"}) {
    hipep_pytorch_executable *executable = nullptr;
    EXPECT(hipep_pytorch_compile_mlir(kIdentity, std::strlen(kIdentity), 0,
                                      options,
                                      &executable) == HIPEP_PYTORCH_OK);
    hipep_pytorch_release_graph(executable);
  }
}

static void testInvalidArguments() {
  hipep_pytorch_executable *executable = compile(kIdentity, HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  void *in = deviceBuffer(std::vector<float>(6, 1.f));
  void *out = deviceBuffer(std::vector<float>(6, 0.f));
  void *const inputs[] = {in};
  void *const outputs[] = {out};
  void *const nullBuffer[] = {nullptr};
  EXPECT(hipep_pytorch_run_graph(nullptr, inputs, 1, outputs, 1, nullptr) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_run_graph(executable, inputs, 2, outputs, 1, nullptr) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_run_graph(executable, inputs, 1, outputs, 2, nullptr) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_run_graph(executable, nullBuffer, 1, outputs, 1,
                                 nullptr) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_run_graph(executable, inputs, 1, nullBuffer, 1,
                                 nullptr) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  (void)hipFree(in);
  (void)hipFree(out);
  hipep_pytorch_release_graph(executable);

  hipep_pytorch_executable *none = nullptr;
  EXPECT(hipep_pytorch_compile_mlir(nullptr, 0, 0, nullptr, &none) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_compile_mlir(kIdentity, std::strlen(kIdentity), -1,
                                    nullptr,
                                    &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  const std::string malformed = "module { func.func @main(";
  EXPECT(hipep_pytorch_compile_mlir(malformed.data(), malformed.size(), 0,
                                    nullptr,
                                    &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(none == nullptr);
  compile(kUnsupported, HIPEP_PYTORCH_UNSUPPORTED);
}

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::fprintf(stderr, "no HIP device available\n");
    return 1;
  }
  EXPECT(hipep_pytorch_abi_version() == HIPEP_PYTORCH_ABI_VERSION);
  EXPECT(hipep_pytorch_capabilities_json() != nullptr);
  testRejectedDeviceDoesNotLock(devices);
  // Every torch.operator the frontend lowers must be published so capability
  // driven importers route it here.
  const char *capabilities = hipep_pytorch_capabilities_json();
  for (const char *name : {"aten.sort.stable", "aten.argsort.stable"})
    EXPECT(capabilities && std::strstr(capabilities, name) != nullptr);
  testDescriptors();
  testRunOnCallerStream();
  testKernelOnDefaultStream();
  testAliasedOutput();
  testTwoOutputs();
  testInvalidArguments();
  testCompileOptions();
  if (failures)
    std::fprintf(stderr, "%d expectation(s) failed\n", failures);
  return failures ? 1 : 0;
}
