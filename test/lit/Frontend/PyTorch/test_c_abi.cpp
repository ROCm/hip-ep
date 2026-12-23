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

// The weight has no data in the text; its contents arrive as a blob.
static const char *kBlobWeight = R"(
module {
  func.func @main(%arg0: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %0 = torch.vtensor.literal(dense_resource<hipep_blob_1> : tensor<2x3xf32>) : !torch.vtensor<[2,3],f32>
    return %0 : !torch.vtensor<[2,3],f32>
  }
}
)";

// Two literals of one weight, as a tied embedding and output head are. MLIR
// names the second handle hipep_blob_0_1.
static const char *kBlobTwice = R"(
module {
  func.func @main(%arg0: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) {
    %0 = torch.vtensor.literal(dense_resource<hipep_blob_0> : tensor<2x3xf32>) : !torch.vtensor<[2,3],f32>
    %1 = torch.vtensor.literal(dense_resource<hipep_blob_0_1> : tensor<2x3xf32>) : !torch.vtensor<[2,3],f32>
    return %0, %1 : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>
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

// Two inputs that share the batch symbol, as torch.export writes them.
static const char *kDynamicAdd = R"(
module {
  func.func @main(%arg0: !torch.vtensor<[?,3],f32>, %arg1: !torch.vtensor<[?,3],f32>) -> !torch.vtensor<[?,3],f32> {
    %int1 = torch.constant.int 1
    %0 = torch.symbolic_int "s0" {min_val = 2, max_val = 8} : !torch.int
    torch.bind_symbolic_shape %arg0, [%0], affine_map<()[s0] -> (s0, 3)> : !torch.vtensor<[?,3],f32>
    torch.bind_symbolic_shape %arg1, [%0], affine_map<()[s0] -> (s0, 3)> : !torch.vtensor<[?,3],f32>
    %1 = torch.aten.add.Tensor %arg0, %arg1, %int1 : !torch.vtensor<[?,3],f32>, !torch.vtensor<[?,3],f32>, !torch.int -> !torch.vtensor<[?,3],f32>
    torch.bind_symbolic_shape %1, [%0], affine_map<()[s0] -> (s0, 3)> : !torch.vtensor<[?,3],f32>
    return %1 : !torch.vtensor<[?,3],f32>
  }
}
)";

// The only input size is s0 + s1, which fixes neither symbol, and the result
// is static. The export's constraint cannot be evaluated for any call.
static const char *kUndeterminedSymbols = R"(
module {
  func.func @main(%arg0: !torch.vtensor<[?,3],f32>) -> !torch.vtensor<[3],f32> {
    %int0 = torch.constant.int 0
    %false = torch.constant.bool false
    %none = torch.constant.none
    %0 = torch.symbolic_int "s0" {min_val = 1, max_val = 8} : !torch.int
    %1 = torch.symbolic_int "s1" {min_val = 1, max_val = 8} : !torch.int
    torch.bind_symbolic_shape %arg0, [%0, %1], affine_map<()[s0, s1] -> (s0 + s1, 3)> : !torch.vtensor<[?,3],f32>
    %2 = torch.prim.ListConstruct %int0 : (!torch.int) -> !torch.list<int>
    %3 = torch.aten.sum.dim_IntList %arg0, %2, %false, %none : !torch.vtensor<[?,3],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[3],f32>
    return %3 : !torch.vtensor<[3],f32>
  }
}
)";

// The batch symbol has no practical upper bound.
static const char *kUnboundedBatch = R"(
module {
  func.func @main(%arg0: !torch.vtensor<[?,3],f32>) -> !torch.vtensor<[?,3],f32> {
    %int1 = torch.constant.int 1
    %0 = torch.symbolic_int "s0" {min_val = 2, max_val = 9223372036854775806} : !torch.int
    torch.bind_symbolic_shape %arg0, [%0], affine_map<()[s0] -> (s0, 3)> : !torch.vtensor<[?,3],f32>
    %1 = torch.aten.add.Tensor %arg0, %arg0, %int1 : !torch.vtensor<[?,3],f32>, !torch.vtensor<[?,3],f32>, !torch.int -> !torch.vtensor<[?,3],f32>
    torch.bind_symbolic_shape %1, [%0], affine_map<()[s0] -> (s0, 3)> : !torch.vtensor<[?,3],f32>
    return %1 : !torch.vtensor<[?,3],f32>
  }
}
)";

// The output size 8 * s0 + 4 wraps modulo 2^64 for s0 = 2^61, and a wrapped
// size would pass for a small, valid one.
static const char *kOverflowingOutput = R"(
module {
  func.func @main(%arg0: !torch.vtensor<[?,3],f32>) -> !torch.vtensor<[?,3],f32> {
    %int1 = torch.constant.int 1
    %0 = torch.symbolic_int "s0" {min_val = 1, max_val = 4611686018427387904} : !torch.int
    torch.bind_symbolic_shape %arg0, [%0], affine_map<()[s0] -> (s0, 3)> : !torch.vtensor<[?,3],f32>
    %1 = torch.aten.add.Tensor %arg0, %arg0, %int1 : !torch.vtensor<[?,3],f32>, !torch.vtensor<[?,3],f32>, !torch.int -> !torch.vtensor<[?,3],f32>
    torch.bind_symbolic_shape %1, [%0], affine_map<()[s0] -> (s0 * 8 + 4, 3)> : !torch.vtensor<[?,3],f32>
    return %1 : !torch.vtensor<[?,3],f32>
  }
}
)";

// The input size s0 * s1 is not linear in the symbols. The runtime cannot
// check it, so the conversion must not rely on it: the graph is refused.
static const char *kProductBinding = R"(
module {
  func.func @main(%arg0: !torch.vtensor<[?,3],f32>) -> !torch.vtensor<[3],f32> {
    %int0 = torch.constant.int 0
    %false = torch.constant.bool false
    %none = torch.constant.none
    %0 = torch.symbolic_int "s0" {min_val = 1, max_val = 2} : !torch.int
    %1 = torch.symbolic_int "s1" {min_val = 1, max_val = 2} : !torch.int
    torch.bind_symbolic_shape %arg0, [%0, %1], affine_map<()[s0, s1] -> (s0 * s1, 3)> : !torch.vtensor<[?,3],f32>
    %2 = torch.prim.ListConstruct %int0 : (!torch.int) -> !torch.list<int>
    %3 = torch.aten.sum.dim_IntList %arg0, %2, %false, %none : !torch.vtensor<[?,3],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[3],f32>
    return %3 : !torch.vtensor<[3],f32>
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
  const int32_t status = hipep_pytorch_compile_mlir(
      text, std::strlen(text), nullptr, 0, 0, nullptr, &executable);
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
  EXPECT(hipep_pytorch_compile_mlir(kIdentity, std::strlen(kIdentity), nullptr,
                                    0, devices, nullptr,
                                    &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  if (devices > 1) {
    EXPECT(hipep_pytorch_compile_mlir(kIdentity, std::strlen(kIdentity),
                                      nullptr, 0, 1, nullptr,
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
    EXPECT(hipep_pytorch_compile_mlir(kIdentity, std::strlen(kIdentity),
                                      nullptr, 0, 0, options,
                                      &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
    EXPECT(none == nullptr);
  }
  for (const char *options :
       {"", "{}", "{\"opt_level\": 0, \"verbose\": false}"}) {
    hipep_pytorch_executable *executable = nullptr;
    EXPECT(hipep_pytorch_compile_mlir(kIdentity, std::strlen(kIdentity),
                                      nullptr, 0, 0, options,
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
  EXPECT(hipep_pytorch_compile_mlir(nullptr, 0, nullptr, 0, 0, nullptr,
                                    &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_compile_mlir(kIdentity, std::strlen(kIdentity), nullptr,
                                    0, -1, nullptr,
                                    &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_compile_mlir(kIdentity, std::strlen(kIdentity), nullptr,
                                    1, 0, nullptr,
                                    &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  const std::string malformed = "module { func.func @main(";
  EXPECT(hipep_pytorch_compile_mlir(malformed.data(), malformed.size(), nullptr,
                                    0, 0, nullptr,
                                    &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(none == nullptr);
  compile(kUnsupported, HIPEP_PYTORCH_UNSUPPORTED);
}

// One executable, compiled once, runs at every size in the exported range and
// rejects sizes that violate the export's constraints.
static void testDynamicShapes() {
  hipep_pytorch_executable *executable = compile(kDynamicAdd, HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  EXPECT(hipep_pytorch_is_dynamic(executable) == 1);
  EXPECT(hipep_pytorch_symbol_count(executable) == 1);
  const char *name = nullptr;
  int64_t min = 0, max = 0;
  EXPECT(hipep_pytorch_get_symbol(executable, 0, &name, &min, &max) ==
         HIPEP_PYTORCH_OK);
  EXPECT(name && std::strcmp(name, "s0") == 0 && min == 2 && max == 8);
  EXPECT(hipep_pytorch_get_symbol(executable, 1, &name, &min, &max) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);

  hipep_pytorch_tensor_desc desc{};
  EXPECT(hipep_pytorch_get_input_desc(executable, 0, &desc) ==
         HIPEP_PYTORCH_OK);
  EXPECT(desc.rank == 2 && desc.sizes[0] == -1 && desc.sizes[1] == 3);
  EXPECT(desc.strides[0] == 3 && desc.strides[1] == 1);
  EXPECT(hipep_pytorch_get_output_desc(executable, 0, &desc) ==
         HIPEP_PYTORCH_OK);
  EXPECT(desc.sizes[0] == -1 && desc.sizes[1] == 3);

  for (const int64_t batch : {2, 5, 8}) {
    const size_t count = static_cast<size_t>(batch) * 3;
    std::vector<float> a(count), b(count);
    for (size_t i = 0; i < count; ++i) {
      a[i] = static_cast<float>(i);
      b[i] = 100.f + static_cast<float>(i);
    }
    void *in[2] = {deviceBuffer(a), deviceBuffer(b)};
    void *out = deviceBuffer(std::vector<float>(count, -1.f));
    const int64_t sizes[4] = {batch, 3, batch, 3};
    int64_t outSizes[2] = {0, 0};
    EXPECT(hipep_pytorch_output_shapes(executable, sizes, 4, outSizes, 2) ==
           HIPEP_PYTORCH_OK);
    EXPECT(outSizes[0] == batch && outSizes[1] == 3);
    EXPECT(hipep_pytorch_run_graph_shaped(executable, in, 2, sizes, 4, &out, 1,
                                          nullptr) == HIPEP_PYTORCH_OK);
    const auto result = readBack(out, count);
    for (size_t i = 0; i < count; ++i)
      EXPECT(result[i] == a[i] + b[i]);
    (void)hipFree(in[0]);
    (void)hipFree(in[1]);
    (void)hipFree(out);
  }

  // Violations of the export's constraints never reach the GPU.
  void *buffers[2] = {nullptr, nullptr};
  void *out = nullptr;
  int64_t outSizes[2] = {0, 0};
  const int64_t outOfRange[4] = {9, 3, 9, 3};
  EXPECT(hipep_pytorch_output_shapes(executable, outOfRange, 4, outSizes, 2) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  const int64_t belowRange[4] = {1, 3, 1, 3};
  EXPECT(hipep_pytorch_output_shapes(executable, belowRange, 4, outSizes, 2) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  const int64_t mismatched[4] = {4, 3, 5, 3};
  EXPECT(hipep_pytorch_output_shapes(executable, mismatched, 4, outSizes, 2) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  const int64_t wrongStatic[4] = {4, 2, 4, 2};
  EXPECT(hipep_pytorch_output_shapes(executable, wrongStatic, 4, outSizes, 2) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_output_shapes(executable, mismatched, 3, outSizes, 2) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  const int64_t valid[4] = {4, 3, 4, 3};
  buffers[0] = buffers[1] = out = reinterpret_cast<void *>(0x1000);
  EXPECT(hipep_pytorch_run_graph_shaped(executable, buffers, 2, mismatched, 4,
                                        &out, 1, nullptr) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  // The fixed-size entry point refuses a graph with dynamic sizes.
  EXPECT(hipep_pytorch_run_graph(executable, buffers, 2, &out, 1, nullptr) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_output_shapes(executable, valid, 4, outSizes, 2) ==
         HIPEP_PYTORCH_OK);
  hipep_pytorch_release_graph(executable);
}

// A constraint that no input size resolves is rejected, not assumed true.
static void testUndeterminedSymbols() {
  hipep_pytorch_executable *executable =
      compile(kUndeterminedSymbols, HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  const int64_t sizes[2] = {4, 3};
  int64_t outSizes[1] = {0};
  EXPECT(hipep_pytorch_output_shapes(executable, sizes, 2, outSizes, 1) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  hipep_pytorch_release_graph(executable);
}

// Sizes whose tensor would not fit in int64 bytes are refused before any
// allocation or overlap check can wrap.
static void testOversizedOutput() {
  hipep_pytorch_executable *executable =
      compile(kUnboundedBatch, HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  const int64_t huge[2] = {int64_t(1) << 62, 3};
  int64_t outSizes[2] = {0, 0};
  EXPECT(hipep_pytorch_output_shapes(executable, huge, 2, outSizes, 2) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  const int64_t small[2] = {4, 3};
  EXPECT(hipep_pytorch_output_shapes(executable, small, 2, outSizes, 2) ==
         HIPEP_PYTORCH_OK);
  hipep_pytorch_release_graph(executable);
}

// A shape expression that overflows int64 is refused instead of wrapping to a
// small size that passes the checks after it.
static void testShapeExpressionOverflow() {
  hipep_pytorch_executable *executable =
      compile(kOverflowingOutput, HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  int64_t outSizes[2] = {0, 0};
  const int64_t wraps[2] = {int64_t(1) << 61, 3};
  EXPECT(hipep_pytorch_output_shapes(executable, wraps, 2, outSizes, 2) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  const int64_t small[2] = {4, 3};
  EXPECT(hipep_pytorch_output_shapes(executable, small, 2, outSizes, 2) ==
         HIPEP_PYTORCH_OK);
  EXPECT(outSizes[0] == 36 && outSizes[1] == 3);
  hipep_pytorch_release_graph(executable);
}

// A binding the runtime cannot check is refused at compile time, not skipped
// when the input sizes are validated.
static void testNonLinearInputBinding() {
  hipep_pytorch_executable *executable =
      compile(kProductBinding, HIPEP_PYTORCH_UNSUPPORTED);
  EXPECT(executable == nullptr);
}

// The shaped calls also work for a static executable.
static void testShapedOnStaticGraph() {
  hipep_pytorch_executable *executable = compile(kIdentity, HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  EXPECT(hipep_pytorch_is_dynamic(executable) == 0);
  EXPECT(hipep_pytorch_symbol_count(executable) == 0);
  const int64_t sizes[2] = {2, 3};
  int64_t outSizes[2] = {0, 0};
  EXPECT(hipep_pytorch_output_shapes(executable, sizes, 2, outSizes, 2) ==
         HIPEP_PYTORCH_OK);
  EXPECT(outSizes[0] == 2 && outSizes[1] == 3);
  const int64_t wrong[2] = {3, 3};
  EXPECT(hipep_pytorch_output_shapes(executable, wrong, 2, outSizes, 2) ==
         HIPEP_PYTORCH_INVALID_ARGUMENT);
  hipep_pytorch_release_graph(executable);
}

// A literal that names a hipep_blob_N resource reads its contents from the
// caller's blob, and a blob that does not fit its literal is rejected.
static void testBlobLiteral() {
  const std::vector<float> weights = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  const std::vector<float> unused = {9.f};
  const hipep_pytorch_blob blobs[] = {
      {unused.data(), unused.size() * sizeof(float)},
      {weights.data(), weights.size() * sizeof(float)}};

  hipep_pytorch_executable *executable = nullptr;
  EXPECT(hipep_pytorch_compile_mlir(kBlobWeight, std::strlen(kBlobWeight),
                                    blobs, 2, 0, nullptr,
                                    &executable) == HIPEP_PYTORCH_OK);
  if (executable) {
    void *in = deviceBuffer(std::vector<float>(6, -1.f));
    void *out = deviceBuffer(std::vector<float>(6, 0.f));
    void *const inputs[] = {in};
    void *const outputs[] = {out};
    EXPECT(hipep_pytorch_run_graph(executable, inputs, 1, outputs, 1,
                                   nullptr) == HIPEP_PYTORCH_OK);
    EXPECT(readBack(out, 6) == weights);
    (void)hipFree(in);
    (void)hipFree(out);
    hipep_pytorch_release_graph(executable);
  }

  hipep_pytorch_executable *none = nullptr;
  const size_t length = std::strlen(kBlobWeight);
  // Index 1 does not exist in a table of one blob.
  EXPECT(hipep_pytorch_compile_mlir(kBlobWeight, length, blobs, 1, 0, nullptr,
                                    &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  // A blob of five elements where the literal needs six.
  const hipep_pytorch_blob wrongSize[] = {blobs[0], {weights.data(), 20}};
  EXPECT(hipep_pytorch_compile_mlir(kBlobWeight, length, wrongSize, 2, 0,
                                    nullptr,
                                    &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(hipep_pytorch_compile_mlir(kBlobWeight, length, nullptr, 0, 0, nullptr,
                                    &none) == HIPEP_PYTORCH_INVALID_ARGUMENT);
  EXPECT(none == nullptr);
}

// Literals that share a weight bind to the same blob, including the one whose
// key MLIR uniquified.
static void testBlobSharedByTwoLiterals() {
  const std::vector<float> weights = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  const hipep_pytorch_blob blobs[] = {
      {weights.data(), weights.size() * sizeof(float)}};
  hipep_pytorch_executable *executable = nullptr;
  EXPECT(hipep_pytorch_compile_mlir(kBlobTwice, std::strlen(kBlobTwice), blobs,
                                    1, 0, nullptr,
                                    &executable) == HIPEP_PYTORCH_OK);
  if (!executable)
    return;
  void *in = deviceBuffer(std::vector<float>(6, -1.f));
  void *a = deviceBuffer(std::vector<float>(6, 0.f));
  void *b = deviceBuffer(std::vector<float>(6, 0.f));
  void *const inputs[] = {in};
  void *const outputs[] = {a, b};
  EXPECT(hipep_pytorch_run_graph(executable, inputs, 1, outputs, 2, nullptr) ==
         HIPEP_PYTORCH_OK);
  EXPECT(readBack(a, 6) == weights);
  EXPECT(readBack(b, 6) == weights);
  (void)hipFree(in);
  (void)hipFree(a);
  (void)hipFree(b);
  hipep_pytorch_release_graph(executable);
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
  // The Python importer keeps exactly these ops whole; see keep_whole_ops.
  const char *keepWhole =
      capabilities ? std::strstr(capabilities, "\"keep_whole\"") : nullptr;
  EXPECT(keepWhole != nullptr);
  for (const char *name : {"aten.scaled_dot_product_attention",
                           "aten.native_layer_norm", "aten.native_group_norm"})
    EXPECT(keepWhole && std::strstr(keepWhole, name) != nullptr);
  testDescriptors();
  testRunOnCallerStream();
  testKernelOnDefaultStream();
  testAliasedOutput();
  testTwoOutputs();
  testInvalidArguments();
  testCompileOptions();
  testDynamicShapes();
  testUndeterminedSymbols();
  testOversizedOutput();
  testShapeExpressionOverflow();
  testNonLinearInputBinding();
  testShapedOnStaticGraph();
  testBlobLiteral();
  testBlobSharedByTwoLiterals();
  if (failures)
    std::fprintf(stderr, "%d expectation(s) failed\n", failures);
  return failures ? 1 : 0;
}
