/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "BlasWarmup.h"

#include "hip/Frontend/Ggml/GgmlTensor.h"

#ifdef HIPEP_BACKEND_BLAS_WARMUP
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>

#include "llvm/Support/DynamicLibrary.h"
#endif

#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace hipep_backend {
namespace {

#ifdef HIPEP_BACKEND_BLAS_WARMUP
/// hipBLASLt's entry points, from the library the runtime's code calls
/// (loaded with it; the library links no BLAS of its own).
struct Functions {
  decltype(&hipblasLtCreate) create = nullptr;
  decltype(&hipblasLtDestroy) destroy = nullptr;
  decltype(&hipblasLtMatmulDescCreate) descCreate = nullptr;
  decltype(&hipblasLtMatmulDescDestroy) descDestroy = nullptr;
  decltype(&hipblasLtMatmulDescSetAttribute) descSet = nullptr;
  decltype(&hipblasLtMatrixLayoutCreate) layoutCreate = nullptr;
  decltype(&hipblasLtMatrixLayoutDestroy) layoutDestroy = nullptr;
  decltype(&hipblasLtMatmulPreferenceCreate) preferenceCreate = nullptr;
  decltype(&hipblasLtMatmulPreferenceDestroy) preferenceDestroy = nullptr;
  decltype(&hipblasLtMatmulAlgoGetHeuristic) heuristic = nullptr;
  decltype(&hipblasLtMatmul) matmul = nullptr;
  bool loaded = false;
};

const Functions &functions() {
  static const Functions resolved = [] {
    Functions f;
#ifdef _WIN32
    const char *names[] = {"hipblaslt.dll", "libhipblaslt.dll"};
#else
    const char *names[] = {"libhipblaslt.so"};
#endif
    for (const char *name : names) {
      llvm::sys::DynamicLibrary library =
          llvm::sys::DynamicLibrary::getPermanentLibrary(name);
      if (!library.isValid())
        continue;
      const auto get = [&](auto &function, const char *symbol) {
        function =
            reinterpret_cast<std::remove_reference_t<decltype(function)>>(
                library.getAddressOfSymbol(symbol));
        return function != nullptr;
      };
      f.loaded = get(f.create, "hipblasLtCreate") &&
                 get(f.destroy, "hipblasLtDestroy") &&
                 get(f.descCreate, "hipblasLtMatmulDescCreate") &&
                 get(f.descDestroy, "hipblasLtMatmulDescDestroy") &&
                 get(f.descSet, "hipblasLtMatmulDescSetAttribute") &&
                 get(f.layoutCreate, "hipblasLtMatrixLayoutCreate") &&
                 get(f.layoutDestroy, "hipblasLtMatrixLayoutDestroy") &&
                 get(f.preferenceCreate, "hipblasLtMatmulPreferenceCreate") &&
                 get(f.preferenceDestroy, "hipblasLtMatmulPreferenceDestroy") &&
                 get(f.heuristic, "hipblasLtMatmulAlgoGetHeuristic") &&
                 get(f.matmul, "hipblasLtMatmul");
      if (f.loaded)
        break;
    }
    return f;
  }();
  return resolved;
}

/// A product of `type` as the runtime runs a product by a weight (the
/// weight hipBLASLt's A, transposed; F32 accumulation and scales), of zeros,
/// on a stream of its own: hipBLASLt loads the type's kernels as it runs it.
void runProduct(int device, hipDataType type) {
  const Functions &f = functions();
  if (!f.loaded || hipSetDevice(device) != hipSuccess)
    return;
  constexpr int64_t kSize = 128;
  constexpr size_t kBytes = kSize * kSize * 2;
  hipStream_t stream = nullptr;
  void *a = nullptr, *b = nullptr, *c = nullptr;
  hipblasLtHandle_t handle = nullptr;
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t layout = nullptr;
  hipblasLtMatmulPreference_t preference = nullptr;
  if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess &&
      hipMalloc(&a, kBytes) == hipSuccess &&
      hipMalloc(&b, kBytes) == hipSuccess &&
      hipMalloc(&c, kBytes) == hipSuccess &&
      hipMemsetAsync(a, 0, kBytes, stream) == hipSuccess &&
      hipMemsetAsync(b, 0, kBytes, stream) == hipSuccess &&
      f.create(&handle) == HIPBLAS_STATUS_SUCCESS &&
      f.descCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) ==
          HIPBLAS_STATUS_SUCCESS &&
      f.layoutCreate(&layout, type, kSize, kSize, kSize) ==
          HIPBLAS_STATUS_SUCCESS &&
      f.preferenceCreate(&preference) == HIPBLAS_STATUS_SUCCESS) {
    const hipblasOperation_t transposed = HIPBLAS_OP_T, plain = HIPBLAS_OP_N;
    hipblasLtMatmulHeuristicResult_t result{};
    int found = 0;
    const float alpha = 1.0f, beta = 0.0f;
    if (f.descSet(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &transposed,
                  sizeof(transposed)) == HIPBLAS_STATUS_SUCCESS &&
        f.descSet(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &plain, sizeof(plain)) ==
            HIPBLAS_STATUS_SUCCESS &&
        f.heuristic(handle, desc, layout, layout, layout, layout, preference, 1,
                    &result, &found) == HIPBLAS_STATUS_SUCCESS &&
        found > 0)
      (void)f.matmul(handle, desc, &alpha, a, layout, b, layout, &beta, c,
                     layout, c, layout, &result.algo, nullptr, 0, stream);
    (void)hipStreamSynchronize(stream);
  }
  if (preference)
    f.preferenceDestroy(preference);
  if (layout)
    f.layoutDestroy(layout);
  if (desc)
    f.descDestroy(desc);
  if (handle)
    f.destroy(handle);
  for (void *buffer : {a, b, c})
    if (buffer)
      (void)hipFree(buffer);
  if (stream)
    (void)hipStreamDestroy(stream);
}
#endif

struct Warmups {
  std::mutex mutex;
  std::set<std::pair<int, std::string>> started;
  std::vector<std::thread> threads;

  // A process that exits while one runs waits for it.
  ~Warmups() {
    for (std::thread &thread : threads)
      if (thread.joinable())
        thread.join();
  }
};

Warmups &warmups() {
  static Warmups instance;
  return instance;
}

} // namespace

void warmHalfProducts(int device,
                      const hip::ggml::capture::SplitDescription &description) {
#ifdef HIPEP_BACKEND_BLAS_WARMUP
  // The compiler makes half-precision products only of a graph without state
  // (an encoder's), by weights of the type.
  const auto &tensors = description.tensors;
  for (const auto &tensor : tensors)
    if (tensor.cache)
      return;
  for (const auto &tensor : tensors) {
    if (tensor.op != "MUL_MAT" || tensor.src[0] < 0)
      continue;
    const auto &weight = tensors[static_cast<size_t>(tensor.src[0])];
    const std::string name = hip::ggml::typeName(weight.type).value_or("");
    if (!weight.weight || (name != "f16" && name != "bf16"))
      continue;
    Warmups &all = warmups();
    std::lock_guard<std::mutex> lock(all.mutex);
    if (!all.started.insert({device, name}).second)
      continue;
    // The library resolved here, on the thread that asks, not the product's.
    if (!functions().loaded)
      return;
    const hipDataType type = name == "f16" ? HIP_R_16F : HIP_R_16BF;
    all.threads.emplace_back([device, type] { runProduct(device, type); });
  }
#else
  (void)device;
  (void)description;
#endif
}

} // namespace hipep_backend
