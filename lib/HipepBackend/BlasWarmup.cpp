/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// On MSVC the HIP host API must precede the LLVM headers (as in Engine.cpp).
#ifdef HIPEP_BACKEND_BLAS_WARMUP
#include <hip/hip_runtime_api.h>
#endif

#include "BlasWarmup.h"

#include "hip/Conversion/GgmlToHip/MulMatProducts.h"
#include "hip/Frontend/Ggml/GgmlTensor.h"

#ifdef HIPEP_BACKEND_BLAS_WARMUP
#include "llvm/Support/DynamicLibrary.h"

#include <cstdint>
#endif

#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace hipep_backend {
namespace {

#ifdef HIPEP_BACKEND_BLAS_WARMUP
/// The part of hipBLASLt's C API this calls, as hipblaslt.h declares it: the
/// header includes hip_runtime.h, which a host compiler (MSVC) does not
/// build, and the library is looked up at run time anyway. Its handles and
/// descriptors are pointers, its enumerations ints.
namespace lt {
using Status = int;                             // hipblasStatus_t
using DataType = int;                           // hipDataType
constexpr DataType kR32F = 0;                   // HIP_R_32F
constexpr DataType kR16F = 2;                   // HIP_R_16F
constexpr DataType kR16BF = 14;                 // HIP_R_16BF
constexpr Status kSuccess = 0;                  // HIPBLAS_STATUS_SUCCESS
constexpr int kCompute32F = 2;                  // HIPBLAS_COMPUTE_32F
constexpr int kOpN = 111, kOpT = 112;           // hipblasOperation_t
constexpr int kDescTransA = 0, kDescTransB = 1; // HIPBLASLT_MATMUL_DESC_TRANS*
} // namespace lt

/// hipBLASLt's entry points, from the library the runtime's code calls
/// (loaded with it; the library links no BLAS of its own).
struct Functions {
  lt::Status (*create)(void **) = nullptr;
  lt::Status (*destroy)(void *) = nullptr;
  lt::Status (*descCreate)(void **, int, lt::DataType) = nullptr;
  lt::Status (*descDestroy)(void *) = nullptr;
  lt::Status (*descSet)(void *, int, const void *, size_t) = nullptr;
  lt::Status (*layoutCreate)(void **, lt::DataType, uint64_t, uint64_t,
                             int64_t) = nullptr;
  lt::Status (*layoutDestroy)(void *) = nullptr;
  // The algorithm (hipblasLtMatmulAlgo_t *) is null: hipBLASLt picks one.
  lt::Status (*matmul)(void *, void *, const void *, const void *, void *,
                       const void *, void *, const void *, const void *, void *,
                       void *, void *, const void *, void *, size_t,
                       hipStream_t) = nullptr;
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
                 get(f.matmul, "hipblasLtMatmul");
      if (f.loaded)
        break;
    }
    return f;
  }();
  return resolved;
}

/// A product of `type` (`elementBytes` an element) as the runtime runs a
/// product by a weight (the weight hipBLASLt's A, transposed; F32
/// accumulation and scales), of zeros, on a stream of its own: hipBLASLt
/// loads the type's kernels as it runs it.
void runProduct(int device, lt::DataType type, size_t elementBytes) {
  const Functions &f = functions();
  if (!f.loaded || hipSetDevice(device) != hipSuccess)
    return;
  constexpr int64_t kSize = 128;
  const size_t bytes = kSize * kSize * elementBytes;
  hipStream_t stream = nullptr;
  void *a = nullptr, *b = nullptr, *c = nullptr;
  void *handle = nullptr, *desc = nullptr, *layout = nullptr;
  if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess &&
      hipMalloc(&a, bytes) == hipSuccess &&
      hipMalloc(&b, bytes) == hipSuccess &&
      hipMalloc(&c, bytes) == hipSuccess &&
      hipMemsetAsync(a, 0, bytes, stream) == hipSuccess &&
      hipMemsetAsync(b, 0, bytes, stream) == hipSuccess &&
      f.create(&handle) == lt::kSuccess &&
      f.descCreate(&desc, lt::kCompute32F, lt::kR32F) == lt::kSuccess &&
      f.layoutCreate(&layout, type, kSize, kSize, kSize) == lt::kSuccess) {
    const int32_t transposed = lt::kOpT, plain = lt::kOpN;
    const float alpha = 1.0f, beta = 0.0f;
    if (f.descSet(desc, lt::kDescTransA, &transposed, sizeof(transposed)) ==
            lt::kSuccess &&
        f.descSet(desc, lt::kDescTransB, &plain, sizeof(plain)) == lt::kSuccess)
      (void)f.matmul(handle, desc, &alpha, a, layout, b, layout, &beta, c,
                     layout, c, layout, /*algo=*/nullptr, nullptr, 0, stream);
    (void)hipStreamSynchronize(stream);
  }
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
  /// (device, MulMatGemm) of the products started.
  std::set<std::pair<int, int>> started;
  std::vector<std::thread> threads;

  /// Joins the products started so far.
  void join() {
    std::vector<std::thread> running;
    {
      std::lock_guard<std::mutex> lock(mutex);
      running.swap(threads);
    }
    for (std::thread &thread : running)
      if (thread.joinable())
        thread.join();
  }

  // A process that exits without closing the library waits for them too.
  ~Warmups() { join(); }
};

Warmups &warmups() {
  static Warmups instance;
  return instance;
}

} // namespace

void waitForWarmups() { warmups().join(); }

void warmEncoderProducts(
    int device, const hip::ggml::capture::SplitDescription &description) {
#ifdef HIPEP_BACKEND_BLAS_WARMUP
  using mlir::hip::MulMatGemm;
  using mlir::hip::MulMatWeight;
  // An encoder's products (a graph without state) by dense weights, as the
  // lowering picks them for its many rows (MulMatProducts.h, halfRows): the
  // hipBLASLt product each runs.
  const auto &tensors = description.tensors;
  for (const auto &tensor : tensors)
    if (tensor.cache)
      return;
  for (const auto &tensor : tensors) {
    if (tensor.op != "MUL_MAT" || tensor.src[0] < 0)
      continue;
    const auto &weight = tensors[static_cast<size_t>(tensor.src[0])];
    const std::string name = hip::ggml::typeName(weight.type).value_or("");
    if (!weight.weight || (name != "f32" && name != "f16" && name != "bf16"))
      continue;
    const MulMatWeight kind = name == "f32"   ? MulMatWeight::F32
                              : name == "f16" ? MulMatWeight::F16
                                              : MulMatWeight::BF16;
    const std::optional<mlir::hip::MulMatProduct> product =
        mlir::hip::selectMulMatProduct(kind, /*halfRows=*/true,
                                       tensor.opParams[0], tensor.opParams[3]);
    const MulMatGemm gemm =
        product ? mlir::hip::gemmOf(*product) : MulMatGemm::None;
    if (gemm == MulMatGemm::None)
      continue;
    Warmups &all = warmups();
    std::lock_guard<std::mutex> lock(all.mutex);
    if (!all.started.insert({device, static_cast<int>(gemm)}).second)
      continue;
    // The library resolved here, on the thread that asks, not the product's.
    if (!functions().loaded)
      return;
    const lt::DataType type = gemm == MulMatGemm::F32   ? lt::kR32F
                              : gemm == MulMatGemm::F16 ? lt::kR16F
                                                        : lt::kR16BF;
    const size_t bytes = gemm == MulMatGemm::F32 ? 4 : 2;
    all.threads.emplace_back(
        [device, type, bytes] { runProduct(device, type, bytes); });
  }
#else
  (void)device;
  (void)description;
#endif
}

} // namespace hipep_backend
