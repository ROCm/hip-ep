/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Benchmarked perfConfig selection. See RocMlirAutotune.h for why this lives
// in LibHipCompiler rather than in hip-rocmlir-compiler's main().

#include "hip/Compiler/RocMlir/RocMlirAutotune.h"

#include "hip/Compiler/RocMlir/AdaptiveBenchmark.h"
#include "hip/Compiler/RocMlir/RocMlirKernelCompiler.h"
#include "hip/InitAllPasses.h"
#include "nearest_conv_tune.h"
// hip_get_env, not std::getenv: this runs inside the static-CRT EP DLL, whose
// CRT cannot see env vars the host process sets afterwards.
#include "hip/debug_log.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/IR/RockTuningParamAttrInterface.h"
#include "mlir/Dialect/Rock/Tuning/RockTuning.h"
#include "mlir/InitRocMLIRDialects.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/raw_ostream.h"

// After the MLIR/LLVM headers: the HIP headers pull in platform definitions
// that collide otherwise. Through rocMLIR's portable wrapper rather than
// <hip/hip_runtime.h>: the LLVM headers above define __has_attribute to 0,
// which sends HIP into a vector-type fallback cl.exe cannot parse. See
// RocMlirKernelCompiler.cpp.
#if defined(HIPDNN_EP_LINK_HIP_HOST) && defined(HIPDNN_HIP_RUNTIME_LIB)
#define HIPDNN_EP_HAVE_HIP_RUNTIME 1
#include "mlir/Support/HipRuntime.h"
#ifndef _WIN32
#include <dlfcn.h>
#endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace mlir {
namespace hip {

const char *autotuneSpaceName(AutotuneSpace space) {
  switch (space) {
  case AutotuneSpace::Quick:
    return "quick";
  case AutotuneSpace::Full:
    return "full";
  case AutotuneSpace::Exhaustive:
    return "exhaustive";
  }
  return "unknown";
}

bool parseAutotuneSpace(StringRef name, AutotuneSpace &out) {
  if (name == "quick")
    out = AutotuneSpace::Quick;
  else if (name == "full")
    out = AutotuneSpace::Full;
  else if (name == "exhaustive")
    out = AutotuneSpace::Exhaustive;
  else
    return false;
  return true;
}

bool rocMlirSkipBenchmarking() {
  // Unset benchmarks. "0" benchmarks. A present empty string skips, and so
  // does any other value: that is what `env && strcmp(env, "0") != 0` did in
  // the tool. hip_get_env returns "" for both unset and empty, so it would
  // turn an explicit empty value back into benchmarking. hip_env_lookup keeps
  // presence, via GetEnvironmentVariableA on Windows, where the static-CRT EP
  // DLL cannot see the host CRT environment.
  std::string value;
  if (!hip_env_lookup("HIP_ROCMLIR_SKIP_BENCHMARKING", value))
    return false;
  return value != "0";
}

bool rocMlirAutotuneSpace(const ::hip::compiler::RocMlirSettings &settings,
                          AutotuneSpace &out) {
  if (rocMlirSkipBenchmarking())
    return false;
  const std::string &mode = settings.autotune;
  if (mode.empty()) {
    out = AutotuneSpace::Quick;
    return true;
  }
  if (parseAutotuneSpace(mode, out))
    return true;
  if (settings.autotuneFromOption)
    llvm::errs()
        << "warning: unknown provider option "
        << ::hip::compiler::kRocMlirAutotuneOption << "='" << mode
        << "'; using quick. Set HIP_ROCMLIR_SKIP_BENCHMARKING=1 to "
           "skip benchmarking (expected quick, full, or exhaustive).\n";
  else
    llvm::errs()
        << "warning: unknown HIPDNN_EP_ROCMLIR_AUTOTUNE='" << mode
        << "'; using quick. Set HIP_ROCMLIR_SKIP_BENCHMARKING=1 to "
           "skip benchmarking (expected quick, full, or exhaustive).\n";
  out = AutotuneSpace::Quick;
  return true;
}

const char *autotuneBenchmarkName(AutotuneBenchmark benchmark) {
  switch (benchmark) {
  case AutotuneBenchmark::Adaptive:
    return "adaptive";
  case AutotuneBenchmark::Simple:
    return "simple";
  }
  return "unknown";
}

bool parseAutotuneBenchmark(StringRef name, AutotuneBenchmark &out) {
  if (name == "adaptive")
    out = AutotuneBenchmark::Adaptive;
  else if (name == "simple")
    out = AutotuneBenchmark::Simple;
  else
    return false;
  return true;
}

llvm::DenseMap<unsigned, int64_t> autotuneKeyCountArguments(func::FuncOp func) {
  llvm::DenseMap<unsigned, int64_t> counts;
  if (func.isExternal())
    return counts;
  Block *entry = &func.getBody().front();
  func.walk([&](rock::AttentionOp attention) {
    Value last = attention.getLastValidKVIndex();
    auto values = dyn_cast<ShapedType>(attention.getValues().getType());
    if (!last || !values || values.getRank() != 3)
      return;
    // The values are [G, T, Hv], or [G, Hv, T] when transposed.
    const int64_t keys = values.getDimSize(attention.getVTransposed() ? 2 : 1);
    if (ShapedType::isDynamic(keys))
      return;
    // The integer arguments the index is computed from.
    llvm::SmallVector<Value, 4> worklist = {last};
    llvm::SmallPtrSet<Operation *, 8> visited;
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      if (auto argument = dyn_cast<BlockArgument>(value)) {
        auto type = dyn_cast<ShapedType>(argument.getType());
        if (argument.getOwner() == entry && type &&
            isa<IntegerType>(type.getElementType()))
          counts[argument.getArgNumber()] = keys;
        continue;
      }
      Operation *producer = value.getDefiningOp();
      if (visited.insert(producer).second)
        llvm::append_range(worklist, producer->getOperands());
    }
  });
  return counts;
}

void rocMlirAutotuneBenchmarkFromEnv(AutotuneBenchmark &out) {
  std::string mode = hip_get_env("HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH");
  if (mode.empty() || parseAutotuneBenchmark(mode, out))
    return;
  llvm::errs() << "warning: ignoring unknown HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH='"
               << mode << "' (expected adaptive or simple)\n";
}

bool rocMlirNearestConfigFromEnv() {
  return hip_env_is_on("HIPDNN_EP_ROCMLIR_NEAREST_CONFIG");
}

// A fused epilogue op (arith/math on whole tensors) that leaves coordinates
// unchanged, so the store path can be followed through it.
static bool isElementwiseEpilogue(Operation *op) {
  if (!op || op->getNumResults() != 1 || op->getNumRegions() != 0 ||
      op->getNumOperands() == 0)
    return false;
  StringRef dialect = op->getName().getDialectNamespace();
  return (dialect == "arith" || dialect == "math") &&
         isa<RankedTensorType>(op->getResult(0).getType());
}

// True when `value` is computed from the kernel's main rock op (conv, gemm,
// attention, ...) through views and elementwise epilogue ops only, as opposed
// to a bias, residual or broadcast constant joined in the epilogue.
static bool reachesKernelOp(Value value, int depth = 0) {
  Operation *op = value.getDefiningOp();
  if (!op || depth > 64)
    return false;
  if (auto view = dyn_cast<rock::TransformOp>(op))
    return reachesKernelOp(view.getInput(), depth + 1);
  if (isElementwiseEpilogue(op))
    return llvm::any_of(op->getOperands(), [&](Value operand) {
      return reachesKernelOp(operand, depth + 1);
    });
  return op->getName().getDialectNamespace() == "rock";
}

std::string rocMlirOutputOrder(ModuleOp module) {
  Operation *store = nullptr;
  module.walk([&](Operation *op) {
    if (op->getName().getStringRef() == "rock.store")
      store = op;
  });
  if (!store || store->getNumOperands() == 0)
    return {};
  // Compose the views the stored value is built from: stored coordinates ->
  // coordinates of the kernel result the views start from. Elementwise
  // epilogue ops keep coordinates, so the walk continues through the operand
  // that carries the kernel result (a transpose fused before a trailing mul
  // sits behind the mul).
  Value value = store->getOperand(0);
  std::optional<AffineMap> toResult;
  while (true) {
    if (auto view = value.getDefiningOp<rock::TransformOp>()) {
      AffineMap map = view.getTransform().getMap().getValue();
      toResult = toResult ? map.compose(*toResult) : map;
      value = view.getInput();
      continue;
    }
    Operation *op = value.getDefiningOp();
    if (!isElementwiseEpilogue(op))
      break;
    auto main = llvm::find_if(op->getOperands(), [&](Value operand) {
      return operand.getType() == value.getType() && reachesKernelOp(operand);
    });
    if (main == op->getOperands().end())
      break;
    value = *main;
  }
  auto resultType = dyn_cast<RankedTensorType>(value.getType());
  auto storedType = dyn_cast<RankedTensorType>(store->getOperand(0).getType());
  if (!toResult || !resultType || !storedType || !resultType.hasStaticShape() ||
      storedType.getRank() != 1 || toResult->getNumDims() != 1 ||
      toResult->getNumSymbols() != 0 ||
      toResult->getNumResults() != resultType.getRank())
    return {};
  // Walk the stored (linear) index up through the dims in the order they
  // advance: at stride s the next dim to move is the one whose coordinate is
  // 1 while every other coordinate is 0.
  ArrayRef<int64_t> shape = resultType.getShape();
  const int64_t rank = resultType.getRank();
  SmallVector<int64_t> order;
  SmallVector<bool> placed(rank, false);
  int64_t stride = 1;
  int64_t nonUnit = 0;
  for (int64_t extent : shape)
    nonUnit += extent > 1 ? 1 : 0;
  for (int64_t step = 0; step < nonUnit; ++step) {
    SmallVector<int64_t> coords = toResult->compose(ArrayRef<int64_t>{stride});
    int64_t moved = -1;
    for (int64_t dim = 0; dim < rank; ++dim) {
      if (coords[dim] == 0)
        continue;
      if (coords[dim] != 1 || moved != -1 || placed[dim] || shape[dim] <= 1)
        return {};
      moved = dim;
    }
    if (moved == -1)
      return {};
    order.push_back(moved);
    placed[moved] = true;
    stride *= shape[moved];
  }
  // Row-major: the non-unit dims advance last dim first.
  if (llvm::is_sorted(llvm::reverse(order)))
    return {};
  std::string text;
  for (auto [index, dim] : llvm::enumerate(order)) {
    if (index)
      text.push_back(',');
    text += std::to_string(dim);
  }
  return text;
}

LogicalResult rocMlirProblemKey(ModuleOp module,
                                llvm::SmallVectorImpl<char> &key) {
  if (failed(rock::getTuningProblemStr(module, key)))
    return failure();
  std::string order = rocMlirOutputOrder(module);
  if (!order.empty()) {
    StringRef suffix = " -outputOrder=";
    key.append(suffix.begin(), suffix.end());
    key.append(order.begin(), order.end());
  }
  return success();
}

#ifdef HIPDNN_EP_HAVE_HIP_RUNTIME

namespace {

#ifdef _WIN32
// Declared rather than including <windows.h>, whose macros collide with the
// MLIR/LLVM headers above. Same pattern as include/hip/debug_log.h and the
// single-symbol lookup in RocMlirKernelCompiler.cpp.
extern "C" __declspec(dllimport) void *__stdcall GetModuleHandleA(const char *);
extern "C" __declspec(dllimport) void *__stdcall LoadLibraryExA(const char *,
                                                                void *,
                                                                unsigned long);
extern "C" __declspec(dllimport) void *__stdcall GetProcAddress(void *,
                                                                const char *);
// From libloaderapi.h. System32 plus the application/AddDllDirectory set;
// notably excludes the working directory and PATH, which users can write to.
#define HIPDNN_LOADER_SEARCH_SYSTEM32 0x00000800
#define HIPDNN_LOADER_SEARCH_DEFAULT_DIRS 0x00001000
#endif

// LibHipCompiler is headers-only against hip::host on purpose: hip-compiler
// links it but only compiles, and a load-time HIP import stops it starting
// where no driver is installed. Benchmarking needs to allocate, launch, and
// time real kernels, so it needs ~18 functions rather than the one
// resolveRocMlirArch looks up. Resolving them at call time keeps the
// dependency out of the import table. Types and launch macros come from the
// HIP headers, which this library does have; only the calls need indirection.
void *hipRuntimeHandle() {
  static void *handle = []() -> void * {
#ifdef _WIN32
    // Already-loaded first: the EP runs inside a process that has HIP mapped.
    if (void *mod = GetModuleHandleA(HIPDNN_HIP_RUNTIME_LIB))
      return mod;
    // Restricted search: the name is unqualified, and the default order would
    // also trust the working directory and PATH.
    return LoadLibraryExA(HIPDNN_HIP_RUNTIME_LIB, nullptr,
                          HIPDNN_LOADER_SEARCH_SYSTEM32 |
                              HIPDNN_LOADER_SEARCH_DEFAULT_DIRS);
#else
    if (void *mod = dlopen(HIPDNN_HIP_RUNTIME_LIB, RTLD_LAZY | RTLD_NOLOAD))
      return mod;
    return dlopen(HIPDNN_HIP_RUNTIME_LIB, RTLD_LAZY);
#endif
  }();
  return handle;
}

void *hipRuntimeSymbol(const char *name) {
  void *mod = hipRuntimeHandle();
  if (!mod)
    return nullptr;
#ifdef _WIN32
  return GetProcAddress(mod, name);
#else
  return dlsym(mod, name);
#endif
}

#define HIPDNN_LOADER_STRINGIFY_(x) #x
#define HIPDNN_LOADER_STRINGIFY(x) HIPDNN_LOADER_STRINGIFY_(x)

// The unversioned hipGetDeviceProperties export fills the R0000 layout, not
// the hipDeviceProp_t declared by the header.
// Return type and parameter list stay separate so the same entry can spell
// both a member declarator -- `ret (*name) params` -- and a cast target --
// `ret (*) params`. A single function-pointer type cannot do both.
#define HIPDNN_HIP_RUNTIME_FUNCTIONS(X)                                        \
  X(hipGetDevice, hipError_t, (int *))                                         \
  X(hipGetDevicePropertiesR0600, hipError_t, (hipDeviceProp_t *, int))         \
  X(hipGetLastError, hipError_t, ())                                           \
  X(hipGetErrorString, const char *, (hipError_t))                             \
  X(hipStreamCreate, hipError_t, (hipStream_t *))                              \
  X(hipStreamDestroy, hipError_t, (hipStream_t))                               \
  X(hipStreamSynchronize, hipError_t, (hipStream_t))                           \
  X(hipMalloc, hipError_t, (void **, size_t))                                  \
  X(hipFree, hipError_t, (void *))                                             \
  X(hipMemsetAsync, hipError_t, (void *, int, size_t, hipStream_t))            \
  X(hipMemsetD8Async, hipError_t,                                              \
    (hipDeviceptr_t, unsigned char, size_t, hipStream_t))                      \
  X(hipMemsetD16Async, hipError_t,                                             \
    (hipDeviceptr_t, unsigned short, size_t, hipStream_t))                     \
  X(hipMemsetD32Async, hipError_t, (hipDeviceptr_t, int, size_t, hipStream_t)) \
  X(hipMemcpy, hipError_t, (void *, const void *, size_t, hipMemcpyKind))      \
  X(hipModuleLoadData, hipError_t, (hipModule_t *, const void *))              \
  X(hipModuleUnload, hipError_t, (hipModule_t))                                \
  X(hipModuleGetFunction, hipError_t,                                          \
    (hipFunction_t *, hipModule_t, const char *))                              \
  X(hipModuleLaunchKernel, hipError_t,                                         \
    (hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned,          \
     unsigned, unsigned, hipStream_t, void **, void **))                       \
  X(hipEventCreate, hipError_t, (hipEvent_t *))                                \
  X(hipEventDestroy, hipError_t, (hipEvent_t))                                 \
  X(hipEventRecord, hipError_t, (hipEvent_t, hipStream_t))                     \
  X(hipEventElapsedTime, hipError_t, (float *, hipEvent_t, hipEvent_t))

// Resolved together on first use, all or nothing: a partial table would fail
// deep inside a benchmark loop instead of at the point where the caller can
// still fall back to the default perfConfig.
struct HipRuntime {
#define HIPDNN_DECLARE_FN(name, ret, params) ret(*name) params = nullptr;
  HIPDNN_HIP_RUNTIME_FUNCTIONS(HIPDNN_DECLARE_FN)
#undef HIPDNN_DECLARE_FN

  bool complete = false;
};

const HipRuntime &hipRuntime() {
  static HipRuntime table = [] {
    HipRuntime t;
    bool ok = hipRuntimeHandle() != nullptr;
#define HIPDNN_RESOLVE_FN(name, ret, params)                                   \
  if (ok) {                                                                    \
    t.name = reinterpret_cast<ret(*) params>(                                  \
        hipRuntimeSymbol(HIPDNN_LOADER_STRINGIFY(name)));                      \
    ok = t.name != nullptr;                                                    \
  }
    HIPDNN_HIP_RUNTIME_FUNCTIONS(HIPDNN_RESOLVE_FN)
#undef HIPDNN_RESOLVE_FN
    t.complete = ok;
    return t;
  }();
  return table;
}

rock::TuningParamSetKind toRockKind(AutotuneSpace space) {
  switch (space) {
  case AutotuneSpace::Quick:
    return rock::TuningParamSetKind::Quick;
  case AutotuneSpace::Full:
    return rock::TuningParamSetKind::Full;
  case AutotuneSpace::Exhaustive:
    return rock::TuningParamSetKind::Exhaustive;
  }
  return rock::TuningParamSetKind::Quick;
}

double millisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

bool getBufferSize(Type type, size_t &bytes) {
  auto shaped = dyn_cast<ShapedType>(type);
  if (!shaped || !shaped.hasStaticShape())
    return false;

  Type elementType = shaped.getElementType();
  uint64_t elementBits =
      elementType.isIndex() ? 64 : elementType.getIntOrFloatBitWidth();
  int64_t elements = shaped.getNumElements();
  if (elements <= 0 || elementBits == 0)
    return false;

  uint64_t numElements = static_cast<uint64_t>(elements);
  if (numElements > std::numeric_limits<uint64_t>::max() / elementBits)
    return false;
  uint64_t totalBits = numElements * elementBits;
  uint64_t totalBytes = totalBits / 8 + (totalBits % 8 != 0);
  if (totalBytes > std::numeric_limits<size_t>::max())
    return false;
  bytes = static_cast<size_t>(totalBytes);
  return true;
}

// Benchmark inputs in the ranges MIGraphX generates: floats in [-1, 1) and
// small integers. All-zero inputs let the hardware skip work and draw less
// power, so they can rank candidates differently from real data. The pattern
// repeats every kPatternElements elements; returns false for sub-byte element
// types, which stay zero-filled.
constexpr size_t kPatternElements = 64 * 1024;

bool fillBenchmarkPattern(Type elementType, uint64_t seed,
                          std::vector<uint8_t> &pattern) {
  const unsigned bits =
      elementType.isIndex() ? 64 : elementType.getIntOrFloatBitWidth();
  if (bits == 0 || bits % 8 != 0)
    return false;
  const unsigned elementBytes = bits / 8;
  pattern.resize(kPatternElements * elementBytes);

  uint64_t state = 0x9E3779B97F4A7C15ull ^ seed;
  auto next = [&state] {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545F4914F6CDD1Dull;
  };
  auto store = [&](size_t element, const llvm::APInt &value) {
    for (unsigned byte = 0; byte < elementBytes; ++byte)
      pattern[element * elementBytes + byte] =
          static_cast<uint8_t>(value.extractBitsAsZExtValue(8, byte * 8));
  };

  auto floatType = dyn_cast<FloatType>(elementType);
  const bool isUnsigned = elementType.isUnsignedInteger();
  for (size_t element = 0; element < kPatternElements; ++element) {
    uint64_t random = next();
    if (floatType) {
      // The top 53 bits scaled into [0, 2).
      double value = -1.0 + static_cast<double>(random >> 11) * 0x1.0p-52;
      llvm::APFloat converted(value);
      bool losesInfo = false;
      (void)converted.convert(floatType.getFloatSemantics(),
                              llvm::APFloat::rmNearestTiesToEven, &losesInfo);
      // Formats without a sign bit turn negative values into NaN.
      if (converted.isNaN()) {
        converted = llvm::APFloat(std::fabs(value));
        (void)converted.convert(floatType.getFloatSemantics(),
                                llvm::APFloat::rmNearestTiesToEven, &losesInfo);
      }
      store(element, converted.bitcastToAPInt());
      continue;
    }
    int64_t value = isUnsigned ? static_cast<int64_t>(random % 8)
                               : static_cast<int64_t>(random % 8) - 4;
    store(element, llvm::APInt(bits, static_cast<uint64_t>(value),
                               /*isSigned=*/!isUnsigned));
  }
  return true;
}

// The pattern of an integer argument that holds `value` in every element.
void fillConstantPattern(Type elementType, int64_t value,
                         std::vector<uint8_t> &pattern) {
  const unsigned bits = elementType.getIntOrFloatBitWidth();
  const unsigned elementBytes = bits / 8;
  llvm::APInt element(bits, static_cast<uint64_t>(value), /*isSigned=*/true,
                      /*implicitTrunc=*/true);
  pattern.resize(kPatternElements * elementBytes);
  for (size_t at = 0; at < pattern.size(); ++at)
    pattern[at] = static_cast<uint8_t>(
        element.extractBitsAsZExtValue(8, (at % elementBytes) * 8));
}

// Dialects the backend pipeline needs, built once. DialectRegistry is
// move-only; each worker context reads this registry while loading its own
// copy of the dialects. A throwaway context loads them on the calling thread
// first so dialect static init is not raced by the pool.
DialectRegistry &autotuneRegistry() {
  static DialectRegistry registry = [] {
    DialectRegistry reg;
    ::hip::compiler::registerAllDialects(reg);
    registerRocMLIRDialects(reg);
    return reg;
  }();
  return registry;
}

void ensureDialectsLoaded() {
  static bool loaded = [] {
    MLIRContext warmup(autotuneRegistry(), MLIRContext::Threading::DISABLED);
    warmup.loadAllAvailableDialects();
    return true;
  }();
  (void)loaded;
}

// One perfConfig compile. A private context is required: PassManager::run is
// not safe on two modules that share an MLIRContext. The post-high-level rock
// module is parsed from text so workers never touch the caller's IR.
bool compilePerfConfig(StringRef rockModule, StringRef arch,
                       StringRef perfConfig, CompiledKernel &out) {
  MLIRContext context(autotuneRegistry(), MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  ParserConfig parserConfig(&context);
  OwningOpRef<ModuleOp> parsed =
      parseSourceString<ModuleOp>(rockModule, parserConfig);
  if (!parsed)
    return false;
  ModuleOp parsedModule = *parsed;
  if (!perfConfig.empty() && !rock::tuningSetStr(parsedModule, perfConfig))
    return false;
  return compileRocMlirBackend(parsedModule, arch, perfConfig, out);
}

struct CompiledCandidate {
  std::string perfConfig;
  CompiledKernel kernel;
  bool compiled = false;
};

// A kernel whose problem key already has a winner. Only its own symbol needs
// compiling; benchmarking happened on the first kernel with that key.
struct DeferredCacheHit {
  std::string kernelName;
  std::string rockModule;
  std::string perfConfig;
  std::string cacheKey;
  CompiledKernel kernel;
  bool compiled = false;
};

// One entry per kernel whose problem key has not been seen yet. Candidates are
// filled with perfConfig strings here and compiled together later.
struct DeferredSearch {
  std::string kernelName;
  std::string rockModule;
  std::string cacheKey;
  std::vector<CompiledCandidate> candidates;
};

// A later kernel whose problem is already queued for search. The winning
// perfConfig is not known until that search is benchmarked, so the compile
// waits for the winner pool.
struct PendingWinnerCompile {
  std::string kernelName;
  std::string rockModule;
  std::string cacheKey;
};

// Device buffers for one kernel's arguments, filled by fillBenchmarkPattern.
// The candidates of one search share them. Sized from the func
// signature, so every argument must be statically shaped.
class AutotuneBuffers {
public:
  AutotuneBuffers() = default;
  AutotuneBuffers(const AutotuneBuffers &) = delete;
  AutotuneBuffers &operator=(const AutotuneBuffers &) = delete;

  ~AutotuneBuffers() {
    const HipRuntime &fns = hipRuntime();
    for (void *buffer : deviceBuffers)
      if (buffer)
        (void)fns.hipFree(buffer);
    if (stream)
      (void)fns.hipStreamDestroy(stream);
  }

  bool initialize(ModuleOp module, const AutotuneOptions &options);

  hipStream_t getStream() const { return stream; }
  std::vector<void *> &getDeviceBuffers() { return deviceBuffers; }
  size_t getBufferBytes(size_t index) const { return bufferBytes[index]; }

private:
  hipStream_t stream = nullptr;
  std::vector<void *> deviceBuffers;
  std::vector<size_t> bufferBytes;
};

} // namespace

// Holds one compile's search state. Instance-scoped rather than process-global
// so concurrent sessions cannot consume each other's queues.
struct RocMlirAutotuner::Impl {
  std::string arch;
  AutotuneOptions options;
  rock::TuningParamSetKind kind;
  AutotunePhaseTimes times;
  bool usable = false;
  // Chip the benchmarks run on, without the target triple suffix. Shipped
  // tables whose gpu_arch is a different device are skipped.
  std::string deviceGfx;
  bool fileCacheArchWarned = false;

  // Winners for this compile, same role as MIGraphX's problem cache. The first
  // kernel with a given problem key is searched; every other kernel with that
  // key compiles only the winning perfConfig. The problem string carries the
  // chip and the conv/gemm shape but not which space produced the winner, so
  // the kind is part of the key. The binary is not reused: each outlined kernel
  // has its own symbol and must be compiled.
  llvm::StringMap<std::string> winnerCache;
  // The subset of winnerCache that a search produced, by the same key. A lookup
  // hit goes into winnerCache too (a tile borrowed from the problem cache,
  // which may be a neighbor's), but not here: only these are measurements, and
  // only these are written back by updateProblemCacheFile.
  llvm::StringMap<std::string> measuredWinners;
  // perfConfigs from the problem cache that failed to compile for this
  // problem. The next lookup skips them and takes the next nearest tile.
  llvm::StringMap<std::vector<std::string>> rejectedSolutions;
  ProblemCacheLut problemCache;
  bool problemCacheLoaded = false;
  std::vector<DeferredSearch> searches;
  std::vector<DeferredCacheHit> cacheHits;
  std::vector<PendingWinnerCompile> pendingWinners;
  llvm::StringSet<> searchesInFlight;

  // RocMlirEmbedOptions holds function_refs, which do not own their callable.
  // The callbacks live here so they outlive installInto's caller frame.
  std::function<bool(ModuleOp, StringRef, CompiledKernel &)> compileOneFn;
  std::function<bool(llvm::StringMap<CompiledKernel> &)> finishFn;

  Impl(StringRef archIn, const AutotuneOptions &opts)
      : arch(archIn.str()), options(opts), kind(toRockKind(opts.space)) {}

  llvm::raw_ostream *log() const { return options.log; }
  // Per-candidate detail: one line per config per kernel.
  llvm::raw_ostream *detail() const {
    return options.verbose ? options.log : nullptr;
  }

  // Diagnostics always go to errs(): a failed benchmark changes which config
  // ships, so it is not something a silent caller should miss.
  bool reportError(hipError_t status, StringRef operation) const {
    if (status == hipSuccess)
      return true;
    llvm::errs() << "error: " << operation
                 << " failed: " << hipRuntime().hipGetErrorString(status)
                 << "\n";
    return false;
  }

  std::string cacheKeyFor(StringRef problem) const {
    std::string key;
    key.reserve(problem.size() + 16);
    key.append(autotuneSpaceName(options.space));
    key.push_back('\n');
    key.append(problem.data(), problem.size());
    return key;
  }

  // Width of the perfConfig compile pool. Every config is queued; this only
  // bounds how many rocMLIR backend compiles run at once. Unset uses one job
  // per hardware thread. GPU benchmarking stays serial either way.
  unsigned compileJobs(unsigned numConfigs) const {
    unsigned jobs = std::thread::hardware_concurrency();
    if (jobs == 0)
      jobs = 1;
    std::string env = hip_get_env("HIP_ROCMLIR_COMPILE_JOBS");
    if (!env.empty()) {
      unsigned parsed = 0;
      if (!StringRef(env).getAsInteger(10, parsed) && parsed > 0)
        jobs = parsed;
      else
        llvm::errs() << "warning: ignoring invalid HIP_ROCMLIR_COMPILE_JOBS='"
                     << env << "'\n";
    }
    return std::max(1u, std::min(jobs, numConfigs));
  }

  bool checkDevice();
  bool launch(hipFunction_t function, const CompiledKernel &kernel,
              AutotuneBuffers &buffers) const;
  // `warmupLaunches` untimed launches, then `nruns` event pairs around
  // `bundle` launches each. Returns the interquartile mean per launch.
  std::optional<double> timeLaunches(hipFunction_t function,
                                     const CompiledKernel &kernel,
                                     AutotuneBuffers &buffers,
                                     unsigned warmupLaunches, unsigned bundle,
                                     unsigned nruns) const;
  // Times the compiled candidates with options.benchmark and keeps the
  // fastest.
  bool pickWinner(std::vector<CompiledCandidate> &candidates,
                  StringRef kernelName, ModuleOp benchModule,
                  std::string &bestConfig, CompiledKernel &winner);
  bool autotuneKernel(ModuleOp module, StringRef kernelName,
                      CompiledKernel &out, bool deferCacheHits);
  void compileAndBenchmarkSearches(llvm::StringMap<CompiledKernel> &byKernel);
  void compileDeferredCacheHits(llvm::StringMap<CompiledKernel> &byKernel);
  const ProblemCacheLut &loadedProblemCache();
  bool checkProblemCacheFile(std::string &error);
  bool problemCacheActive() const;
  std::optional<std::string>
  searchLut(const ProblemCacheLut &lut, StringRef problem,
            const std::vector<std::string> &rejected);
  std::optional<std::string>
  lookupShippedLut(StringRef problem, const std::vector<std::string> &rejected);
  std::optional<std::string>
  lookupExternalCache(StringRef problem,
                      const std::vector<std::string> &rejected);
  bool updateProblemCacheFile() const;
  // A kernel whose search or compile fails is reported and left without a
  // binary in `byKernel`. The other kernels still compile: the embed decides
  // whether the kernel runs as its hip ops or fails the module.
  void finish(llvm::StringMap<CompiledKernel> &byKernel) {
    compileAndBenchmarkSearches(byKernel);
    compileDeferredCacheHits(byKernel);
  }
};

namespace {

bool AutotuneBuffers::initialize(ModuleOp module,
                                 const AutotuneOptions &options) {
  const HipRuntime &fns = hipRuntime();
  auto funcs = module.getOps<func::FuncOp>();
  if (funcs.empty()) {
    llvm::errs() << "error: autotune module has no function\n";
    return false;
  }
  func::FuncOp func = *funcs.begin();
  llvm::SmallVector<Type> kernelArgTypes(func.getArgumentTypes());
  llvm::append_range(kernelArgTypes, func.getResultTypes());

  if (kernelArgTypes.empty()) {
    llvm::errs() << "error: autotune kernel has no buffer arguments\n";
    return false;
  }
  if (fns.hipStreamCreate(&stream) != hipSuccess) {
    llvm::errs() << "error: hipStreamCreate failed\n";
    return false;
  }

  const llvm::DenseMap<unsigned, int64_t> keyCounts =
      autotuneKeyCountArguments(func);
  std::vector<uint8_t> pattern;
  for (auto [argIndex, type] : llvm::enumerate(kernelArgTypes)) {
    size_t bytes = 0;
    if (!getBufferSize(type, bytes)) {
      llvm::errs() << "error: autotune requires statically-shaped "
                      "tensor/memref kernel arguments; unsupported type: "
                   << type << "\n";
      return false;
    }
    void *buffer = nullptr;
    if (hipError_t status = fns.hipMalloc(&buffer, bytes);
        status != hipSuccess) {
      llvm::errs() << "error: hipMalloc failed for " << bytes
                   << " bytes: " << fns.hipGetErrorString(status) << "\n";
      return false;
    }
    deviceBuffers.push_back(buffer);
    bufferBytes.push_back(bytes);
    Type elementType = cast<ShapedType>(type).getElementType();
    auto keyCount = keyCounts.find(static_cast<unsigned>(argIndex));
    const bool wholeBytes = elementType.isIntOrFloat() &&
                            elementType.getIntOrFloatBitWidth() % 8 == 0;
    if (keyCount != keyCounts.end() && wholeBytes) {
      fillConstantPattern(elementType, keyCount->second, pattern);
    } else if (!fillBenchmarkPattern(elementType, argIndex, pattern)) {
      if (hipError_t status = fns.hipMemsetAsync(buffer, 0, bytes, stream);
          status != hipSuccess) {
        llvm::errs() << "error: hipMemsetAsync failed: "
                     << fns.hipGetErrorString(status) << "\n";
        return false;
      }
      continue;
    }
    for (size_t offset = 0; offset < bytes; offset += pattern.size()) {
      size_t chunk = std::min(pattern.size(), bytes - offset);
      if (hipError_t status =
              fns.hipMemcpy(static_cast<uint8_t *>(buffer) + offset,
                            pattern.data(), chunk, hipMemcpyHostToDevice);
          status != hipSuccess) {
        llvm::errs() << "error: hipMemcpy failed: "
                     << fns.hipGetErrorString(status) << "\n";
        return false;
      }
    }
  }
  (void)options;
  // Named, like the failures above: this is where an async fault from the
  // memsets above actually surfaces, and reporting it as a bare false left the
  // caller with nothing but a generic deferred-compilation failure.
  if (hipError_t status = fns.hipStreamSynchronize(stream);
      status != hipSuccess) {
    llvm::errs() << "error: hipStreamSynchronize failed: "
                 << fns.hipGetErrorString(status) << "\n";
    return false;
  }
  return true;
}

} // namespace

bool RocMlirAutotuner::Impl::checkDevice() {
  const HipRuntime &fns = hipRuntime();
  if (!fns.complete) {
    llvm::errs() << "warning: rocMLIR autotuning requested but the HIP runtime "
                    "could not be loaded; keeping the default perfConfig\n";
    return false;
  }
  int device = 0;
  hipDeviceProp_t properties{};
  if (!reportError(fns.hipGetDevice(&device), "hipGetDevice") ||
      !reportError(fns.hipGetDevicePropertiesR0600(&properties, device),
                   "hipGetDeviceProperties"))
    return false;
  StringRef requestedArch = StringRef(arch).split(':').first;
  StringRef deviceArch = StringRef(properties.gcnArchName).split(':').first;
  deviceGfx = deviceArch.str();
  if (requestedArch != deviceArch)
    llvm::errs() << "warning: autotuning for " << requestedArch << " on device "
                 << deviceArch << "; compiled candidates may not load\n";
  return true;
}

bool RocMlirAutotuner::Impl::launch(hipFunction_t function,
                                    const CompiledKernel &kernel,
                                    AutotuneBuffers &buffers) const {
  const HipRuntime &fns = hipRuntime();
  std::vector<void *> &deviceBuffers = buffers.getDeviceBuffers();
  // The arguments rocMLIR marks rock.prefill are filled before every launch,
  // as at inference, so a split-K candidate is both correct and timed with
  // its fill.
  for (const KernelPrefill &prefill : kernel.prefills) {
    if (prefill.argIndex < 0 ||
        static_cast<size_t>(prefill.argIndex) >= deviceBuffers.size())
      return false;
    auto *device = static_cast<hipDeviceptr_t>(deviceBuffers[prefill.argIndex]);
    size_t count =
        buffers.getBufferBytes(prefill.argIndex) / prefill.elementBytes;
    hipError_t status = hipErrorInvalidValue;
    if (prefill.elementBytes == 1)
      status = fns.hipMemsetD8Async(device,
                                    static_cast<unsigned char>(prefill.pattern),
                                    count, buffers.getStream());
    else if (prefill.elementBytes == 2)
      status = fns.hipMemsetD16Async(
          device, static_cast<unsigned short>(prefill.pattern), count,
          buffers.getStream());
    else if (prefill.elementBytes == 4)
      status = fns.hipMemsetD32Async(
          device, static_cast<int>(static_cast<uint32_t>(prefill.pattern)),
          count, buffers.getStream());
    if (!reportError(status, "hipMemsetD*Async(prefill)"))
      return false;
  }
  size_t kernargSize = deviceBuffers.size() * sizeof(void *);
  void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, deviceBuffers.data(),
                    HIP_LAUNCH_PARAM_BUFFER_SIZE, &kernargSize,
                    HIP_LAUNCH_PARAM_END};
  (void)fns.hipGetLastError();
  hipError_t status = fns.hipModuleLaunchKernel(
      function, static_cast<unsigned>(kernel.gridSize), 1, 1,
      static_cast<unsigned>(kernel.blockSize), 1, 1, 0, buffers.getStream(),
      nullptr, config);
  // Both statuses, unconditionally: `&&` would skip hipGetLastError whenever
  // the launch call itself reported an error, leaving that error sticky for
  // whatever HIP call runs next -- which is a different candidate's benchmark,
  // so one bad perfConfig would be blamed on its successor.
  const bool launchOk = reportError(status, "hipModuleLaunchKernel");
  const bool pendingOk = reportError(fns.hipGetLastError(), "kernel launch");
  return launchOk && pendingOk;
}

std::optional<double> RocMlirAutotuner::Impl::timeLaunches(
    hipFunction_t function, const CompiledKernel &kernel,
    AutotuneBuffers &buffers, unsigned warmupLaunches, unsigned bundle,
    unsigned nruns) const {
  const HipRuntime &fns = hipRuntime();
  bool ok = true;
  for (unsigned i = 0; ok && i < warmupLaunches; ++i)
    ok = launch(function, kernel, buffers);
  if (ok && warmupLaunches > 0)
    ok = reportError(fns.hipStreamSynchronize(buffers.getStream()),
                     "hipStreamSynchronize(warmup)");

  std::vector<hipEvent_t> starts(nruns, nullptr);
  std::vector<hipEvent_t> stops(nruns, nullptr);
  for (unsigned i = 0; ok && i < nruns; ++i)
    ok = reportError(fns.hipEventCreate(&starts[i]), "hipEventCreate(start)") &&
         reportError(fns.hipEventCreate(&stops[i]), "hipEventCreate(stop)");
  for (unsigned i = 0; ok && i < nruns; ++i) {
    ok = reportError(fns.hipEventRecord(starts[i], buffers.getStream()),
                     "hipEventRecord(start)");
    for (unsigned j = 0; ok && j < bundle; ++j)
      ok = launch(function, kernel, buffers);
    ok = ok && reportError(fns.hipEventRecord(stops[i], buffers.getStream()),
                           "hipEventRecord(stop)");
  }
  if (ok)
    ok = reportError(fns.hipStreamSynchronize(buffers.getStream()),
                     "hipStreamSynchronize(benchmark)");

  std::vector<double> samples;
  for (unsigned i = 0; ok && i < nruns; ++i) {
    float elapsed = 0.0f;
    ok = reportError(fns.hipEventElapsedTime(&elapsed, starts[i], stops[i]),
                     "hipEventElapsedTime");
    if (ok)
      samples.push_back(static_cast<double>(elapsed) / bundle);
  }
  for (hipEvent_t event : starts)
    if (event)
      (void)fns.hipEventDestroy(event);
  for (hipEvent_t event : stops)
    if (event)
      (void)fns.hipEventDestroy(event);

  if (!ok || samples.empty())
    return std::nullopt;
  // Interquartile mean: drops the tail a shared GPU introduces without
  // letting one lucky sample decide the winner.
  std::sort(samples.begin(), samples.end());
  size_t trim = samples.size() / 4;
  auto first = samples.begin() + trim;
  auto last = samples.end() - trim;
  return std::accumulate(first, last, 0.0) / std::distance(first, last);
}

bool RocMlirAutotuner::Impl::pickWinner(
    std::vector<CompiledCandidate> &candidates, StringRef kernelName,
    ModuleOp benchModule, std::string &bestConfig, CompiledKernel &winner) {
  const unsigned numConfigs = static_cast<unsigned>(candidates.size());
  auto line = [&](unsigned index) -> llvm::raw_ostream & {
    return *detail() << options.logPrefix << " autotune " << (index + 1) << "/"
                     << numConfigs << ": ";
  };

  // A single candidate is already the winner, as in MIGraphX's run_benchmark.
  if (numConfigs == 1 && candidates.front().compiled) {
    bestConfig = candidates.front().perfConfig;
    winner = std::move(candidates.front().kernel);
    if (detail())
      *detail() << options.logPrefix << " autotune winner for '" << kernelName
                << "': only candidate  " << bestConfig << "\n";
    return true;
  }

  // Benchmarking is only meaningful when this kernel has the GPU to itself.
  // Search state is per-instance so concurrent sessions can each tune, but two
  // instances timing candidates at once would measure each other's work and
  // could pick a slower winner. Held across the whole candidate loop, not per
  // launch: interleaving at a finer grain reintroduces the interference. The
  // compile pools stay outside it and still overlap.
  static std::mutex benchmarkMutex;
  std::lock_guard<std::mutex> benchmarkGuard(benchmarkMutex);

  AutotuneBuffers buffers;
  if (!buffers.initialize(benchModule, options))
    return false;

  // Loaded once for both adaptive passes.
  const HipRuntime &fns = hipRuntime();
  std::vector<hipModule_t> modules(numConfigs, nullptr);
  std::vector<hipFunction_t> functions(numConfigs, nullptr);
  // rmt-core dropped llvm::make_scope_exit; scope_exit runs the same cleanup.
  llvm::scope_exit unloadModules([&] {
    for (hipModule_t hipModule : modules)
      if (hipModule)
        (void)fns.hipModuleUnload(hipModule);
  });
  const std::string kernelNameStorage = kernelName.str();
  unsigned compiled = 0;
  for (unsigned index = 0; index < numConfigs; ++index) {
    CompiledCandidate &candidate = candidates[index];
    if (!candidate.compiled) {
      if (detail())
        line(index) << "compile failed\n";
      continue;
    }
    ++compiled;
    if (!reportError(fns.hipModuleLoadData(&modules[index],
                                           candidate.kernel.binary.data()),
                     "hipModuleLoadData") ||
        !reportError(fns.hipModuleGetFunction(&functions[index], modules[index],
                                              kernelNameStorage.c_str()),
                     "hipModuleGetFunction")) {
      functions[index] = nullptr;
      if (detail())
        line(index) << "load failed\n";
    }
  }

  const auto benchmarkStart = std::chrono::steady_clock::now();
  CandidateTimer timer = [&](size_t index, unsigned warmupLaunches,
                             unsigned bundle,
                             unsigned nruns) -> std::optional<double> {
    if (!functions[index])
      return std::nullopt;
    return timeLaunches(functions[index], candidates[index].kernel, buffers,
                        warmupLaunches, bundle, nruns);
  };
  std::optional<BenchmarkSelection> selection =
      options.benchmark == AutotuneBenchmark::Simple
          ? selectBySimpleBenchmark(numConfigs, options.warmupRuns,
                                    /*bundle=*/1, options.measuredRuns, timer)
          : selectByAdaptiveBenchmark(numConfigs, AdaptiveBenchmarkOptions{},
                                      timer);
  // Let the GPU settle before the next problem, as MIGraphX does.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  times.benchmarkMs += millisecondsSince(benchmarkStart);

  if (!selection) {
    llvm::errs() << "error: autotune found no runnable perfConfig for '"
                 << kernelName << "' (compiled " << compiled << ")\n";
    return false;
  }
  if (detail()) {
    for (unsigned index = 0; index < numConfigs; ++index) {
      if (!functions[index])
        continue;
      llvm::raw_ostream &os = line(index);
      if (!selection->coarseMs.empty())
        os << "coarse " << selection->coarseMs[index] << " ms, ";
      os << "precise " << selection->preciseMs[index] << " ms  "
         << candidates[index].perfConfig << "\n";
    }
  }
  CompiledCandidate &best = candidates[selection->winner];
  bestConfig = best.perfConfig;
  winner = std::move(best.kernel);
  if (detail())
    *detail() << options.logPrefix << " autotune winner for '" << kernelName
              << "': " << selection->winnerMs << " ms  " << bestConfig << " ("
              << autotuneBenchmarkName(options.benchmark) << ")\n";
  return true;
}

// Generated from tools/problem-cache/lut/*.fb. One blob per checked-in arch.
// Present only in the real autotune build; the stub does not reference them.
extern "C" const unsigned char *const kRocmlirProblemCacheBlobs[];
extern "C" const size_t kRocmlirProblemCacheBlobSizes[];
extern "C" const size_t kRocmlirProblemCacheBlobCount;

static const std::vector<ProblemCacheLut> &shippedProblemCaches() {
  static const std::vector<ProblemCacheLut> luts = [] {
    std::vector<ProblemCacheLut> loaded;
    loaded.reserve(kRocmlirProblemCacheBlobCount);
    for (size_t i = 0; i < kRocmlirProblemCacheBlobCount; ++i) {
      ProblemCacheLut lut;
      std::string error;
      if (!loadProblemCacheLut(kRocmlirProblemCacheBlobs[i],
                               kRocmlirProblemCacheBlobSizes[i], lut, error)) {
        llvm::errs() << "warning: shipped problem cache: " << error << "\n";
        continue;
      }
      loaded.push_back(std::move(lut));
    }
    return loaded;
  }();
  return luts;
}

bool RocMlirAutotuner::Impl::problemCacheActive() const {
  // A tuning type asks for a fresh search: no table answers a lookup, neither
  // the shipped LUT nor the external file. The file is then only written, so
  // its winners replace what it holds.
  if (options.tuningTypeProvided)
    return false;
  return !options.problemCachePath.empty() ||
         kRocmlirProblemCacheBlobCount != 0;
}

std::optional<std::string>
RocMlirAutotuner::Impl::searchLut(const ProblemCacheLut &lut, StringRef problem,
                                  const std::vector<std::string> &rejected) {
  if ((!lut.gpuArch.empty() && lut.gpuArch != deviceGfx) || lut.entries.empty())
    return std::nullopt;
  // A kernel with a fused output transpose keys as "<problem>
  // -outputOrder=...". Rows written before that suffix existed hold the plain
  // problem, whose tile was measured for the row-major store. A lookup that
  // only consumes tables takes such a row when no row names the order. A
  // tuning run (a tuning type was given) does not: the order is searched and
  // its winner is written under its own key, so a channels-last store gets a
  // tile tuned for it.
  std::optional<NearestConvTuneHit> hit = findConvTuneForStoreOrder(
      std::string_view(problem.data(), problem.size()), lut.entries, rejected,
      lut.weightM, lut.weightN, lut.weightK, options.nearestConfig,
      /*plainFallback=*/!options.tuningTypeProvided);
  if (!hit)
    return std::nullopt;
  if (log())
    *log() << options.logPrefix << " nearest-tune "
           << (hit->exact ? "exact" : "nearest")
           << " d=" << llvm::format("%.3f", hit->distance) << " matched "
           << hit->matchedProblem << " -> " << hit->solution << "\n";
  return std::move(hit->solution);
}

// The shipped FlatBuffer LUTs. A tuning type does not read them.
std::optional<std::string> RocMlirAutotuner::Impl::lookupShippedLut(
    StringRef problem, const std::vector<std::string> &rejected) {
  if (options.tuningTypeProvided || kRocmlirProblemCacheBlobCount == 0)
    return std::nullopt;
  for (const ProblemCacheLut &lut : shippedProblemCaches()) {
    if (std::optional<std::string> solution = searchLut(lut, problem, rejected))
      return solution;
  }
  return std::nullopt;
}

// The external JSON table; that file is checked before the search.
std::optional<std::string> RocMlirAutotuner::Impl::lookupExternalCache(
    StringRef problem, const std::vector<std::string> &rejected) {
  if (options.problemCachePath.empty())
    return std::nullopt;
  const ProblemCacheLut &lut = loadedProblemCache();
  if (!lut.gpuArch.empty() && lut.gpuArch != deviceGfx) {
    if (!fileCacheArchWarned) {
      llvm::errs() << "warning: problem cache is for " << lut.gpuArch
                   << ", device is " << deviceGfx << "; ignoring it\n";
      fileCacheArchWarned = true;
    }
    return std::nullopt;
  }
  return searchLut(lut, problem, rejected);
}

std::function<bool(StringRef)>
rocMlirProblemCacheRowLookup(StringRef arch, StringRef problemCachePath) {
  // Compare the processor only: the arch may carry target features.
  auto hasRow = [arch = arch.split(':').first.str()](const ProblemCacheLut &lut,
                                                     StringRef key) {
    if (!lut.gpuArch.empty() && lut.gpuArch != arch)
      return false;
    return findConvTuneForStoreOrder(std::string_view(key.data(), key.size()),
                                     lut.entries, {}, lut.weightM, lut.weightN,
                                     lut.weightK, /*allowNearest=*/false,
                                     /*plainFallback=*/false)
        .has_value();
  };
  auto shipped = [hasRow](StringRef key) {
    return kRocmlirProblemCacheBlobCount != 0 &&
           llvm::any_of(
               shippedProblemCaches(),
               [&](const ProblemCacheLut &lut) { return hasRow(lut, key); });
  };
  if (problemCachePath.empty())
    return shipped;
  // As in the autotuner's lookup: the shipped LUT first, then the external
  // file.
  auto external = std::make_shared<ProblemCacheLut>();
  std::string error;
  if (!loadProblemCacheLutJsonFile(problemCachePath.str(), *external, error))
    *external = {};
  return [hasRow, shipped, external](StringRef key) {
    return shipped(key) || hasRow(*external, key);
  };
}

bool RocMlirAutotuner::Impl::autotuneKernel(ModuleOp module,
                                            StringRef kernelName,
                                            CompiledKernel &out,
                                            bool deferCacheHits) {
  std::string rockModule;
  {
    llvm::raw_string_ostream os(rockModule);
    module.print(os);
  }
  ensureDialectsLoaded();

  // An elementwise kernel has no tuning space or perfConfig, so there is
  // nothing to search or cache: it compiles once with an empty perfConfig.
  if (isRocMlirElementwiseKernelModule(module)) {
    if (deferCacheHits) {
      DeferredCacheHit hit;
      hit.kernelName = kernelName.str();
      hit.rockModule = std::move(rockModule);
      cacheHits.push_back(std::move(hit));
      return true;
    }
    const auto compileStart = std::chrono::steady_clock::now();
    bool ok = compilePerfConfig(rockModule, arch, /*perfConfig=*/"", out);
    times.perfConfigCompileMs += millisecondsSince(compileStart);
    return ok;
  }

  // Lookup order: the shipped FlatBuffer LUT, this compile's winner cache, the
  // external JSON file, then the selected tuning space. A tuning type skips the
  // shipped LUT and the file, so the search runs and its winner replaces the
  // file's row for that problem.
  // A known winner is compiled in the second pool. A problem already queued
  // waits for that pool once the search has been benchmarked. A cached
  // perfConfig that fails to compile is dropped and the search runs.
  llvm::SmallString<2048> problem;
  std::string cacheKey;
  if (succeeded(rocMlirProblemKey(module, problem))) {
    cacheKey = cacheKeyFor(problem);
    const bool cacheActive = problemCacheActive();
    bool retryNearest = true;
    while (retryNearest) {
      retryNearest = false;
      std::string chosen;
      const std::vector<std::string> &rejected = rejectedSolutions[cacheKey];
      if (std::optional<std::string> fromShipped =
              lookupShippedLut(problem, rejected)) {
        chosen = std::move(*fromShipped);
        winnerCache[cacheKey] = chosen;
      } else if (auto cached = winnerCache.find(cacheKey);
                 cached != winnerCache.end()) {
        chosen = cached->getValue();
      } else if (std::optional<std::string> fromFile =
                     cacheActive ? lookupExternalCache(problem, rejected)
                                 : std::nullopt) {
        chosen = std::move(*fromFile);
        winnerCache[cacheKey] = chosen;
      }
      if (chosen.empty())
        break;
      if (deferCacheHits) {
        DeferredCacheHit hit;
        hit.kernelName = kernelName.str();
        hit.rockModule = std::move(rockModule);
        hit.perfConfig = std::move(chosen);
        hit.cacheKey = std::move(cacheKey);
        cacheHits.push_back(std::move(hit));
        return true;
      }
      const auto compileStart = std::chrono::steady_clock::now();
      bool ok = compilePerfConfig(rockModule, arch, chosen, out);
      times.perfConfigCompileMs += millisecondsSince(compileStart);
      if (ok)
        return true;
      llvm::errs() << "warning: cached perfConfig failed to compile for '"
                   << kernelName << "'";
      if (cacheActive)
        llvm::errs() << "; trying the next problem-cache tile\n";
      else
        llvm::errs() << "; searching the " << autotuneSpaceName(options.space)
                     << " space\n";
      rejectedSolutions[cacheKey].push_back(std::move(chosen));
      winnerCache.erase(cacheKey);
      // A tile that failed to compile is not a winner, measured or not.
      if (auto measured = measuredWinners.find(cacheKey);
          measured != measuredWinners.end() &&
          measured->getValue() == rejectedSolutions[cacheKey].back())
        measuredWinners.erase(measured);
      if (cacheActive)
        retryNearest = true;
    }
    if (deferCacheHits && searchesInFlight.count(cacheKey)) {
      PendingWinnerCompile pending;
      pending.kernelName = kernelName.str();
      pending.rockModule = std::move(rockModule);
      pending.cacheKey = std::move(cacheKey);
      pendingWinners.push_back(std::move(pending));
      return true;
    }
  }

  std::unique_ptr<rock::TuningParamSet> space(
      rock::createTunableParamSpace(module, kind));
  if (!space || space->tuningRange.empty()) {
    llvm::errs() << "error: autotune perfConfig search space is empty\n";
    return false;
  }

  std::vector<CompiledCandidate> candidates(space->tuningRange.size());
  for (auto [index, tuningAttr] : llvm::enumerate(space->tuningRange)) {
    llvm::SmallString<1024> perfConfig;
    tuningAttr.getPerfConfigStr(perfConfig);
    candidates[index].perfConfig = perfConfig.str().str();
  }
  // A one-row gemm, such as a fully connected layer at batch 1, only streams
  // its weights. Without matrix instructions, the tuning spaces have no K tile
  // long enough to reach the memory bandwidth, so also try a few GEMV tiles.
  module.walk([&](rock::GemmOp gemm) {
    auto size = gemm.getGemmSize();
    if (size.m != 1 || size.k < 256)
      return;
    for (const char *perfConfig :
         {"gemm:mPerBlock=1,nPerBlock=8,kPerBlock=256,numWaves=2,numStages=2",
          "gemm:mPerBlock=1,nPerBlock=8,kPerBlock=128,numWaves=2,numStages=3",
          "gemm:mPerBlock=1,nPerBlock=16,kPerBlock=128,numWaves=2,numStages=3"})
      candidates.emplace_back().perfConfig = perfConfig;
  });
  const unsigned numConfigs = static_cast<unsigned>(candidates.size());

  // The fallback path (deferCacheHits == false) compiles this kernel on its
  // own. The normal path queues every candidate and returns; one pool compiles
  // them with every other kernel after high-level lowering has finished.
  if (deferCacheHits) {
    DeferredSearch search;
    search.kernelName = kernelName.str();
    search.rockModule = std::move(rockModule);
    search.cacheKey = std::move(cacheKey);
    search.candidates = std::move(candidates);
    if (!search.cacheKey.empty())
      searchesInFlight.insert(search.cacheKey);
    searches.push_back(std::move(search));
    return true;
  }

  const unsigned jobs = compileJobs(numConfigs);
  if (log())
    *log() << options.logPrefix << " compiling " << numConfigs << " "
           << autotuneSpaceName(options.space) << " perfConfigs for '"
           << kernelName << "' on " << jobs << " threads\n";
  {
    // Each task owns a context. Nested MLIR/LLVM parallelism stays off inside
    // compileRocMlirBackend (rocMLIR pins llvm::parallel::strategy to 1
    // thread).
    const auto compileStart = std::chrono::steady_clock::now();
    llvm::DefaultThreadPool pool(llvm::hardware_concurrency(jobs));
    for (unsigned index = 0; index < numConfigs; ++index) {
      pool.async([&, index] {
        candidates[index].compiled =
            compilePerfConfig(rockModule, arch, candidates[index].perfConfig,
                              candidates[index].kernel);
      });
    }
    pool.wait();
    times.perfConfigCompileMs += millisecondsSince(compileStart);
  }

  std::string bestConfig;
  if (!pickWinner(candidates, kernelName, module, bestConfig, out))
    return false;
  if (!cacheKey.empty()) {
    winnerCache[cacheKey] = bestConfig;
    measuredWinners[cacheKey] = bestConfig;
  }
  return true;
}

void RocMlirAutotuner::Impl::compileAndBenchmarkSearches(
    llvm::StringMap<CompiledKernel> &byKernel) {
  std::vector<DeferredSearch> queued = std::move(searches);
  searches.clear();
  searchesInFlight.clear();

  if (!queued.empty()) {
    unsigned total = 0;
    for (const DeferredSearch &search : queued)
      total += static_cast<unsigned>(search.candidates.size());
    const unsigned jobs = compileJobs(total);
    if (log())
      *log() << options.logPrefix << " compiling " << total << " "
             << autotuneSpaceName(options.space) << " perfConfigs for "
             << queued.size() << " kernels on " << jobs << " threads\n";
    {
      const auto compileStart = std::chrono::steady_clock::now();
      llvm::DefaultThreadPool pool(llvm::hardware_concurrency(jobs));
      for (unsigned searchIndex = 0; searchIndex < queued.size();
           ++searchIndex) {
        const unsigned numCandidates =
            static_cast<unsigned>(queued[searchIndex].candidates.size());
        for (unsigned candidateIndex = 0; candidateIndex < numCandidates;
             ++candidateIndex) {
          pool.async([&, searchIndex, candidateIndex] {
            DeferredSearch &search = queued[searchIndex];
            CompiledCandidate &candidate = search.candidates[candidateIndex];
            candidate.compiled =
                compilePerfConfig(search.rockModule, arch, candidate.perfConfig,
                                  candidate.kernel);
          });
        }
      }
      pool.wait();
      times.perfConfigCompileMs += millisecondsSince(compileStart);
    }

    for (DeferredSearch &search : queued) {
      MLIRContext context(autotuneRegistry(), MLIRContext::Threading::DISABLED);
      context.loadAllAvailableDialects();
      ParserConfig parserConfig(&context);
      OwningOpRef<ModuleOp> parsed =
          parseSourceString<ModuleOp>(search.rockModule, parserConfig);
      if (!parsed) {
        llvm::errs() << "error: failed to reparse rock module for '"
                     << search.kernelName << "'\n";
        continue;
      }
      CompiledKernel winner;
      std::string bestConfig;
      if (!pickWinner(search.candidates, search.kernelName, *parsed, bestConfig,
                      winner))
        continue;
      if (!search.cacheKey.empty()) {
        winnerCache[search.cacheKey] = bestConfig;
        measuredWinners[search.cacheKey] = bestConfig;
      }
      byKernel[search.kernelName] = std::move(winner);
      search.candidates.clear();
    }
  }

  std::vector<PendingWinnerCompile> pending = std::move(pendingWinners);
  pendingWinners.clear();
  for (PendingWinnerCompile &item : pending) {
    auto cached = winnerCache.find(item.cacheKey);
    if (cached == winnerCache.end()) {
      llvm::errs() << "error: no autotune winner for repeated problem on '"
                   << item.kernelName << "'\n";
      continue;
    }
    DeferredCacheHit hit;
    hit.kernelName = std::move(item.kernelName);
    hit.rockModule = std::move(item.rockModule);
    hit.perfConfig = cached->getValue();
    hit.cacheKey = std::move(item.cacheKey);
    cacheHits.push_back(std::move(hit));
  }
}

// One pool for every kernel that reused a winner. Each task compiles that
// kernel's own symbol; benchmarking already happened on the first kernel with
// the key. A compile failure drops the cached tile only when it is still the
// one that failed. Several kernels can share one bad LUT tile; the first
// failure searches and stores a replacement, and a later failure must keep
// that replacement instead of searching again.
void RocMlirAutotuner::Impl::compileDeferredCacheHits(
    llvm::StringMap<CompiledKernel> &byKernel) {
  std::vector<DeferredCacheHit> hits = std::move(cacheHits);
  cacheHits.clear();
  if (hits.empty())
    return;

  const unsigned jobs = compileJobs(static_cast<unsigned>(hits.size()));
  if (log())
    *log() << options.logPrefix << " compiling " << hits.size() << " cached "
           << autotuneSpaceName(options.space) << " perfConfigs on " << jobs
           << " threads\n";
  {
    const auto compileStart = std::chrono::steady_clock::now();
    llvm::DefaultThreadPool pool(llvm::hardware_concurrency(jobs));
    for (unsigned index = 0; index < hits.size(); ++index) {
      pool.async([&, index] {
        hits[index].compiled =
            compilePerfConfig(hits[index].rockModule, arch,
                              hits[index].perfConfig, hits[index].kernel);
      });
    }
    pool.wait();
    times.perfConfigCompileMs += millisecondsSince(compileStart);
  }

  for (DeferredCacheHit &hit : hits) {
    if (hit.compiled) {
      byKernel[hit.kernelName] = std::move(hit.kernel);
      continue;
    }
    // An elementwise kernel has no perfConfig to search; its kernel is left
    // without a binary and goes back to the hip ops.
    if (hit.perfConfig.empty())
      continue;
    llvm::errs() << "warning: cached perfConfig failed to compile for '"
                 << hit.kernelName << "'";
    if (problemCacheActive())
      llvm::errs() << "; trying the next problem-cache tile\n";
    else
      llvm::errs() << "; searching the " << autotuneSpaceName(options.space)
                   << " space\n";
    rejectedSolutions[hit.cacheKey].push_back(hit.perfConfig);
    // The entry may already be a replacement recorded by an earlier duplicate
    // of this problem. Erase only the tile that just failed.
    if (auto cached = winnerCache.find(hit.cacheKey);
        cached != winnerCache.end() && cached->getValue() == hit.perfConfig)
      winnerCache.erase(cached);
    if (auto measured = measuredWinners.find(hit.cacheKey);
        measured != measuredWinners.end() &&
        measured->getValue() == hit.perfConfig)
      measuredWinners.erase(measured);
    MLIRContext context(autotuneRegistry(), MLIRContext::Threading::DISABLED);
    context.loadAllAvailableDialects();
    ParserConfig parserConfig(&context);
    OwningOpRef<ModuleOp> parsed =
        parseSourceString<ModuleOp>(hit.rockModule, parserConfig);
    CompiledKernel winner;
    if (!parsed || !autotuneKernel(*parsed, hit.kernelName, winner,
                                   /*deferCacheHits=*/false))
      continue;
    byKernel[hit.kernelName] = std::move(winner);
  }
}

bool RocMlirAutotuner::Impl::checkProblemCacheFile(std::string &error) {
  if (!options.problemCacheRewrite || options.problemCachePath.empty())
    return true;
  // The file this compile will rewrite. Load it the way the rewrite will read
  // it, so a file the rewrite would refuse is found now, before the search,
  // rather than after it. A missing or blank file is a new, empty table.
  problemCacheLoaded = true;
  if (!checkProblemCacheJsonFile(options.problemCachePath, deviceGfx,
                                 problemCache, error)) {
    problemCache = {};
    return false;
  }
  if (log())
    *log() << options.logPrefix << " nearest-tune loaded "
           << problemCache.entries.size() << " entries from "
           << options.problemCachePath << "\n";
  return true;
}

const ProblemCacheLut &RocMlirAutotuner::Impl::loadedProblemCache() {
  if (problemCacheLoaded)
    return problemCache;
  if (options.problemCachePath.empty()) {
    problemCacheLoaded = true;
    return problemCache;
  }
  std::string error;
  if (options.problemCacheRewrite) {
    // Normally checked by the caller before the compile; this covers a caller
    // that did not. The rewrite at the end refuses the same file again.
    if (!checkProblemCacheFile(error))
      llvm::errs() << "warning: problem cache ignored: " << error << "\n";
    return problemCache;
  }
  problemCacheLoaded = true;
  if (!loadProblemCacheLutJsonFile(options.problemCachePath, problemCache,
                                   error)) {
    llvm::errs() << "warning: " << error << "\n";
    problemCache = {};
  } else if (log()) {
    *log() << options.logPrefix << " nearest-tune loaded "
           << problemCache.entries.size() << " entries from "
           << options.problemCachePath << "\n";
  }
  return problemCache;
}

// The in-process winner key is "<kind>\n<problem>". The problem cache stores
// the problem text getTuningProblemStr produced, which is what a later lookup
// compares.
static StringRef problemOfCacheKey(StringRef cacheKey) {
  auto split = cacheKey.split('\n');
  if (split.first == "quick" || split.first == "full" ||
      split.first == "exhaustive")
    return split.second;
  return cacheKey;
}

RocMlirAutotuner::RocMlirAutotuner(StringRef arch,
                                   const AutotuneOptions &options)
    : impl(std::make_unique<Impl>(arch, options)) {
  // Once per compile, and only when the caller asked for a log. An external
  // table is used as given. With none, a provided tuning type skips the
  // shipped LUT.
  if (options.problemCachePath.empty() && options.tuningTypeProvided &&
      options.log)
    *options.log << options.logPrefix << " " << autotuneSpaceName(options.space)
                 << " autotune skips the shipped problem-cache LUT\n";
  impl->usable = impl->checkDevice();
}

RocMlirAutotuner::~RocMlirAutotuner() = default;

bool RocMlirAutotuner::isUsable() const { return impl->usable; }

const AutotunePhaseTimes &RocMlirAutotuner::phaseTimes() const {
  return impl->times;
}

bool RocMlirAutotuner::Impl::updateProblemCacheFile() const {
  if (!options.problemCacheRewrite || options.problemCachePath.empty())
    return true;
  // Only what a search produced. winnerCache also holds tiles borrowed from the
  // problem cache, which are not measurements for this problem; writing those
  // back would turn a neighbor's tile into an exact entry.
  std::vector<ProblemCacheWinner> winners;
  winners.reserve(measuredWinners.size());
  for (const auto &entry : measuredWinners) {
    StringRef problem = problemOfCacheKey(entry.getKey());
    if (problem.empty() || entry.getValue().empty())
      continue;
    winners.push_back({problem.str(), entry.getValue()});
  }
  std::string error;
  if (!updateProblemCacheJsonFile(options.problemCachePath, deviceGfx, winners,
                                  error)) {
    llvm::errs() << "error: cannot update problem cache: " << error << "\n";
    return false;
  }
  if (log())
    *log() << options.logPrefix << " updated problem cache "
           << options.problemCachePath << " with " << winners.size()
           << " benchmarked winner" << (winners.size() == 1 ? "" : "s") << "\n";
  return true;
}

bool RocMlirAutotuner::checkProblemCacheFile(std::string &error) {
  return impl->checkProblemCacheFile(error);
}

bool RocMlirAutotuner::updateProblemCacheFile() const {
  return impl->updateProblemCacheFile();
}

void RocMlirAutotuner::installInto(RocMlirEmbedOptions &opts) {
  if (!impl->usable)
    return;
  // `compileOne` only queues each kernel; `finishCompiles` compiles every
  // search config in one pool, benchmarks them, then compiles the winning
  // perfConfig for every repeated problem in a second pool. Both callbacks
  // capture `impl`, which this object owns, so it must outlive the embed call.
  Impl *state = impl.get();
  state->compileOneFn = [state](ModuleOp single, StringRef name,
                                CompiledKernel &out) {
    return state->autotuneKernel(single, name, out, /*deferCacheHits=*/true);
  };
  state->finishFn = [state](llvm::StringMap<CompiledKernel> &byKernel) {
    state->finish(byKernel);
    return true;
  };
  opts.compileOne = state->compileOneFn;
  opts.finishCompiles = state->finishFn;
}

#else // no HIP runtime to benchmark against

struct RocMlirAutotuner::Impl {
  AutotunePhaseTimes times;
};

RocMlirAutotuner::RocMlirAutotuner(StringRef, const AutotuneOptions &)
    : impl(std::make_unique<Impl>()) {}
RocMlirAutotuner::~RocMlirAutotuner() = default;
bool RocMlirAutotuner::isUsable() const { return false; }
const AutotunePhaseTimes &RocMlirAutotuner::phaseTimes() const {
  return impl->times;
}
bool RocMlirAutotuner::checkProblemCacheFile(std::string &error) {
  error = "autotune requires a real HIP build";
  return false;
}
bool RocMlirAutotuner::updateProblemCacheFile() const { return false; }
void RocMlirAutotuner::installInto(RocMlirEmbedOptions &) {}

std::function<bool(StringRef)> rocMlirProblemCacheRowLookup(StringRef,
                                                            StringRef) {
  return [](StringRef) { return false; };
}

#endif

} // namespace hip
} // namespace mlir
