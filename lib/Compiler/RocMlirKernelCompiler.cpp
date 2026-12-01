/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Moved out of tools/hip-rocmlir-compiler/hip-rocmlir-compiler.cpp so the EP's
// in-process CompilerDriver can run the same flow. See the header for why.

#include "hip/Compiler/RocMlirKernelCompiler.h"

#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"
#include "hip/Dialect/IR/HipDialect.h"
#include "hip/Dialect/Transforms/Passes.h"
#include "hip/debug_log.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

// rocMLIR (rocmlirTriton) C++ API -- linked in-tree, same LLVM/MLIR as us.
#include "mlir/Dialect/Rock/IR/AmdArchDb.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/IR/RockTuningParamAttrInterface.h"
#include "mlir/Dialect/Rock/Pipelines/Pipelines.h"
#include "mlir/Dialect/Rock/Tuning/RockTuning.h"
#include "mlir/Dialect/Rock/utility/KnobUtils.h"
#include "mlir/Dialect/Rock/utility/RocmDeviceName.h"
#include "mlir/Dialect/Rock/utility/loweringUtils.h"
#include "mlir/InitRocMLIRDialects.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#ifdef HIPDNN_EP_LINK_HIP_HOST
// Headers only -- see loadHipRuntimeSymbol below for why the HIP runtime
// is resolved at call time rather than linked. Reached through rocMLIR's
// portable wrapper, not <hip/hip_runtime.h> directly: HIP's headers use
// GCC/Clang attribute syntax unguarded, and the LLVM headers above define
// __has_attribute to 0, which steers HIP into a non-Clang vector-type fallback
// that cl.exe cannot parse. The wrapper applies both workarounds around the
// include and is exactly <hip/hip_runtime.h> on a Clang-based compiler.
#include "mlir/Support/HipRuntime.h"
#ifdef _WIN32
// Declared rather than including <windows.h>, whose macros collide with the
// MLIR/LLVM headers here. Same pattern as include/hip/debug_log.h.
extern "C" __declspec(dllimport) void *__stdcall GetModuleHandleA(const char *);
extern "C" __declspec(dllimport) void *__stdcall LoadLibraryExA(const char *,
                                                                void *,
                                                                unsigned long);
extern "C" __declspec(dllimport) void *__stdcall GetProcAddress(void *,
                                                                const char *);
// From libloaderapi.h. System32 plus the application/AddDllDirectory set;
// notably excludes the working directory and PATH, which users can write to.
#define HIPDNN_LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#define HIPDNN_LOAD_LIBRARY_SEARCH_DEFAULT_DIRS 0x00001000
#else
#include <dlfcn.h>
#endif
#endif

#include <map>
#include <memory>
#include <mutex>
#include <optional>

namespace mlir {
namespace hip {

namespace {

// Read one `name=value` field out of a serialized perfConfig string of the
// form `prefix:key=value,key=value,...` (see getPerfConfigStr in
// RockAttrDefs.td). Returns `fallback` when the field is absent or
// unparseable.
int64_t perfConfigField(StringRef perf, StringRef name, int64_t fallback) {
  // Drop the `gemm:`/`attn:` prefix if present so a prefix substring can't be
  // mistaken for a field.
  size_t colon = perf.find(':');
  if (colon != StringRef::npos)
    perf = perf.drop_front(colon + 1);

  while (!perf.empty()) {
    auto [field, rest] = perf.split(',');
    auto [key, value] = field.split('=');
    if (key.trim() == name) {
      int64_t parsed = 0;
      if (!value.trim().getAsInteger(10, parsed))
        return parsed;
      return fallback;
    }
    perf = rest;
  }
  return fallback;
}

// Map a parsed perfConfig string + arch onto rock's Triton/backend option
// structs. The Triton/backend knobs are the tuning fields of the chosen
// perfConfig, read straight out of the string rather than re-defaulted
// (perfConfig field `numWaves` is the backend's `numWarps`); a missing field
// falls back to the rock default and kKnobDefault (-1) leaves a bool knob at
// its arch default. An elementwise kernel has no perfConfig, so it gets the
// defaults throughout.
bool buildBackendPipelineFor(OpPassManager &pm, StringRef arch,
                             StringRef perfConfig, bool elementwise,
                             bool strictFloat) {
  RocmDeviceName devName;
  if (arch.empty() || failed(devName.parse(arch)))
    return false;

  rock::KernelOptions kOpts;
  kOpts.disableFastMath = strictFloat;
  if (elementwise)
    rock::buildElementwisePipeline(pm, kOpts);
  else
    rock::buildKernelPipeline(pm, kOpts);

  rock::TritonOptions tOpts;
  tOpts.arch = devName.getChip().str();
  tOpts.numWarps = static_cast<int>(perfConfigField(perfConfig, "numWaves", 4));
  tOpts.numCTAs = static_cast<int>(perfConfigField(perfConfig, "numCTAs", 1));
  tOpts.numStages =
      static_cast<int>(perfConfigField(perfConfig, "numStages", 1));
  tOpts.matrixInstrNonkdim =
      static_cast<int>(perfConfigField(perfConfig, "matrixInstrNonkdim", 0));
  tOpts.kpack = static_cast<int>(perfConfigField(perfConfig, "kpack", 1));
  tOpts.useAsyncCopy = perfConfigField(perfConfig, "useAsyncCopy", -1);
  tOpts.useBlockPingpong = perfConfigField(perfConfig, "useBlockPingpong", -1);
  tOpts.useInThreadTranspose =
      perfConfigField(perfConfig, "useInThreadTranspose", -1);
  tOpts.useBufferOps = perfConfigField(perfConfig, "useBufferOps", -1);
  tOpts.useBufferAtomics = perfConfigField(perfConfig, "useBufferAtomics", -1);
  tOpts.useReductionLayout =
      perfConfigField(perfConfig, "useReductionLayout", -1);
  tOpts.useOptimizeEpilogue =
      perfConfigField(perfConfig, "useOptimizeEpilogue", -1);
  rock::buildTritonPipeline(pm, tOpts);

  rock::BackendOptions bOpts;
  bOpts.triple = devName.getTriple().str();
  bOpts.chip = devName.getChip().str();
  bOpts.features = devName.getFeaturesForBackend();
  bOpts.optLevel = 3;
  bOpts.numWarps = tOpts.numWarps;
  bOpts.numCTAs = tOpts.numCTAs;
  bOpts.wavesPerEU =
      static_cast<int>(perfConfigField(perfConfig, "wavesPerEU", 0));
  // The fast-math flags are one source of mul+add fusion; the backend's own
  // FP-op fusion (llvm AllowFPOpFusion=Fast) is the other.
  bOpts.enableFpFusion = !strictFloat;
  rock::buildBackendPipeline(pm, bOpts);
  return true;
}

// One `rock.prefill` entry, {index, value}. The value has the buffer's
// element type, and the fill repeats its bit pattern. Nullopt for a negative
// index, or a value or a width that the fill cannot write.
static std::optional<KernelPrefill> parsePrefill(Attribute entry) {
  auto dict = dyn_cast<DictionaryAttr>(entry);
  if (!dict)
    return std::nullopt;
  auto index = dyn_cast_if_present<IntegerAttr>(dict.get("index"));
  Attribute value = dict.get("value");
  APInt bits;
  if (auto integer = dyn_cast_if_present<IntegerAttr>(value))
    bits = integer.getValue();
  else if (auto real = dyn_cast_if_present<FloatAttr>(value))
    bits = real.getValue().bitcastToAPInt();
  else
    return std::nullopt;
  unsigned width = bits.getBitWidth();
  if (!index || index.getInt() < 0 ||
      (width != 8 && width != 16 && width != 32))
    return std::nullopt;
  KernelPrefill prefill;
  prefill.argIndex = index.getInt();
  prefill.elementBytes = width / 8;
  prefill.pattern = bits.getZExtValue();
  return prefill;
}

// Walk the compiled module for the single gpu.binary object and pull out its
// ELF blob, the {block, grid} launch geometry and the arguments to pre-fill.
bool extractCompiledKernel(ModuleOp mod, CompiledKernel &out) {
  unsigned count = 0;
  bool unsupportedPrefill = false;
  mod.walk([&](gpu::BinaryOp binary) {
    auto object = llvm::cast<gpu::ObjectAttr>(binary.getObjects()[0]);
    StringRef blob = object.getObject().getValue();
    out.binary.assign(blob.begin(), blob.end());
    for (auto kernel : object.getKernels()) {
      auto block =
          kernel.getAttr<IntegerAttr>(rock::BlockSizeAttr::getMnemonic());
      auto grid =
          kernel.getAttr<IntegerAttr>(rock::GridSizeAttr::getMnemonic());
      if (!block || !grid)
        continue;
      out.blockSize = block.getInt();
      out.gridSize = grid.getInt();
      out.prefills.clear();
      if (auto prefills =
              kernel.getAttr<ArrayAttr>(rock::PrefillAttr::getMnemonic())) {
        for (Attribute entry : prefills) {
          if (std::optional<KernelPrefill> prefill = parsePrefill(entry)) {
            out.prefills.push_back(*prefill);
            continue;
          }
          llvm::errs() << "error: rocMLIR kernel '"
                       << kernel.getName().getValue()
                       << "' needs a pre-fill that the runtime cannot write: "
                       << entry
                       << " (expected an integer index and a 1-, 2- or "
                          "4-byte integer or float value)\n";
          unsupportedPrefill = true;
        }
      }
      ++count;
    }
  });
  return count == 1 && !out.binary.empty() && !unsupportedPrefill;
}

#if defined(HIPDNN_EP_LINK_HIP_HOST) && defined(HIPDNN_HIP_RUNTIME_LIB)
// Resolved at call time, not linked: hip-compiler links this library but only
// compiles, and a load-time HIP import stops it starting where no driver is
// installed. (hip-rocmlir-compiler links HIP itself for autotuning, by design.)
using HipGetDevicePropsFn = hipError_t (*)(hipDeviceProp_t *, int);
using HipGetDeviceFn = hipError_t (*)(int *);

#define HIPDNN_STRINGIFY_(x) #x
#define HIPDNN_STRINGIFY(x) HIPDNN_STRINGIFY_(x)

void *loadHipRuntimeSymbol(const char *symbol) {
#ifdef _WIN32
  void *mod = GetModuleHandleA(HIPDNN_HIP_RUNTIME_LIB);
  if (!mod)
    // Restricted search: the name is unqualified, and the default order would
    // also trust the working directory and PATH. A runtime reachable only via
    // PATH is missed, and the caller falls back to the build's architecture.
    mod = LoadLibraryExA(HIPDNN_HIP_RUNTIME_LIB, nullptr,
                         HIPDNN_LOAD_LIBRARY_SEARCH_SYSTEM32 |
                             HIPDNN_LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
#else
  void *mod = dlopen(HIPDNN_HIP_RUNTIME_LIB, RTLD_LAZY | RTLD_NOLOAD);
  if (!mod)
    mod = dlopen(HIPDNN_HIP_RUNTIME_LIB, RTLD_LAZY);
#endif
  if (!mod)
    return nullptr;
#ifdef _WIN32
  return GetProcAddress(mod, symbol);
#else
  return dlsym(mod, symbol);
#endif
}

// One query per device: the answer cannot change while the process runs, and
// every compile asks (arch, CU count, artifact target).
std::optional<RocMlirDevice> queryHipDevice() {
  // Stringified through the macro: the header #defines this to the versioned
  // export (hipGetDevicePropertiesR0600), which is what the runtime exports.
  static auto getProps = reinterpret_cast<HipGetDevicePropsFn>(
      loadHipRuntimeSymbol(HIPDNN_STRINGIFY(hipGetDeviceProperties)));
  static auto getDevice =
      reinterpret_cast<HipGetDeviceFn>(loadHipRuntimeSymbol("hipGetDevice"));
  if (!getProps)
    return std::nullopt;
  // The calling thread's current device is the one the runtime dispatches to;
  // device 0 when the runtime cannot say.
  int device = 0;
  if (!getDevice || getDevice(&device) != hipSuccess)
    device = 0;

  static std::mutex mutex;
  static std::map<int, std::optional<RocMlirDevice>> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto [it, inserted] = cache.try_emplace(device);
  if (!inserted)
    return it->second;
  hipDeviceProp_t prop{};
  if (getProps(&prop, device) != hipSuccess)
    return it->second;
  RocMlirDevice found;
  found.arch = prop.gcnArchName;
  if (auto colon = found.arch.find(':'); colon != std::string::npos)
    found.arch.resize(colon); // "gfx1100:xnack-" -> "gfx1100"
  found.numCU = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 0;
  found.l2CacheBytes = prop.l2CacheSize > 0 ? prop.l2CacheSize : 0;
  // Empty gcnArchName has been seen on some Windows TheRock builds; without an
  // arch the CU count cannot be attributed to a target either.
  if (!found.arch.empty())
    it->second = std::move(found);
  return it->second;
}
#endif

// Put the hip ops `hipKernel` was outlined from back in place of each of its
// dispatches in `module`, so they run on the HIP path instead.
void inlineRocMlirKernel(ModuleOp module, func::FuncOp hipKernel) {
  SmallVector<RocMlirOp> dispatches;
  module.walk([&](RocMlirOp op) {
    if (op.getKernel() == hipKernel.getSymName())
      dispatches.push_back(op);
  });
  // Fusion clones a hip.constant into the kernel and leaves the original in
  // the graph when something else still reads it. The clone keeps
  // serialization_order. Putting that clone back beside the original makes
  // hip-externalize-constants reject the module. Reuse a carrier only when it
  // is already in this function and dominates the dispatch; a value from
  // another function, or one that does not dominate, is not a legal SSA use.
  // An order that is already claimed but cannot be reused is stripped so two
  // fallback kernels do not collide.
  llvm::DenseMap<int64_t, Value> constantByOrder;
  module.walk([&](ConstantOp op) {
    if (IntegerAttr order = op.getSerializationOrderAttr())
      constantByOrder.try_emplace(order.getInt(), op.getResult());
  });
  Block &body = hipKernel.getBody().front();
  for (RocMlirOp dispatch : dispatches) {
    OpBuilder builder(dispatch);
    func::FuncOp parent = dispatch->getParentOfType<func::FuncOp>();
    DominanceInfo dominance(parent);
    IRMapping mapping;
    mapping.map(body.getArguments(), dispatch.getInputs());
    auto reusableCarrier = [&](ConstantOp constant) -> Value {
      IntegerAttr order = constant.getSerializationOrderAttr();
      if (!order)
        return {};
      auto existing = constantByOrder.find(order.getInt());
      if (existing == constantByOrder.end() ||
          existing->second.getType() != constant.getResult().getType())
        return {};
      Operation *def = existing->second.getDefiningOp();
      if (!def || def->getParentOfType<func::FuncOp>() != parent ||
          !dominance.properlyDominates(def, dispatch))
        return {};
      return existing->second;
    };
    for (Operation &op : body.without_terminator()) {
      // The kernel has a poison where main_graph has the hip.context.
      if (op.getNumResults() == 1 &&
          isa<ContextType>(op.getResult(0).getType())) {
        mapping.map(op.getResult(0), dispatch.getCtx());
        continue;
      }
      if (auto constant = dyn_cast<ConstantOp>(&op)) {
        if (Value carrier = reusableCarrier(constant)) {
          mapping.map(constant.getResult(), carrier);
          continue;
        }
      }
      Operation *cloned = builder.clone(op, mapping);
      if (auto constant = dyn_cast<ConstantOp>(cloned)) {
        if (IntegerAttr order = constant.getSerializationOrderAttr()) {
          if (!constantByOrder.try_emplace(order.getInt(), constant.getResult())
                   .second)
            constant.removeSerializationOrderAttr();
        }
      }
    }
    auto ret = cast<func::ReturnOp>(body.getTerminator());
    SmallVector<Value> results = llvm::map_to_vector(
        ret.getOperands(), [&](Value v) { return mapping.lookup(v); });
    dispatch->replaceAllUsesWith(results);
    dispatch->erase();
  }
}

} // namespace

bool isRocMlirElementwiseKernelModule(ModuleOp kernelModule) {
  return llvm::any_of(kernelModule.getOps<func::FuncOp>(), [](func::FuncOp f) {
    return f->hasAttr("rock.kernel") && f->hasAttr("rock.elementwise");
  });
}

bool hasRocMlirComputation(ModuleOp kernelModule) {
  bool elementwise = isRocMlirElementwiseKernelModule(kernelModule);
  WalkResult found = kernelModule.walk([&](Operation *op) {
    bool gemm =
        isa<rock::RockGemmWrapperInterface, rock::RockGemmGemmWrapperInterface>(
            op);
    bool computes = gemm || (elementwise && rock::isFusionOp(op));
    return computes ? WalkResult::interrupt() : WalkResult::advance();
  });
  return found.wasInterrupted();
}

std::optional<RocMlirDevice> queryRocMlirDevice() {
#if defined(HIPDNN_EP_LINK_HIP_HOST) && defined(HIPDNN_HIP_RUNTIME_LIB)
  return queryHipDevice();
#else
  return std::nullopt;
#endif
}

std::string resolveRocMlirArch() {
  // hip_get_env, not std::getenv: this runs inside the static-CRT EP DLL when
  // called from CompilerDriver, and std::getenv there cannot see env vars set
  // by the host process -- a ROCK_ARCH override would be silently dropped.
  std::string arch = hip_get_env("ROCK_ARCH");
  if (!arch.empty())
    return arch;

  // Ask the GPU we are about to run on. Guessing here is not a harmless
  // default: a code object built for the wrong chip loads with "no kernel
  // image is available for execution on the device" at the first dispatch.
  // Mirrors LlvmIrJit::detectCustomKernelArch. A machine with no HIP runtime
  // (or no device) just falls through to the build's target below.
  if (std::optional<RocMlirDevice> device = queryRocMlirDevice()) {
    return device->arch;
  }

#ifdef HIPDNN_ROCMLIR_DEFAULT_ARCH
  // Whatever this build was configured for (HIP_ARCHITECTURES), which at
  // least matches the kernels shipped beside it.
  return HIPDNN_ROCMLIR_DEFAULT_ARCH;
#else
  return "gfx1151";
#endif
}

int64_t selectRocMlirNumCU(StringRef targetArch,
                           const std::optional<RocMlirDevice> &device) {
  if (!device || device->numCU <= 0)
    return 0;
  // Compare the processor only: ROCK_ARCH may carry target features.
  StringRef target = targetArch.split(':').first;
  return target == device->arch ? device->numCU : 0;
}

int64_t resolveRocMlirNumCU() {
  return selectRocMlirNumCU(resolveRocMlirArch(), queryRocMlirDevice());
}

bool rocMlirSplitKTuningEnabled() {
  return hip_env_is_on("HIPDNN_EP_ROCMLIR_SPLITK");
}

int64_t resolveRocMlirL2CacheBytes() {
  std::optional<RocMlirDevice> device = queryRocMlirDevice();
  return device ? device->l2CacheBytes : 0;
}

int64_t resolveRocMlirAttentionF32MinScoreBytes(StringRef arch) {
  std::string env =
      hip_get_env("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MIN_SCORE_BYTES");
  if (!env.empty()) {
    int64_t bytes = 0;
    if (!StringRef(env).getAsInteger(10, bytes) && bytes >= 0)
      return bytes;
    llvm::errs() << "warning: ignoring "
                    "HIPDNN_EP_ROCMLIR_ATTENTION_F32_MIN_SCORE_BYTES='"
                 << env << "' (expected a byte count)\n";
  }
  // Another chip's cache says nothing about the target's. Compare chips only:
  // a ROCK_ARCH such as "gfx1100:xnack-" still targets the device's gfx1100.
  std::optional<RocMlirDevice> device = queryRocMlirDevice();
  if (!device || device->arch != arch.split(':').first)
    return 0;
  return resolveRocMlirL2CacheBytes();
}

void setRocMlirAttentionOptions(FuseRocMlirAnchorPassOptions &options) {
  options.attention = !hip_env_is_on("HIPDNN_EP_ROCMLIR_NO_ATTENTION");
  options.attentionF32MinScoreBytes =
      resolveRocMlirAttentionF32MinScoreBytes(options.arch);
}

std::vector<std::string> getRocMlirGemmAccelTypes(MLIRContext &context,
                                                  StringRef arch) {
  Builder b(&context);
  Type candidates[] = {b.getF32Type(),
                       b.getF16Type(),
                       b.getBF16Type(),
                       b.getI8Type(),
                       b.getType<Float8E4M3FNType>(),
                       b.getType<Float8E5M2Type>(),
                       b.getType<Float8E4M3FNUZType>(),
                       b.getType<Float8E5M2FNUZType>()};
  std::vector<std::string> accelerated;
  for (Type type : candidates) {
    if (rock::getMatrixAccelKind(arch, type, type) ==
        rock::MatrixAccelKind::None)
      continue;
    std::string name;
    llvm::raw_string_ostream os(name);
    type.print(os);
    accelerated.push_back(std::move(name));
  }
  return accelerated;
}

void registerRocMlirDialects(MLIRContext &context) {
  DialectRegistry rockRegistry;
  registerRocMLIRDialects(rockRegistry);
  context.appendDialectRegistry(rockRegistry);
  context.loadAllAvailableDialects();
}

OwningOpRef<ModuleOp> buildRocMlirTosaClone(ModuleOp module) {
  OwningOpRef<ModuleOp> tosaModule = module.clone();
  PassManager pm(tosaModule->getContext());
  pm.addNestedPass<func::FuncOp>(createConvertHipToTosaPass());
  pm.addPass(createCanonicalizerPass());
  if (failed(pm.run(*tosaModule)))
    return nullptr;
  return tosaModule;
}

OwningOpRef<ModuleOp>
takeRocMlirKernelsAsTosaModule(ModuleOp module, StringRef arch, int64_t numCU) {
  const bool splitKTuning = rocMlirSplitKTuningEnabled();
  OpBuilder builder(module.getContext());
  OwningOpRef<ModuleOp> kernels = ModuleOp::create(builder.getUnknownLoc());

  // Unlink and re-parent rather than clone. Each kernel is dead in `module`
  // from here on -- its body ships as an embedded binary and the symbol goes
  // away -- so there is nothing to preserve, and an outlined kernel is
  // IsolatedFromAbove, so no enclosing SSA value or module attribute has to
  // travel with it (rock.arch rides on the func, put there by the rocMLIR
  // fusion).
  for (auto func : llvm::make_early_inc_range(module.getOps<func::FuncOp>())) {
    if (!func->hasAttr("rock.kernel"))
      continue;
    // The rock tuning passes read rock.arch from the func, and the rocMLIR
    // fusion leaves it unset when it ran without an arch option. Point it at
    // the arch we are actually compiling for, or the tuning parameters get
    // chosen for a different chip than the backend emits code for.
    if (!arch.empty())
      func->setAttr("rock.arch", builder.getStringAttr(arch));
    // The full and exhaustive spaces always contain the quick list (some of
    // its entries are split-K), but rocMLIR adds split-K variants of the other
    // tiles only with rock.enable_splitk_for_tuning, and only where the tile
    // grid leaves rock.num_cu unbalanced (work imbalance >= 1.2). Without
    // rock.num_cu rocMLIR assumes the arch minimum (2 on RDNA), where only
    // grids of 1, 3 or 5 workgroups qualify.
    if (numCU > 0)
      func->setAttr("rock.num_cu", builder.getI64IntegerAttr(numCU));
    if (splitKTuning)
      func->setAttr("rock.enable_splitk_for_tuning", builder.getUnitAttr());
    func->remove();
    kernels->getBody()->push_back(func);
  }
  if (kernels->getBody()->empty())
    return kernels;

  // One pass-manager run for every kernel at once. Per-kernel runs would be
  // simpler but measurably slower: the canonicalizer rebuilds its pattern set
  // from every loaded dialect each time it is constructed, and with the rock
  // and triton dialects registered that fixed cost dominates the actual work
  // on a single outlined kernel.
  PassManager pm(kernels->getContext());
  pm.addNestedPass<func::FuncOp>(createConvertHipToTosaPass());
  pm.addPass(createCanonicalizerPass());
  if (failed(pm.run(*kernels)))
    return nullptr;
  return kernels;
}

OwningOpRef<ModuleOp> takeRocMlirKernelModule(ModuleOp kernelsModule,
                                              StringRef kernelName) {
  func::FuncOp kernel;
  for (auto func : kernelsModule.getOps<func::FuncOp>())
    if (func.getSymName() == kernelName) {
      kernel = func;
      break;
    }
  if (!kernel)
    return nullptr;

  OpBuilder builder(kernelsModule.getContext());
  OwningOpRef<ModuleOp> single = ModuleOp::create(builder.getUnknownLoc());
  kernel->remove();
  single->getBody()->push_back(kernel);
  return single;
}

// A rock-form kernel that compiles with IEEE rounding instead of rocMLIR's
// fast-math flags (contract, reassoc, arcp, afn):
//  - an 8-bit integer convolution or matmul. Its accumulator is exact, and the
//    f32 epilogue (dequantize multiply, bias add) is re-quantized by the next
//    layer: an FMA of the multiply and the add rounds about a quarter of the
//    outputs to the neighbouring float, and some of those flip a quantization
//    step, which then spreads through the network;
//  - a kernel the fusion marked kStrictFloatKernelAttrName: it computes the
//    scale or zero point of an exact (DynamicQuantizeLinear) quantize, which
//    must divide and round as the reference does.
static bool detectStrictFloat(ModuleOp kernelModule);

// HIPDNN_EP_ROCMLIR_STRICT_FLOAT=1 / 0 forces strict / fast float for every
// kernel (diagnosis); unset picks per kernel. HIPDNN_EP_ROCMLIR_VERBOSE logs
// each strict kernel.
static bool needsStrictFloat(ModuleOp kernelModule) {
  std::string force = hip_get_env("HIPDNN_EP_ROCMLIR_STRICT_FLOAT");
  bool strict = force.empty() ? detectStrictFloat(kernelModule) : force != "0";
  if (strict && !hip_get_env("HIPDNN_EP_ROCMLIR_VERBOSE").empty())
    for (auto f : kernelModule.getOps<func::FuncOp>())
      if (f->hasAttr("rock.kernel"))
        llvm::errs() << "[rocmlir] strict float: " << f.getSymName() << "\n";
  return strict;
}

static bool detectStrictFloat(ModuleOp kernelModule) {
  auto hasElement = [](unsigned width) {
    return [width](Type type) {
      auto shaped = dyn_cast<ShapedType>(type);
      return shaped && shaped.getElementType().isInteger(width);
    };
  };
  // i8 operands and an i32 accumulator: a weight-only quantized (dequantize
  // in the prologue) gemm has a float accumulator and keeps fast math.
  // The accumulator is a result in tensor form and an operand once bufferized.
  WalkResult integerAnchor = kernelModule.walk([&](Operation *op) {
    if (isa<rock::RockGemmWrapperInterface>(op) &&
        llvm::any_of(op->getOperandTypes(), hasElement(8)) &&
        (llvm::any_of(op->getResultTypes(), hasElement(32)) ||
         llvm::any_of(op->getOperandTypes(), hasElement(32))))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (integerAnchor.wasInterrupted())
    return true;
  return llvm::any_of(kernelModule.getOps<func::FuncOp>(), [](func::FuncOp f) {
    return f->hasAttr("rock.kernel") && f->hasAttr(kStrictFloatKernelAttrName);
  });
}

bool compileRocMlirBackend(ModuleOp kernelModule, StringRef arch,
                           StringRef perfConfig, CompiledKernel &out) {
  PassManager pm(kernelModule.getContext());
  pm.setNesting(PassManager::Nesting::Implicit);
  if (!buildBackendPipelineFor(pm, arch, perfConfig,
                               isRocMlirElementwiseKernelModule(kernelModule),
                               needsStrictFloat(kernelModule)) ||
      failed(pm.run(kernelModule)))
    return false;
  return extractCompiledKernel(kernelModule, out);
}

bool runRocMlirHighLevelPipeline(ModuleOp kernelModule) {
  PassManager pm(kernelModule.getContext());
  pm.setNesting(PassManager::Nesting::Implicit);
  rock::buildHighlevelPipeline(pm);
  return succeeded(pm.run(kernelModule));
}

bool compileRocMlirDefaultPerfConfig(ModuleOp kernelModule, StringRef arch,
                                     CompiledKernel &out) {
  // Only an elementwise kernel can fold away to nothing rocMLIR can compile.
  // A conv or gemm keeps the tuning-space path below.
  if (isRocMlirElementwiseKernelModule(kernelModule)) {
    if (!hasRocMlirComputation(kernelModule))
      return false;
    return compileRocMlirBackend(kernelModule, arch, /*perfConfig=*/"", out);
  }

  // Affix a perfConfig to the gemm op (the `perf_config` string attr), taking
  // entries of the tuning search space in order; autotuning callers substitute
  // their own compileOne instead, which is why this is not folded into the
  // backend call. Entry 0 is conservatively applicable for most problems but
  // not all: a very large GEMM can give it a launch over the dispatch packet's
  // work-item limit. rocMLIR marks such a config `rock.not_applicable`, so try
  // the next one; any other failure is a real lowering error and stops here.
  // Every failed config gets a warning on stderr.
  std::unique_ptr<rock::TuningParamSet> space(rock::createTunableParamSpace(
      kernelModule, rock::TuningParamSetKind::Full));
  if (!space || space->tuningRange.empty())
    return false;

  StringRef kernelName = "<unnamed>";
  for (auto func : kernelModule.getOps<func::FuncOp>()) {
    kernelName = func.getSymName();
    break;
  }

  // A rejected config's diagnostics would read as a failed compile even when a
  // later config succeeds, so hold each attempt's back and replay only those of
  // the attempt that decides the outcome; a skipped config's warning carries
  // its first error instead. Whole diagnostics are kept so the replay carries
  // their notes (e.g. the failing op) and severity unchanged; a Diagnostic owns
  // its strings, and everything else it refers to lives in the context.
  MLIRContext *ctx = kernelModule.getContext();
  SmallVector<Diagnostic> captured;
  auto replayCaptured = [&] {
    for (Diagnostic &diag : captured)
      ctx->getDiagEngine().emit(std::move(diag));
    captured.clear();
  };

  const size_t numConfigs = space->tuningRange.size();
  for (auto [index, tuningAttr] : llvm::enumerate(space->tuningRange)) {
    llvm::SmallString<1024> perfConfig; // ROCMLIR_TUNING_PARAM_STRING_BUFSZ
    tuningAttr.getPerfConfigStr(perfConfig);

    // The backend pipeline rewrites the module in place, so each attempt
    // needs an untouched copy of the rock-form kernel.
    OwningOpRef<ModuleOp> attempt = kernelModule.clone();
    ModuleOp attemptOp = attempt.get();
    captured.clear();
    bool compiled;
    {
      ScopedDiagnosticHandler capture(ctx, [&](Diagnostic &diag) {
        captured.push_back(std::move(diag));
        return success();
      });
      compiled = rock::tuningSetStr(attemptOp, perfConfig) &&
                 compileRocMlirBackend(attemptOp, arch, perfConfig, out);
    }
    if (compiled) {
      replayCaptured();
      return true;
    }

    bool notApplicable =
        attemptOp->hasAttr(rock::NotApplicableAttr::getMnemonic());
    bool tryNext = notApplicable && index + 1 < numConfigs;
    llvm::errs() << "warning: rocMLIR perfConfig '" << perfConfig
                 << "' failed to compile for '" << kernelName << "' ("
                 << (index + 1) << " of " << numConfigs << ")";
    if (tryNext) {
      auto firstError = llvm::find_if(captured, [](const Diagnostic &diag) {
        return diag.getSeverity() == DiagnosticSeverity::Error;
      });
      if (firstError != captured.end())
        llvm::errs() << ": " << firstError->str();
      llvm::errs() << "; trying the next perfConfig\n";
      continue;
    }
    llvm::errs() << "\n";
    replayCaptured();
    return false;
  }
  return false;
}

bool runRocMlirOnKernel(ModuleOp kernelModule, StringRef arch,
                        bool stopAfterHighLevel, CompiledKernel &out) {
  if (!runRocMlirHighLevelPipeline(kernelModule))
    return false;

  if (stopAfterHighLevel) {
    llvm::raw_string_ostream os(out.highLevelMlir);
    kernelModule.print(os);
    return true;
  }

  return compileRocMlirDefaultPerfConfig(kernelModule, arch, out);
}

SmallVector<std::string> collectRocMlirKernelNames(ModuleOp module) {
  SmallVector<std::string> names;
  for (auto func : module.getOps<func::FuncOp>())
    if (func->hasAttr("rock.kernel"))
      names.push_back(func.getSymName().str());
  return names;
}

LogicalResult
compileAndEmbedRocMlirKernels(ModuleOp module,
                              const RocMlirEmbedOptions &options) {
  SmallVector<std::string> kernelNames = collectRocMlirKernelNames(module);
  if (kernelNames.empty())
    return success();

  // Pristine HIP bodies of elementwise kernels. A conv or gemm that rocMLIR
  // cannot compile still fails the module. An elementwise kernel can fold
  // away (hip.max(%x, %x)) or fail in the backend (an i64 chain:
  // rock.blockwise_load/store stop at 32-bit integers); that kernel runs as
  // its hip ops. With `strictElementwise`, only a kernel that folds away does.
  OwningOpRef<ModuleOp> hipKernels = ModuleOp::create(module.getLoc());
  for (auto func : module.getOps<func::FuncOp>())
    if (func->hasAttr("rock.kernel"))
      hipKernels->push_back(func.clone());
  auto elementwiseKernel = [&](StringRef name) {
    auto func = hipKernels->lookupSymbol<func::FuncOp>(name);
    return func && func->hasAttr("rock.elementwise");
  };
  auto canFallBack = [&](StringRef name) {
    return !options.strictElementwise && elementwiseKernel(name);
  };
  llvm::StringSet<> onHipPath;
  auto runOnHipPath = [&](StringRef name, StringRef reason) {
    inlineRocMlirKernel(module, hipKernels->lookupSymbol<func::FuncOp>(name));
    onHipPath.insert(name);
    if (options.onHipPath)
      options.onHipPath(name, reason);
  };
  auto fallBack = [&](StringRef name, StringRef stage) {
    llvm::errs() << "warning: rocMLIR " << stage << " failed for kernel '"
                 << name << "'; running its hip ops instead\n";
    runOnHipPath(name, stage);
  };

  // Lift the kernels out of `module` and convert them all to tosa in one go.
  // This used to clone the whole module for the conversion and then clone it
  // again per kernel, so a graph with N kernels made N+1 deep copies of the
  // entire model and converted `main_graph` to tosa every time only to erase
  // it. Handing the IR over whole was unavoidable when rocMLIR sat behind a
  // dlopen boundary; it is built in-tree now, so the kernels can simply be
  // re-parented.
  OwningOpRef<ModuleOp> kernels =
      takeRocMlirKernelsAsTosaModule(module, options.arch, options.numCU);
  if (!kernels)
    return module.emitError() << "hip->tosa conversion failed";

  // The tuning and backend entry points are module-scoped and assume a single
  // anchor op per module, so the kernels still have to be compiled one at a
  // time -- but splitting one off is now just a re-parent, with no pass run
  // and nothing copied.
  llvm::StringMap<CompiledKernel> compiledByKernel;
  for (auto [index, name] : llvm::enumerate(kernelNames)) {
    if (onHipPath.contains(name))
      continue;
    if (options.log && kernelNames.size() > 1)
      *options.log << options.logPrefix << " compiling kernel '" << name
                   << "' (" << (index + 1) << " of " << kernelNames.size()
                   << ")\n";

    OwningOpRef<ModuleOp> single = takeRocMlirKernelModule(*kernels, name);
    if (!single)
      return module.emitError() << "no tosa kernel named '" << name << "'";

    // tosa -> rock happens here, not inside compileOne: the tuning entry
    // points a custom compileOne uses (createTunableParamSpace, tuningSetStr)
    // only see anything once the kernel is in rock form. Handing the callback
    // raw tosa instead gave --autotune an empty search space.
    if (!runRocMlirHighLevelPipeline(*single)) {
      if (!canFallBack(name))
        return module.emitError()
               << "rocMLIR high-level pipeline failed for kernel '" << name
               << "'";
      fallBack(name, "high-level pipeline");
      continue;
    }

    if (elementwiseKernel(name) && !hasRocMlirComputation(*single)) {
      if (options.log)
        *options.log << options.logPrefix << " kernel '" << name
                     << "' has no computation left after lowering; running "
                        "its hip ops instead\n";
      runOnHipPath(name, "folded");
      continue;
    }

    CompiledKernel out;
    bool ok = options.compileOne
                  ? options.compileOne(*single, name, out)
                  : compileRocMlirDefaultPerfConfig(*single, options.arch, out);
    if (!ok) {
      if (!canFallBack(name))
        return module.emitError()
               << "rocMLIR failed to compile kernel '" << name << "'";
      fallBack(name, "compile");
      continue;
    }
    compiledByKernel[name] = std::move(out);
  }

  // A deferred compile that fails leaves its kernel without a binary.
  if (options.finishCompiles && !options.finishCompiles(compiledByKernel))
    return module.emitError() << "rocMLIR deferred kernel compiles failed";
  for (const std::string &name : kernelNames) {
    if (onHipPath.contains(name))
      continue;
    auto it = compiledByKernel.find(name);
    if (it == compiledByKernel.end() || it->second.binary.empty()) {
      if (!canFallBack(name))
        return module.emitError() << "rocMLIR deferred kernel compiles failed";
      compiledByKernel.erase(name);
      fallBack(name, "deferred compile");
    }
  }

  // Stamp the compiled artifact onto each `hip.rocmlir` dispatch
  // (kernel_binary + grid_size + block_size). The kernel funcs themselves are
  // already gone from `module` -- they were moved out above -- which is what
  // used to be a separate erase pass here. Each dispatch names its kernel
  // func, so give it that kernel's binary and geometry; the hip.rocmlir ->
  // wrap_rocmlir lowering reads both per op.
  MLIRContext *context = module.getContext();
  auto i64 = IntegerType::get(context, 64);

  size_t totalBytes = 0;
  WalkResult walked = module.walk([&](RocMlirOp op) {
    StringRef callee = op.getKernel();
    auto it = compiledByKernel.find(callee);
    if (it == compiledByKernel.end() || it->second.binary.empty()) {
      op.emitError() << "no compiled kernel for '" << callee << "'";
      return WalkResult::interrupt();
    }
    const CompiledKernel &kernel = it->second;
    op.setKernelBinaryAttr(StringAttr::get(
        context, StringRef(kernel.binary.data(), kernel.binary.size())));
    op.setGridSizeAttr(IntegerAttr::get(i64, kernel.gridSize));
    op.setBlockSizeAttr(IntegerAttr::get(i64, kernel.blockSize));
    SmallVector<int64_t> prefill;
    for (const KernelPrefill &entry : kernel.prefills)
      llvm::append_values(prefill, entry.argIndex, entry.elementBytes,
                          static_cast<int64_t>(entry.pattern));
    op.setPrefill(prefill);
    totalBytes += kernel.binary.size();
    return WalkResult::advance();
  });
  if (walked.wasInterrupted())
    return failure();

  if (options.log) {
    for (const std::string &name : kernelNames) {
      if (onHipPath.contains(name))
        continue;
      const CompiledKernel &kernel = compiledByKernel[name];
      *options.log << options.logPrefix << "   " << name << ": "
                   << kernel.binary.size()
                   << "-byte binary, grid_size=" << kernel.gridSize
                   << " block_size=" << kernel.blockSize << "\n";
    }
    *options.log << options.logPrefix << " embedded " << totalBytes
                 << "-byte binary; deleted " << kernelNames.size()
                 << " kernel func(s), " << onHipPath.size()
                 << " of them back on the hip path\n";
  }
  return success();
}

} // namespace hip
} // namespace mlir
