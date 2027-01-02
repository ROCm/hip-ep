/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The kernel-compilation half of the rocMLIR offload path.
//
// The rocMLIR fusion outlines eligible op groups into `rock.kernel` funcs and
// leaves a `hip.rocmlir` dispatch behind for each. A dispatch carries its GPU
// binary and launch geometry inline, so something has to run rocMLIR over the
// kernels and stamp the results back before the module is lowered. That step
// used to live only in hip-rocmlir-compiler's main(), which is why forcing the
// rocMLIR fusion into the EP's pipeline produced dispatches with an empty
// kernel_binary that failed at hipModuleLoadData. It lives here so both the
// offline tool and the EP's in-process CompilerDriver run the same code.
//
// Only built when ENABLE_ROCMLIRTRITON is on, which is also the macro
// consumers gate on.

#ifndef HIP_COMPILER_ROCMLIRKERNELCOMPILER_H
#define HIP_COMPILER_ROCMLIRKERNELCOMPILER_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir {
namespace hip {

// One compiled kernel: the ELF blob plus the launch geometry rocMLIR picked.
// A kernel argument that rocMLIR needs filled before every launch
// (`rock.prefill`), such as the output of a split-K kernel, which the kernel
// accumulates into with atomics.
struct KernelPrefill {
  int64_t argIndex = 0;
  // Bytes per element: 1, 2 or 4.
  int64_t elementBytes = 0;
  // The element's bit pattern, repeated over the buffer.
  uint64_t pattern = 0;
};

struct CompiledKernel {
  std::string binary;
  int64_t gridSize = 0;
  int64_t blockSize = 0;
  std::vector<KernelPrefill> prefills;
  // Only populated when stopping after the high-level pipeline.
  std::string highLevelMlir;
};

// Compile one single-kernel module, already lowered to rock form by
// runRocMlirHighLevelPipeline. Lets a caller substitute its own strategy --
// hip-rocmlir-compiler passes an autotuning implementation.
using RocMlirKernelCompileFn =
    llvm::function_ref<bool(ModuleOp, StringRef, CompiledKernel &)>;

// Runs once after every kernel went through `compileOne` and before any
// binary is stamped. A `compileOne` may queue work and leave its entry empty;
// this fills those entries in, e.g. from one model-wide compile pool. A kernel
// whose deferred compile fails is left without a binary, and the embed treats
// it as a kernel whose compile failed. False fails the whole module.
using RocMlirFinishCompilesFn =
    llvm::function_ref<bool(llvm::StringMap<CompiledKernel> &)>;

struct RocMlirEmbedOptions {
  std::string arch;
  // Stamped as rock.num_cu on every kernel; 0 leaves it unset (rocMLIR then
  // assumes the arch's minimum CU count).
  int64_t numCU = 0;
  // Per-kernel progress. Null keeps the compile silent, which is what the EP
  // wants: its compiles happen inside ORT session creation.
  llvm::raw_ostream *log = nullptr;
  StringRef logPrefix = "[rocmlir]";
  // Empty means runRocMlirOnKernel.
  RocMlirKernelCompileFn compileOne = RocMlirKernelCompileFn();
  // Empty means every kernel is complete when `compileOne` returns.
  RocMlirFinishCompilesFn finishCompiles = RocMlirFinishCompilesFn();
  // A kernel that can run as its hip ops does so when rocMLIR fails to
  // compile it: an elementwise kernel, and an attention kernel (its body
  // holds a hip.multi_head_attention, which then runs on the HIP runtime as
  // if it had never been outlined). With `strict`, such a failure fails the
  // module, as that of a conv or gemm kernel always does. An elementwise
  // kernel that folds away runs as its hip ops either way.
  bool strict = false;
  // Called for each kernel that runs as its hip ops, with the reason:
  // "folded" or the stage that failed.
  llvm::function_ref<void(StringRef kernel, StringRef reason)> onHipPath =
      nullptr;
};

// The GPU the kernels run on: the calling thread's current HIP device, which
// is the one the runtime dispatches to.
struct RocMlirDevice {
  std::string arch;  // gcnArchName without target features ("gfx1151")
  int64_t numCU = 0; // multiProcessorCount (WGPs on RDNA)
};

// Empty when no HIP runtime or device answers. Each device is queried once.
std::optional<RocMlirDevice> queryRocMlirDevice();

// ROCK_ARCH wins, else the device's arch, else the build's default arch.
std::string resolveRocMlirArch();

// The compute-unit count to stamp as rock.num_cu when compiling for
// `targetArch`: the device's multiProcessorCount when the device is a
// `targetArch` part (target features are ignored); else 0, which leaves
// rock.num_cu unset so rocMLIR assumes the arch's minimum. A count read from
// another chip would tune for, and key the problem cache with, the wrong
// hardware. There is no user override. Pure, so the policy is testable without
// a GPU.
int64_t selectRocMlirNumCU(StringRef targetArch,
                           const std::optional<RocMlirDevice> &device);

// selectRocMlirNumCU for resolveRocMlirArch() and queryRocMlirDevice().
int64_t resolveRocMlirNumCU();

// Whether full and exhaustive tuning may add split-K variants of every tile
// (rock.enable_splitk_for_tuning). Off unless HIPDNN_EP_ROCMLIR_SPLITK is on.
bool rocMlirSplitKTuningEnabled();

// The gemm element types, printed as in IR (f16, bf16, ...), that `arch`
// runs on matrix cores, for the rocMLIR fusion's gemm-gemm-accel-types option.
std::vector<std::string> getRocMlirGemmAccelTypes(MLIRContext &context,
                                                  StringRef arch);

// The bytes of the last-level cache of the GPU `arch` names, from rocMLIR's
// chip table (the largest configuration the chip ships in), for the rocMLIR
// fusion's cache-bytes option. It is a fact of the arch, so the artifact
// target, which names the arch, covers it.
int64_t getRocMlirLastLevelCacheBytes(StringRef arch);

// The widest head for which an f32 attention kernel is faster than two
// products and a softmax on `arch`, for the rocMLIR fusion's max-f32-head-dim
// option; 0, no limit, where f32 runs on matrix cores. A fact of the arch,
// like the cache. docs/design/rocmlir-fusion.md has the measurements.
int64_t getRocMlirMaxF32HeadDim(MLIRContext &context, StringRef arch);

// Register rock/migraphx/triton into `context` alongside the hip dialects, so
// the rock pipelines run on our own ModuleOp with no serialization boundary.
// Safe to call more than once on the same context.
void registerRocMlirDialects(MLIRContext &context);
// The same dialects added to `registry`, e.g. as a pass's dependent dialects.
void registerRocMlirDialects(DialectRegistry &registry);

// hip -> tosa on a clone of the whole `module`, non-kernel funcs included.
// Only for debugging (hip-rocmlir-compiler's --dump-tosa): it deep-copies the
// entire model, which on a large graph is expensive enough that the compile
// path deliberately avoids it. Returns null on failure.
OwningOpRef<ModuleOp> buildRocMlirTosaClone(ModuleOp module);

// Move every `rock.kernel` func out of `module` into one fresh module and
// lower them hip -> tosa in a single pass-manager run. The funcs are unlinked
// from `module`, not copied -- they are dead there once their binaries are
// embedded -- so this costs nothing beyond the kernels themselves. Outlined
// kernels are IsolatedFromAbove and carry `rock.arch` on the func, so nothing
// from the enclosing module needs to come with them. \p arch, when non-empty,
// replaces the fixed `rock.arch` the rocMLIR fusion wrote, so the tuning passes
// see the chip the backend is targeting. \p numCU, when positive, is stamped
// as `rock.num_cu`. Returns an empty module when there are no kernels, null on
// failure.
OwningOpRef<ModuleOp> takeRocMlirKernelsAsTosaModule(ModuleOp module,
                                                     StringRef arch = {},
                                                     int64_t numCU = 0);

// Split one func back out of the module returned above into its own
// single-func module, which is the shape the rock pipelines want. Another
// re-parent: no pass runs, nothing copied. Returns null if not found.
OwningOpRef<ModuleOp> takeRocMlirKernelModule(ModuleOp kernelsModule,
                                              StringRef kernelName);

// tosa -> rock over a module holding exactly one `rock.kernel` func: the
// attention op of convert-hip-to-tosa becomes rock.attention
// (TosaAttentionToRock.h), then rocMLIR's high-level pipeline runs.
// compileAndEmbedRocMlirKernels runs this before it hands a kernel to
// `compileOne`, so a callback never has to.
bool runRocMlirHighLevelPipeline(ModuleOp kernelModule);

// Whether `kernelModule` holds a standalone elementwise kernel: a
// `rock.kernel` func the rocMLIR fusion also marked `rock.nongemm` (no conv
// or gemm in the chain). rocMLIR lowers it through buildNonGemmPipeline
// instead of buildKernelPipeline, and it has no tuning space or perf_config.
bool isRocMlirElementwiseKernelModule(ModuleOp kernelModule);

// Whether an elementwise `kernelModule` (in rock form) still has an arith or
// math op. Lowering can fold the whole kernel away -- an identity cast, or
// hip.max(%x, %x) -- and the elementwise pipeline then has nothing to compile.
// A gemm-like op counts as well, so a conv or gemm module is left to the
// tuning-space path.
bool hasRocMlirComputation(ModuleOp kernelModule);

// Compile an elementwise kernel with no perfConfig, or a conv, gemm or
// attention with the first perfConfig of the tuning search space that rocMLIR
// does not reject as not applicable (for example a launch over the dispatch
// work-item limit), without benchmarking. Each config that fails gets a warning
// on stderr. Expects `kernelModule` to already be in rock form. Each config is
// tried on a copy, so a conv or gemm module is left unmodified; an
// elementwise kernel compiles in place. This is what a caller gets when it
// supplies no `compileOne`.
bool compileRocMlirDefaultPerfConfig(ModuleOp kernelModule, StringRef arch,
                                     CompiledKernel &out);

// High-level + backend pipelines over a module holding exactly one
// `rock.kernel` func. With `stopAfterHighLevel` it stops after tosa -> rock
// and returns the printed rock MLIR in `out.highLevelMlir`.
bool runRocMlirOnKernel(ModuleOp kernelModule, StringRef arch,
                        bool stopAfterHighLevel, CompiledKernel &out);

// Backend only, for a caller that already affixed a perfConfig.
bool compileRocMlirBackend(ModuleOp kernelModule, StringRef arch,
                           StringRef perfConfig, CompiledKernel &out);

// Names of the `rock.kernel` funcs in `module`, in declaration order.
SmallVector<std::string> collectRocMlirKernelNames(ModuleOp module);

// Compile every `rock.kernel` func in `module` and stamp the binary and launch
// geometry onto the matching `hip.rocmlir` dispatches. On return the kernel
// funcs are gone from `module`: each one is consumed in place of being cloned
// and then erased.
//
// A module with no kernels succeeds and changes nothing -- the rocMLIR fusion
// declining every anchor is the ordinary library-path outcome, not an error.
LogicalResult compileAndEmbedRocMlirKernels(ModuleOp module,
                                            const RocMlirEmbedOptions &options);

} // namespace hip
} // namespace mlir

#endif // HIP_COMPILER_ROCMLIRKERNELCOMPILER_H
