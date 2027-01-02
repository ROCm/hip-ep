/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Elementwise versus anchor pipeline selection, compiled for gfx1151 without
// a GPU. The module holds two outlined kernels: a conv + add chain and a
// mul + add chain that carries rock.nongemm. The marker has to survive
// HIP-to-TOSA and the rock high-level pipeline, because rocMLIR picks
// buildNonGemmPipeline by it. Both kernels then compile with the default
// compile, the pointwise one with no perfConfig. A marked kernel whose
// computation folds away, or that rocMLIR cannot compile, goes back to its
// hip ops; in strict mode only the folded one does.

#include "hip/Compiler/RocMlir/RocMlirKernelCompiler.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/InitAllPasses.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <utility>

namespace {

int g_failures = 0;

void check(bool cond, llvm::StringRef what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

constexpr llvm::StringLiteral kGraph = R"mlir(
func.func @rocMlir0(%in: tensor<1x8x8x8xf16>, %w: tensor<16x8x3x3xf16>,
                    %b: tensor<16xf16>, %other: tensor<1x16x8x8xf16>)
    -> tensor<1x16x8x8xf16> attributes {rock.arch = "gfx1151", rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<1x16x8x8xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x8x8xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x8x8xf16>
  %ea = tensor.empty() : tensor<1x16x8x8xf16>
  %r = hip.add(%ctx) ins(%c, %other : tensor<1x16x8x8xf16>,
                                      tensor<1x16x8x8xf16>)
      outs(%ea : tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  return %r : tensor<1x16x8x8xf16>
}

func.func @rocMlir1(%x: tensor<1x16x8x8xf16>, %y: tensor<1x16x8x8xf16>,
                    %z: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
    attributes {rock.arch = "gfx1151", rock.nongemm, rock.kernel} {
  %ctx = ub.poison : !hip.context
  %em = tensor.empty() : tensor<1x16x8x8xf16>
  %m = hip.mul(%ctx) ins(%x, %y : tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>)
      outs(%em : tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  %ep = tensor.empty() : tensor<1x16x8x8xf16>
  %r = hip.add(%ctx) ins(%m, %z : tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>)
      outs(%ep : tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
  return %r : tensor<1x16x8x8xf16>
}

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x8x8xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %other: tensor<1x16x8x8xf16>, %x: tensor<1x16x8x8xf16>,
                      %y: tensor<1x16x8x8xf16>, %z: tensor<1x16x8x8xf16>)
    -> (tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>) {
  %e0 = tensor.empty() : tensor<1x16x8x8xf16>
  %anchored = hip.rocmlir(%ctx) @rocMlir0
      ins(%in, %w, %b, %other : tensor<1x8x8x8xf16>, tensor<16x8x3x3xf16>,
                                tensor<16xf16>, tensor<1x16x8x8xf16>)
      outs(%e0 : tensor<1x16x8x8xf16>) : tensor<1x16x8x8xf16>
  %e1 = tensor.empty() : tensor<1x16x8x8xf16>
  %pointwise = hip.rocmlir(%ctx) @rocMlir1
      ins(%x, %y, %z : tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>,
                       tensor<1x16x8x8xf16>)
      outs(%e1 : tensor<1x16x8x8xf16>) : tensor<1x16x8x8xf16>
  return %anchored, %pointwise : tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>
}
)mlir";

// hip.max(%x, %x) is %x: the kernel has nothing left to compute once lowered.
constexpr llvm::StringLiteral kFolded = R"mlir(
func.func @rocMlir0(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16>
    attributes {rock.arch = "gfx1151", rock.nongemm, rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<1x16x8x8xf16>
  %r = hip.max(%ctx) ins(%x, %x : tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>)
      outs(%e : tensor<1x16x8x8xf16>) : tensor<1x16x8x8xf16>
  return %r : tensor<1x16x8x8xf16>
}

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x16x8x8xf16>)
    -> tensor<1x16x8x8xf16> {
  %e = tensor.empty() : tensor<1x16x8x8xf16>
  %r = hip.rocmlir(%ctx) @rocMlir0 ins(%x : tensor<1x16x8x8xf16>)
      outs(%e : tensor<1x16x8x8xf16>) : tensor<1x16x8x8xf16>
  return %r : tensor<1x16x8x8xf16>
}
)mlir";

// A compare with an ONNX BOOL result, which is ui8, and the same chain without
// one.
constexpr llvm::StringLiteral kSubnormals = R"mlir(
func.func @rocMlir0(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>)
    -> tensor<4x8xui8>
    attributes {rock.arch = "gfx1151", rock.nongemm, rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<4x8xf32>
  %a = hip.add(%ctx) ins(%x, %y : tensor<4x8xf32>, tensor<4x8xf32>)
      outs(%e : tensor<4x8xf32>) -> tensor<4x8xf32>
  %be = tensor.empty() : tensor<4x8xui8>
  %r = hip.less(%ctx) ins(%a, %y : tensor<4x8xf32>, tensor<4x8xf32>)
      outs(%be : tensor<4x8xui8>) : tensor<4x8xui8>
  return %r : tensor<4x8xui8>
}

func.func @rocMlir1(%x: tensor<4x8xf32>, %y: tensor<4x8xf32>)
    -> tensor<4x8xf32>
    attributes {rock.arch = "gfx1151", rock.nongemm, rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<4x8xf32>
  %a = hip.add(%ctx) ins(%x, %y : tensor<4x8xf32>, tensor<4x8xf32>)
      outs(%e : tensor<4x8xf32>) -> tensor<4x8xf32>
  %r = hip.neg(%ctx) ins(%a : tensor<4x8xf32>)
      outs(%e : tensor<4x8xf32>) : tensor<4x8xf32>
  return %r : tensor<4x8xf32>
}
)mlir";

// rock.blockwise_load/store stop at 32-bit integers, so an i64 chain fails
// in the backend.
constexpr llvm::StringLiteral kUncompilable = R"mlir(
func.func @rocMlir0(%x: tensor<1x16x8x8xi64>, %y: tensor<1x16x8x8xi64>)
    -> tensor<1x16x8x8xi64>
    attributes {rock.arch = "gfx1151", rock.nongemm, rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e = tensor.empty() : tensor<1x16x8x8xi64>
  %r = hip.add(%ctx) ins(%x, %y : tensor<1x16x8x8xi64>, tensor<1x16x8x8xi64>)
      outs(%e : tensor<1x16x8x8xi64>) -> tensor<1x16x8x8xi64>
  return %r : tensor<1x16x8x8xi64>
}

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x16x8x8xi64>,
                      %y: tensor<1x16x8x8xi64>) -> tensor<1x16x8x8xi64> {
  %e = tensor.empty() : tensor<1x16x8x8xi64>
  %r = hip.rocmlir(%ctx) @rocMlir0 ins(%x, %y : tensor<1x16x8x8xi64>,
                                                tensor<1x16x8x8xi64>)
      outs(%e : tensor<1x16x8x8xi64>) : tensor<1x16x8x8xi64>
  return %r : tensor<1x16x8x8xi64>
}
)mlir";

// The dispatches and the hip ops of type OpT left in `module`.
template <typename OpT> std::pair<int, int> countOps(mlir::ModuleOp module) {
  int dispatches = 0;
  int hipOps = 0;
  module.walk([&](mlir::Operation *op) {
    if (llvm::isa<mlir::hip::RocMlirOp>(op))
      ++dispatches;
    if (llvm::isa<OpT>(op))
      ++hipOps;
  });
  return {dispatches, hipOps};
}

// High-level pipeline then default compile, on the kernel `name` taken out of
// the TOSA module.
void compileKernel(mlir::ModuleOp tosaKernels, llvm::StringRef name,
                   bool elementwise, llvm::StringRef what) {
  mlir::OwningOpRef<mlir::ModuleOp> single =
      mlir::hip::takeRocMlirKernelModule(tosaKernels, name);
  check(static_cast<bool>(single), (what + ": kernel split out").str());
  if (!single)
    return;
  check(mlir::hip::runRocMlirHighLevelPipeline(*single),
        (what + ": high-level pipeline").str());
  check(mlir::hip::isRocMlirElementwiseKernelModule(*single) == elementwise,
        (what + (elementwise ? ": marker survives high-level"
                             : ": no marker after high-level"))
            .str());
  check(mlir::hip::hasRocMlirComputation(*single),
        (what + ": has computation after high-level").str());
  mlir::hip::CompiledKernel out;
  bool ok = mlir::hip::compileRocMlirDefaultPerfConfig(*single, "gfx1151", out);
  check(ok && !out.binary.empty() && out.gridSize > 0 && out.blockSize > 0,
        (what + ": default compile yields a binary and launch geometry").str());
}

} // namespace

int main() {
  mlir::MLIRContext context;
  mlir::DialectRegistry registry;
  hip::compiler::registerAllDialects(registry);
  context.appendDialectRegistry(registry);
  mlir::hip::registerRocMlirDialects(context);

  mlir::OwningOpRef<mlir::ModuleOp> graph =
      mlir::parseSourceString<mlir::ModuleOp>(kGraph, &context);
  if (!graph) {
    llvm::errs() << "failed to parse the graph module\n";
    return 1;
  }
  std::string anchorName = "rocMlir0";
  std::string pointwiseName = "rocMlir1";

  mlir::OwningOpRef<mlir::ModuleOp> embedded = graph->clone();

  mlir::OwningOpRef<mlir::ModuleOp> tosaKernels =
      mlir::hip::takeRocMlirKernelsAsTosaModule(*graph, "gfx1151",
                                                /*numCU=*/20);
  check(static_cast<bool>(tosaKernels), "HIP-to-TOSA converts both kernels");
  if (!tosaKernels)
    return 1;
  auto tosaAnchor = tosaKernels->lookupSymbol<mlir::func::FuncOp>(anchorName);
  auto tosaPointwise =
      tosaKernels->lookupSymbol<mlir::func::FuncOp>(pointwiseName);
  auto numCU = tosaAnchor
                   ? tosaAnchor->getAttrOfType<mlir::IntegerAttr>("rock.num_cu")
                   : mlir::IntegerAttr();
  check(numCU && numCU.getInt() == 20, "kernel carries rock.num_cu");
  check(tosaAnchor && tosaAnchor->hasAttr("rock.enable_splitk_for_tuning") ==
                          mlir::hip::rocMlirSplitKTuningEnabled(),
        "rock.enable_splitk_for_tuning follows HIPDNN_EP_ROCMLIR_SPLITK");
  check(tosaAnchor && !tosaAnchor->hasAttr("rock.nongemm"),
        "conv kernel has no marker after HIP-to-TOSA");
  check(tosaPointwise && tosaPointwise->hasAttr("rock.nongemm"),
        "marker survives HIP-to-TOSA");

  check(!tosaAnchor->hasAttr("hip.keep_subnormals") &&
            !tosaPointwise->hasAttr("hip.keep_subnormals"),
        "a kernel without a BOOL result has no subnormals mark");

  compileKernel(*tosaKernels, anchorName, /*elementwise=*/false, "conv kernel");
  compileKernel(*tosaKernels, pointwiseName, /*elementwise=*/true,
                "pointwise kernel");

  // Only a kernel with a BOOL result is marked to keep fp32 subnormals, and the
  // backend, which reads the mark, runs after the high-level pipeline.
  auto keepsSubnormals = [](mlir::ModuleOp module, llvm::StringRef name) {
    auto func = module.lookupSymbol<mlir::func::FuncOp>(name);
    return func && func->hasAttr("hip.keep_subnormals");
  };
  mlir::OwningOpRef<mlir::ModuleOp> subnormals =
      mlir::parseSourceString<mlir::ModuleOp>(kSubnormals, &context);
  if (!subnormals) {
    llvm::errs() << "failed to parse the subnormals module\n";
    return 1;
  }
  mlir::OwningOpRef<mlir::ModuleOp> subnormalKernels =
      mlir::hip::takeRocMlirKernelsAsTosaModule(*subnormals, "gfx1151",
                                                /*numCU=*/20);
  check(subnormalKernels && keepsSubnormals(*subnormalKernels, "rocMlir0") &&
            !keepsSubnormals(*subnormalKernels, "rocMlir1"),
        "the kernel with a compare, and no other, has the subnormals mark");
  if (subnormalKernels) {
    mlir::OwningOpRef<mlir::ModuleOp> single =
        mlir::hip::takeRocMlirKernelModule(*subnormalKernels, "rocMlir0");
    check(single && mlir::hip::runRocMlirHighLevelPipeline(*single) &&
              keepsSubnormals(*single, "rocMlir0"),
          "the subnormals mark survives the high-level pipeline");
  }

  // The same graph through the EP's entry point with the default compile.
  llvm::SmallVector<std::string> reasons;
  auto onHipPath = [&](llvm::StringRef, llvm::StringRef reason) {
    reasons.push_back(reason.str());
  };
  mlir::hip::RocMlirEmbedOptions options;
  options.arch = "gfx1151";
  options.onHipPath = onHipPath;
  if (mlir::failed(
          mlir::hip::compileAndEmbedRocMlirKernels(*embedded, options))) {
    llvm::errs() << "compileAndEmbedRocMlirKernels failed\n";
    return 1;
  }
  int withBinary = 0;
  int hipOps = 0;
  embedded->walk([&](mlir::Operation *op) {
    if (auto dispatch = llvm::dyn_cast<mlir::hip::RocMlirOp>(op))
      if (!dispatch.getKernelBinary().empty())
        ++withBinary;
    if (llvm::isa<mlir::hip::ConvOp, mlir::hip::MulOp, mlir::hip::AddOp>(op))
      ++hipOps;
  });
  check(withBinary == 2, "both dispatches carry a rocMLIR binary");
  check(hipOps == 0 && reasons.empty(), "no kernel fell back to its hip ops");

  // A kernel that folds away runs its hip ops, also in strict mode.
  mlir::hip::RocMlirEmbedOptions strict = options;
  strict.strict = true;
  mlir::OwningOpRef<mlir::ModuleOp> folded =
      mlir::parseSourceString<mlir::ModuleOp>(kFolded, &context);
  if (!folded) {
    llvm::errs() << "failed to parse the folded module\n";
    return 1;
  }
  reasons.clear();
  check(mlir::succeeded(
            mlir::hip::compileAndEmbedRocMlirKernels(*folded, strict)),
        "strict: a folded kernel does not fail the module");
  check(countOps<mlir::hip::MaxOp>(*folded) == std::make_pair(0, 1),
        "a marked kernel that folds to nothing runs its hip ops");
  check(reasons.size() == 1 && reasons[0] == "folded",
        "the folded kernel is reported as folded");

  // A kernel that fails in the backend runs its hip ops, except in strict
  // mode.
  mlir::OwningOpRef<mlir::ModuleOp> uncompilable =
      mlir::parseSourceString<mlir::ModuleOp>(kUncompilable, &context);
  if (!uncompilable) {
    llvm::errs() << "failed to parse the uncompilable module\n";
    return 1;
  }
  mlir::OwningOpRef<mlir::ModuleOp> uncompilableStrict = uncompilable->clone();
  reasons.clear();
  check(mlir::succeeded(
            mlir::hip::compileAndEmbedRocMlirKernels(*uncompilable, options)),
        "a kernel rocMLIR cannot compile does not fail the module");
  check(countOps<mlir::hip::AddOp>(*uncompilable) == std::make_pair(0, 1),
        "a kernel rocMLIR cannot compile runs its hip ops");
  check(reasons.size() == 1 && reasons[0] != "folded",
        "the failed kernel is reported with its failed stage");
  check(mlir::failed(mlir::hip::compileAndEmbedRocMlirKernels(
            *uncompilableStrict, strict)),
        "strict: a kernel rocMLIR cannot compile fails the module");

  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "rocmlir elementwise pipeline selection passed\n";
  return 0;
}
