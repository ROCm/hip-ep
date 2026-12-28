/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The Loom backend's compile pass and the entry points
// include/hip/Loom/Loom.h declares. The pass hands every operation a
// registered operator provider owns to that provider: rejected operations
// stop compilation, declined ones stay for hip-ep's own lowering, and the
// selected ones are compiled ahead of time before the HIP-to-LLVM lowering.

#include "hip/Loom/Loom.h"

#include "DeviceTarget.h"
#include "OperatorProvider.h"
#include "PackedToolchain.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/Process.h"

#include <limits>

namespace mlir::hip::loom {
#define GEN_PASS_DECL_LOOMCOMPILE
#define GEN_PASS_DEF_LOOMCOMPILE
#define GEN_PASS_DECL_LOOMCOMPILEPACKEDMATMUL
#define GEN_PASS_DEF_LOOMCOMPILEPACKEDMATMUL
#include "LoomPasses.h.inc"
} // namespace mlir::hip::loom

namespace mlir::hip::loom {
namespace {

/// The target to compile for: |processor| and |computeUnits| from the pass
/// options, or the current HIP device. Diagnoses at |module|, prefixed with
/// the pass argument |pass|.
FailureOr<DeviceTarget> resolveTarget(ModuleOp module, StringRef pass,
                                      StringRef processor,
                                      int64_t computeUnits) {
  if (!processor.empty()) {
    if (computeUnits <= 0)
      return module.emitError(pass) << ": processor " << processor
                                    << " needs a positive compute-units";
    return DeviceTarget{processor.str(), computeUnits};
  }
  auto device = queryCurrentDevice();
  if (!device)
    return module.emitError(pass) << ": " << llvm::toString(device.takeError());
  return *device;
}

FailureOr<unsigned> resolveJobs(ModuleOp module, StringRef pass, int64_t jobs) {
  if (jobs == 0) {
    if (auto value = llvm::sys::Process::GetEnv("HIP_EP_LOOM_COMPILE_JOBS")) {
      int64_t envJobs;
      if (StringRef(*value).getAsInteger(10, envJobs) || envJobs <= 0 ||
          envJobs > std::numeric_limits<int>::max()) {
        module.emitWarning(pass)
            << ": ignoring invalid HIP_EP_LOOM_COMPILE_JOBS; "
               "using the default compile job count";
      } else {
        jobs = envJobs;
      }
    }
  }
  if (jobs < 0 || jobs > std::numeric_limits<int>::max())
    return module.emitError(pass) << ": jobs is out of range";
  return static_cast<unsigned>(jobs);
}

/// Compiles every operation of |module| that a registered provider owns and
/// selects. A module without such operations needs no device.
LogicalResult compileOperations(ModuleOp module, StringRef pass,
                                StringRef processor, int64_t computeUnits,
                                int64_t jobs, StringRef boardCacheDirectory) {
  const OperatorRegistry &registry = getOperatorRegistry();
  // Each provider's operations in program order; providers in the order the
  // module first uses them.
  llvm::MapVector<const OperatorProvider *, SmallVector<Operation *>> owned;
  module.walk([&](Operation *op) {
    if (const OperatorProvider *provider = registry.getOwner(op))
      owned[provider].push_back(op);
  });
  if (owned.empty())
    return success();

  FailureOr<DeviceTarget> target =
      resolveTarget(module, pass, processor, computeUnits);
  if (failed(target))
    return failure();
  FailureOr<unsigned> jobCount = resolveJobs(module, pass, jobs);
  if (failed(jobCount))
    return failure();
  CompileSession session(module, *target, *jobCount, boardCacheDirectory);
  SmallVector<std::unique_ptr<CompilePlan>> plans;
  SmallVector<CompileProduct *> products;
  SmallVector<Operation *> anchors;
  for (auto &[provider, ops] : owned) {
    if (llvm::Error error = provider->checkTarget(session.getTarget()))
      return module.emitError(pass) << ": " << llvm::toString(std::move(error));
    SmallVector<Operation *> selected;
    for (Operation *op : ops) {
      Probe probe = provider->probe(op, session);
      switch (probe.disposition) {
      case Disposition::Selected:
        selected.push_back(op);
        break;
      case Disposition::Declined:
        break;
      case Disposition::Rejected:
        return op->emitOpError(probe.reason);
      }
    }
    if (selected.empty())
      continue;
    auto plan = provider->plan(selected, session);
    if (!plan)
      return selected.front()->emitOpError("Loom planning failed: ")
             << llvm::toString(plan.takeError());
    for (const auto &[work, anchor] : (*plan)->getProducts()) {
      products.push_back(work);
      anchors.push_back(anchor);
    }
    plans.push_back(std::move(*plan));
  }

  size_t failedProduct = 0;
  if (auto error = session.getScheduler().run(products, failedProduct))
    return anchors[failedProduct]->emitOpError("Loom compilation failed: ")
           << llvm::toString(std::move(error));
  for (auto &plan : plans)
    if (failed(plan->materialize(session)))
      return failure();
  session.publish();
  return success();
}

struct CompilePass : impl::LoomCompileBase<CompilePass> {
  using LoomCompileBase::LoomCompileBase;

  void runOnOperation() override {
    if (failed(compileOperations(getOperation(), getArgument(), processor,
                                 computeUnits, jobs, compileCache)))
      signalPassFailure();
  }
};

/// loom-compile under its earlier name, kept while scripts and tests move.
struct CompilePackedMatmulPass
    : impl::LoomCompilePackedMatmulBase<CompilePackedMatmulPass> {
  using LoomCompilePackedMatmulBase::LoomCompilePackedMatmulBase;

  void runOnOperation() override {
    if (failed(compileOperations(getOperation(), getArgument(), processor,
                                 computeUnits, jobs, compileCache)))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createCompilePass() {
  return std::make_unique<CompilePass>();
}

std::unique_ptr<Pass> createCompilePass(StringRef boardCacheDirectory) {
  LoomCompileOptions options;
  options.compileCache = boardCacheDirectory.str();
  return std::make_unique<CompilePass>(options);
}

std::unique_ptr<Pass> createCompilePackedMatmulPass() {
  return std::make_unique<CompilePackedMatmulPass>();
}

void populateLoweringPatterns(const LLVMTypeConverter &converter,
                              RewritePatternSet &patterns) {
  for (const auto &provider : getOperatorRegistry().getProviders())
    provider->populateLoweringPatterns(converter, patterns);
}

std::string getPackageIdentity() { return HIP_LOOM_PACKAGE_ID; }

} // namespace mlir::hip::loom
