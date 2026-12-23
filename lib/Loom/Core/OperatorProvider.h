/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- OperatorProvider.h - How an operator joins the Loom backend --------===//
//
// Each operator the backend compiles is one OperatorProvider: it names the
// operations it owns, says per operation whether it compiles it on the
// current target, plans work for the ones it selected, and lowers them to its
// launcher. The shared compile pass (CompilePass.cpp) and the HIP-to-LLVM
// hook reach operators only through the registry, so nothing shared switches
// on an operator. See docs/design/loom-backend.md, "Operator providers".
//
//===----------------------------------------------------------------------===//

#ifndef HIP_COMPILER_LOOM_OPERATORPROVIDER_H
#define HIP_COMPILER_LOOM_OPERATORPROVIDER_H

#include "CompileCache.h"
#include "CompileScheduler.h"
#include "DeviceTarget.h"
#include "RecipeCompiler.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <memory>
#include <set>
#include <string>
#include <vector>

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;
} // namespace mlir

namespace mlir::hip::loom {

/// What a provider does with an operation it owns, on the current target.
enum class Disposition {
  /// The provider compiles the operation.
  Selected,
  /// The provider leaves the operation to hip-ep's own lowering.
  Declined,
  /// The provider cannot compile the operation and nothing else may: an
  /// error at the operation.
  Rejected,
};

/// A provider's answer for one operation. |reason| explains a rejection.
struct Probe {
  Disposition disposition = Disposition::Selected;
  std::string reason;
};

/// One run of the compile pass: the module and the target every provider
/// compiles for.
class CompileSession {
public:
  CompileSession(ModuleOp module, DeviceTarget target, unsigned jobs,
                 StringRef boardDirectory = {})
      : module(module), target(std::move(target)), scheduler(jobs),
        cache(CompileCache::open(boardDirectory)) {}

  ModuleOp getModule() const { return module; }
  const DeviceTarget &getTarget() const { return target; }
  CompileScheduler &getScheduler() { return scheduler; }
  std::pair<RecipeCompiler *, bool>
  internRecipe(const std::filesystem::path &package, StringRef packageIdentity,
               RecipeInvocation invocation) {
    auto targetIdentity =
        target.processor + ":" + std::to_string(target.computeUnits);
    auto digest =
        invocation.digest(packageIdentity, targetIdentity, environment);
    auto [it, inserted] = recipes.try_emplace(std::move(digest));
    if (inserted) {
      it->second = std::make_unique<RecipeCompiler>(
          package, std::move(invocation), environment);
      if (cache)
        cacheKeys.emplace(it->second.get(), it->first);
    }
    return {it->second.get(), inserted};
  }

  bool lookup(RecipeCompiler *recipe,
              llvm::function_ref<bool(RecipeOutputs &&)> assemble) const {
    return cache && cache->lookup(cacheKeys.at(recipe), assemble);
  }
  bool schedule(RecipeCompiler *recipe) {
    return scheduled.insert(recipe).second;
  }
  void stage(RecipeCompiler *recipe, RecipeOutputs outputs,
             std::function<bool(const RecipeOutputs &)> validate) {
    if (cache && staged.insert(recipe).second)
      publications.push_back({cacheKeys.at(recipe).str(), std::move(outputs),
                              std::move(validate)});
  }
  void publish() const {
    if (cache)
      cache->publish(publications);
  }

private:
  ModuleOp module;
  DeviceTarget target;
  CompileScheduler scheduler;
  std::vector<std::string> environment = recipeEnvironment();
  std::map<std::string, std::unique_ptr<RecipeCompiler>> recipes;
  std::optional<CompileCache> cache;
  std::map<RecipeCompiler *, StringRef> cacheKeys;
  std::set<RecipeCompiler *> scheduled, staged;
  std::vector<CompileCache::Publication> publications;
};

struct PlannedProduct {
  CompileProduct *work;
  Operation *anchor;
};

/// Provider-owned work and state for this session. Products never touch MLIR.
/// The pass uses the anchors for diagnostics and materializes on the pass
/// thread in plan order, only after every product of every plan succeeds.
class CompilePlan {
public:
  virtual ~CompilePlan() = default;
  virtual ArrayRef<PlannedProduct> getProducts() const = 0;
  virtual LogicalResult materialize(CompileSession &session) = 0;
};

/// One operator of the Loom backend.
class OperatorProvider {
public:
  virtual ~OperatorProvider();

  /// The operator's name in diagnostics, for example "packed matmul".
  virtual StringRef getName() const = 0;

  /// The operations this provider owns, by full name (for example
  /// "hip.matmul_packed"). Exactly one provider owns an operation name.
  virtual ArrayRef<StringRef> getOperationNames() const = 0;

  /// Whether the provider compiles anything for |target| (recipes for its
  /// family, a toolchain target). Checked once per run, before any probe.
  virtual llvm::Error checkTarget(const DeviceTarget &target) const = 0;

  /// Whether the provider compiles |op| in |session|'s module for its
  /// target. Pure: no diagnostics or IR changes. Selected operations can be
  /// planned and compiled unless a tool fails.
  virtual Probe probe(Operation *op, const CompileSession &session) const = 0;

  /// Plans selected operations in program order without changing IR or
  /// emitting diagnostics. The plan owns worker state until materialization.
  virtual llvm::Expected<std::unique_ptr<CompilePlan>>
  plan(ArrayRef<Operation *> ops, CompileSession &session) const = 0;

  /// Lowers the provider's compiled operations to their launcher calls, for
  /// convert-hip-to-llvm.
  virtual void populateLoweringPatterns(const LLVMTypeConverter &converter,
                                        RewritePatternSet &patterns) const = 0;
};

/// The operator providers of one build.
class OperatorRegistry {
public:
  /// Adds |provider|. Its operation names must not be owned yet.
  void add(std::unique_ptr<OperatorProvider> provider);

  ArrayRef<std::unique_ptr<OperatorProvider>> getProviders() const {
    return providers;
  }

  /// The provider that owns |op|, or nullptr.
  const OperatorProvider *getOwner(Operation *op) const;

private:
  std::vector<std::unique_ptr<OperatorProvider>> providers;
};

/// Every provider this build includes (lib/Loom/Ops/Registry.cpp).
const OperatorRegistry &getOperatorRegistry();

} // namespace mlir::hip::loom

#endif // HIP_COMPILER_LOOM_OPERATORPROVIDER_H
