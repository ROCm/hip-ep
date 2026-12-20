/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Compiler/RocMlirChannelsLastGate.h"

#include "hip/Compiler/RocMlir/RocMlirAutotune.h"
#include "hip/Compiler/RocMlir/RocMlirKernelCompiler.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/Dialect/Hip/Transforms/RocMlirChannelsLast.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>

namespace mlir {
namespace hip {

namespace {

double millisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

LogicalResult runFinishPasses(ModuleOp module) {
  PassManager pm(module.getContext());
  addRocMlirFusionFinishPasses(pm);
  return pm.run(module);
}

// The kernels whose signature differs from the same-named kernel of `before`.
SmallVector<std::string> changedKernels(ModuleOp before, ModuleOp after) {
  llvm::StringMap<FunctionType> types;
  for (auto func : before.getOps<func::FuncOp>())
    if (func->hasAttr("rock.kernel"))
      types[func.getSymName()] = func.getFunctionType();
  SmallVector<std::string> changed;
  for (auto func : after.getOps<func::FuncOp>()) {
    auto it = types.find(func.getSymName());
    if (func->hasAttr("rock.kernel") && it != types.end() &&
        it->second != func.getFunctionType())
      changed.push_back(func.getSymName().str());
  }
  return changed;
}

std::string edgeName(const RocMlirChannelsLastEdge &edge) {
  return edge.producer + "#" + std::to_string(edge.result);
}

// A kernel's body follows from which of its arguments and results the pass
// stored NHWC, which its signature shows, so a key is computed once per
// kernel and signature.
std::string signatureOf(func::FuncOp kernel) {
  std::string text = kernel.getSymName().str() + " ";
  llvm::raw_string_ostream os(text);
  kernel.getFunctionType().print(os);
  return text;
}

} // namespace

LogicalResult runRocMlirFusionWithChannelsLastGate(
    ModuleOp module, const FuseRocMlirAnchorPassOptions &fuseOptions,
    StringRef reportPath, bool winograd,
    const FuseRocMlirAttentionPassOptions &attentionOptions, int64_t minSpatial,
    StringRef arch, int64_t numCU, llvm::function_ref<bool(StringRef)> hasRow,
    bool checkAll, bool perEdge, RocMlirChannelsLastGateResult &result,
    const RocMlirChannelsLastOptions &layoutOptions,
    const RocMlirFusionExtraOptions &extra) {
  result = {};
  MLIRContext *context = module.getContext();
  {
    PassManager pm(context);
    addRocMlirFusionAnchorPasses(pm, fuseOptions, reportPath, winograd,
                                 attentionOptions, extra);
    if (failed(pm.run(module)))
      return failure();
  }

  auto start = std::chrono::steady_clock::now();
  SmallVector<RocMlirChannelsLastEdge, 0> edges =
      findRocMlirChannelsLastEdges(module, minSpatial, layoutOptions);
  result.edges = edges.size();
  if (edges.empty()) {
    // Nothing to store NHWC: both layouts are this module.
    result.channelsLast = true;
    result.gateMs = millisecondsSince(start);
    return runFinishPasses(module);
  }

  OwningOpRef<ModuleOp> before = module.clone();
  llvm::StringMap<unsigned> edgeIndex;
  llvm::StringMap<SmallVector<unsigned>> edgesOfKernel;
  for (auto [position, edge] : llvm::enumerate(edges)) {
    const auto index = static_cast<unsigned>(position);
    edgeIndex[edgeName(edge)] = index;
    edgesOfKernel[edge.producer].push_back(index);
    for (const std::string &reader : edge.readers)
      edgesOfKernel[reader].push_back(index);
  }
  std::vector<bool> keep(edges.size(), true);
  llvm::StringMap<bool> rowOfSignature;
  llvm::StringSet<> missingKeys;
  // Readers whose KYXC key has no row keep their OIHW filter.
  llvm::StringSet<> oihwReaders;
  auto isOihwReader = [&](StringRef kernel) {
    return oihwReaders.contains(kernel);
  };
  RocMlirChannelsLastOptions options = layoutOptions;
  options.keepOihwFilter = isOihwReader;
  SmallVector<std::string> kyxcKernels;
  OwningOpRef<ModuleOp> work;
  double firstFinishMs = 0;
  // Runs the finish and returns its time; negative when it fails.
  auto timedFinish = [&](ModuleOp target) {
    auto finishStart = std::chrono::steady_clock::now();
    if (failed(runFinishPasses(target)))
      return -1.0;
    const double ms = millisecondsSince(finishStart);
    result.finishMs += ms;
    return ms;
  };

  while (true) {
    ++result.rounds;
    // The first round builds in place, so a model whose keys all have rows
    // costs one clone, as without the gate.
    if (result.rounds > 1)
      work = before->clone();
    ModuleOp target = result.rounds == 1 ? module : *work;
    kyxcKernels = applyRocMlirChannelsLast(
        target, minSpatial,
        [&](const RocMlirChannelsLastEdge &edge) {
          auto it = edgeIndex.find(edgeName(edge));
          return it != edgeIndex.end() && keep[it->second];
        },
        options);
    SmallVector<std::string> changed = changedKernels(*before, target);
    if (result.rounds == 1)
      result.changedKernels = changed.size();
    const double roundFinishMs = timedFinish(target);
    if (roundFinishMs < 0)
      return failure();
    if (result.rounds == 1)
      firstFinishMs = roundFinishMs;

    // The changed kernels without a row, looking up each signature once.
    auto lookupStart = std::chrono::steady_clock::now();
    SmallVector<std::string> missing;
    SmallVector<std::pair<std::string, std::string>> unknown; // name, signature
    for (const std::string &name : changed) {
      // A kernel the duplicate merge folded into another has that one's key.
      auto kernel = target.lookupSymbol<func::FuncOp>(name);
      if (!kernel)
        continue;
      std::string signature = signatureOf(kernel);
      auto it = rowOfSignature.find(signature);
      if (it == rowOfSignature.end())
        unknown.push_back({name, std::move(signature)});
      else if (!it->second)
        missing.push_back(name);
    }
    if (!unknown.empty() && (perEdge || checkAll || missing.empty())) {
      // A kernel rocMLIR cannot lower only misses here; its diagnostics
      // belong to the embed, which reports them if this layout is kept.
      ScopedDiagnosticHandler quiet(context,
                                    [](Diagnostic &) { return success(); });
      OwningOpRef<ModuleOp> probe = ModuleOp::create(target.getLoc());
      for (const auto &entry : unknown)
        probe->push_back(
            target.lookupSymbol<func::FuncOp>(entry.first).clone());
      OwningOpRef<ModuleOp> kernels =
          takeRocMlirKernelsAsTosaModule(*probe, arch, numCU);
      for (const auto &[name, signature] : unknown) {
        ++result.keysChecked;
        llvm::SmallString<2048> key;
        OwningOpRef<ModuleOp> single;
        if (kernels)
          single = takeRocMlirKernelModule(*kernels, name);
        RocMlirChannelsLastKernelKey lookup;
        lookup.kernel = name;
        if (!single || !runRocMlirHighLevelPipeline(*single) ||
            failed(rocMlirProblemKey(*single, key))) {
          lookup.key = name + ": no problem key";
        } else {
          lookup.key = key.str().str();
          lookup.hasRow = hasRow(key);
        }
        rowOfSignature[signature] = lookup.hasRow;
        if (!lookup.hasRow) {
          missing.push_back(name);
          if (missingKeys.insert(lookup.key).second)
            result.keysWithoutRows.push_back(lookup.key);
        }
        result.lookups.push_back(std::move(lookup));
        if (!missing.empty() && !perEdge && !checkAll)
          break;
      }
    }
    result.lookupMs += millisecondsSince(lookupStart);
    if (missing.empty())
      break;

    // A KYXC reader without a row retries with its OIHW filter first.
    SmallVector<std::string> withoutRow;
    for (std::string &name : missing) {
      if (llvm::is_contained(kyxcKernels, name) &&
          oihwReaders.insert(name).second) {
        result.oihwFallbacks.push_back(name);
        continue;
      }
      withoutRow.push_back(std::move(name));
    }
    missing = std::move(withoutRow);
    if (missing.empty())
      continue;

    bool dropped = false;
    if (perEdge)
      for (const std::string &name : missing)
        for (unsigned index : edgesOfKernel.lookup(name))
          if (keep[index]) {
            keep[index] = false;
            dropped = true;
          }
    // Per model, or should a missing kernel name no edge, nothing is kept.
    if (!dropped)
      keep.assign(keep.size(), false);
    if (llvm::none_of(keep, [](bool kept) { return kept; })) {
      // Nothing left NHWC: exactly the fusion without the pass.
      work = OwningOpRef<ModuleOp>();
      module.getBodyRegion().takeBody(before->getBodyRegion());
      module->setAttrs((*before)->getAttrDictionary());
      if (timedFinish(module) < 0)
        return failure();
      break;
    }
  }

  if (work) {
    module.getBodyRegion().takeBody(work->getBodyRegion());
    module->setAttrs((*work)->getAttrDictionary());
  }
  // Only what the module now holds: a fallback to NCHW leaves none.
  for (const std::string &name : kyxcKernels)
    if (llvm::is_contained(keep, true) &&
        module.lookupSymbol<func::FuncOp>(name))
      result.kyxcKernels.push_back(name);
  for (auto [index, edge] : llvm::enumerate(edges))
    if (keep[index]) {
      ++result.edgesKept;
      result.keptEdges.push_back(edgeName(edge));
    }
  result.channelsLast = result.edgesKept > 0;
  result.gateMs += millisecondsSince(start) - firstFinishMs;
  return success();
}

} // namespace hip
} // namespace mlir
