/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ResolveExternConstants.cpp - Replace extern globals with hip.get_constant
//
// The --hip-resolve-extern-constants pass bridges the gap between compile-time
// constant externalization (which produces memref.global ops with
// hip.external_data attributes and no initial value) and LLVM lowering (which
// needs a runtime mechanism to provide constant data).
//
// Strategy:
//
// For each function that uses externalized constants via memref.get_global:
//   1. Get !hip.context from arg 0 (inserted by hip-add-context-arg).
//   2. Read the constant index from hip.external_data on the memref.global.
//   3. Replace memref.get_global with hip.get_constant(%ctx, %index).
//   4. Erase the now-unused memref.global ops.
//   5. Keep hip.constants_file for downstream metadata generation.
//
// The runtime is responsible for:
//   - Loading constants.bin via the FileSystem abstraction
//   - Uploading constants to GPU memory during initialization
//   - Returning GPU pointers via hipdnn_ep_constant_get(state, index)
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hip-resolve-extern-constants"

STATISTIC(NumGlobalsResolved, "Number of extern globals resolved to views");
STATISTIC(NumFuncsUpdated, "Number of functions receiving constants argument");

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_RESOLVEEXTERNCONSTANTSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

struct ResolveExternConstantsPass
    : public impl::ResolveExternConstantsPassBase<ResolveExternConstantsPass> {
  void runOnOperation() override;
};

void ResolveExternConstantsPass::runOnOperation() {
  ModuleOp module = getOperation();

  // Collect extern globals that have hip.external_data.
  struct ExternGlobalInfo {
    memref::GlobalOp globalOp;
    int64_t index;
    int64_t offset;
    int64_t size;
    bool diskResident;
  };
  SmallVector<ExternGlobalInfo> externGlobals;

  for (auto globalOp : module.getOps<memref::GlobalOp>()) {
    auto extDataAttr =
        globalOp->getAttrOfType<DictionaryAttr>("hip.external_data");
    if (!extDataAttr)
      continue;
    auto indexAttr = extDataAttr.getAs<IntegerAttr>("index");
    auto offsetAttr = extDataAttr.getAs<IntegerAttr>("offset");
    auto sizeAttr = extDataAttr.getAs<IntegerAttr>("size");
    if (!indexAttr || !offsetAttr || !sizeAttr) {
      globalOp.emitError("hip.external_data missing index, offset, or size");
      return signalPassFailure();
    }
    externGlobals.push_back({globalOp, indexAttr.getInt(), offsetAttr.getInt(),
                             sizeAttr.getInt(),
                             extDataAttr.contains("disk_resident")});
  }

  if (externGlobals.empty())
    return;

  // Index-based lookup avoids storing pointers into the SmallVector.
  DenseMap<StringRef, size_t> globalsByName;
  for (auto [idx, info] : llvm::enumerate(externGlobals))
    globalsByName[info.globalOp.getSymName()] = idx;

  // Replace memref.get_global with hip.get_constant in every function.
  for (auto funcOp : module.getOps<func::FuncOp>()) {
    if (funcOp.isDeclaration())
      continue;

    // Get !hip.context from arg 0.
    auto &entry = funcOp.getBody().front();
    if (entry.getNumArguments() == 0)
      continue;
    Value ctxArg = entry.getArgument(0);
    if (!isa<hip::ContextType>(ctxArg.getType()))
      continue;

    SmallVector<memref::GetGlobalOp> getGlobalOps;
    funcOp.walk([&](memref::GetGlobalOp op) {
      if (globalsByName.contains(op.getName()))
        getGlobalOps.push_back(op);
    });

    if (!getGlobalOps.empty()) {
      ++NumFuncsUpdated;
      LLVM_DEBUG(llvm::dbgs()
                 << "  Resolving constants in @" << funcOp.getName() << "\n");
    }

    for (auto getGlobalOp : getGlobalOps) {
      ExternGlobalInfo &info =
          externGlobals[globalsByName[getGlobalOp.getName()]];
      OpBuilder builder(getGlobalOp);
      Location loc = getGlobalOp.getLoc();

      // Create index constant.
      Value indexVal =
          arith::ConstantOp::create(builder, loc, builder.getI64Type(),
                                    builder.getI64IntegerAttr(info.index));

      // Produce hip.get_constant with the original memref type so that all
      // downstream users see the same type they expected from the
      // memref.get_global.  The HipToLLVM lowering will emit the correct
      // GPU-pointer logic regardless of the declared address space.
      auto origMemRefType = getGlobalOp.getType();
      auto getConstOp = hip::GetConstantOp::create(builder, loc, origMemRefType,
                                                   ctxArg, indexVal);
      if (info.diskResident) {
        auto isDiskData = [](OpOperand &use) {
          Operation *user = use.getOwner();
          if (auto gather = dyn_cast<hip::GatherOp>(user)) {
            return use.getOperandNumber() ==
                   gather.getDataMutable().getOperandNumber();
          }
          if (auto gbq = dyn_cast<hip::GatherBlockQuantizedOp>(user)) {
            return use.getOperandNumber() ==
                   gbq.getDataMutable().getOperandNumber();
          }
          if (auto qmoe = dyn_cast<hip::QMoEOp>(user)) {
            return qmoe.isExpertOperand(use);
          }
          return false;
        };
        for (OpOperand &use : getGlobalOp.getResult().getUses()) {
          if (!isDiskData(use)) {
            use.getOwner()->emitError(
                "disk-resident constant has no GPU copy; only hip.gather / "
                "hip.gather_block_quantized data and hip.qmoe expert operands "
                "may use it");
            return signalPassFailure();
          }
        }
        getConstOp->setAttr("hip.disk_resident", builder.getUnitAttr());
      }

      getGlobalOp.replaceAllUsesWith(getConstOp.getResult());
      getGlobalOp.erase();
      ++NumGlobalsResolved;
    }
  }

  SmallVector<hip::QMoEOp> offloaded;
  module.walk([&](hip::QMoEOp qmoe) {
    auto source =
        qmoe.getFc1ExpertsWeights().getDefiningOp<hip::GetConstantOp>();
    if (source && source->hasAttr("hip.disk_resident")) {
      offloaded.push_back(qmoe);
    }
  });
  // Only QMoE operands count. Disk-resident Gather tables are unrelated.
  // Match bytesForSlots in the runtime, including each segment's alignment.
  auto sizes =
      module->getAttrOfType<DenseI64ArrayAttr>("hipdnn.constant_sizes");
  int64_t bytes = 0;
  bool known = sizes && !offloaded.empty();
  for (auto [node, qmoe] : llvm::enumerate(offloaded)) {
    for (OpOperand &operand : qmoe->getOpOperands()) {
      if (!known || !qmoe.isExpertOperand(operand))
        continue;
      auto table = operand.get().getDefiningOp<hip::GetConstantOp>();
      llvm::APInt index;
      if (!table || !table->hasAttr("hip.disk_resident") ||
          !matchPattern(table.getIndex(), m_ConstantInt(&index)) ||
          index.getLimitedValue() >= sizes.asArrayRef().size()) {
        known = false;
        break;
      }
      int64_t n = sizes.asArrayRef()[index.getZExtValue()];
      if (n <= 0 || n > INT64_MAX - bytes - 255) {
        known = false;
        break;
      }
      bytes += (n + 255) & ~int64_t{255};
    }
    qmoe->setAttr(
        "hip.expert_offload_node",
        DenseI64ArrayAttr::get(module.getContext(),
                               {static_cast<int64_t>(node),
                                static_cast<int64_t>(offloaded.size())}));
  }

  if (known)
    module->setAttr("hipdnn.expert_resident_bytes",
                    OpBuilder(module).getI64IntegerAttr(bytes));

  // Clean up -- erase extern globals and strip module attribute.
  for (auto &info : externGlobals)
    info.globalOp.erase();

  // Keep hip.constants_file so GenerateInterface can embed the correct
  // constants-file name in the model metadata.
}

} // namespace
} // namespace hip
} // namespace mlir
