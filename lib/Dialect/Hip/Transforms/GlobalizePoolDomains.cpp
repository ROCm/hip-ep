/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- GlobalizePoolDomains.cpp - module-unique hip.get_pool domains -----===//
//
// hip-pool-allocs runs per function and numbers each function's pool domains
// from 0. At runtime every function therefore maps its domain 0 to the same
// session pool slot (pool_base[0]). That is a hazard whenever a function stays
// live across a call into another function that also pools -- the outlined
// body of a hip.if / hip.loop / hip.scan. The body's domain-0 pool then aliases
// the parent's domain-0 pool: the body's temporaries overwrite (or, when the
// body's pool is larger, grow/realloc out from under) the parent values the
// callee reads through captures or writes through outputs. The lmx PhotoAI
// model hit this -- a scalar captured by hip.if was clobbered by a then-branch
// temporary, so Pow read garbage and the whole output went NaN.
//
// This pass makes the domain ids globally unique across the module: each
// function's domains are shifted by a running base so no two functions share a
// runtime pool slot, which holds for arbitrary nesting (if-in-if, if-in-loop,
// ...). The first function in module order (the entry graph) keeps base 0 so
// its domain 0 -- the one hipdnn_ep_pool_init eagerly sizes -- is unchanged,
// and single-function models stay bit-identical to the pre-pass IR. Runtime
// pool slots grow on demand, so extra ids cost nothing until first used.
//
// Trade-off: pools are no longer shared between independent functions, so peak
// device memory can rise for models with many outlined bodies. This favors
// correctness over sharing; a future interference-aware coloring (disjoint
// domains only for functions that can be simultaneously live) could recover the
// sharing between truly independent functions.
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hip-globalize-pool-domains"

STATISTIC(NumDomainsShifted, "Number of hip.get_pool domain ids shifted");

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_GLOBALIZEPOOLDOMAINSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

struct GlobalizePoolDomainsPass
    : public impl::GlobalizePoolDomainsPassBase<GlobalizePoolDomainsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();

    // Running base: the number of pool domains claimed by all earlier
    // functions. The first pooled function sees base 0 (left unshifted); every
    // later function is shifted so its [0, localCount) range lands in a fresh,
    // disjoint slice of the global domain space.
    int64_t base = 0;
    for (func::FuncOp func : module.getOps<func::FuncOp>()) {
      if (func.isExternal())
        continue;

      // Collect this function's get_pool ops and its local domain count. Branch
      // / loop / scan bodies are already separate top-level functions by this
      // point (outlining ran in the ONNX-to-HIP head), so walk() stays within
      // the current function and never crosses into another body.
      SmallVector<GetPoolOp> pools;
      int64_t localCount = 0; // max local domain id + 1
      func.walk([&](GetPoolOp op) {
        pools.push_back(op);
        localCount =
            std::max(localCount, static_cast<int64_t>(op.getDomainId()) + 1);
      });
      if (pools.empty())
        continue;

      if (base != 0) {
        for (GetPoolOp op : pools) {
          op.setDomainId(static_cast<uint64_t>(
              static_cast<int64_t>(op.getDomainId()) + base));
          ++NumDomainsShifted;
        }
        LLVM_DEBUG(llvm::dbgs()
                   << "  " << func.getName() << ": shifted " << pools.size()
                   << " get_pool domain(s) by +" << base << "\n");
      }
      base += localCount;
    }
  }
};

} // namespace
} // namespace hip
} // namespace mlir
