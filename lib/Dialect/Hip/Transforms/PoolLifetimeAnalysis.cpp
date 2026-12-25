/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- PoolLifetimeAnalysis.cpp - Pool lifetimes across calls -------------===//
//
// Keep one edge per call site and possible callee. A function-level call
// graph alone cannot distinguish different live captures or pool arrays.
//
//===----------------------------------------------------------------------===//

#include "PoolLifetimeAnalysis.h"

#include "hip/Dialect/Hip/Transforms/FunctionRoles.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferViewFlowOpInterface.h"
#include "mlir/Dialect/Bufferization/Transforms/BufferViewFlowAnalysis.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"

#include <cassert>
#include <cstdint>

namespace mlir::hip {

// LowerAllocs checks whether two allocations have the same base before
// freeing a loop accumulator. The comparison observes the address, but
// cannot recover a descriptor. Keep the base live through that observation.
static bool isBaseComparison(Operation *op) {
  auto cmp = dyn_cast<arith::CmpIOp>(op);
  return cmp &&
         (cmp.getPredicate() == arith::CmpIPredicate::eq ||
          cmp.getPredicate() == arith::CmpIPredicate::ne) &&
         cmp.getLhs().getDefiningOp<memref::ExtractAlignedPointerAsIndexOp>() &&
         cmp.getRhs().getDefiningOp<memref::ExtractAlignedPointerAsIndexOp>();
}

static Operation *lastUseInBlock(Block &block, Operation *use) {
  Operation *last = block.findAncestorOpInBlock(*use);
  auto ptr = dyn_cast<memref::ExtractAlignedPointerAsIndexOp>(use);
  if (!ptr)
    return last;
  for (Operation *user : ptr->getUsers()) {
    if (!isBaseComparison(user))
      return nullptr;
    Operation *at = block.findAncestorOpInBlock(*user);
    if (last->isBeforeInBlock(at))
      last = at;
  }
  return last;
}

PoolLifetimeAnalysis::PoolLifetimeAnalysis(ModuleOp module) {
  valid = succeeded(collectFunctions(module)) &&
          succeeded(computeCallerFirstOrder(module)) &&
          succeeded(collectLivePools());
}

// A function reference without a call contract could otherwise hide a body
// from both the planner and verifier. Globals and device kernels aren't calls.
static LogicalResult checkSymbolUses(func::FuncOp fn,
                                     SymbolTableCollection &symbols) {
  auto uses = SymbolTable::getSymbolUses(&fn.getBody());
  if (!uses)
    return fn.emitError(
        "cannot determine pool ownership across unknown symbol tables");
  for (const auto &use : *uses) {
    Operation *user = use.getUser();
    if (isa<HipOutlinedCallOpInterface, CallOpInterface>(user))
      continue;
    Operation *target =
        symbols.lookupNearestSymbolFrom(user, use.getSymbolRef());
    if (isa_and_nonnull<CallableOpInterface>(target) &&
        !target->hasAttr(kRockKernelAttrName))
      return user->emitError("unmodeled function reference ")
             << use.getSymbolRef()
             << "; expected HipOutlinedCallOpInterface or CallOpInterface";
  }
  return success();
}

LogicalResult PoolLifetimeAnalysis::collectFunctions(ModuleOp module) {
  SymbolTableCollection symbols;
  DenseMap<Operation *, unsigned> indices;
  for (auto fn : module.getOps<func::FuncOp>()) {
    if (fn.isExternal() || fn->hasAttr(kRockKernelAttrName))
      continue;
    indices.try_emplace(fn, functions.size());
    functions.emplace_back().op = fn;
  }

  for (Function &fn : functions) {
    auto addEdge = [&](Operation *site, Operation *target, SymbolRefAttr name,
                       bool isolated, bool unconditional) -> LogicalResult {
      auto index = indices.find(target);
      if (index == indices.end())
        return site->emitError(
                   "cannot analyze pool use of external or unresolved callee ")
               << name;
      Function &callee = functions[index->second];
      if (callee.op.getSymName() == kMainGraphName)
        return site->emitError()
               << kMainGraphName << " must be a pool planning root";
      fn.calls.push_back({site, index->second, isolated, unconditional, {}});
      ++callee.incoming;
      return success();
    };

    llvm::SmallDenseSet<unsigned, 4> local;
    WalkResult result = fn.op.walk([&](Operation *op) -> WalkResult {
      if (auto outlined = dyn_cast<HipOutlinedCallOpInterface>(op)) {
        auto callees = outlined.getOutlinedCallees();
        if (callees.empty())
          return op->emitError("outlined call must declare its callees");
        for (FlatSymbolRefAttr ref : callees) {
          Operation *target = symbols.lookupNearestSymbolFrom(op, ref);
          if (failed(addEdge(op, target, ref, outlined.usesIsolatedPool(),
                             /*unconditional=*/false)))
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
      }
      if (auto call = dyn_cast<CallOpInterface>(op)) {
        auto ref = dyn_cast<SymbolRefAttr>(call.getCallableForCallee());
        if (!ref)
          return op->emitError("cannot prove pool ownership for indirect call");
        return addEdge(op, call.resolveCallableInTable(&symbols), ref,
                       /*isolated=*/false, op->getBlock() == &fn.op.front());
      }
      // A stored descriptor can be reloaded after the call without an SSA
      // edge. Check helpers too: they can store a capture without acquiring
      // a local pool. Ordinary stores of data into a pool are fine.
      if (auto store = dyn_cast<memref::StoreOp>(op);
          store && isa<BaseMemRefType>(store.getValue().getType()))
        return store.emitError("cannot track a stored memref descriptor "
                               "across pool acquisitions");
      auto pool = dyn_cast<GetPoolOp>(op);
      if (!pool)
        return WalkResult::advance();
      if (pool->getBlock() != &fn.op.front() || pool.getDomainId() >= INT32_MAX)
        return pool.emitError(
            "expected entry-block pool with valid runtime ID");
      if (!local.insert(pool.getDomainId()).second) {
        pool.emitError("duplicate local pool domain ") << pool.getDomainId();
        return WalkResult::interrupt();
      }
      fn.pools.push_back(pool);
      return WalkResult::advance();
    });
    if (result.wasInterrupted() || failed(checkSymbolUses(fn.op, symbols)))
      return failure();
    if ((!fn.pools.empty() || !fn.calls.empty()) &&
        !fn.op.getBody().hasOneBlock())
      return fn.op.emitError("pool ownership requires a single block");
  }
  return success();
}

LogicalResult PoolLifetimeAnalysis::computeCallerFirstOrder(ModuleOp module) {
  // A shared body has one assignment for every incoming path. The runtime
  // has one isolated array, so a second switch on any path is unsupported.
  SmallVector<unsigned> pending;
  llvm::SmallBitVector mayRunIsolated(functions.size());
  pending.reserve(functions.size());
  order.reserve(functions.size());
  for (auto [i, fn] : llvm::enumerate(functions)) {
    pending.push_back(fn.incoming);
    if (!fn.incoming)
      order.push_back(i);
  }
  // The order doubles as the worklist: visiting a caller appends callees.
  for (unsigned i = 0; i < order.size(); ++i) {
    unsigned index = order[i];
    for (const Call &call : functions[index].calls) {
      if (call.isolated && mayRunIsolated[index])
        return call.site->emitError(
            "nested isolated calls have no separate pool array");
      if (call.isolated || mayRunIsolated[index])
        mayRunIsolated.set(call.target);
      if (!--pending[call.target])
        order.push_back(call.target);
    }
  }
  if (order.size() != functions.size())
    return module.emitError("recursive pool ownership is unsupported");
  return success();
}

LogicalResult PoolLifetimeAnalysis::collectLivePools() {
  for (Function &fn : functions) {
    if (fn.pools.empty() || fn.calls.empty())
      continue;
    Block &block = fn.op.front();
    BufferViewFlowAnalysis aliases(fn.op);
    for (GetPoolOp pool : fn.pools) {
      Operation *last = pool;
      for (Value value : aliases.resolve(pool.getPool()))
        for (Operation *use : value.getUsers()) {
          Operation *at = lastUseInBlock(block, use);
          if (!at)
            return use->emitError("pool descriptor may escape its owner");
          if (last->isBeforeInBlock(at))
            last = at;
        }
      for (Call &call : fn.calls) {
        Operation *site = block.findAncestorOpInBlock(*call.site);
        if (pool->isBeforeInBlock(site) && !last->isBeforeInBlock(site))
          call.live.push_back(pool);
      }
    }
  }
  return success();
}

unsigned PoolLifetimeAnalysis::domain(GetPoolOp pool, const Mapping &mapping) {
  auto it = mapping.find(pool);
  return it == mapping.end() ? pool.getDomainId() : it->second;
}

// Check uses directly, not the planner's live sets. The enclosing operation
// covers all iterations of a nested region. Only roots may return views; a
// subsequent invocation can invalidate them.
static LogicalResult
verifyPoolUses(GetPoolOp pool, unsigned id,
               const PoolLifetimeAnalysis::Function &fn,
               const BufferViewFlowAnalysis &aliases,
               ArrayRef<llvm::SmallDenseSet<unsigned, 4>> acquired,
               ArrayRef<PoolLifetimeAnalysis::Function> functions) {
  Block &block = *pool->getBlock();
  for (Value value : aliases.resolve(pool.getPool())) {
    for (Operation *use : value.getUsers()) {
      Operation *at = lastUseInBlock(block, use);
      if (!at || (fn.incoming && use == block.getTerminator()))
        return use->emitError("pool descriptor may escape its owner");
      if (llvm::any_of(use->getResultTypes(), llvm::IsaPred<TensorType>))
        return use->emitError("cannot track tensor alias of pool domain ")
               << id;
      // BufferViewFlowAnalysis treats unknown results as terminals, not as
      // aliases. Absence of an edge is not proof of independent storage.
      if (llvm::any_of(use->getResultTypes(), llvm::IsaPred<BaseMemRefType>) &&
          !isa<bufferization::BufferViewFlowOpInterface, ViewLikeOpInterface,
               RegionBranchOpInterface, CallOpInterface>(use))
        return use->emitError("cannot track memref alias of pool domain ")
               << id;

      auto conflict = llvm::find_if(fn.calls, [&](const auto &call) {
        if (call.isolated || !acquired[call.target].contains(id))
          return false;
        Operation *site = block.findAncestorOpInBlock(*call.site);
        return pool->isBeforeInBlock(site) && !at->isBeforeInBlock(site);
      });
      if (conflict == fn.calls.end())
        continue;
      func::FuncOp callee = functions[conflict->target].op;
      return conflict->site->emitError("live caller pool domain ")
             << id << " may be acquired by @" << callee.getSymName()
             << " or a descendant";
    }
  }
  return success();
}

LogicalResult PoolLifetimeAnalysis::verify(const Mapping &mapping) const {
  assert(valid && "cannot verify an incomplete call graph");
  SmallVector<llvm::SmallDenseSet<unsigned, 4>, 0> acquired(functions.size());
  for (unsigned index : llvm::reverse(order)) {
    const Function &fn = functions[index];
    auto &subtree = acquired[index];
    if (!fn.pools.empty()) {
      BufferViewFlowAnalysis aliases(fn.op);
      for (GetPoolOp pool : fn.pools) {
        unsigned id = domain(pool, mapping);
        if (id >= INT32_MAX)
          return pool.emitError("invalid proposed pool domain ") << id;
        if (!subtree.insert(id).second)
          return pool.emitError("duplicate local pool domain ") << id;
        if (failed(verifyPoolUses(pool, id, fn, aliases, acquired, functions)))
          return failure();
      }
    }
    for (const Call &call : fn.calls)
      if (!call.isolated)
        subtree.insert_range(acquired[call.target]);
  }
  return success();
}

} // namespace mlir::hip
