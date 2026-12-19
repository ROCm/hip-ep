/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "PoolLifetimeAnalysis.h"
#include "hip/Dialect/Hip/Transforms/BufferUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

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
  if (auto ptr = dyn_cast<memref::ExtractAlignedPointerAsIndexOp>(use)) {
    for (Operation *user : ptr->getUsers()) {
      if (!isBaseComparison(user))
        return nullptr;
      auto *at = block.findAncestorOpInBlock(*user);
      if (last->isBeforeInBlock(at))
        last = at;
    }
  }
  return last;
}

PoolLifetimeAnalysis::PoolLifetimeAnalysis(ModuleOp module) {
  valid = succeeded(build(module));
}

LogicalResult PoolLifetimeAnalysis::build(ModuleOp module) {
  SymbolTableCollection symbols;
  DenseMap<Operation *, unsigned> indices;
  for (auto fn : module.getOps<func::FuncOp>()) {
    // Device kernels are symbols for dispatch, not host pool owners.
    if (fn.isExternal() || fn->hasAttr("rock.kernel"))
      continue;
    indices[fn] = functions.size();
    functions.emplace_back().op = fn;
  }

  for (Function &fn : functions) {
    DenseSet<unsigned> local;
    auto result = fn.op.walk([&](Operation *op) -> WalkResult {
      auto edge = [&](Operation *target, SymbolRefAttr name, bool isolated,
                      bool unconditional) {
        auto index = indices.find(target);
        if (index == indices.end()) {
          op->emitError(
              "cannot analyze pool use of external or unresolved callee ")
              << name;
          return WalkResult::interrupt();
        }
        Function &callee = functions[index->second];
        if (callee.op.getSymName() == "main_graph") {
          op->emitError("main_graph must be a pool planning root");
          return WalkResult::interrupt();
        }
        fn.calls.push_back({op, index->second, isolated, unconditional, {}});
        ++callee.incoming;
        return WalkResult::advance();
      };

      if (auto outlined = dyn_cast<HipOutlinedCallOpInterface>(op)) {
        auto callees = outlined.getOutlinedCallees();
        if (callees.empty()) {
          op->emitError("outlined call must declare its callees");
          return WalkResult::interrupt();
        }
        for (FlatSymbolRefAttr ref : callees)
          if (edge(symbols.lookupNearestSymbolFrom(op, ref), ref,
                   outlined.usesIsolatedPool(), /*unconditional=*/false)
                  .wasInterrupted())
            return WalkResult::interrupt();
        return WalkResult::advance();
      }
      if (auto call = dyn_cast<CallOpInterface>(op)) {
        auto ref = dyn_cast<SymbolRefAttr>(call.getCallableForCallee());
        if (!ref) {
          op->emitError("cannot prove pool ownership for indirect call");
          return WalkResult::interrupt();
        }
        return edge(call.resolveCallableInTable(&symbols), ref,
                    /*isolated=*/false, op->getBlock() == &fn.op.front());
      }
      if (auto pool = dyn_cast<GetPoolOp>(op)) {
        if (pool->getBlock() != &fn.op.front() ||
            pool.getDomainId() >= INT32_MAX) {
          pool.emitError("expected entry-block pool with valid runtime ID");
          return WalkResult::interrupt();
        }
        if (!local.insert(pool.getDomainId()).second) {
          pool.emitError("duplicate local pool domain ") << pool.getDomainId();
          return WalkResult::interrupt();
        }
        fn.pools.push_back(pool);
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return failure();

    // A function reference without a call contract could otherwise hide a
    // body from both the planner and verifier. Non-callable symbols such as
    // memref globals are not call edges.
    auto uses = SymbolTable::getSymbolUses(&fn.op.getBody());
    if (!uses)
      return fn.op.emitError(
          "cannot determine pool ownership across unknown symbol tables");
    for (const auto &use : *uses) {
      Operation *user = use.getUser();
      if (isa<HipOutlinedCallOpInterface, CallOpInterface>(user))
        continue;
      Operation *target =
          symbols.lookupNearestSymbolFrom(user, use.getSymbolRef());
      if (isa_and_nonnull<CallableOpInterface>(target) &&
          !target->hasAttr("rock.kernel"))
        return user->emitError("unmodeled function reference ")
               << use.getSymbolRef()
               << "; expected HipOutlinedCallOpInterface or CallOpInterface";
    }
    if ((!fn.pools.empty() || !fn.calls.empty()) &&
        !fn.op.getBody().hasOneBlock())
      return fn.op.emitError("pool ownership requires a single block");
  }

  // A shared body has one assignment for every incoming path. The runtime
  // has one isolated array, so a second switch on any path is unsupported.
  SmallVector<unsigned> pending;
  SmallVector<bool> mayRunIsolated(functions.size(), false);
  for (auto [i, fn] : llvm::enumerate(functions)) {
    pending.push_back(fn.incoming);
    if (!fn.incoming)
      order.push_back(i);
  }
  for (unsigned i = 0; i < order.size(); ++i) {
    unsigned index = order[i];
    Function &fn = functions[index];
    for (const Call &call : fn.calls) {
      if (call.isolated && mayRunIsolated[index])
        return call.site->emitError(
            "nested isolated calls have no separate pool array");
      mayRunIsolated[call.target] |= call.isolated || mayRunIsolated[index];
      if (!--pending[call.target])
        order.push_back(call.target);
    }
  }
  if (order.size() != functions.size())
    return module.emitError("recursive pool ownership is unsupported");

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

LogicalResult PoolLifetimeAnalysis::verify(const Mapping &mapping) const {
  assert(valid && "cannot verify an incomplete call graph");
  SmallVector<DenseSet<unsigned>> acquired(functions.size());
  for (unsigned index : llvm::reverse(order)) {
    const Function &fn = functions[index];
    auto &subtree = acquired[index];
    func::FuncOp owner = fn.op;
    Block &block = owner.front();
    BufferViewFlowAnalysis aliases(owner);
    for (GetPoolOp pool : fn.pools) {
      unsigned id = domain(pool, mapping);
      if (id >= INT32_MAX)
        return pool.emitError("invalid proposed pool domain ") << id;
      if (!subtree.insert(id).second)
        return pool.emitError("duplicate local pool domain ") << id;
      // Check uses directly, not the planner's live sets. The enclosing
      // operation covers all iterations of a nested region.
      for (Value value : aliases.resolve(pool.getPool())) {
        for (Operation *use : value.getUsers()) {
          // Only roots may return views; the next invocation can invalidate
          // them.
          Operation *at = lastUseInBlock(block, use);
          if (!at || (fn.incoming && use == block.getTerminator()))
            return use->emitError("pool descriptor may escape its owner");
          if (llvm::any_of(use->getResultTypes(), llvm::IsaPred<TensorType>))
            return use->emitError("cannot track tensor alias of pool domain ")
                   << id;
          for (const Call &call : fn.calls) {
            if (call.isolated || !acquired[call.target].contains(id))
              continue;
            Operation *site = block.findAncestorOpInBlock(*call.site);
            if (pool->isBeforeInBlock(site) && !at->isBeforeInBlock(site)) {
              func::FuncOp callee = functions[call.target].op;
              return call.site->emitError("live caller pool domain ")
                     << id << " may be acquired by @" << callee.getSymName()
                     << " or a descendant";
            }
          }
        }
      }
    }
    for (const Call &call : fn.calls)
      if (!call.isolated)
        subtree.insert(acquired[call.target].begin(),
                       acquired[call.target].end());
  }
  return success();
}

} // namespace mlir::hip
