/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- ResolvePoolDomainConflicts.cpp - Protect live caller pools ---------===//
//
// Before: %p = hip.get_pool(%ctx, %size) : memref<?xi8>
// After:  %p = hip.get_pool(%ctx, %size) {domain_id = 1 : i64} : memref<?xi8>
//
// Only the acquisition in the outlined body changes when the caller still
// holds domain 0. Plan against all callers, then verify before rewriting.
//
//===----------------------------------------------------------------------===//

#include "PoolLifetimeAnalysis.h"
#include "PoolMetadata.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Arith/Transforms/BufferViewFlowOpInterfaceImpl.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <tuple>
#include <utility>

#define DEBUG_TYPE "hip-resolve-pool-domain-conflicts"

namespace mlir::hip {

#define GEN_PASS_DEF_RESOLVEPOOLDOMAINCONFLICTSPASS
#define GEN_PASS_DEF_VERIFYPOOLDOMAINSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {
using Mapping = PoolLifetimeAnalysis::Mapping;
using Function = PoolLifetimeAnalysis::Function;
using DomainSet = llvm::SmallDenseSet<unsigned, 4>;

// The largest constant request and whether a dynamic request may exceed it.
struct Demand {
  uint64_t bytes = 0;
  bool dynamic = false;

  void include(GetPoolOp pool) {
    APInt size;
    if (matchPattern(pool.getPoolSize(), m_ConstantInt(&size)))
      bytes = std::max({bytes, uint64_t{1}, size.getZExtValue()});
    else
      dynamic = true;
  }
};
using Demands = DenseMap<unsigned, Demand>;

struct Profile {
  Demands demand;
  bool initialized = false;

  // Only credit demand common to incoming paths in this runtime array.
  void merge(const Demands &incoming) {
    if (!initialized) {
      demand = incoming;
      initialized = true;
      return;
    }
    demand.remove_if([&](auto &entry) {
      auto other = incoming.find(entry.first);
      if (other == incoming.end())
        return true;
      entry.second.bytes = std::min(entry.second.bytes, other->second.bytes);
      entry.second.dynamic &= other->second.dynamic;
      return false;
    });
  }
};

struct Context {
  // Safety is the union over all callers, but capacities belong to separate
  // arrays. An ID must work in both even if it saves space in just one.
  DomainSet held;
  Profile ordinary;
  Profile isolated;

  void include(unsigned id, GetPoolOp pool) {
    for (Profile *profile : {&ordinary, &isolated})
      if (profile->initialized)
        profile->demand[id].include(pool);
  }
};

// Guaranteed demand outranks possible reuse. A branch may never run and a
// loop may have zero trips. Dynamic requests have no known byte bound.
static auto growthCost(Demand need, unsigned id, const Context &ctx) {
  auto growth = [&](const Profile &profile) {
    if (!profile.initialized)
      return std::make_pair(false, uint64_t{0});
    Demand have = profile.demand.lookup(id);
    uint64_t limit = need.dynamic ? UINT64_MAX : need.bytes;
    return std::make_pair(need.dynamic && !have.dynamic,
                          limit - std::min(limit, have.bytes));
  };
  auto ordinary = growth(ctx.ordinary);
  auto isolated = growth(ctx.isolated);
  return std::make_pair(std::max(ordinary, isolated),
                        std::min(ordinary, isolated));
}

static unsigned chooseDomain(GetPoolOp pool, const Context &ctx,
                             const DomainSet &local) {
  Demand need;
  need.include(pool);
  auto cost = [&](unsigned id) {
    return std::make_pair(growthCost(need, id, ctx), id);
  };
  unsigned fresh = 0;
  while (ctx.held.contains(fresh) || local.contains(fresh))
    ++fresh;
  auto best = cost(fresh);
  for (const Profile *profile : {&ctx.ordinary, &ctx.isolated})
    for (unsigned id : llvm::make_first_range(profile->demand))
      if (!ctx.held.contains(id) && !local.contains(id))
        best = std::min(best, cost(id));
  return best.second;
}

// Each function acquires a given domain at most once. Record movable requests
// in caller-first order and settle them in reverse order. A stack of prefix
// maxima lets us remove one request in O(1), even for repeated equal sizes.
struct DomainCapacity {
  uint64_t settled = 0;
  SmallVector<uint64_t, 2> pending;

  uint64_t maximum() const {
    return pending.empty() ? settled : std::max(settled, pending.back());
  }

  void record(uint64_t bytes, bool movable) {
    if (movable)
      pending.push_back(std::max(bytes, maximum()));
    else
      settled = std::max(settled, bytes);
  }
};

// Estimate sum(max(request bytes)) over domain IDs if all reachable bodies
// execute. Count a shared function once per entry point and runtime array.
class RetainedCapacity {
  enum class PoolArray { Ordinary, Isolated };
  using Scope = std::pair<unsigned, PoolArray>;
  using Ledger = DenseMap<unsigned, DomainCapacity>;
  SmallVector<llvm::SmallDenseSet<Scope, 2>, 0> scopes;
  DenseMap<Scope, Ledger> ledgers;

public:
  RetainedCapacity(const PoolLifetimeAnalysis &analysis, const Mapping &mapping)
      : scopes(analysis.getFunctions().size()) {
    for (unsigned index : analysis.getCallerFirstOrder()) {
      const Function &fn = analysis.getFunctions()[index];
      if (!fn.incoming)
        scopes[index].insert({index, PoolArray::Ordinary});
      for (Scope scope : scopes[index]) {
        for (const auto &call : fn.calls) {
          PoolArray array = call.isolated ? PoolArray::Isolated : scope.second;
          scopes[call.target].insert({scope.first, array});
        }
        Ledger &ledger = ledgers[scope];
        for (GetPoolOp pool : fn.pools) {
          Demand need;
          need.include(pool);
          if (need.dynamic)
            continue;
          unsigned id = PoolLifetimeAnalysis::domain(pool, mapping);
          ledger[id].record(need.bytes, mapping.contains(pool));
        }
      }
    }
  }

  // After excluding the current request, the other maxima are common to
  // every candidate. Only the increase at the chosen ID needs summing.
  unsigned settle(unsigned index, unsigned current, Demand need,
                  const Context &ctx, const DomainSet &blocked) {
    DomainSet candidates;
    for (Scope scope : scopes[index]) {
      Ledger &ledger = ledgers.at(scope);
      auto &pending = ledger.at(current).pending;
      assert(!pending.empty() && pending.back() >= need.bytes &&
             "missing pending pool demand");
      pending.pop_back();
      for (const auto &[id, capacity] : ledger)
        if (capacity.maximum() && !blocked.contains(id))
          candidates.insert(id);
    }

    auto score = [&](unsigned id) {
      uint64_t extra = 0;
      for (Scope scope : scopes[index]) {
        const Ledger &ledger = ledgers.at(scope);
        auto it = ledger.find(id);
        uint64_t have = it == ledger.end() ? 0 : it->second.maximum();
        extra =
            llvm::SaturatingAdd(extra, need.bytes - std::min(need.bytes, have));
      }
      // Keep the current ID on a tie, then prefer the lowest ID. Never
      // let hash table traversal order decide the generated IR.
      return std::make_tuple(growthCost(need, id, ctx), extra, id != current,
                             id);
    };
    auto best = score(current);
    for (unsigned id : candidates)
      best = std::min(best, score(id));
    unsigned chosen = std::get<3>(best);
    for (Scope scope : scopes[index])
      ledgers.at(scope)[chosen].record(need.bytes, /*movable=*/false);
    return chosen;
  }
};

static void refineDomains(const PoolLifetimeAnalysis &analysis,
                          ArrayRef<Context> contexts, Mapping &mapping) {
  RetainedCapacity capacity(analysis, mapping);

  // Children settle first. Ancestors still have their original planned IDs,
  // so their live sets remain valid. Don't move an ancestor onto a domain
  // used by a descendant while that ancestor is live.
  SmallVector<DomainSet, 0> acquired(analysis.getFunctions().size());
  for (unsigned index : llvm::reverse(analysis.getCallerFirstOrder())) {
    const Function &fn = analysis.getFunctions()[index];
    const Context &ctx = contexts[index];
    DomainSet &local = acquired[index];
    for (GetPoolOp pool : fn.pools)
      local.insert(PoolLifetimeAnalysis::domain(pool, mapping));
    for (GetPoolOp pool : fn.pools) {
      auto move = mapping.find(pool);
      if (move == mapping.end())
        continue;
      Demand need;
      need.include(pool);
      if (need.dynamic)
        continue;
      unsigned current = move->second;
      DomainSet blocked = ctx.held;
      blocked.insert_range(local);
      for (const auto &call : fn.calls)
        if (!call.isolated && llvm::is_contained(call.live, pool))
          blocked.insert_range(acquired[call.target]);
      unsigned best = capacity.settle(index, current, need, ctx, blocked);
      local.erase(current);
      local.insert(best);
      move->second = best;
    }
    for (const auto &call : fn.calls)
      if (!call.isolated)
        local.insert_range(acquired[call.target]);
  }
}

// Reserve non-conflicting IDs before moving any conflicts. Roots have no
// inherited conflicts, so entry metadata remains unchanged.
static void assignLocalDomains(const Function &fn, const Context &ctx,
                               Mapping &mapping) {
  if (ctx.held.empty())
    return;
  DomainSet local;
  for (GetPoolOp pool : fn.pools)
    if (!ctx.held.contains(pool.getDomainId()))
      local.insert(pool.getDomainId());
  for (GetPoolOp pool : fn.pools) {
    if (!ctx.held.contains(pool.getDomainId()))
      continue;
    unsigned id = chooseDomain(pool, ctx, local);
    local.insert(id);
    mapping.try_emplace(pool, id);
  }
}

static Mapping planDomains(const PoolLifetimeAnalysis &analysis) {
  Mapping mapping;
  ArrayRef<Function> functions = analysis.getFunctions();
  SmallVector<Context, 0> contexts(functions.size());
  for (unsigned index : analysis.getCallerFirstOrder()) {
    const Function &fn = functions[index];
    assignLocalDomains(fn, contexts[index], mapping);
    if (fn.calls.empty())
      continue;

    // Preserve incoming demand for refinement; local requests must not
    // count as their own reusable capacity.
    Context ctx = contexts[index];
    if (!fn.incoming)
      ctx.ordinary.merge({});
    for (GetPoolOp pool : fn.pools)
      ctx.include(PoolLifetimeAnalysis::domain(pool, mapping), pool);

    for (const auto &call : fn.calls) {
      Context &child = contexts[call.target];
      if (call.isolated) {
        child.isolated.merge({});
        continue;
      }
      if (ctx.ordinary.initialized)
        child.ordinary.merge(ctx.ordinary.demand);
      if (ctx.isolated.initialized)
        child.isolated.merge(ctx.isolated.demand);
      child.held.insert_range(ctx.held);
      for (GetPoolOp pool : call.live)
        child.held.insert(PoolLifetimeAnalysis::domain(pool, mapping));

      // A returned direct callee leaves its high-water marks behind. Only
      // count IDs known to remain fixed: no other caller can force a move.
      const Function &callee = functions[call.target];
      if (!call.unconditional || callee.incoming != 1)
        continue;
      for (GetPoolOp pool : callee.pools)
        if (!child.held.contains(pool.getDomainId()))
          ctx.include(pool.getDomainId(), pool);
    }
  }
  if (!mapping.empty())
    refineDomains(analysis, contexts, mapping);
  return mapping;
}

struct ResolvePoolDomainConflictsPass
    : impl::ResolvePoolDomainConflictsPassBase<ResolvePoolDomainConflictsPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    arith::registerBufferViewFlowOpInterfaceExternalModels(registry);
  }

  void runOnOperation() override {
    const auto &analysis = getAnalysis<PoolLifetimeAnalysis>();
    if (!analysis.isValid())
      return signalPassFailure();
    Mapping mapping = planDomains(analysis);
    if (failed(analysis.verify(mapping)))
      return signalPassFailure();
    if (mapping.empty())
      return markAllAnalysesPreserved();

    // Only the entry's summary is published. Drop stale local summaries
    // on changed bodies, even when running without metadata collection.
    Builder builder(&getContext());
    for (const auto &fn : analysis.getFunctions()) {
      bool changed = false;
      for (GetPoolOp pool : fn.pools) {
        auto it = mapping.find(pool);
        if (it == mapping.end())
          continue;
        LLVM_DEBUG(llvm::dbgs()
                   << "Reassign pool domain " << pool.getDomainId() << " to "
                   << it->second << " at " << pool.getLoc() << "\n");
        pool.setDomainIdAttr(builder.getI64IntegerAttr(it->second));
        changed = true;
      }
      if (changed)
        for (StringRef name : kPoolMetadataAttrs)
          fn.op->removeAttr(name);
    }
  }
};

// Parse a verifier-only function:domain:replacement without mutating IR.
static LogicalResult addProposal(StringRef entry,
                                 const PoolLifetimeAnalysis &analysis,
                                 Mapping &mapping) {
  SmallVector<StringRef, 3> parts;
  entry.split(parts, ':');
  unsigned from, to;
  if (parts.size() != 3 || parts[1].getAsInteger(10, from) ||
      parts[2].getAsInteger(10, to))
    return failure();

  ArrayRef<Function> functions = analysis.getFunctions();
  auto fn = llvm::find_if(functions, [&](const Function &candidate) {
    func::FuncOp op = candidate.op;
    return op.getSymName() == parts.front();
  });
  if (fn == functions.end())
    return failure();
  auto pool = llvm::find_if(
      fn->pools, [&](GetPoolOp op) { return op.getDomainId() == from; });
  if (pool == fn->pools.end())
    return failure();
  mapping[*pool] = to;
  return success();
}

struct VerifyPoolDomainsPass
    : impl::VerifyPoolDomainsPassBase<VerifyPoolDomainsPass> {
  using VerifyPoolDomainsPassBase::VerifyPoolDomainsPassBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    arith::registerBufferViewFlowOpInterfaceExternalModels(registry);
  }

  void runOnOperation() override {
    const auto &analysis = getAnalysis<PoolLifetimeAnalysis>();
    if (!analysis.isValid())
      return signalPassFailure();
    Mapping mapping;
    for (StringRef entry : propose)
      if (failed(addProposal(entry, analysis, mapping))) {
        getOperation().emitError("no pool domain matches proposal ") << entry;
        return signalPassFailure();
      }
    if (failed(analysis.verify(mapping)))
      return signalPassFailure();
    markAllAnalysesPreserved();
  }
};
} // namespace
} // namespace mlir::hip
