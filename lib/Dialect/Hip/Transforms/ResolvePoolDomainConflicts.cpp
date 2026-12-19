/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "PoolLifetimeAnalysis.h"
#include "PoolMetadata.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "mlir/Dialect/Arith/Transforms/BufferViewFlowOpInterfaceImpl.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <tuple>

#define DEBUG_TYPE "hip-resolve-pool-domain-conflicts"

namespace mlir::hip {

#define GEN_PASS_DEF_RESOLVEPOOLDOMAINCONFLICTSPASS
#define GEN_PASS_DEF_VERIFYPOOLDOMAINSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {
using Mapping = PoolLifetimeAnalysis::Mapping;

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
using Demands = std::map<unsigned, Demand>;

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
    for (auto it = demand.begin(); it != demand.end();) {
      auto other = incoming.find(it->first);
      if (other == incoming.end()) {
        it = demand.erase(it);
        continue;
      }
      it->second.bytes = std::min(it->second.bytes, other->second.bytes);
      it->second.dynamic &= other->second.dynamic;
      ++it;
    }
  }
};

struct Context {
  // Safety is the union over all callers, but capacities belong to separate
  // arrays. An ID must work in both even if it saves space in just one.
  DenseSet<unsigned> held;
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
    auto it = profile.demand.find(id);
    Demand have = it == profile.demand.end() ? Demand{} : it->second;
    uint64_t limit = need.dynamic ? UINT64_MAX : need.bytes;
    return std::make_pair(need.dynamic && !have.dynamic,
                          limit - std::min(limit, have.bytes));
  };
  auto a = growth(ctx.ordinary);
  auto b = growth(ctx.isolated);
  return std::make_pair(std::max(a, b), std::min(a, b));
}

static unsigned chooseDomain(GetPoolOp pool, const Context &ctx,
                             const DenseSet<unsigned> &local) {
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
    for (auto &entry : profile->demand)
      if (!ctx.held.contains(entry.first) && !local.contains(entry.first))
        best = std::min(best, cost(entry.first));
  return best.second;
}

// After the first legal placement, rank ties by the retained capacity when
// all reachable bodies have run: sum(max(request bytes)) over domain IDs.
// Each entry point and each runtime array has its own ledger. A shared
// function contributes once per ledger, not once per incoming edge.
using Ledger = std::map<unsigned, std::multiset<uint64_t>>;

static void refineDomains(const PoolLifetimeAnalysis &analysis,
                          ArrayRef<Context> contexts, Mapping &mapping) {
  auto functions = analysis.getFunctions();
  auto order = analysis.getCallerFirstOrder();
  using Scope = std::pair<unsigned, bool>; // root, isolated array
  SmallVector<std::set<Scope>, 0> scopes(functions.size());
  std::map<Scope, Ledger> ledgers;
  for (unsigned index : order) {
    const auto &fn = functions[index];
    if (!fn.incoming)
      scopes[index].emplace(index, false);
    for (auto scope : scopes[index]) {
      for (const auto &call : fn.calls)
        scopes[call.target].emplace(scope.first, scope.second || call.isolated);
      for (GetPoolOp pool : fn.pools) {
        Demand need;
        need.include(pool);
        if (!need.dynamic)
          ledgers[scope][PoolLifetimeAnalysis::domain(pool, mapping)].insert(
              need.bytes);
      }
    }
  }

  // Children settle first. Ancestors still have their original planned IDs,
  // so their live sets remain valid. Don't move an ancestor onto a domain
  // used by a descendant while that ancestor is live.
  SmallVector<DenseSet<unsigned>> acquired(functions.size());
  for (unsigned index : llvm::reverse(order)) {
    const auto &fn = functions[index];
    const auto &ctx = contexts[index];
    DenseSet<unsigned> local;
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
      DenseSet<unsigned> blocked = ctx.held;
      for (const auto &call : fn.calls)
        if (!call.isolated && llvm::is_contained(call.live, pool))
          blocked.insert(acquired[call.target].begin(),
                         acquired[call.target].end());

      // Remove just this request. All other maxima are common to every
      // candidate, so only the increase at the chosen ID needs summing.
      std::set<unsigned> candidates{current};
      for (auto scope : scopes[index]) {
        Ledger &ledger = ledgers.at(scope);
        auto &requests = ledger.at(current);
        requests.erase(requests.find(need.bytes));
        for (auto &[id, sizes] : ledger)
          if (!sizes.empty() && !local.contains(id) && !blocked.contains(id))
            candidates.insert(id);
      }
      auto score = [&](unsigned id) {
        uint64_t extra = 0;
        for (auto scope : scopes[index]) {
          const auto &ledger = ledgers.at(scope);
          auto it = ledger.find(id);
          uint64_t have = it == ledger.end() || it->second.empty()
                              ? 0
                              : *it->second.rbegin();
          extra = llvm::SaturatingAdd(extra,
                                      need.bytes - std::min(need.bytes, have));
        }
        return std::make_tuple(growthCost(need, id, ctx), extra, id != current);
      };
      unsigned best = current;
      auto bestScore = score(current);
      for (unsigned id : candidates) {
        auto candidate = score(id);
        if (candidate < bestScore) {
          best = id;
          bestScore = candidate;
        }
      }
      local.erase(current);
      local.insert(best);
      move->second = best;
      for (auto scope : scopes[index])
        ledgers.at(scope)[best].insert(need.bytes);
    }
    auto &subtree = acquired[index];
    subtree.insert(local.begin(), local.end());
    for (const auto &call : fn.calls)
      if (!call.isolated)
        subtree.insert(acquired[call.target].begin(),
                       acquired[call.target].end());
  }
}

static Mapping planDomains(const PoolLifetimeAnalysis &analysis) {
  Mapping mapping;
  auto functions = analysis.getFunctions();
  SmallVector<Context, 0> contexts(functions.size());
  for (unsigned index : analysis.getCallerFirstOrder()) {
    const auto &fn = functions[index];
    // Preserve incoming demand for refinement; local requests must not
    // count as their own reusable capacity.
    Context ctx = contexts[index];
    if (!fn.incoming)
      ctx.ordinary.merge({});
    // Reserve all non-conflicting IDs before moving any conflicts. Roots
    // have no inherited conflicts, so entry metadata remains unchanged.
    DenseSet<unsigned> local;
    for (GetPoolOp pool : fn.pools)
      if (!ctx.held.contains(pool.getDomainId()))
        local.insert(pool.getDomainId());
    for (GetPoolOp pool : fn.pools) {
      if (!ctx.held.contains(pool.getDomainId()))
        continue;
      unsigned id = chooseDomain(pool, ctx, local);
      local.insert(id);
      mapping[pool] = id;
    }
    // Later acquisitions inform ranking, not immediate or measured capacity.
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
      child.held.insert(ctx.held.begin(), ctx.held.end());
      for (GetPoolOp pool : call.live)
        child.held.insert(PoolLifetimeAnalysis::domain(pool, mapping));

      // A returned direct callee leaves its high-water marks behind. Only
      // count IDs known to remain fixed: no other caller can force a move.
      const auto &callee = functions[call.target];
      if (call.unconditional && callee.incoming == 1)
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
    for (StringRef entry : propose) {
      SmallVector<StringRef, 3> parts;
      entry.split(parts, ':');
      unsigned from = 0, to = 0;
      GetPoolOp match;
      if (parts.size() == 3 && !parts[1].getAsInteger(10, from) &&
          !parts[2].getAsInteger(10, to)) {
        Operation *target = getOperation().lookupSymbol(parts[0]);
        for (const auto &fn : analysis.getFunctions()) {
          if (fn.op != target)
            continue;
          for (GetPoolOp pool : fn.pools)
            if (pool.getDomainId() == from)
              match = pool;
          break;
        }
      }
      if (!match) {
        getOperation().emitError("no pool domain matches proposal ") << entry;
        return signalPassFailure();
      }
      mapping[match] = to;
    }
    if (failed(analysis.verify(mapping)))
      return signalPassFailure();
    markAllAnalysesPreserved();
  }
};
} // namespace
} // namespace mlir::hip
