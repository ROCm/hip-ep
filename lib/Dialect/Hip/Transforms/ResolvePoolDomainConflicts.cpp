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
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <map>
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
  // Prefer an equally cheap ID that all arms of a driver can share.
  DenseSet<unsigned> armDomains;

  void include(unsigned id, GetPoolOp pool) {
    for (Profile *profile : {&ordinary, &isolated})
      if (profile->initialized)
        profile->demand[id].include(pool);
  }
};

// Dynamic sizes cannot guarantee savings. Prefer an existing dynamic
// domain for such a request, then least static growth, then lowest ID.
static unsigned chooseDomain(GetPoolOp pool, const Context &ctx,
                             const DenseSet<unsigned> &local) {
  Demand need;
  need.include(pool);
  auto growth = [&](unsigned id, const Profile &profile) {
    if (!profile.initialized)
      return std::make_pair(false, uint64_t{0});
    auto it = profile.demand.find(id);
    Demand have = it == profile.demand.end() ? Demand{} : it->second;
    uint64_t limit = need.dynamic ? UINT64_MAX : need.bytes;
    return std::make_pair(need.dynamic && !have.dynamic,
                          limit - std::min(limit, have.bytes));
  };
  auto cost = [&](unsigned id) {
    auto a = growth(id, ctx.ordinary);
    auto b = growth(id, ctx.isolated);
    // Minimize the worse growth first, then the other array. Never charge
    // an isolated request against ordinary capacity or vice versa.
    return std::make_tuple(std::max(a, b), std::min(a, b),
                           ctx.armDomains.contains(id), id);
  };
  unsigned fresh = 0;
  while (ctx.held.contains(fresh) || local.contains(fresh) ||
         ctx.armDomains.contains(fresh))
    ++fresh;
  auto best = cost(fresh);
  for (const Profile *profile : {&ctx.ordinary, &ctx.isolated})
    for (auto &entry : profile->demand)
      if (!ctx.held.contains(entry.first) && !local.contains(entry.first))
        best = std::min(best, cost(entry.first));
  return std::get<3>(best);
}

static Mapping planDomains(const PoolLifetimeAnalysis &analysis) {
  Mapping mapping;
  auto functions = analysis.getFunctions();
  SmallVector<Context, 0> contexts(functions.size());
  for (unsigned index : analysis.getCallerFirstOrder()) {
    const auto &fn = functions[index];
    Context &ctx = contexts[index];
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
      LLVM_DEBUG(llvm::dbgs()
                 << "Reassign pool domain " << pool.getDomainId() << " to "
                 << id << " at " << pool.getLoc() << "\n");
      local.insert(id);
      mapping[pool] = id;
    }
    // Later acquisitions inform ranking, not immediate or measured capacity.
    for (GetPoolOp pool : fn.pools)
      ctx.include(PoolLifetimeAnalysis::domain(pool, mapping), pool);

    // All possible bodies of the same site are contiguous in the analysis.
    // Their local IDs are a tie-breaker, never credit for an untaken arm.
    ArrayRef<PoolLifetimeAnalysis::Call> remaining = fn.calls;
    while (!remaining.empty()) {
      auto group = remaining.take_while([&](const auto &call) {
        return call.site == remaining.front().site;
      });
      remaining = remaining.drop_front(group.size());
      if (group.size() < 2)
        continue;
      DenseSet<unsigned> reserved;
      for (const auto &arm : group)
        for (GetPoolOp pool : functions[arm.target].pools)
          reserved.insert(pool.getDomainId());
      for (const auto &arm : group)
        contexts[arm.target].armDomains.insert(reserved.begin(),
                                               reserved.end());
    }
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
