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

struct Context {
  // A shared function must avoid every domain held on any incoming path.
  DenseSet<unsigned> held;
  Demands demand;
  bool initialized = false;

  // Rank by demand common to all incoming paths. A sibling may never run;
  // a switch to an isolated array cannot carry over any caller capacity.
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

// Dynamic sizes cannot guarantee savings. Prefer an existing dynamic
// domain for such a request, then least static growth, then lowest ID.
static unsigned chooseDomain(GetPoolOp pool, const Context &ctx,
                             const DenseSet<unsigned> &local) {
  Demand need;
  need.include(pool);
  auto cost = [&](unsigned id, Demand have) {
    uint64_t limit = need.dynamic ? UINT64_MAX : need.bytes;
    return std::make_tuple(need.dynamic && !have.dynamic,
                           limit - std::min(limit, have.bytes), id);
  };
  unsigned fresh = 0;
  while (ctx.held.contains(fresh) || local.contains(fresh))
    ++fresh;
  auto best = cost(fresh, {});
  for (auto &[id, have] : ctx.demand)
    if (!ctx.held.contains(id) && !local.contains(id))
      best = std::min(best, cost(id, have));
  return std::get<2>(best);
}

static Mapping planDomains(const PoolLifetimeAnalysis &analysis) {
  Mapping mapping;
  auto functions = analysis.getFunctions();
  SmallVector<Context, 0> contexts(functions.size());
  for (unsigned index : analysis.getCallerFirstOrder()) {
    const auto &fn = functions[index];
    Context &ctx = contexts[index];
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
      ctx.demand[PoolLifetimeAnalysis::domain(pool, mapping)].include(pool);
    for (const auto &call : fn.calls) {
      Context &child = contexts[call.target];
      if (call.isolated) {
        child.merge({});
        continue;
      }
      child.merge(ctx.demand);
      child.held.insert(ctx.held.begin(), ctx.held.end());
      for (GetPoolOp pool : call.live)
        child.held.insert(PoolLifetimeAnalysis::domain(pool, mapping));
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
