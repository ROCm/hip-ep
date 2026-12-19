/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Experimental module-wide planning and checks for the single-block IR
// emitted by hip-pool-allocs. A domain is a runtime allocation, not an SSA
// value: acquiring it can invalidate every descriptor derived from its old
// base.

#include "hip/Compiler/PluginAPI.h"
#include "hip/Compiler/PluginRegistry.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/BufferUtils.h"

#include "mlir/Dialect/Arith/Transforms/BufferViewFlowOpInterfaceImpl.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

#include <map>
#include <tuple>

using namespace mlir;

namespace {
using mlir::hip::GetPoolOp;

// hipdnn_ep_run_scan switches arrays for the entire dynamic extent of
// its body. If, Loop and direct calls inherit the current array.
enum Space : unsigned { Ordinary = 1, Scan = 2 };

struct Call {
  Operation *site;
  unsigned target;
  bool entersScan;
};

struct Function {
  func::FuncOp op;
  SmallVector<GetPoolOp> pools;
  SmallVector<Call> calls;
  unsigned spaces = 0;
  unsigned incoming = 0;
};

// A shared callee has just one set of numeric IDs, even if it runs in
// both spaces. Build a caller-first order independent of textual order.
struct Program {
  SmallVector<Function, 0> functions;
  SmallVector<unsigned> order;

  LogicalResult analyze(ModuleOp module) {
    SymbolTable symbols(module);
    DenseMap<Operation *, unsigned> indices;
    for (auto fn : module.getOps<func::FuncOp>()) {
      if (fn.isExternal())
        continue;
      indices[fn] = functions.size();
      functions.emplace_back().op = fn;
    }
    for (Function &fn : functions) {
      DenseSet<unsigned> local;
      auto result = fn.op.walk([&](Operation *op) -> WalkResult {
        auto edge = [&](StringRef name, bool scan = false) -> WalkResult {
          auto target = symbols.lookup<func::FuncOp>(name);
          // An external callee receives the context and could acquire any
          // slot. Rejected until a target IR needs such calls.
          if (!target || target.isExternal()) {
            op->emitError("cannot analyze pool use of external or unresolved "
                          "callee @")
                << name;
            return WalkResult::interrupt();
          }
          if (target.getSymName() == "main_graph") {
            op->emitError("main_graph must be a pool planning root");
            return WalkResult::interrupt();
          }
          unsigned index = indices.at(target);
          fn.calls.push_back({op, index, scan});
          ++functions[index].incoming;
          return WalkResult::advance();
        };
        if (auto branch = dyn_cast<mlir::hip::IfOp>(op)) {
          if (edge(branch.getThenFunc()).wasInterrupted())
            return WalkResult::interrupt();
          return edge(branch.getElseFunc());
        }
        if (auto loop = dyn_cast<mlir::hip::LoopOp>(op))
          return edge(loop.getBodyFunc());
        if (auto scan = dyn_cast<mlir::hip::ScanOp>(op))
          return edge(scan.getBodyFunc(), true);
        if (auto call = dyn_cast<func::CallOp>(op))
          return edge(call.getCallee());
        if (isa<func::CallIndirectOp>(op)) {
          op->emitError("cannot prove pool ownership for indirect call");
          return WalkResult::interrupt();
        }
        if (auto pool = dyn_cast<GetPoolOp>(op)) {
          if (pool->getBlock() != &fn.op.front() ||
              pool.getDomainId() >= INT32_MAX) {
            pool.emitError("expected entry-block pool with valid runtime ID");
            return WalkResult::interrupt();
          }
          if (!local.insert(pool.getDomainId()).second) {
            pool.emitError("duplicate local pool slot ") << pool.getDomainId();
            return WalkResult::interrupt();
          }
          fn.pools.push_back(pool);
        }
        return WalkResult::advance();
      });
      if (result.wasInterrupted())
        return failure();
      if ((!fn.pools.empty() || !fn.calls.empty()) &&
          !fn.op.getBody().hasOneBlock())
        return fn.op.emitError("pool ownership requires a single block");
    }
    SmallVector<unsigned> pending;
    for (auto [i, fn] : llvm::enumerate(functions)) {
      pending.push_back(fn.incoming);
      if (!fn.incoming) {
        fn.spaces = Ordinary;
        order.push_back(i);
      }
    }
    for (unsigned i = 0; i < order.size(); ++i) {
      Function &fn = functions[order[i]];
      for (Call call : fn.calls) {
        if (call.entersScan && (fn.spaces & Scan))
          return call.site->emitError("nested Scan has no separate pool array");
        functions[call.target].spaces |= call.entersScan ? Scan : fn.spaces;
        if (!--pending[call.target])
          order.push_back(call.target);
      }
    }
    if (order.size() != functions.size())
      return module.emitError("recursive pool ownership is unsupported");
    return success();
  }
};

// Proposed IDs for a subset of the pools; the others keep the ID in the IR.
using Mapping = DenseMap<Operation *, unsigned>;
static unsigned slot(GetPoolOp pool, const Mapping &mapping) {
  auto it = mapping.find(pool);
  return it == mapping.end() ? pool.getDomainId() : it->second;
}

// The verifier works bottom-up from the actual (or proposed) domain IDs.
// It does not consult the planner's live sets, blocked slots or costs.
static LogicalResult verifySlots(Program &program, const Mapping &mapping) {
  SmallVector<DenseSet<unsigned>> acquired(program.functions.size());
  for (unsigned index : llvm::reverse(program.order)) {
    Function &fn = program.functions[index];
    Block &block = fn.op.front();
    auto &subtree = acquired[index];
    BufferViewFlowAnalysis aliases(fn.op);
    for (GetPoolOp pool : fn.pools) {
      unsigned id = slot(pool, mapping);
      if (id >= INT32_MAX)
        return pool.emitError("invalid proposed pool slot ") << id;
      if (!subtree.insert(id).second)
        return pool.emitError("duplicate local pool slot ") << id;
      // Compare each use of the raw descriptor or any alias with every call
      // into a subtree that may acquire the same slot. A use by the call
      // itself (capture, output, carried value) counts. For nested regions,
      // treat their entire enclosing op as live, including all iterations.
      for (Value value : aliases.resolve(pool.getPool())) {
        for (Operation *use : value.getUsers()) {
          // A root may return a view: hip-pool-allocs pools a returned alloc.
          // The root's next invocation invalidates that view, which this
          // check cannot see.
          if ((fn.incoming && isa<func::ReturnOp>(use)) ||
              isa<memref::ExtractAlignedPointerAsIndexOp>(use))
            return use->emitError("pool descriptor may escape its owner");
          // The alias walk follows memrefs only.
          if (llvm::any_of(use->getResultTypes(), llvm::IsaPred<TensorType>))
            return use->emitError("cannot track tensor alias of pool slot ")
                   << id;
          Operation *at = block.findAncestorOpInBlock(*use);
          assert(at && "an owner has a single block");
          for (Call call : fn.calls) {
            if (call.entersScan || !acquired[call.target].contains(id))
              continue;
            Operation *site = block.findAncestorOpInBlock(*call.site);
            if (pool->isBeforeInBlock(site) && !at->isBeforeInBlock(site))
              return call.site->emitError("live caller pool slot ")
                     << id << " may be acquired by @"
                     << program.functions[call.target].op.getSymName()
                     << " or a descendant";
          }
        }
      }
    }
    for (Call call : fn.calls)
      if (!call.entersScan)
        subtree.insert(acquired[call.target].begin(),
                       acquired[call.target].end());
  }
  return success();
}

// The largest constant request for a slot, and whether a request computed at
// run time may exceed it.
struct Demand {
  uint64_t bytes = 0;
  bool dynamic = false;
  void include(Demand other) {
    bytes = std::max(bytes, other.bytes);
    dynamic |= other.dynamic;
  }
  std::string str() const {
    return (Twine(bytes) + " B" + (dynamic ? " + dynamic" : "")).str();
  }
};
using Slots = std::map<unsigned, Demand>;

static Demand request(GetPoolOp pool) {
  APInt size;
  if (matchPattern(pool.getPoolSize(), m_ConstantInt(&size)))
    return {std::max<uint64_t>(1, size.getZExtValue()), false};
  return {0, true};
}

// Only rank by demand common to all incoming paths in the same array.
// A sibling (e.g. an untaken arm) may never run. A Scan starts with no
// ordinary-array credit, even if it uses the same numeric IDs.
struct Context {
  Slots held;
  Slots demand;
  bool initialized = false;

  void merge(const Slots &incoming) {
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

// Whole-slot placement, callers first. A pool keeps its ID unless an ancestor
// on some call path holds that slot live across the call. Otherwise it takes
// the unblocked slot of the same array(s) that has to grow least, which may be
// one the caller acquires only after the call, or else the lowest free ID.
// Roots keep their numbering, so the entry's eager slot 0 is unchanged.
//
// Later acquisitions inform ranking, not immediate or measured capacity.
static Mapping planSlots(Program &program) {
  Mapping mapping;
  SmallVector<Context, 0> contexts(program.functions.size());
  for (unsigned index : program.order) {
    Function &fn = program.functions[index];
    Block &block = fn.op.front();
    const Slots &held = contexts[index].held;
    Slots &demand = contexts[index].demand;
    DenseSet<unsigned> local;
    for (GetPoolOp pool : fn.pools)
      if (!held.count(pool.getDomainId()))
        local.insert(pool.getDomainId());
    for (GetPoolOp pool : fn.pools) {
      auto owner = held.find(pool.getDomainId());
      if (owner == held.end())
        continue;
      Demand need = request(pool);
      unsigned fresh = 0;
      while (held.count(fresh) || local.count(fresh))
        ++fresh;
      // Unknown sizes cannot guarantee savings. For dynamic requests
      // favor existing dynamic domains, then known capacity, then ID.
      auto cost = [&](unsigned id, Demand have) {
        uint64_t limit = need.dynamic ? UINT64_MAX : need.bytes;
        return std::make_tuple(need.dynamic && !have.dynamic,
                               limit - std::min(limit, have.bytes), id);
      };
      auto best = cost(fresh, {});
      for (auto &[id, have] : demand) {
        if (held.count(id) || local.count(id))
          continue;
        best = std::min(best, cost(id, have));
      }
      unsigned id = std::get<2>(best);
      auto alt = demand.find(id);
      pool.emitRemark() << "pool slot " << owner->first << " reassigned to "
                        << id << ": request " << need.str() << ", protected "
                        << owner->second.str() << ", ancestor demand "
                        << (alt == demand.end() ? Demand() : alt->second).str();
      local.insert(id);
      mapping[pool] = id;
    }
    // A capture whose last use is the call is still live in the callee.
    BufferViewFlowAnalysis aliases(fn.op);
    for (GetPoolOp pool : fn.pools) {
      unsigned id = slot(pool, mapping);
      demand[id].include(request(pool));
      Operation *last =
          mlir::hip::findLastAliasedUser(pool.getPool(), aliases, block);
      for (Call call : fn.calls) {
        Operation *site = block.findAncestorOpInBlock(*call.site);
        if (!call.entersScan && pool->isBeforeInBlock(site) &&
            !last->isBeforeInBlock(site))
          contexts[call.target].held[id].include(request(pool));
      }
    }
    for (Call call : fn.calls) {
      auto &child = contexts[call.target];
      if (call.entersScan) {
        child.merge({});
        continue;
      }
      child.merge(demand);
      for (auto &[id, size] : held)
        child.held[id].include(size);
    }
  }
  return mapping;
}

// Only the entry's pool summary is read (hip-collect-pool-metadata), and
// roots are never renumbered. A renumbered body's summary would be stale
// wherever it is still present, so drop it.
static void applySlots(Program &program, const Mapping &mapping) {
  for (Function &fn : program.functions) {
    bool changed = false;
    for (GetPoolOp pool : fn.pools) {
      unsigned id = slot(pool, mapping);
      if (id == pool.getDomainId())
        continue;
      pool.setDomainIdAttr(Builder(pool.getContext()).getI64IntegerAttr(id));
      changed = true;
    }
    if (changed)
      for (StringRef name : {"hipdnn.pool_size", "hipdnn.buffer_count",
                             "hipdnn.buffer_offsets", "hipdnn.domain_count",
                             "hipdnn.pool_sizes", "hipdnn.buffer_domains"})
        fn.op->removeAttr(name);
  }
}

struct VerifyPoolSlots : PassWrapper<VerifyPoolSlots, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyPoolSlots)
  VerifyPoolSlots() = default;
  VerifyPoolSlots(const VerifyPoolSlots &other) : PassWrapper(other) {}
  StringRef getArgument() const final { return "hip-verify-pool-slots"; }
  StringRef getDescription() const final {
    return "Check device pool ownership across outlined control flow";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    arith::registerBufferViewFlowOpInterfaceExternalModels(registry);
  }
  void runOnOperation() override {
    Program program;
    if (failed(program.analyze(getOperation())))
      return signalPassFailure();
    Mapping mapping;
    for (StringRef entry : propose) {
      SmallVector<StringRef, 3> parts;
      entry.split(parts, ':');
      unsigned from = 0, to = 0;
      GetPoolOp match;
      if (parts.size() == 3 && !parts[1].getAsInteger(10, from) &&
          !parts[2].getAsInteger(10, to))
        for (Function &fn : program.functions)
          if (fn.op.getSymName() == parts[0])
            for (GetPoolOp pool : fn.pools)
              if (pool.getDomainId() == from)
                match = pool;
      if (!match) {
        getOperation().emitError("no pool slot matches proposal ") << entry;
        return signalPassFailure();
      }
      mapping[match] = to;
    }
    if (failed(verifySlots(program, mapping)))
      signalPassFailure();
  }
  ListOption<std::string> propose{
      *this, "propose",
      llvm::cl::desc("Check function:slot:replacement instead of the IDs in "
                     "the IR, without changing it")};
};

struct AssignPoolSlots : PassWrapper<AssignPoolSlots, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AssignPoolSlots)
  StringRef getArgument() const final { return "hip-assign-pool-slots"; }
  StringRef getDescription() const final {
    return "Move outlined bodies off device pool slots their callers hold";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    arith::registerBufferViewFlowOpInterfaceExternalModels(registry);
  }
  void runOnOperation() override {
    Program program;
    if (failed(program.analyze(getOperation())))
      return signalPassFailure();
    Mapping mapping = planSlots(program);
    if (failed(verifySlots(program, mapping)))
      return signalPassFailure();
    applySlots(program, mapping);
  }
};
} // namespace

HIP_EP_DEFINE_PLUGIN(pool_slots) {
  R.registerPass<VerifyPoolSlots>();
  R.registerPass<AssignPoolSlots>();
  // Test builds only. The plugin hook follows metadata collection, which
  // copies only the unchanged root's summary. No production pipeline edits.
#ifdef HIP_EP_TEST_POOL_SLOTS_PIPELINE
  auto slot = ::hip::compiler::PipelineSlot::AfterPoolAllocs;
  R.requestPipelineSlot(slot, "hip-assign-pool-slots");
  R.requestPipelineSlot(slot, "hip-verify-pool-slots");
#endif
}
