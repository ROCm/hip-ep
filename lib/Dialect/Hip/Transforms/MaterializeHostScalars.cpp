/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- MaterializeHostScalars.cpp - Place host scalar buffers ------------===//
//
// Place small static buffers in runtime-owned mapped scratch before buffer
// reuse and device pooling. Each candidate gets a separate aligned region.
// Keep all payload operations and their order. The runtime backs every
// function's scratch request with the same buffer, so regions are laid out
// across the whole module and each function requests the module total.
//
// Run after linalg-to-loops so host stores are visible. Run before
// OptimizeMemRefs: reuse can merge a candidate into a larger allocation that
// exceeds the size limit. Pooling would then put host stores in device memory.
// HIP-to-LLVM checks redundant readbacks separately.
//
// Before: %a = memref.alloc() : memref<1xi32>
//         memref.store %n, %a[%c0] : memref<1xi32>
// After:  %a = memref.view %scratch[%offset][]
//             : memref<?xi8> to memref<1xi32>
//         memref.store %n, %a[%c0] : memref<1xi32>
//
// A host load placed after a memref.copy into the buffer or a HIP op whose
// memory effects write it becomes a stream-synchronized hip.readback_scalar.
// Both run asynchronously, so a plain load could read the slot before they
// land. A loop-local slot with queued GPU work on it, reading or writing, is
// preceded by hip.stream_wait: the next iteration's host accesses reuse the
// slot while the previous iteration's work may be pending. Loops include
// cf.br/cf.cond_br cycles. Slots in outlined hip.loop and hip.scan bodies, in
// functions referenced inside a loop, and in functions they reach, count as
// loop-local.
// For a slot allocated outside a loop, each host store in the loop waits
// first, and each host load in it becomes a readback if the slot has an
// async writer. A dynamic memref.reshape whose shape operand follows such a
// write is also preceded by hip.stream_wait: its lowering loads the extents on
// the host.
//
// Limits: at most 16 elements; context in argument zero, and every HIP user on
// that context; no unknown consumers.
// Float buffers need a HIP consumer. This bounded rule does not make all host
// accesses safe. Larger and unsupported allocations need separate handling.
//
// Tiny inline constant globals read by HIP ops are placed the same way. An
// initialized `memref.global` lowers to storage in the host JIT module, which
// a HIP kernel cannot dereference. Each read gets its own region after the
// allocations, filled by host stores of the initial value. Globals with
// `hip.external_data` are runtime-uploaded and are left alone.
//
// Before: %g = memref.get_global @c : memref<i64>   // dense<1>
//         hip.add(%ctx) ins(%a, %g : ...)
// After:  %g = memref.view %scratch[%offset][] : memref<?xi8> to memref<i64>
//         memref.store %c1, %g[] : memref<i64>
//         hip.add(%ctx) ins(%a, %g : ...)
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/RuntimeAccessOpInterface.h"
#include "hip/Dialect/Hip/Transforms/BufferUtils.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#define DEBUG_TYPE "hip-materialize-host-scalars"

STATISTIC(NumAllocsMaterialized,
          "Number of memref.alloc redirected to host-mapped scratch");
STATISTIC(NumConstantsMaterialized,
          "Number of constant memref.get_global redirected to host scratch");

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_MATERIALIZEHOSTSCALARSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

/// Preserve host-I/O placement through aliases and existing HIP consumers.
/// This is not a proof that arbitrary device-filled buffers can be mapped.
static bool classifyHostScalarUsers(Value memrefVal, bool &sawHostIO,
                                    bool &sawHipUser) {
  for (Operation *user : memrefVal.getUsers()) {
    if (isa<memref::StoreOp, memref::LoadOp>(user)) {
      sawHostIO = true;
      continue;
    }
    if (isa<memref::DimOp, memref::DeallocOp>(user))
      continue;
    // Keep the existing placement rule for HIP consumers of host-fed data.
    if (isa_and_nonnull<HipDialect>(user->getDialect())) {
      sawHipUser = true;
      continue;
    }
    // A reshape result aliases its data operand, not its shape operand.
    if (auto view = dyn_cast<ViewLikeOpInterface>(user)) {
      if (view.getViewSource() == memrefVal) {
        if (!classifyHostScalarUsers(view->getResult(0), sawHostIO, sawHipUser))
          return false;
      }
      continue;
    }
    if (isa<memref::CopyOp>(user))
      continue;

    return false;
  }
  return true;
}

// Keep a small copy-filled shape buffer in mapped storage when an explicit
// readback observes it. Preserve every copy and readback. This avoids a new
// device-pool slot when early placement separates it from a host-written
// buffer.
static bool isCopyReadbackCandidate(memref::AllocOp allocOp) {
  auto func = allocOp->getParentOfType<func::FuncOp>();
  auto rootType = allocOp.getType();
  if (!func || !llvm::hasSingleElement(func.getBody()) ||
      allocOp->getBlock() != &func.front() ||
      !rootType.getLayout().isIdentity() ||
      !rootType.getElementType().isIntOrIndex())
    return false;

  SmallVector<Value> pending{allocOp.getResult()};
  llvm::SmallPtrSet<Operation *, 16> visited;
  bool hasCopy = false, hasReadback = false;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    auto type = cast<MemRefType>(value.getType());
    SmallVector<int64_t> strides;
    int64_t offset;
    // These aliases retain the aligned base. Static contiguous layouts give
    // an exact interval in the original allocation. Reject offsets or extents
    // that could reach another scratch region.
    if (type.getElementType() != rootType.getElementType() ||
        !type.hasStaticShape() ||
        failed(type.getStridesAndOffset(strides, offset)) || offset < 0 ||
        offset > rootType.getNumElements() ||
        type.getNumElements() > rootType.getNumElements() - offset)
      return false;
    if (!isContiguousRowMajor(type.getShape(), strides))
      return false;
    for (Operation *user : value.getUsers()) {
      if (user->getBlock() != allocOp->getBlock())
        return false;
      if (isa<memref::SubViewOp, memref::CollapseShapeOp, memref::ExpandShapeOp,
              memref::ReinterpretCastOp, memref::CastOp>(user)) {
        if (visited.insert(user).second)
          pending.push_back(user->getResult(0));
        continue;
      }
      if (isa<memref::DimOp>(user))
        continue;
      if (auto copy = dyn_cast<memref::CopyOp>(user)) {
        // This bounded case uses scalar flat copies. The runtime accepts
        // mapped pointers and retains the descriptor offset on both sides.
        for (Value operand : copy->getOperands()) {
          auto operandType = cast<MemRefType>(operand.getType());
          SmallVector<int64_t> copyStrides;
          int64_t copyOffset;
          if (!operandType.hasStaticShape() ||
              operandType.getNumElements() != 1 ||
              failed(
                  operandType.getStridesAndOffset(copyStrides, copyOffset)) ||
              llvm::is_contained(copyStrides, ShapedType::kDynamic))
            return false;
        }
        hasCopy |= copy.getTarget() == value;
        continue;
      }
      if (isa<ReadbackScalarOp, ReadbackDimOp>(user)) {
        if (user->getOperand(0) != func.getArgument(0))
          return false;
        hasReadback = true;
        continue;
      }
      // Query the backend contract. Memory effects alone do not establish
      // mapped-input support. Keep kernel destinations in device storage.
      auto access = dyn_cast<RuntimeAccessOpInterface>(user);
      if (access && access.supportsHostMappedInputs() &&
          user->getNumOperands() != 0 &&
          user->getOperand(0) == func.getArgument(0) &&
          type.getLayout().isIdentity()) {
        auto effects = dyn_cast<MemoryEffectOpInterface>(user);
        if (!effects)
          return false;
        SmallVector<MemoryEffects::EffectInstance> instances;
        effects.getEffectsOnValue(value, instances);
        if (llvm::all_of(instances, [](const auto &effect) {
              return isa<MemoryEffects::Read>(effect.getEffect());
            }))
          continue;
      }
      return false;
    }
  }
  return hasCopy && hasReadback;
}

/// Appends every (user, aliased value) pair reaching \p buffer, directly or
/// through views of it.
static void
collectAliasUses(Value buffer,
                 SmallVectorImpl<std::pair<Operation *, Value>> &uses) {
  // getUsers() yields one entry per operand, so an op using \p buffer twice
  // (e.g. memref.reshape %a(%a)) would otherwise be visited twice.
  llvm::SmallPtrSet<Operation *, 8> seen;
  for (Operation *user : buffer.getUsers()) {
    if (!seen.insert(user).second)
      continue;
    uses.push_back({user, buffer});
    if (auto view = dyn_cast<ViewLikeOpInterface>(user))
      if (view.getViewSource() == buffer)
        collectAliasUses(view->getResult(0), uses);
  }
}

/// Whether every HIP user reaching \p allocOp runs on the function's own
/// context. Readbacks and stream waits on the slot synchronize that context's
/// stream only, so work queued on another context could still be pending.
static bool usesOnlyFunctionContext(memref::AllocOp allocOp) {
  auto func = allocOp->getParentOfType<func::FuncOp>();
  if (!func || func.getNumArguments() == 0)
    return false;
  Value ctx = func.getArgument(0);
  SmallVector<std::pair<Operation *, Value>> uses;
  collectAliasUses(allocOp.getResult(), uses);
  return llvm::none_of(uses, [&](const auto &use) {
    return isa_and_nonnull<HipDialect>(use.first->getDialect()) &&
           llvm::any_of(use.first->getOperands(), [&](Value operand) {
             return isa<ContextType>(operand.getType()) && operand != ctx;
           });
  });
}

static bool isHostScalarCandidate(memref::AllocOp allocOp) {
  MemRefType type = allocOp.getType();
  if (!type.hasStaticShape())
    return false;
  if (type.getNumElements() > 16)
    return false;
  Type elem = type.getElementType();
  bool isFloat = isa<FloatType>(elem);
  if (!elem.isIntOrIndex() && !isFloat)
    return false;

  bool hasHostIO = false;
  bool hasHipUser = false;
  if (!classifyHostScalarUsers(allocOp.getResult(), hasHostIO, hasHipUser) ||
      !usesOnlyFunctionContext(allocOp))
    return false;
  return (hasHostIO && (!isFloat || hasHipUser)) ||
         isCopyReadbackCandidate(allocOp);
}

/// Return the initial value of the global \p op reads if it is a tiny inline
/// constant read by a HIP op, or null.
static DenseElementsAttr getHostConstantCandidate(memref::GetGlobalOp op) {
  MemRefType type = op.getType();
  if (!type.hasStaticShape() || !type.getLayout().isIdentity() ||
      type.getNumElements() > 16)
    return {};
  // arith.constant only produces signless integers. A signed or unsigned
  // element is filled below through a same-width signless constant and a cast
  // back to the element type.
  Type elem = type.getElementType();
  if (!elem.isIntOrIndex() && !isa<FloatType>(elem))
    return {};
  auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
      op, op.getNameAttr());
  // A mutable global may be written elsewhere, so its initial value is not
  // what this read observes.
  if (!global || !global.getConstant() || global->hasAttr("hip.external_data"))
    return {};
  auto init = dyn_cast_or_null<DenseElementsAttr>(global.getInitialValueAttr());
  if (!init)
    return {};
  bool hasHostIO = false;
  bool hasHipUser = false;
  if (!classifyHostScalarUsers(op.getResult(), hasHostIO, hasHipUser) ||
      !hasHipUser)
    return {};
  return init;
}

/// Whether \p user is a hip op queued on the stream. hip ops are async kernels.
static bool isAsyncHipOp(Operation *user) {
  return user->getDialect() && user->getDialect()->getNamespace() == "hip" &&
         !isa<ReadbackScalarOp, ReadbackDimOp>(user);
}

/// Whether \p user, reached through \p val, may write the buffer from queued
/// GPU work. memref.copy lowers to an async hipMemcpy. A hip op counts as a
/// writer unless its declared memory effects only read \p val, such as the
/// shape operand of hip.expand: a host read after it needs no sync, and one
/// per layer would serialize the whole graph.
static bool isAsyncWriter(Operation *user, Value val) {
  if (auto copy = dyn_cast<memref::CopyOp>(user))
    return copy.getTarget() == val;
  if (!isAsyncHipOp(user))
    return false;
  auto iface = dyn_cast<MemoryEffectOpInterface>(user);
  if (!iface)
    return true;
  SmallVector<MemoryEffects::EffectInstance> effects;
  iface.getEffects(effects);
  return llvm::any_of(effects, [&](const MemoryEffects::EffectInstance &e) {
    return isa<MemoryEffects::Write>(e.getEffect()) &&
           (!e.getValue() || e.getValue() == val);
  });
}

/// Whether \p user, reached through \p val, may access the buffer from queued
/// GPU work, as a reader or a writer.
static bool isQueuedAccess(Operation *user, Value val) {
  auto copy = dyn_cast<memref::CopyOp>(user);
  return isAsyncHipOp(user) ||
         (copy && (copy.getSource() == val || copy.getTarget() == val));
}

/// Whether \p block lies on a control-flow cycle of its region that does not
/// pass through \p avoid.
static bool isOnCfgCycle(Block *block, Block *avoid) {
  SmallVector<Block *> worklist(block->getSuccessors());
  llvm::SmallPtrSet<Block *, 8> visited;
  while (!worklist.empty()) {
    Block *next = worklist.pop_back_val();
    if (next == block)
      return true;
    if (next != avoid && visited.insert(next).second)
      llvm::append_range(worklist, next->getSuccessors());
  }
  return false;
}

/// Whether \p op may run more than once per run of \p anchor, or per call of
/// its function when \p anchor is null. Repetition comes from a repetitive
/// region, such as an scf.for body, or from a cf.br/cf.cond_br cycle. \p anchor
/// must dominate \p op.
static bool repeatsWithout(Operation *op, Operation *anchor) {
  for (Operation *cur = op; !isa<func::FuncOp>(cur);) {
    Region *region = cur->getParentRegion();
    if (!region)
      return false;
    Block *block = cur->getBlock();
    // Repetition of the region holding the anchor reruns the anchor too.
    if (anchor && region == anchor->getParentRegion())
      return block != anchor->getBlock() &&
             isOnCfgCycle(block, anchor->getBlock());
    if (isOnCfgCycle(block, /*avoid=*/nullptr))
      return true;
    cur = region->getParentOp();
    if (auto branch = dyn_cast<RegionBranchOpInterface>(cur))
      if (branch.isRepetitiveRegion(region->getRegionNumber()))
        return true;
  }
  return false;
}

namespace {
/// Host reads of a slot that may run before queued GPU work writing it, so
/// they read the scratch before that work lands.
struct HostReadsAfterAsyncWrites {
  /// Plain loads, each replaced by a synchronized readback.
  SmallVector<memref::LoadOp> loads;
  /// Reshapes with a dynamic result shape that use the slot as their shape
  /// operand. Their LLVM lowering loads the extents on the host, which a later
  /// readback cannot repair, so the stream is synchronized before them.
  SmallVector<memref::ReshapeOp> reshapes;
};
} // namespace

/// Host reads of \p allocOp that may follow queued GPU work writing it.
/// Ordering is only proven within the allocation's block; a writer or read
/// outside it is assumed to be ordered write-first. A read that repeats
/// without the allocation may follow a write of an earlier repetition.
static HostReadsAfterAsyncWrites
findHostReadsAfterAsyncWrites(memref::AllocOp allocOp) {
  SmallVector<std::pair<Operation *, Value>> uses;
  collectAliasUses(allocOp.getResult(), uses);
  Block *block = allocOp->getBlock();
  // Each writer's ancestor in `block`, or null when it lies outside it.
  SmallVector<Operation *> writers;
  for (auto [user, val] : uses)
    if (isAsyncWriter(user, val))
      writers.push_back(block->findAncestorOpInBlock(*user));
  auto followsAsyncWrite = [&](Operation *read) {
    if (!writers.empty() && repeatsWithout(read, allocOp))
      return true;
    Operation *at = block->findAncestorOpInBlock(*read);
    return llvm::any_of(writers, [&](Operation *w) {
      return !w || !at || w == at || w->isBeforeInBlock(at);
    });
  };
  HostReadsAfterAsyncWrites reads;
  for (auto [user, val] : uses) {
    if (auto load = dyn_cast<memref::LoadOp>(user)) {
      if (isa<IntegerType, FloatType, IndexType>(load.getType()) &&
          followsAsyncWrite(load))
        reads.loads.push_back(load);
    } else if (auto reshape = dyn_cast<memref::ReshapeOp>(user)) {
      if (reshape.getShape() == val &&
          !cast<ShapedType>(reshape.getType()).hasStaticShape() &&
          followsAsyncWrite(reshape))
        reads.reshapes.push_back(reshape);
    }
  }
  return reads;
}

/// Whether a later iteration of an enclosing loop reuses the fixed scratch
/// slot of \p allocOp while GPU work queued on it in an earlier iteration may
/// still be pending, whether that work writes the slot or copies from it.
/// Block order within one iteration does not order host accesses with that
/// work. \p inRepeatedFunc marks a function the runtime invokes once per
/// iteration of an outlined loop or scan without waiting between them.
static bool isReusedWhileQueued(memref::AllocOp allocOp, bool inRepeatedFunc) {
  if (!inRepeatedFunc && !repeatsWithout(allocOp, /*anchor=*/nullptr))
    return false;
  SmallVector<std::pair<Operation *, Value>> uses;
  collectAliasUses(allocOp.getResult(), uses);
  return llvm::any_of(uses, [](const auto &use) {
    return isQueuedAccess(use.first, use.second);
  });
}

/// Host stores to \p allocOp that may run again, without the allocation running
/// in between, while GPU work queued on the slot may still be pending, such as
/// stores in an scf.for body to a slot allocated before the loop. Each needs a
/// wait first. A store is skipped when an earlier returned store in its block
/// has no queued access between them: that wait already covers it.
static SmallVector<memref::StoreOp>
findRepeatedHostWrites(memref::AllocOp allocOp) {
  SmallVector<std::pair<Operation *, Value>> uses;
  collectAliasUses(allocOp.getResult(), uses);
  SmallVector<Operation *> queued;
  for (auto [user, val] : uses)
    if (isQueuedAccess(user, val))
      queued.push_back(user);
  SmallVector<memref::StoreOp> stores;
  if (queued.empty())
    return stores;
  for (auto [user, val] : uses) {
    auto store = dyn_cast<memref::StoreOp>(user);
    if (!store || store.getMemRef() != val || !repeatsWithout(store, allocOp))
      continue;
    Block *block = store->getBlock();
    bool covered = llvm::any_of(uses, [&](const auto &use) {
      auto prev = dyn_cast<memref::StoreOp>(use.first);
      if (!prev || prev.getMemRef() != use.second ||
          !repeatsWithout(prev, allocOp))
        return false;
      if (prev->getBlock() != block || !prev->isBeforeInBlock(store))
        return false;
      return llvm::none_of(queued, [&](Operation *q) {
        Operation *at = block->findAncestorOpInBlock(*q);
        return at && prev->isBeforeInBlock(at) && at->isBeforeInBlock(store);
      });
    });
    if (!covered)
      stores.push_back(store);
  }
  return stores;
}

/// Replaces \p load with a stream-synchronized hip.readback_scalar of the same
/// element.
static void rewriteAsReadback(memref::LoadOp load, Value ctx) {
  OpBuilder b(load);
  Location loc = load.getLoc();
  Value src = load.getMemRef();
  int64_t rank = load.getMemRefType().getRank();
  if (rank > 0) {
    SmallVector<OpFoldResult> offsets(load.getIndices());
    SmallVector<OpFoldResult> ones(rank, b.getIndexAttr(1));
    Value elem = memref::SubViewOp::create(b, loc, src, offsets, ones, ones);
    src = memref::CollapseShapeOp::create(b, loc, elem,
                                          ArrayRef<ReassociationIndices>{});
  }
  Value v = ReadbackScalarOp::create(b, loc, load.getType(), ctx, src);
  load.replaceAllUsesWith(v);
  load.erase();
}

/// Bytes \p type occupies in scratch, matching the default layout used by
/// HIP-to-LLVM, including element padding.
static int64_t scratchBytes(MemRefType type) {
  const DataLayout dataLayout;
  Type elemTy = type.getElementType();
  int64_t elemBytes =
      llvm::alignTo(dataLayout.getTypeSize(elemTy).getFixedValue(),
                    dataLayout.getTypeABIAlignment(elemTy));
  return std::max(int64_t{1}, type.getNumElements() * elemBytes);
}

namespace {
/// The scratch slots one function needs, at offsets in the module-wide layout.
struct FunctionScratch {
  func::FuncOp funcOp;
  SmallVector<memref::AllocOp> candidates;
  SmallVector<int64_t> offsets;
  SmallVector<std::pair<memref::GetGlobalOp, DenseElementsAttr>> constants;
  SmallVector<int64_t> constantOffsets;
  /// Whether the function may run once per iteration of a hip.loop/hip.scan.
  bool repeated = false;
};

/// Outlined hip.loop and hip.scan bodies, functions referenced from inside a
/// repetitive region such as an scf.for body or a control-flow cycle, plus
/// every function they reach through symbol references. These run as separate
/// functions, so their allocations have no enclosing repetitive region, yet
/// they are invoked once per iteration without waiting on the stream in
/// between.
static llvm::SmallPtrSet<Operation *, 8>
collectRepeatedFunctions(ModuleOp module) {
  SymbolTable symbols(module);
  llvm::SmallPtrSet<Operation *, 8> repeated;
  SmallVector<func::FuncOp> worklist;
  auto add = [&](StringAttr name) {
    auto func = symbols.lookup<func::FuncOp>(name);
    if (func && repeated.insert(func).second)
      worklist.push_back(func);
  };
  module.walk([&](Operation *op) {
    if (auto loop = dyn_cast<LoopOp>(op))
      add(loop.getBodyFuncAttr().getAttr());
    else if (auto scan = dyn_cast<ScanOp>(op))
      add(scan.getBodyFuncAttr().getAttr());
    SmallVector<StringAttr> refs;
    op->getAttrDictionary().walk(
        [&](SymbolRefAttr ref) { refs.push_back(ref.getRootReference()); });
    if (!refs.empty() && repeatsWithout(op, /*anchor=*/nullptr))
      for (StringAttr ref : refs)
        add(ref);
  });
  while (!worklist.empty()) {
    func::FuncOp func = worklist.pop_back_val();
    if (auto uses = SymbolTable::getSymbolUses(&func.getBody()))
      for (const SymbolTable::SymbolUse &use : *uses)
        add(use.getSymbolRef().getRootReference());
  }
  return repeated;
}

/// Collect the candidates of \p funcOp, or return false if it has none or
/// cannot reach the runtime scratch buffer.
static bool collectCandidates(func::FuncOp funcOp, FunctionScratch &plan) {
  if (funcOp.empty())
    return false;
  if (funcOp.getNumArguments() == 0 ||
      !isa<ContextType>(funcOp.getArgument(0).getType()))
    return false;

  // Collect candidates before rewriting. Keep their traversal order.
  plan.funcOp = funcOp;
  funcOp.walk([&](memref::AllocOp op) {
    if (isHostScalarCandidate(op))
      plan.candidates.push_back(op);
  });
  // Constant globals go after the allocations, so alloc offsets do not
  // depend on them.
  funcOp.walk([&](memref::GetGlobalOp op) {
    if (DenseElementsAttr init = getHostConstantCandidate(op))
      plan.constants.emplace_back(op, init);
  });
  return !plan.candidates.empty() || !plan.constants.empty();
}

/// Replace the candidates of one function with views of the session scratch
/// buffer, requested at its module-wide size \p total.
static void materialize(FunctionScratch &plan, int64_t total) {
  func::FuncOp funcOp = plan.funcOp;
  Value ctx = funcOp.getArgument(0);
  auto &candidates = plan.candidates;
  auto &offsets = plan.offsets;
  auto &constants = plan.constants;
  auto &constantOffsets = plan.constantOffsets;

  Block &entry = funcOp.getBody().front();
  OpBuilder builder(funcOp.getContext());
  builder.setInsertionPointToStart(&entry);
  Location loc = funcOp.getLoc();
  Value totalSize = arith::ConstantIndexOp::create(builder, loc, total);
  auto scratchType =
      MemRefType::get({ShapedType::kDynamic}, builder.getIntegerType(8));
  Value scratch =
      GetHostScratchOp::create(builder, loc, scratchType, ctx, totalSize);

  // The runtime owns scratch. Replace allocations and erase their deallocs.
  for (auto [allocOp, offset] : llvm::zip(candidates, offsets)) {
    bool waitForQueuedWork = isReusedWhileQueued(allocOp, plan.repeated);
    for (memref::StoreOp store : findRepeatedHostWrites(allocOp)) {
      builder.setInsertionPoint(store);
      StreamWaitOp::create(builder, store.getLoc(), ctx);
    }
    HostReadsAfterAsyncWrites reads = findHostReadsAfterAsyncWrites(allocOp);
    for (memref::LoadOp load : reads.loads)
      rewriteAsReadback(load, ctx);
    for (memref::ReshapeOp reshape : reads.reshapes) {
      builder.setInsertionPoint(reshape);
      StreamWaitOp::create(builder, reshape.getLoc(), ctx);
    }

    builder.setInsertionPoint(allocOp);
    // Each iteration starts with the slot free of earlier iterations' work.
    if (waitForQueuedWork)
      StreamWaitOp::create(builder, allocOp.getLoc(), ctx);
    Value offsetVal =
        arith::ConstantIndexOp::create(builder, allocOp.getLoc(), offset);
    auto view = memref::ViewOp::create(builder, allocOp.getLoc(),
                                       allocOp.getType(), scratch, offsetVal,
                                       /*sizes=*/ValueRange{});

    SmallVector<memref::DeallocOp> deallocs;
    for (Operation *user : allocOp->getUsers())
      if (auto d = dyn_cast<memref::DeallocOp>(user))
        deallocs.push_back(d);
    for (auto d : deallocs)
      d.erase();

    allocOp.replaceAllUsesWith(view.getResult());
    allocOp.erase();
    ++NumAllocsMaterialized;
    LLVM_DEBUG(llvm::dbgs()
               << "  Materialized " << view << " at offset " << offset << "\n");
  }

  // Replace each constant global read with a scratch view the host fills at
  // the same point.
  for (auto [entry, offset] : llvm::zip(constants, constantOffsets)) {
    auto [getGlobal, init] = entry;
    Location opLoc = getGlobal.getLoc();
    MemRefType type = getGlobal.getType();
    builder.setInsertionPoint(getGlobal);
    Value offsetVal = arith::ConstantIndexOp::create(builder, opLoc, offset);
    auto view = memref::ViewOp::create(builder, opLoc, type, scratch, offsetVal,
                                       /*sizes=*/ValueRange{});
    Type elemType = type.getElementType();
    auto intElem = dyn_cast<IntegerType>(elemType);
    IntegerType signlessElem = intElem && !intElem.isSignless()
                                   ? builder.getIntegerType(intElem.getWidth())
                                   : IntegerType();
    ArrayRef<int64_t> shape = type.getShape();
    auto values = init.getValues<Attribute>();
    for (int64_t linear = 0; linear < type.getNumElements(); ++linear) {
      Attribute elemAttr = init.isSplat() ? init.getSplatValue<Attribute>()
                                          : *(values.begin() + linear);
      Value value;
      if (signlessElem) {
        APInt bits = cast<IntegerAttr>(elemAttr).getValue();
        Value raw = arith::ConstantOp::create(
            builder, opLoc, builder.getIntegerAttr(signlessElem, bits));
        value =
            UnrealizedConversionCastOp::create(builder, opLoc, elemType, raw)
                .getResult(0);
      } else {
        value = arith::ConstantOp::create(builder, opLoc,
                                          cast<TypedAttr>(elemAttr));
      }
      SmallVector<Value> indices(shape.size());
      int64_t rest = linear;
      for (int64_t d = static_cast<int64_t>(shape.size()) - 1; d >= 0; --d) {
        indices[d] =
            arith::ConstantIndexOp::create(builder, opLoc, rest % shape[d]);
        rest /= shape[d];
      }
      memref::StoreOp::create(builder, opLoc, value, view, indices);
    }
    getGlobal.replaceAllUsesWith(view.getResult());
    getGlobal.erase();
    ++NumConstantsMaterialized;
    LLVM_DEBUG(llvm::dbgs() << "  Materialized constant " << view
                            << " at offset " << offset << "\n");
  }
}

struct MaterializeHostScalarsPass
    : public impl::MaterializeHostScalarsPassBase<MaterializeHostScalarsPass> {

  void runOnOperation() override;
};

void MaterializeHostScalarsPass::runOnOperation() {
  llvm::SmallPtrSet<Operation *, 8> repeated =
      collectRepeatedFunctions(getOperation());
  std::vector<FunctionScratch> functions;
  for (func::FuncOp funcOp : getOperation().getOps<func::FuncOp>()) {
    FunctionScratch plan;
    if (collectCandidates(funcOp, plan)) {
      plan.repeated = repeated.contains(funcOp);
      functions.push_back(std::move(plan));
    }
  }
  if (functions.empty())
    return;

  // Every function of the session shares one runtime scratch buffer, and a
  // caller's views stay live across a call into an outlined `hip.if` branch.
  // So functions get disjoint offsets and all request the same total: a
  // callee then neither overwrites its caller's slots nor grows (and so
  // reallocates) the buffer under them.
  constexpr int64_t kAlign = 64;
  int64_t total = 0;
  auto place = [&](MemRefType ty) {
    int64_t off = llvm::alignTo(total, kAlign);
    total = off + scratchBytes(ty);
    return off;
  };
  for (FunctionScratch &plan : functions) {
    for (memref::AllocOp allocOp : plan.candidates)
      plan.offsets.push_back(place(allocOp.getType()));
    for (auto &entry : plan.constants)
      plan.constantOffsets.push_back(place(entry.first.getType()));
  }
  total = llvm::alignTo(total, kAlign);

  for (FunctionScratch &plan : functions)
    materialize(plan, total);
}

} // namespace
} // namespace hip
} // namespace mlir
