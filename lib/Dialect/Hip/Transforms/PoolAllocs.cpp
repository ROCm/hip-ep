/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- PoolAllocs.cpp - Pack memref.alloc into per-domain i8 pools --------===//
//
// Packs all memref.alloc ops in a single-block function into one or more
// contiguous byte pools (memref<?xi8>), replacing each original alloc with a
// memref.view at a computed byte offset. Each pool is acquired via
// hip.get_pool(%ctx, %pool_size) so the runtime can grow on demand.
//
// Single-domain output (the canonical case where every pooled alloc's
// dyn-operand defs sit above the earliest alloc) is bit-identical to the
// pre-multi-domain output: one hip.get_pool, one set of views, the legacy
// `hipdnn.pool_size` / `hipdnn.buffer_count` / `hipdnn.buffer_offsets`
// module attributes only.
//
// Multi-domain output emerges only when some alloc's dyn-operand chain comes
// from values defined BELOW an earlier pooled alloc — typically a
// `memref.load` of a host-staged scalar that itself sits between two pooled
// allocs and cannot be hoisted above the earlier one. Each domain gets its
// own hip.get_pool (one anchor per domain) plus per-domain offsets. Domains
// with disjoint lifetimes can reuse the same growable runtime pool.
//
// Algorithm overview:
//   Phase 1   - Liveness: assign [defIndex, lastUseIndex] to each alloc,
//               following view-like ops transitively via
//               BufferViewFlowAnalysis.
//   Phase 1.5 - Domain partition: greedy textual-order clustering of allocs
//               by dominance feasibility. Allocs whose dyn-operand chain is
//               defined below the earliest alloc of every existing domain
//               open a new domain. Plan pool reuse backwards from last uses.
//   Phase 2..5 (PER DOMAIN):
//     Phase 2 - Partition: split this domain's allocs into static and dynamic.
//     Phase 3 - Static packing: greedy best-fit offset assignment within
//               this domain.
//     Phase 4 - Dynamic packing: build runtime-factor groups, then assign
//               groups with pairwise disjoint member lifetimes to shared slabs.
//     Phase 5 - IR emission: insert this domain's hip.get_pool and views;
//               offsets are local to this domain's pool.
//
// All sub-buffer offsets use the configured alignment (default 256 bytes).
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/BufferUtils.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferViewFlowOpInterfaceImpl.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#define DEBUG_TYPE "hip-pool-allocs"

STATISTIC(NumAllocsPooled, "Number of allocations pooled into byte buffer");
STATISTIC(NumStaticPacked, "Number of static allocations packed");
STATISTIC(NumDynSlabs, "Number of dynamic shared slabs created");
STATISTIC(NumSmallBuckets, "Number of grouped-mode small size buckets created");
STATISTIC(NumSmallBins, "Number of grouped-mode small lifetime bins created");
STATISTIC(NumDomains, "Number of dominance domains created");
STATISTIC(NumStaticFragBytes,
          "Static-pool bytes beyond the max-load lower bound (fragmentation)");
STATISTIC(NumDynFragUnits,
          "Dynamic coefficient excess above the max-load lower bound for "
          "common-factor domains with alignment-multiple slab coefficients");
STATISTIC(NumDynFragComparableDomains,
          "Number of domains with dynamic groups and a numeric coefficient "
          "comparison");
STATISTIC(NumDynFragUnavailableDomains,
          "Number of domains with dynamic groups but no numeric coefficient "
          "comparison");
STATISTIC(NumSmallBucketExcessBins,
          "Small-bucket bins beyond the peak concurrent count");

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_POOLALLOCSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// AllocInfo - per-alloc metadata collected in Phase 1
//===----------------------------------------------------------------------===//

struct AllocInfo {
  memref::AllocOp allocOp;
  unsigned defIndex;      ///< sequential index of the alloc op in the block
  unsigned lastUseIndex;  ///< highest index of any (transitive) user
  int64_t staticByteSize; ///< >0 for static shapes, 0 for dynamic
};

/// True when two allocs' [def, lastUse] intervals overlap.
static bool lifetimesOverlap(const AllocInfo &a, const AllocInfo &b) {
  return !(a.lastUseIndex < b.defIndex || b.lastUseIndex < a.defIndex);
}

/// Compile-time byte coefficient: element bytes times all static dimensions.
/// For dynamic memrefs, multiplying this coefficient by the ordered dynamic
/// size operands yields the runtime byte size.
static int64_t staticFactorBytes(MemRefType type) {
  int64_t staticElems = 1;
  for (int64_t dim : type.getShape())
    if (!ShapedType::isDynamic(dim))
      staticElems *= dim;
  return static_cast<int64_t>(
      llvm::divideCeil(staticElems * getStorageBitWidth(type), 8));
}

/// Max-load lower bound: the peak sum of `sizeOf` over members live at a single
/// point in time. No contiguous packing of these intervals can be smaller, so a
/// packer's highwater minus this is its fragmentation. The load only rises when
/// an interval starts, so the peak occurs at some member's def point; summing
/// the members live AT each such point (not merely overlapping the anchor's
/// interval -- two members can each overlap the anchor yet never coexist) is
/// exact. O(n^2), fine here (n = allocs per domain, tens in practice).
static int64_t
maxConcurrentLoad(ArrayRef<const AllocInfo *> members,
                  llvm::function_ref<int64_t(const AllocInfo *)> sizeOf) {
  int64_t peak = 0;
  for (const AllocInfo *anchor : members) {
    unsigned point = anchor->defIndex;
    int64_t load = 0;
    for (const AllocInfo *other : members)
      if (other->defIndex <= point && point <= other->lastUseIndex)
        load += sizeOf(other); // live at `point` (includes anchor itself)
    peak = std::max(peak, load);
  }
  return peak;
}

//===----------------------------------------------------------------------===//
// findLatestLegalInsertionPoint - dominator-aware insertion in a single block
//===----------------------------------------------------------------------===//
//
// PoolAllocs::runOnOperation enforces single-block functions, so SSA
// dominance inside the function body collapses to "comes earlier in the
// block". The helper picks the latest position in the block consistent
// with two ordering constraints:
//
//   - every op in `requiredAfter`  must come strictly before the result;
//   - every op in `requiredBefore` must come strictly after the result.
//
// "Latest" (rather than "earliest") matters for Phase 5: emitting the
// per-bucket size arithmetic just below its dyn-operand defs (instead of
// hoisting it to block start) keeps the size SSA close to the IR that
// produced it and avoids reordering unrelated ops.

/// Latest position in `block` such that:
///   - every op in `requiredAfter` comes strictly before the result, AND
///   - every op in `requiredBefore` comes strictly after the result.
///
/// All input ops must already live in `block`; the caller is responsible
/// for filtering out cross-block / cross-region defs (those already
/// dominate any insertion point inside `block` and need not be considered).
///
/// Returns `std::nullopt` when the constraints are infeasible — i.e. some
/// op in `requiredAfter` is at-or-after some op in `requiredBefore`. That
/// situation cannot arise for the bucket cases we care about (the
/// alloc's dyn-operand defs always dominate the alloc itself), but a
/// future caller might pass an inconsistent set; signaling infeasibility
/// is cleaner than asserting.
///
/// Returns `Block::end()` when both lists are empty (a fresh empty block,
/// or a caller that passed nothing) — a degenerate but well-defined point.
///
/// Example:
///
/// ```mlir
/// // requiredAfter: [%size_def]   requiredBefore: [%alloc]
/// %size_def = arith.muli %dim, %c4 : index
/// %something_else = ...                  // ← returned iterator points here
/// %alloc = memref.alloc(%size_def) : memref<?xf16>
/// ```
///
/// The returned iterator is `std::next(%size_def's iterator)`, i.e. the
/// position immediately after the latest predecessor. Callers feed this
/// to `OpBuilder::setInsertionPoint(block, *iter)` (or, when the
/// requiredBefore list is non-empty, simply `setInsertionPoint(*iter)` is
/// equivalent because the iterator points at the operation we want to
/// insert before).
static std::optional<Block::iterator>
findLatestLegalInsertionPoint(Block &block, ArrayRef<Operation *> requiredAfter,
                              ArrayRef<Operation *> requiredBefore) {
  // `lo` = the latest op in `requiredAfter`. If non-empty, the result
  // must be strictly after `lo` (i.e. iterator = std::next(lo)).
  Operation *lo = nullptr;
  for (Operation *op : requiredAfter) {
    assert(op && op->getBlock() == &block &&
           "findLatestLegalInsertionPoint: requiredAfter op outside block");
    if (!lo || lo->isBeforeInBlock(op))
      lo = op;
  }

  // `hi` = the earliest op in `requiredBefore`. If non-empty, the result
  // must be strictly before `hi`.
  Operation *hi = nullptr;
  for (Operation *op : requiredBefore) {
    assert(op && op->getBlock() == &block &&
           "findLatestLegalInsertionPoint: requiredBefore op outside block");
    if (!hi || op->isBeforeInBlock(hi))
      hi = op;
  }

  // Both empty: degenerate, hand back end() so OpBuilder can no-op.
  if (!lo && !hi)
    return block.end();

  // Only `requiredBefore` constrained: insert immediately before the
  // earliest one.
  if (!lo)
    return Block::iterator(hi);

  // Only `requiredAfter` constrained: insert immediately after the
  // latest one. `Block::end()` is a valid result if `lo` is the
  // terminator.
  if (!hi)
    return std::next(Block::iterator(lo));

  // Both constrained: feasible iff lo is strictly before hi. The strict
  // comparison matches the contract ("strictly before"/"strictly after"):
  // when lo == hi (same op required to be both predecessor and successor)
  // there is no legal insertion point.
  if (!lo->isBeforeInBlock(hi))
    return std::nullopt;
  return std::next(Block::iterator(lo));
}

//===----------------------------------------------------------------------===//
// Phase 1.5 - Dominance-domain partition
//===----------------------------------------------------------------------===//
//
// A Domain holds a subset of pooled allocs that share a common dominance
// feasibility region — i.e. there is at least one block position that
// strictly dominates every alloc in the domain AND is strictly dominated by
// every dyn-operand def of every alloc in the domain. Such a position is
// the only place where a single hip.get_pool can be inserted that's both:
//
//   - reachable from every alloc's view replacement (pool dominates uses), AND
//   - reachable by every alloc's dyn-size SSA (dyn-defs dominate pool size).
//
// Allocs whose dyn-defs are defined BELOW the earliest pooled alloc in a
// domain cannot share that domain's pool; they require their own.

struct Domain {
  /// Pooled allocs assigned to this domain, in textual (defIndex) order.
  SmallVector<AllocInfo *> allocs;
};

/// Advisory threshold on the number of domains a single function produces.
/// This is NOT a cap — the runtime grows its per-domain pool arrays on demand
/// with no upper bound, so any domain count compiles and runs correctly. But a
/// well-canonicalised graph produces 1 domain (the typical case once size
/// arithmetic has been hoisted to block top) or 2 (when a host-load-dependent
/// alloc forces a second domain). A count far above that usually means the
/// earlier `--hip-hoist-alloc-size-arith` pass did not run, or size arithmetic
/// it should have lifted is still pinned below its allocs — so we emit a
/// non-fatal remark to flag the likely pre-condition gap, then proceed
/// normally.
static constexpr unsigned kDomainCountAdvisoryThreshold = 8;

/// Greedy textual-order clustering of pooled allocs into dominance domains.
///
/// Algorithm:
///
///   for each alloc A in textual order:
///     for each existing domain D, most-recently-created first:
///       speculatively add A to D
///       if D ∪ {A} still admits a single common insertion point: keep
///       else: roll back
///     if no D accepted A: open a new domain {A}
///
/// Most-recent-first iteration order is deliberate: domains created later
/// have later first-allocs and so their dominance window admits the
/// strictest constraints. If alloc A's dyn-operand chain lives above the
/// latest-created domain D_recent, the merge into D_recent succeeds; if A's
/// dyn-defs are below D_recent's earliest alloc, A is structurally below
/// every earlier domain's earliest alloc too (their first-allocs are
/// earlier) and merging there will also fail. So the first feasible domain
/// is always the most recent one — but we still walk in reverse-creation
/// order to remain robust against future reorderings.
///
/// Single-domain output (the typical post-hoist case): every alloc's
/// dyn-operand defs dominate every pooled alloc, so the first probe of D0
/// always succeeds and partitionByDominanceDomain returns one domain
/// containing every alloc — exactly the single-domain input shape the
/// downstream packing phases expect.
static SmallVector<Domain>
partitionByDominanceDomain(MutableArrayRef<AllocInfo> allInfos, Block &block) {
  SmallVector<AllocInfo *> ordered;
  ordered.reserve(allInfos.size());
  for (AllocInfo &info : allInfos)
    ordered.push_back(&info);
  llvm::sort(ordered, [](const AllocInfo *a, const AllocInfo *b) {
    return a->defIndex < b->defIndex;
  });

  // Feasibility probe: collect the union of requiredAfter and requiredBefore
  // sets across `allocs` and ask findLatestLegalInsertionPoint whether any
  // common strict insertion point exists.
  auto domainFeasible = [&block](ArrayRef<AllocInfo *> allocs) -> bool {
    SmallVector<Operation *> requiredAfter;
    SmallVector<Operation *> requiredBefore;
    for (AllocInfo *info : allocs) {
      requiredBefore.push_back(info->allocOp.getOperation());
      for (Value dynOp : info->allocOp.getDynamicSizes())
        if (auto *def = dynOp.getDefiningOp())
          if (def->getBlock() == &block)
            requiredAfter.push_back(def);
    }
    return findLatestLegalInsertionPoint(block, requiredAfter, requiredBefore)
        .has_value();
  };

  SmallVector<Domain> domains;
  for (AllocInfo *info : ordered) {
    bool merged = false;
    for (Domain &domain : llvm::reverse(domains)) {
      domain.allocs.push_back(info);
      if (domainFeasible(domain.allocs)) {
        merged = true;
        break;
      }
      domain.allocs.pop_back();
    }
    if (!merged) {
      Domain d;
      d.allocs.push_back(info);
      domains.push_back(std::move(d));
    }
  }
  return domains;
}

/// Color whole-domain lifetimes backwards. Forward first-fit can give a
/// recently vacated large workspace to a long-lived mask, forcing subsequent
/// workspaces to grow other pools. Planning from the right sees those later
/// conflicts first, without guessing dynamic byte sizes or adding more slots.
static SmallVector<unsigned> planPoolSlots(ArrayRef<Domain> domains) {
  SmallVector<unsigned> slots(domains.size(), 0);
  if (domains.size() < 2)
    return slots;

  // Only domain starts matter for overlap. Bucket each inclusive last use
  // at the last start it covers. Keep domain 0 on its private legacy slot.
  SmallVector<SmallVector<unsigned, 1>> endingAt(domains.size());
  for (unsigned i = 1; i < domains.size(); ++i) {
    unsigned lastUse = domains[i].allocs.front()->defIndex;
    for (const AllocInfo *info : domains[i].allocs)
      lastUse = std::max(lastUse, info->lastUseIndex);
    auto after = llvm::upper_bound(
        domains, lastUse, [](unsigned index, const Domain &domain) {
          return index < domain.allocs.front()->defIndex;
        });
    endingAt[after - domains.begin() - 1].push_back(i);
  }

  // Within a bucket, give the later (shorter) intervals first choice.
  // A slot is safe only if its next occupant starts strictly after this end.
  SmallVector<unsigned> nextStart;
  for (size_t end = domains.size() - 1; end > 0; --end) {
    for (unsigned i : llvm::reverse(endingAt[end])) {
      unsigned slot = 0;
      while (slot < nextStart.size() && nextStart[slot] <= end)
        ++slot;
      if (slot == nextStart.size())
        nextStart.push_back(i);
      else
        nextStart[slot] = i;
      slots[i] = slot;
    }
  }

  // Number runtime slots in first-acquisition order, as before.
  SmallVector<unsigned> ids(nextStart.size(), 0);
  unsigned nextId = 1;
  for (unsigned &slot : llvm::drop_begin(slots)) {
    if (!ids[slot])
      ids[slot] = nextId++;
    slot = ids[slot];
  }
  return slots;
}

//===----------------------------------------------------------------------===//
// Phase 3 - Static packing: greedy best-fit gap finding
//===----------------------------------------------------------------------===//
//
// Assigns a byte offset in a 1D address space to each static alloc.
// Two allocs whose lifetimes don't overlap may share the same address range.
//
// Example (4 static allocs of 32768 bytes each, fully overlapping lifetimes):
//
//   Alloc  Lifetime      Offset assigned   Why
//   -----  ------------  ----------------  -------------------------------
//   A      [3, 16]       0                 first alloc, placed at start
//   B      [5, 13]       32768             overlaps A -> append after A
//   C      [7, 14]       65536             overlaps A,B -> append after B
//   D      [9, 11]       98304             overlaps A,B,C -> append after C
//
//   Pool: |----A----|----B----|----C----|----D----|  = 131072 bytes
//
// If alloc X's lifetime ends before alloc Y starts, Y can reuse X's
// address range.  The gap-finding loop looks for such opportunities.

/// A placed allocation in the linear address space.
struct Reservation {
  AllocInfo *info;
  int64_t offset;
  int64_t size; ///< aligned byte size
};

/// Greedy best-fit gap packer over a lifetime-annotated set.
///
/// `items` MUST be pre-sorted largest-first (by `sizeOf`) for good packing.
/// For each item, scan the reservations whose lifetimes overlap, find the
/// smallest gap that fits, and place it there; otherwise append after the
/// last overlapping reservation. Returns `(item, alignedByteOffset)` and sets
/// `highwater` = total span (aligned). `sizeOf` gives each item's UNALIGNED
/// byte size (the packer aligns it).
///
/// Shared by Phase 3 (static packing, `sizeOf = staticByteSize`) and Phase 4's
/// aligned-dynamic groups (`sizeOf = staticFactor`, offsets later scaled by the
/// group's common dynamic factor -- see `packDynamicAllocs`).
static SmallVector<std::pair<AllocInfo *, int64_t>>
packGreedyBestFit(ArrayRef<AllocInfo *> items,
                  llvm::function_ref<int64_t(const AllocInfo *)> sizeOf,
                  int64_t alignment, int64_t &highwater) {
  SmallVector<std::pair<AllocInfo *, int64_t>> assignments;
  SmallVector<Reservation, 16> reservations; // kept sorted by offset
  highwater = 0;

  for (AllocInfo *info : items) {
    int64_t size = llvm::alignTo(sizeOf(info), alignment);
    int64_t bestOffset = -1;
    int64_t bestFit = INT64_MAX;

    // Walk existing reservations with overlapping lifetimes and look for
    // the smallest gap between them that fits this allocation.
    int64_t currentOffset = 0;
    for (auto &res : reservations) {
      if (!lifetimesOverlap(*info, *res.info))
        continue;
      int64_t alignedOffset = llvm::alignTo(currentOffset, alignment);
      if (alignedOffset + size <= res.offset &&
          res.offset - alignedOffset < bestFit) {
        bestOffset = alignedOffset;
        bestFit = res.offset - alignedOffset;
      }
      currentOffset = std::max(currentOffset, res.offset + res.size);
    }

    // No gap found - append after all overlapping reservations.
    if (bestOffset < 0)
      bestOffset = llvm::alignTo(currentOffset, alignment);

    // Insert into the sorted reservation list.
    Reservation newRes{info, bestOffset, size};
    auto insertIt = reservations.begin();
    while (insertIt != reservations.end() && insertIt->offset < newRes.offset)
      ++insertIt;
    reservations.insert(insertIt, newRes);
    assignments.emplace_back(info, bestOffset);
    highwater = std::max(highwater, bestOffset + size);
  }

  return assignments;
}

/// Assign byte offsets to static allocs using greedy best-fit (thin wrapper
/// over `packGreedyBestFit`). `statics` is pre-sorted largest-first by the
/// caller.
static SmallVector<std::pair<AllocInfo *, int64_t>>
packStaticAllocs(MutableArrayRef<AllocInfo> statics, int64_t alignment) {
  SmallVector<AllocInfo *> items;
  items.reserve(statics.size());
  for (AllocInfo &info : statics)
    items.push_back(&info);
  int64_t highwater = 0;
  return packGreedyBestFit(
      items, [](const AllocInfo *i) { return i->staticByteSize; }, alignment,
      highwater);
}

//===----------------------------------------------------------------------===//
// Phase 4 - Dynamic packing by runtime factor and lifetime
//===----------------------------------------------------------------------===//
//
// A dynamic allocation has byte size `C * F`, where C is its compile-time byte
// coefficient and F is the product of its ordered dynamic-size operands.
//
// In lifetime-only mode, each allocation forms a group. The pass assigns each
// group to the first slab whose existing groups have no overlapping member
// lifetimes. Groups in a slab share its base; its width is the runtime maximum
// of their footprints. A slab is rounded up when its width is not known to be
// alignment-multiple.
//
// In grouped mode, alignment-multiple allocations with SSA-identical ordered
// dynamic-size operands are best-fit-packed as one group before slab
// assignment. Other allocations use per-size lifetime bins in byte space.

/// A bucket groups dynamic allocs that share the same runtime byte size.
/// Within a bucket, each "bin" holds allocs with non-overlapping lifetimes
/// that can share a single offset at runtime.
///
/// Phase 4 (`packDynamicAllocs`) populates the structural fields:
///   `staticFactor`, `dynOperands`, and `bins`.
///
/// Phase 5 (`emitBucketSize`) populates the SSA-value fields:
///   `byteSizeValue` (= staticFactor * product(dynOperands), inserted at
///                    the builder's current position), and
///   `alignedSize`   (= alignUp(byteSizeValue, alignment), or the same
///                    SSA value when staticFactor is already aligned).
///
/// Structural fields are populated during planning; SSA size values are
/// populated during emission after their dynamic operands are available.
struct DynBucket {
  /// Element bytes times the product of static dims of this bucket's
  /// MemRefType. Multiplying by `dynOperands` yields the runtime byte
  /// size; rounded up to alignment when not already a multiple.
  int64_t staticFactor;
  /// SSA values for the dynamic dimensions, in declaration order. All
  /// allocs in the bucket share the same dyn operands by construction.
  SmallVector<Value, 2> dynOperands;
  /// Bins of non-overlapping allocs sharing one runtime offset.
  SmallVector<SmallVector<AllocInfo *>> bins;

  /// Populated by `emitBucketSize` at Phase 5 emission time. Null until
  /// then.
  Value byteSizeValue;
  Value alignedSize;
};

/// A group whose offsets and span are byte coefficients of one runtime factor
/// `F = product(dynOperands)`. Emitted offsets are
/// `slabBase + unitOffset * F`; the footprint is `spanUnits * F`.
struct DynGroup {
  SmallVector<Value, 2> dynOperands;
  SmallVector<std::pair<AllocInfo *, int64_t>> assignments;
  int64_t spanUnits = 0;
};

/// Dynamic groups assigned to shared slabs, plus grouped-mode small buckets.
struct DynPacking {
  SmallVector<DynGroup> groups;
  SmallVector<DynBucket> smallBuckets;
  /// Each slab lists group indices whose member lifetimes are pairwise
  /// disjoint. Its runtime width is the maximum group footprint.
  SmallVector<SmallVector<unsigned>> slabs;
  bool empty() const { return groups.empty() && smallBuckets.empty(); }
};

/// Build dynamic groups and assign groups with disjoint member lifetimes to
/// shared slabs.
static DynPacking packDynamicAllocs(MutableArrayRef<AllocInfo> dynamics,
                                    int64_t alignment, bool lifetimeOnly) {
  // staticFactor (elem bytes * product of static dims) + dynOperands per alloc.
  auto computeKey = [](AllocInfo &info) {
    MemRefType type = info.allocOp.getType();
    auto dynSizes = info.allocOp.getDynamicSizes();
    int64_t staticFactor = staticFactorBytes(type);
    SmallVector<Value, 2> dynOperands;
    unsigned dynIdx = 0;
    for (int64_t dim : type.getShape())
      if (ShapedType::isDynamic(dim))
        dynOperands.push_back(dynSizes[dynIdx++]);
    return std::make_pair(staticFactor, dynOperands);
  };

  DynPacking result;
  DenseMap<const AllocInfo *, int64_t> staticFactorOf;

  // Collect allocations by SSA-identical ordered dynamic-size operands.
  struct FactorClass {
    SmallVector<Value, 2> dynOperands;
    SmallVector<AllocInfo *> allocs;
  };
  SmallVector<FactorClass> factorClasses;
  auto findFactorClass = [&](ArrayRef<Value> ops) -> FactorClass & {
    for (FactorClass &factorClass : factorClasses)
      if (ArrayRef<Value>(factorClass.dynOperands) == ops)
        return factorClass;
    factorClasses.push_back(
        {SmallVector<Value, 2>(ops.begin(), ops.end()), {}});
    return factorClasses.back();
  };

  // Grouped-mode small allocations use per-key first-fit lifetime bins.
  auto findOrCreateBucket = [&](int64_t sf,
                                ArrayRef<Value> ops) -> DynBucket & {
    for (auto &b : result.smallBuckets)
      if (b.staticFactor == sf && ArrayRef<Value>(b.dynOperands) == ops)
        return b;
    DynBucket b;
    b.staticFactor = sf;
    b.dynOperands.assign(ops.begin(), ops.end());
    result.smallBuckets.push_back(std::move(b));
    return result.smallBuckets.back();
  };
  auto binPack = [](DynBucket &bucket, AllocInfo *info) {
    for (auto &bin : bucket.bins) {
      bool conflicts = false;
      for (AllocInfo *e : bin)
        if (lifetimesOverlap(*info, *e)) {
          conflicts = true;
          break;
        }
      if (!conflicts) {
        bin.push_back(info);
        return;
      }
    }
    bucket.bins.push_back({info});
  };

  for (AllocInfo &info : dynamics) {
    auto [sf, ops] = computeKey(info);
    staticFactorOf[&info] = sf;
    // Lifetime-only packs every dynamic alloc (aligned or not) through the
    // slab assignment below. Grouped mode keeps
    // non-alignment-multiple allocs in byte-space buckets.
    if (lifetimeOnly || sf % alignment == 0)
      findFactorClass(ops).allocs.push_back(&info);
    else
      binPack(findOrCreateBucket(sf, ops), &info);
  }

  if (lifetimeOnly) {
    for (FactorClass &factorClass : factorClasses)
      for (AllocInfo *a : factorClass.allocs) {
        DynGroup g;
        g.dynOperands = factorClass.dynOperands;
        g.assignments.push_back({a, /*unitOffset=*/0});
        g.spanUnits = staticFactorOf.lookup(a);
        result.groups.push_back(std::move(g));
      }
    // Runtime factors are symbolic, so the static coefficient is only a
    // deterministic compile-time proxy for footprint.
    llvm::stable_sort(result.groups, [](const DynGroup &a, const DynGroup &b) {
      return a.spanUnits > b.spanUnits;
    });
  } else {
    for (FactorClass &factorClass : factorClasses) {
      llvm::stable_sort(factorClass.allocs, [&](AllocInfo *a, AllocInfo *b) {
        return staticFactorOf.lookup(a) > staticFactorOf.lookup(b);
      });
      DynGroup g;
      g.dynOperands = std::move(factorClass.dynOperands);
      g.assignments = packGreedyBestFit(
          factorClass.allocs,
          [&](const AllocInfo *i) { return staticFactorOf.lookup(i); },
          alignment, g.spanUnits);
      result.groups.push_back(std::move(g));
    }
  }

  // Assign each group to the first slab whose existing groups have no
  // overlapping member lifetimes.
  auto groupsDisjoint = [](const DynGroup &a, const DynGroup &b) {
    return llvm::none_of(a.assignments, [&](const auto &ea) {
      return llvm::any_of(b.assignments, [&](const auto &eb) {
        return lifetimesOverlap(*ea.first, *eb.first);
      });
    });
  };
  for (auto [gi, group] : llvm::enumerate(result.groups)) {
    auto *slab = llvm::find_if(result.slabs, [&](ArrayRef<unsigned> members) {
      return llvm::all_of(members, [&](unsigned other) {
        return groupsDisjoint(group, result.groups[other]);
      });
    });
    if (slab == result.slabs.end())
      result.slabs.push_back({static_cast<unsigned>(gi)});
    else
      slab->push_back(static_cast<unsigned>(gi));
  }

  return result;
}

/// Emit the SSA values describing a bucket's runtime byte size at the
/// builder's current insertion point. Populates `bucket.byteSizeValue`
/// and `bucket.alignedSize`.
///
/// Before:
/// ```mlir
/// // builder at some point dominated by all bucket.dynOperands
/// ```
/// After (general case):
/// ```mlir
/// %static = arith.constant <staticFactor> : index
/// %byte   = arith.muli %static, %dyn0 : index
/// %byte   = arith.muli %byte,   %dyn1 : index    // for each dyn operand
/// // alignedSize = alignUp(%byte, alignment), unless staticFactor is
/// // already a multiple of alignment — then alignedSize == byteSizeValue.
/// ```
static void emitBucketSize(OpBuilder &builder, Location loc, DynBucket &bucket,
                           int64_t alignment) {
  Value byteSize =
      arith::ConstantIndexOp::create(builder, loc, bucket.staticFactor);
  for (Value dynDim : bucket.dynOperands)
    byteSize = builder.createOrFold<arith::MulIOp>(loc, byteSize, dynDim);
  bucket.byteSizeValue = byteSize;
  // When staticFactor is a multiple of alignment, the byte size
  // (staticFactor * dynDim0 * dynDim1 * ...) is guaranteed to already
  // be a multiple of alignment regardless of the dynamic dimensions, so
  // alignUp would be a semantic no-op. Skip it explicitly to avoid
  // emitting the divui + muli + addi triple it would otherwise produce.
  if (bucket.staticFactor % alignment == 0)
    bucket.alignedSize = byteSize;
  else
    bucket.alignedSize = emitAlignUp(builder, loc, byteSize, alignment);
}

//===----------------------------------------------------------------------===//
// Pass entry point
//===----------------------------------------------------------------------===//

struct PoolAllocsPass : public impl::PoolAllocsPassBase<PoolAllocsPass> {
  using PoolAllocsPassBase::PoolAllocsPassBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, memref::MemRefDialect>();
    arith::registerBufferViewFlowOpInterfaceExternalModels(registry);
  }

  void runOnOperation() override;
};

void PoolAllocsPass::runOnOperation() {
  func::FuncOp funcOp = getOperation();

  if (alignment <= 0 || (alignment & (alignment - 1)) != 0) {
    funcOp.emitError("hip-pool-allocs: alignment must be a positive power of 2"
                     " (got ")
        << alignment << ")";
    return signalPassFailure();
  }

  if (funcOp.empty())
    return;

  // TODO: Generalize to multi-block functions using MLIR's Liveness analysis
  // instead of sequential op indices.
  if (!funcOp.getBody().hasOneBlock()) {
    funcOp.emitError("hip-pool-allocs requires single-block functions; "
                     "liveness analysis uses sequential op indices that do "
                     "not generalize to control flow");
    return signalPassFailure();
  }

  Block &block = funcOp.getBody().front();

  // ----- Phase 1: liveness analysis ------------------------------------

  BufferViewFlowAnalysis aliasAnalysis(funcOp);

  DenseMap<Operation *, unsigned> opIndex;
  unsigned idx = 0;
  for (Operation &op : block)
    opIndex[&op] = idx++;
  unsigned blockSize = idx;

  SmallVector<AllocInfo> allInfos;
  for (Operation &op : block) {
    auto allocOp = dyn_cast<memref::AllocOp>(op);
    if (!allocOp)
      continue;
    Value result = allocOp.getResult();
    if (result.use_empty())
      continue;
    AllocInfo info;
    info.allocOp = allocOp;
    info.defIndex = opIndex[&op];
    info.lastUseIndex = findLastAliasedUseIndex(result, aliasAnalysis, block,
                                                opIndex, blockSize);
    info.staticByteSize = getStaticByteSize(allocOp.getType());
    LLVM_DEBUG(llvm::dbgs() << "  alloc " << allocOp << " [" << info.defIndex
                            << ", " << info.lastUseIndex << "] "
                            << info.staticByteSize << " bytes\n");
    allInfos.push_back(info);
  }

  // Bail only when there is nothing to pool. A SINGLE surviving alloc must
  // still be pooled: it lowers to hip.alloc -> hip_device_malloc, which has no
  // runtime definition (the pipeline assumes every transient is either pooled
  // or written through to an out-param). The canonical single-alloc trigger is
  // a one-op graph whose op needs a destination temp it can't write through,
  // e.g. a lone rank-3 Conv (the collapse_shape before the return blocks
  // write-through). Pooling a single alloc is cheap (pool_size == that alloc's
  // size) and keeps it on the RuntimeState-managed pool instead of an
  // undefined per-call malloc.
  if (allInfos.empty()) {
    // Still emit zeroed pool metadata so downstream consumers
    // (GenerateInterface) see the attributes regardless of input shape — a
    // missing attribute would crash the metadata reader, while a zeroed one
    // is a well-defined "no pool".
    ModuleOp moduleOp = funcOp->getParentOfType<ModuleOp>();
    OpBuilder zeroBuilder(funcOp.getContext());
    moduleOp->setAttr("hipdnn.pool_size", zeroBuilder.getI64IntegerAttr(0));
    moduleOp->setAttr("hipdnn.buffer_count", zeroBuilder.getI64IntegerAttr(0));
    moduleOp->setAttr("hipdnn.buffer_offsets",
                      zeroBuilder.getArrayAttr(SmallVector<Attribute>{}));
    return;
  }

  // Validate function signature once: hip.context arg 0 is required for
  // every domain's hip.get_pool emission below.
  if (funcOp.getNumArguments() == 0 ||
      !isa<hip::ContextType>(funcOp.getArgument(0).getType())) {
    funcOp.emitError("function missing !hip.context as arg 0 — "
                     "run hip-add-context-arg before hip-pool-allocs");
    return signalPassFailure();
  }

  // ----- Phase 1.5: partition allocs into dominance domains ------------

  SmallVector<Domain> domains = partitionByDominanceDomain(allInfos, block);
  NumDomains += domains.size();

  // The domain count is unbounded — the runtime grows its per-domain pool
  // arrays on demand — so a high count is correct, just suspicious. Emit a
  // non-fatal remark (compilation continues) pointing at the likely missing
  // pipeline pre-condition, rather than failing the pass.
  if (domains.size() > kDomainCountAdvisoryThreshold) {
    funcOp.emitRemark("hip-pool-allocs: dominance partition produced ")
        << domains.size() << " domains (advisory threshold "
        << kDomainCountAdvisoryThreshold
        << "); this usually means the earlier --hip-hoist-alloc-size-arith "
           "pass did not run, or canonicalization left unhoistable size "
           "arithmetic in place. Compilation continues.";
  }

  LLVM_DEBUG({
    llvm::dbgs() << "Domains: " << domains.size() << "\n";
    for (auto [i, domain] : llvm::enumerate(domains))
      llvm::dbgs() << "  domain " << i << ": " << domain.allocs.size()
                   << " allocs\n";
  });

  // Position-in-allInfos lookup, used to write per-alloc metadata into
  // parallel vectors keyed on textual order. Built once before any erase.
  DenseMap<Operation *, unsigned> allocToPos;
  for (auto [i, info] : llvm::enumerate(allInfos))
    allocToPos[info.allocOp.getOperation()] = static_cast<unsigned>(i);

  // Per-alloc results, indexed by allInfos position. `bufferOffsets` is
  // -1 for dynamic-offset allocs (legacy semantics) and a non-negative
  // byte offset for constant-offset allocs. `bufferDomains` records which
  // pool each alloc consumes.
  SmallVector<int64_t> bufferOffsets(allInfos.size(), -1);
  SmallVector<unsigned> bufferDomains(allInfos.size(), 0);
  // Runtime slots are independent of the dominance domains that determine
  // where sizes become available. Slot 0 keeps the legacy static layout.
  const auto poolSlots = planPoolSlots(domains);
  SmallVector<int64_t> poolStaticSizes;

  // ----- Phases 2..5 (per domain) --------------------------------------

  Location loc = funcOp.getLoc();
  OpBuilder builder(funcOp.getContext());
  int64_t align = alignment;
  Value ctx = funcOp.getArgument(0);
  auto poolType =
      MemRefType::get({ShapedType::kDynamic}, builder.getIntegerType(8));

  for (auto [domainId, domain] : llvm::enumerate(domains)) {
    // Phase 2: split this domain's allocs into static / dynamic.
    SmallVector<AllocInfo> statics, dynamics;
    for (AllocInfo *info : domain.allocs) {
      if (info->staticByteSize > 0)
        statics.push_back(*info);
      else
        dynamics.push_back(*info);
    }
    llvm::sort(statics, [](const AllocInfo &a, const AllocInfo &b) {
      return a.staticByteSize > b.staticByteSize;
    });

    // Phase 3: pack statics within this domain.
    auto staticAssignments = packStaticAllocs(statics, align);
    NumStaticPacked += staticAssignments.size();

    int64_t staticPoolSize = 0;
    for (auto &[info, offset] : staticAssignments) {
      int64_t end = offset + llvm::alignTo(info->staticByteSize, align);
      staticPoolSize = std::max(staticPoolSize, end);
    }

    // Phase 4: pack dynamic allocations within this domain.
    auto dynPacking = packDynamicAllocs(dynamics, align, lifetimeOnly);
    NumDynSlabs += dynPacking.slabs.size();
    NumSmallBuckets += dynPacking.smallBuckets.size();
    bool hasDynamic = !dynPacking.empty();
    // F = product(dynOperands) per group; reused by pool-size and offset
    // arithmetic.
    SmallVector<Value> groupFactors(dynPacking.groups.size());

    // Compare each part of the packed footprint with peak concurrent load, a
    // lower bound for any contiguous packing. The difference is overhead
    // relative to that bound; zero means the bound is attained.
    //
    // Dynamic coefficients are comparable only when all groups share one
    // runtime factor and each effective slab-width coefficient is
    // alignment-multiple. The analysis always updates statistics; remarks are
    // optional and do not affect generated IR.
    {
      SmallVector<const AllocInfo *> members;
      members.reserve(statics.size());
      for (const AllocInfo &s : statics)
        members.push_back(&s);
      int64_t staticLb = maxConcurrentLoad(members, [&](const AllocInfo *i) {
        return llvm::alignTo(i->staticByteSize, align);
      });
      int64_t staticFrag = staticPoolSize - staticLb;
      NumStaticFragBytes += staticFrag;

      ArrayRef<DynGroup> groups = dynPacking.groups;
      bool singleF = llvm::all_of(groups, [&](const DynGroup &g) {
        return ArrayRef<Value>(g.dynOperands) ==
               ArrayRef<Value>(groups.front().dynOperands);
      });
      int64_t dynPoolUnits = 0;
      bool slabCoefficientsAligned = true;
      for (ArrayRef<unsigned> slab : dynPacking.slabs) {
        int64_t width = 0;
        for (unsigned gi : slab)
          width = std::max(width, groups[gi].spanUnits);
        dynPoolUnits += width;
        slabCoefficientsAligned &= width % align == 0;
      }
      bool coefficientComparable = singleF && slabCoefficientsAligned;
      members.clear();
      for (const DynGroup &g : groups)
        for (const auto &[info, unitOffset] : g.assignments)
          members.push_back(info);
      int64_t dynLbUnits = maxConcurrentLoad(members, [](const AllocInfo *i) {
        memref::AllocOp op = i->allocOp; // copy handle to drop constness
        return staticFactorBytes(op.getType());
      });
      int64_t dynFrag = coefficientComparable ? dynPoolUnits - dynLbUnits : 0;
      if (!groups.empty()) {
        if (coefficientComparable) {
          NumDynFragUnits += dynFrag;
          ++NumDynFragComparableDomains;
        } else {
          ++NumDynFragUnavailableDomains;
        }
      }

      int64_t smallBins = 0, smallMinBins = 0;
      for (const DynBucket &bucket : dynPacking.smallBuckets) {
        members.clear();
        for (const auto &bin : bucket.bins)
          members.append(bin.begin(), bin.end());
        smallBins += static_cast<int64_t>(bucket.bins.size());
        smallMinBins += maxConcurrentLoad(
            members, [](const AllocInfo *) { return int64_t{1}; });
      }
      NumSmallBins += smallBins;
      NumSmallBucketExcessBins += smallBins - smallMinBins;

      if (emitFragmentationReport) {
        InFlightDiagnostic remark = funcOp.emitRemark();
        remark << "hip-pool-allocs fragmentation: domain " << domainId
               << ": static " << staticPoolSize << "/" << staticLb << " B ("
               << staticFrag << " frag); ";
        if (coefficientComparable)
          remark << "dyn-pool " << dynPoolUnits << "/" << dynLbUnits
                 << " units (" << dynFrag << " frag); ";
        else if (!singleF)
          remark
              << "dyn-pool coefficient unavailable (mixed runtime factors); ";
        else
          remark << "dyn-pool coefficient unavailable (runtime alignment); ";
        remark << "small-buckets " << smallBins << "/" << smallMinBins
               << " bins (" << (smallBins - smallMinBins) << " excess)";
      }
    }

    const unsigned poolId = poolSlots[domainId];
    const bool reusePool = poolId < poolStaticSizes.size();
    if (!reusePool)
      poolStaticSizes.push_back(0);
    poolStaticSizes[poolId] = std::max(poolStaticSizes[poolId], staticPoolSize);

    if (!hasDynamic && staticPoolSize == 0)
      continue;

    // Phase 5: emit size arithmetic, the pool, offsets, and views. Every
    // emitted value is constrained to dominate this domain's allocations.
    SmallVector<Operation *> domainAllocOps;
    domainAllocOps.reserve(domain.allocs.size());
    for (AllocInfo *info : domain.allocs)
      domainAllocOps.push_back(info->allocOp.getOperation());

    // Select the latest insertion point after all dynamic operand definitions
    // and before every allocation in this domain.
    auto seekSizeInsertionPoint = [&](ArrayRef<Value> dynOperands) -> bool {
      SmallVector<Operation *> requiredAfter;
      for (Value dynOp : dynOperands)
        if (auto *def = dynOp.getDefiningOp())
          if (def->getBlock() == &block)
            requiredAfter.push_back(def);
      auto ip =
          findLatestLegalInsertionPoint(block, requiredAfter, domainAllocOps);
      if (!ip) {
        funcOp.emitError(
            "hip-pool-allocs: cannot place dynamic size arithmetic at a legal "
            "point in the block (a dyn-operand def is at-or-after the earliest "
            "pooled alloc in its domain)");
        return false;
      }
      builder.setInsertionPoint(&block, *ip);
      return true;
    };

    // Emit each group's F = product(dynOperands).
    for (auto [gi, group] : llvm::enumerate(dynPacking.groups)) {
      if (!seekSizeInsertionPoint(group.dynOperands))
        return signalPassFailure();
      Value f = arith::ConstantIndexOp::create(builder, loc, 1);
      for (Value d : group.dynOperands)
        f = builder.createOrFold<arith::MulIOp>(loc, f, d);
      groupFactors[gi] = f;
    }

    // Emit each small bucket's aligned byte size.
    for (auto &bucket : dynPacking.smallBuckets) {
      if (!seekSizeInsertionPoint(bucket.dynOperands))
        return signalPassFailure();
      emitBucketSize(builder, loc, bucket, align);
    }

    // Pool acquisition follows every emitted size prerequisite and precedes
    // every allocation in this domain.
    {
      SmallVector<Operation *> requiredAfter;
      for (Value f : groupFactors)
        if (f)
          if (auto *def = f.getDefiningOp())
            if (def->getBlock() == &block)
              requiredAfter.push_back(def);
      for (auto &bucket : dynPacking.smallBuckets) {
        Value v =
            bucket.alignedSize ? bucket.alignedSize : bucket.byteSizeValue;
        if (!v)
          continue;
        if (auto *def = v.getDefiningOp())
          if (def->getBlock() == &block)
            requiredAfter.push_back(def);
      }
      auto ip =
          findLatestLegalInsertionPoint(block, requiredAfter, domainAllocOps);
      if (!ip) {
        funcOp.emitError(
            "hip-pool-allocs: cannot place hip.get_pool at a legal point "
            "(some dynamic size arithmetic is at-or-after an alloc in its "
            "domain)");
        return signalPassFailure();
      }
      builder.setInsertionPoint(&block, *ip);
    }

    // Per-group footprint = spanUnits * F; per-slab width = max of member
    // footprints (lifetime-disjoint groups share a slab). Emitted before
    // hip.get_pool so they dominate every alloc, and reused for the per-alloc
    // offsets below.
    SmallVector<Value> groupFootprints(dynPacking.groups.size());
    for (auto [gi, group] : llvm::enumerate(dynPacking.groups)) {
      Value spanVal =
          arith::ConstantIndexOp::create(builder, loc, group.spanUnits);
      groupFootprints[gi] =
          builder.createOrFold<arith::MulIOp>(loc, groupFactors[gi], spanVal);
    }
    SmallVector<Value> slabWidths(dynPacking.slabs.size());
    for (auto [si, slab] : llvm::enumerate(dynPacking.slabs)) {
      Value width = groupFootprints[slab[0]];
      int64_t maxSpanUnits = dynPacking.groups[slab[0]].spanUnits;
      bool commonFactor = llvm::all_of(slab, [&](unsigned gi) {
        return ArrayRef<Value>(dynPacking.groups[gi].dynOperands) ==
               ArrayRef<Value>(dynPacking.groups[slab[0]].dynOperands);
      });
      bool hasUnalignedSpan = maxSpanUnits % align != 0;
      for (unsigned gi : llvm::drop_begin(slab)) {
        width = builder.createOrFold<arith::MaxUIOp>(loc, width,
                                                     groupFootprints[gi]);
        maxSpanUnits = std::max(maxSpanUnits, dynPacking.groups[gi].spanUnits);
        hasUnalignedSpan |= dynPacking.groups[gi].spanUnits % align != 0;
      }
      // With a common runtime factor, the effective coefficient is the maximum
      // span. With mixed factors, any unaligned member may determine the width.
      bool needAlign =
          commonFactor ? maxSpanUnits % align != 0 : hasUnalignedSpan;
      if (needAlign)
        width = emitAlignUp(builder, loc, width, align);
      slabWidths[si] = width;
    }

    // Pool size = staticPoolSize
    //           + sum_slabs(max member footprint)
    //           + sum_smallBuckets(alignedSize * numBins).
    Value poolSize =
        arith::ConstantIndexOp::create(builder, loc, staticPoolSize);
    for (Value w : slabWidths)
      poolSize = builder.createOrFold<arith::AddIOp>(loc, poolSize, w);
    for (auto &bucket : dynPacking.smallBuckets) {
      Value numBinsVal = arith::ConstantIndexOp::create(
          builder, loc, static_cast<int64_t>(bucket.bins.size()));
      Value contribution = builder.createOrFold<arith::MulIOp>(
          loc, bucket.alignedSize, numBinsVal);
      poolSize =
          builder.createOrFold<arith::AddIOp>(loc, poolSize, contribution);
    }

    // Size operands can be ready while the old slot is still live. Delay the
    // acquisition itself until the first allocation covered by the proof.
    if (reusePool)
      builder.setInsertionPoint(domainAllocOps.front());
    Value pool = hip::GetPoolOp::create(builder, loc, poolType, ctx, poolSize,
                                        builder.getI64IntegerAttr(poolId));

    // Per-alloc offsets in this domain's pool. Static offsets are emitted
    // as constants right after the pool; dynamic offsets walk the buckets
    // with `currentBase` advancing past each so distinct buckets never
    // alias within this pool.
    DenseMap<Operation *, Value> allocToOffset;
    for (auto &[info, offset] : staticAssignments) {
      Value offsetVal = arith::ConstantIndexOp::create(builder, loc, offset);
      allocToOffset[info->allocOp.getOperation()] = offsetVal;
    }
    if (hasDynamic) {
      Value currentBase =
          arith::ConstantIndexOp::create(builder, loc, staticPoolSize);
      // Groups in a slab share its base. Within a group, each allocation starts
      // at base + unitOffset * F.
      for (auto [si, slab] : llvm::enumerate(dynPacking.slabs)) {
        for (unsigned gi : slab) {
          Value f = groupFactors[gi];
          for (auto &[info, unitOffset] : dynPacking.groups[gi].assignments) {
            Value off = currentBase;
            if (unitOffset != 0) {
              Value uo =
                  arith::ConstantIndexOp::create(builder, loc, unitOffset);
              Value scaled = builder.createOrFold<arith::MulIOp>(loc, f, uo);
              off =
                  builder.createOrFold<arith::AddIOp>(loc, currentBase, scaled);
            }
            allocToOffset[info->allocOp.getOperation()] = off;
          }
        }
        currentBase = builder.createOrFold<arith::AddIOp>(loc, currentBase,
                                                          slabWidths[si]);
      }
      // Small buckets: bin offset = currentBase + binIdx * alignedSize.
      for (auto &bucket : dynPacking.smallBuckets) {
        for (auto [binIdx, bin] : llvm::enumerate(bucket.bins)) {
          Value binIdxVal = arith::ConstantIndexOp::create(
              builder, loc, static_cast<int64_t>(binIdx));
          Value binContrib = builder.createOrFold<arith::MulIOp>(
              loc, bucket.alignedSize, binIdxVal);
          Value binOffset =
              builder.createOrFold<arith::AddIOp>(loc, currentBase, binContrib);
          for (AllocInfo *info : bin)
            allocToOffset[info->allocOp.getOperation()] = binOffset;
        }
        Value numBinsVal = arith::ConstantIndexOp::create(
            builder, loc, static_cast<int64_t>(bucket.bins.size()));
        Value bucketTotal = builder.createOrFold<arith::MulIOp>(
            loc, bucket.alignedSize, numBinsVal);
        currentBase =
            builder.createOrFold<arith::AddIOp>(loc, currentBase, bucketTotal);
      }
    }

    LLVM_DEBUG(llvm::dbgs()
               << "  Pool[" << poolId << "]: static=" << staticPoolSize
               << " bytes, " << dynPacking.groups.size() << " dynamic groups, "
               << dynPacking.slabs.size() << " slabs, "
               << dynPacking.smallBuckets.size() << " small buckets, "
               << domain.allocs.size() << " allocs\n");

    // Replace this domain's allocs with views into THIS domain's pool.
    // Metadata (offset + domain id) is recorded BEFORE erasing the alloc
    // so the Operation* key into `allocToPos` stays valid.
    for (AllocInfo *info : domain.allocs) {
      auto it = allocToOffset.find(info->allocOp.getOperation());
      if (it == allocToOffset.end())
        continue;
      Value offset = it->second;

      auto posIt = allocToPos.find(info->allocOp.getOperation());
      assert(posIt != allocToPos.end() && "alloc missing from allocToPos");
      unsigned pos = posIt->second;
      bufferDomains[pos] = poolId;
      if (auto constOp = offset.getDefiningOp<arith::ConstantIndexOp>())
        bufferOffsets[pos] = constOp.value();
      else
        bufferOffsets[pos] = -1;

      builder.setInsertionPoint(info->allocOp);
      MemRefType viewType = info->allocOp.getType();
      auto dynSizes = info->allocOp.getDynamicSizes();
      auto view =
          memref::ViewOp::create(builder, info->allocOp.getLoc(), viewType,
                                 pool, offset, SmallVector<Value>(dynSizes));
      info->allocOp.replaceAllUsesWith(view.getResult());
      info->allocOp.erase();
      ++NumAllocsPooled;
    }
  }

  // Erase deallocs that now target views — the pool is owned by the
  // runtime state (not this function), so no pool dealloc is inserted.
  SmallVector<memref::DeallocOp> orphanedDeallocs;
  funcOp.walk([&](memref::DeallocOp op) {
    if (op.getMemref().getDefiningOp<memref::ViewOp>())
      orphanedDeallocs.push_back(op);
  });
  for (auto op : orphanedDeallocs)
    op.erase();

  // ----- Module metadata for GenerateInterface -------------------------
  //
  // Layout:
  //
  //   Always emitted (legacy contract — single-domain models are
  //   bit-identical to pre-multi-domain output):
  //     hipdnn.pool_size      = i64           // domain 0's static prefix
  //     hipdnn.buffer_count   = i64           // total pooled allocs
  //     hipdnn.buffer_offsets = array<i64>    // -1 for dynamic offsets
  //
  //   Emitted only when domain_count > 1 (informational/code-generation
  //   metadata; runtime domain selection is carried by each lowered
  //   hip.get_pool call's domain_id and size operands):
  //     hipdnn.domain_count   = i64
  //     hipdnn.pool_sizes     = array<i64>    // max static prefix per slot
  //     hipdnn.buffer_domains = array<i64>    // per-buffer runtime slot
  ModuleOp moduleOp = funcOp->getParentOfType<ModuleOp>();
  MLIRContext *mlirCtx = funcOp.getContext();
  int64_t legacyPoolSize = poolStaticSizes.empty() ? 0 : poolStaticSizes[0];
  moduleOp->setAttr("hipdnn.pool_size",
                    builder.getI64IntegerAttr(legacyPoolSize));
  moduleOp->setAttr("hipdnn.buffer_count",
                    builder.getI64IntegerAttr((int64_t)allInfos.size()));
  SmallVector<Attribute> offsetAttrs;
  for (int64_t off : bufferOffsets)
    offsetAttrs.push_back(builder.getI64IntegerAttr(off));
  moduleOp->setAttr("hipdnn.buffer_offsets",
                    ArrayAttr::get(mlirCtx, offsetAttrs));

  if (poolStaticSizes.size() > 1) {
    moduleOp->setAttr("hipdnn.domain_count",
                      builder.getI64IntegerAttr(
                          static_cast<int64_t>(poolStaticSizes.size())));
    SmallVector<Attribute> poolSizeAttrs;
    for (int64_t s : poolStaticSizes)
      poolSizeAttrs.push_back(builder.getI64IntegerAttr(s));
    moduleOp->setAttr("hipdnn.pool_sizes",
                      ArrayAttr::get(mlirCtx, poolSizeAttrs));
    SmallVector<Attribute> domainAttrs;
    for (unsigned d : bufferDomains)
      domainAttrs.push_back(builder.getI64IntegerAttr(static_cast<int64_t>(d)));
    moduleOp->setAttr("hipdnn.buffer_domains",
                      ArrayAttr::get(mlirCtx, domainAttrs));
  }
}

} // namespace
} // namespace hip
} // namespace mlir
