/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- UseOutputAllocator.cpp - returned allocs -> hip.alloc_output -------===//
//
// Turns each graph-output `memref.alloc` into a `hip.alloc_output`. A graph
// output is a buffer that func.return hands back -- either the alloc directly,
// or the alloc after it goes through view ops like `memref.cast`,
// `memref.collapse_shape`, `memref.expand_shape`, or `memref.subview` (any
// number of them, in any order). `hip.alloc_output` gets its buffer from the
// EP's output allocator, so the EP owns and frees it. Allocs that are NOT
// returned are left alone and get freed / pooled later like normal temporaries.
//
// For each matching alloc the rewrite:
//   - sets `out_idx` to its position in func.return (the graph output index),
//   - reuses the alloc's dynamic-size operands unchanged,
//   - deletes any `memref.dealloc` of it (the EP frees it, not us),
//   - leaves the view ops in place -- only the alloc op itself changes,
//   - when the output is returned through a rank-changing view (collapse_shape
//     or expand_shape), stamps `hipdnn.abi_shape` / `hipdnn.abi_groups` so the
//     HIP->LLVM lowering issues the output-allocator callback at the returned
//     graph rank rather than the internal compute rank (see
//     stampAbiReshapeAttrs).
//
// How outputs are found. Rather than listing every view op by hand, the pass
// asks `BufferViewFlowAnalysis` one question per alloc: does any value derived
// from the alloc (through any chain of view ops) show up in func.return? That
// covers every case with no per-op special-casing -- a direct return, a single
// `memref.cast`, or a reshaped output such as a rank-4 conv result collapsed to
// rank-2 before the return.
//
// Only public (graph-entry) functions are rewritten. Private helper functions
// may also take a `!hip.context` arg and return allocs, but those buffers stay
// inside the DLL and are not EP outputs --
// rewriting them would hand out an `out_idx` that clashes with the real
// outputs. Functions whose arg 0 is not `!hip.context` are skipped too (no
// runtime handle to pass to the new op). A pass-through output (a returned
// value that comes from a block argument or a view of an input, not from an
// alloc) is copied into a fresh `hip.alloc_output`: the EP output allocator
// requires every graph output to be allocated in-graph, and an aliased input
// never calls that callback. The same holds for a view (or a repeat) of
// another output's buffer returned in a different slot, such as
// `return %a, %a` or `return %a, view(%a)`: each slot needs its own
// callback request, so only the lowest slot keeps the alloc itself and the
// others are copied. Likewise, when the callback cannot describe the returned
// shape, the compute buffer stays a plain `memref.alloc` and each returned
// view is copied into a `hip.alloc_output` with the returned shape. A single
// `expand_shape` that splits one dynamic extent into several instead
// allocates the output at the external rank and collapses it for the compute
// (see createExternalRankAllocation). Which allocs are rewritten, and every
// error the rewrite could hit, is decided in one planning step before the IR is
// touched (see OutputPlan), so a failed pass leaves the function unchanged. The
// function signature
// is not touched here -- `convert-hip-to-llvm` builds the `-> i32` entry
// wrapper later.
//
// Before:
//   func.func @main_graph(%ctx: !hip.context, ...) -> memref<?x?xf16> {
//     %out = memref.alloc(%M, %N) : memref<?x?xf16>      // returned output
//     hip.sigmoid(%ctx) ins(%t) outs(%out)
//     return %out : memref<?x?xf16>
//   }
//
// After:
//   func.func @main_graph(%ctx: !hip.context, ...) -> memref<?x?xf16> {
//     %out = hip.alloc_output(%ctx, %M, %N) {out_idx = 0 : i64}
//          : memref<?x?xf16>                            // EP-owned output
//     hip.sigmoid(%ctx) ins(%t) outs(%out)
//     return %out : memref<?x?xf16>
//   }
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/BufferUtils.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/Transforms/BufferViewFlowAnalysis.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#define DEBUG_TYPE "hip-use-output-allocator"

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_USEOUTPUTALLOCATORPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

// Stamp `hipdnn.abi_shape` / `hipdnn.abi_groups` when the graph output is
// returned through a single rank-changing view (collapse_shape or expand_shape,
// optionally wrapped in memref.cast) of the EP-owned buffer.
//
// Collapse (internal rank > return rank): abi_groups[e] = # internal dims
// folded into external dim e (sum = internal rank, len = external rank).
//
// Expand (internal rank < return rank, e.g. DETR logits): abi_groups[i] = #
// external dims expanded from internal dim i (sum = external rank, len =
// internal rank).
//
// Static: empty abi_groups means every external dim is a constant. For a
// memref.reshape of a dynamic allocation, check the element count before
// requesting storage. A trailing cast may hide the static result shape.
//
// When the callback cannot reconstruct the returned shape, planAbiReshape
// reports that as NeedsCopy; the caller then keeps the compute buffer internal
// and phase 3 copies the returned view into an output of the returned shape.
struct AbiReshapePlan {
  enum class Kind {
    None,      // Nothing to stamp; the internal shape is the returned shape.
    Stamp,     // Stamp `shape` / `groups` on the hip.alloc_output.
    NeedsCopy, // The callback cannot describe the returned shape.
  };
  Kind kind = Kind::None;
  SmallVector<int64_t> shape;
  SmallVector<int64_t> groups;

  bool hasStaticABI() const { return kind == Kind::Stamp && groups.empty(); }
};

/// Decide how the output allocator callback learns the returned shape of
/// \p retVal, a view chain rooted at \p root. Pure analysis: it does not touch
/// the IR, so one function answers both "must this output be copied" and
/// "what is stamped".
static AbiReshapePlan planAbiReshape(Value root, Value retVal, int64_t outIdx) {
  AbiReshapePlan plan;
  auto rootType = dyn_cast<MemRefType>(root.getType());
  if (!rootType)
    return plan;

  memref::CollapseShapeOp collapse;
  memref::ExpandShapeOp expand;
  int64_t reshapes = 0;
  bool hasReshape = false;
  bool hasSubview = false;
  // Type of the outermost reshape: a memref.cast above it can hide static
  // extents that the callback still knows.
  MemRefType outerReshapeType;
  Value cur = retVal;
  while (cur != root) {
    Operation *def = cur.getDefiningOp();
    if (!def)
      break;
    if (auto subview = dyn_cast<memref::SubViewOp>(def)) {
      hasSubview = true;
      cur = subview.getSource();
      continue;
    }
    if (isa<memref::ReshapeOp>(def)) {
      hasReshape = true;
      if (!outerReshapeType)
        outerReshapeType = dyn_cast<MemRefType>(cur.getType());
      cur = def->getOperand(0);
      continue;
    }
    if (auto c = dyn_cast<memref::CollapseShapeOp>(def)) {
      collapse = c;
      if (!outerReshapeType)
        outerReshapeType = c.getResultType();
      ++reshapes;
      cur = c.getSrc();
      continue;
    }
    if (auto e = dyn_cast<memref::ExpandShapeOp>(def)) {
      expand = e;
      if (!outerReshapeType)
        outerReshapeType = e.getResultType();
      ++reshapes;
      cur = e.getSrc();
      continue;
    }
    if (auto castOp = dyn_cast<memref::CastOp>(def)) {
      cur = castOp.getSource();
      continue;
    }
    break;
  }
  // A subview can change the offset or the number of elements.
  if (cur != root || hasSubview) {
    if (hasReshape)
      plan.kind = AbiReshapePlan::Kind::NeedsCopy;
    return plan;
  }
  if (!hasReshape && reshapes == 0)
    return plan;

  auto extType = cast<MemRefType>(retVal.getType());
  if (hasReshape || reshapes > 1) {
    // Equal types prove equal runtime shapes only with at most one dynamic
    // extent, which the element count then determines. With several, `?x?`
    // may come back as the same type with the extents swapped.
    if (!hasReshape && rootType.getShape() == outerReshapeType.getShape() &&
        rootType.getNumDynamicDims() <= 1)
      return plan;
    if (!outerReshapeType || !outerReshapeType.hasStaticShape() ||
        outerReshapeType.getRank() == 0 ||
        (!hasReshape && !rootType.hasStaticShape()) ||
        (rootType.hasStaticShape() &&
         rootType.getNumElements() != outerReshapeType.getNumElements())) {
      plan.kind = AbiReshapePlan::Kind::NeedsCopy;
      return plan;
    }
    plan.kind = AbiReshapePlan::Kind::Stamp;
    plan.shape.assign(outerReshapeType.getShape().begin(),
                      outerReshapeType.getShape().end());
    return plan;
  }
  if (extType.getRank() == rootType.getRank())
    return plan;

  if (auto module = root.getDefiningOp()->getParentOfType<ModuleOp>()) {
    auto outputShapes =
        module->getAttrOfType<ArrayAttr>("hipdnn.output_shapes");
    if (outputShapes && outIdx >= 0 &&
        outIdx < static_cast<int64_t>(outputShapes.size())) {
      if (auto metaShape = dyn_cast<DenseI64ArrayAttr>(
              outputShapes[static_cast<unsigned>(outIdx)])) {
        if (static_cast<int64_t>(metaShape.size()) != extType.getRank())
          return plan;
      }
    }
  }

  SmallVector<int64_t> groups;
  if (collapse) {
    int64_t total = 0;
    for (ArrayRef<int64_t> g : collapse.getReassociationIndices()) {
      groups.push_back(static_cast<int64_t>(g.size()));
      total += static_cast<int64_t>(g.size());
    }
    if (total != rootType.getRank() ||
        static_cast<int64_t>(groups.size()) != extType.getRank())
      return plan;
  } else {
    int64_t total = 0;
    for (ArrayRef<int64_t> g : expand.getReassociationIndices()) {
      groups.push_back(static_cast<int64_t>(g.size()));
      total += static_cast<int64_t>(g.size());
    }
    if (total != extType.getRank() ||
        static_cast<int64_t>(groups.size()) != rootType.getRank())
      return plan;
  }

  plan.kind = AbiReshapePlan::Kind::Stamp;
  plan.shape.assign(extType.getShape().begin(), extType.getShape().end());
  plan.groups = std::move(groups);
  return plan;
}

// The callback must never allocate fewer elements than the producer writes.
// Check before allocation using only sizes already available at that point.
static void checkStaticOutputSize(memref::AllocOp alloc,
                                  ArrayRef<int64_t> shape, OpBuilder &builder) {
  Location loc = alloc.getLoc();
  Value count = arith::ConstantIntOp::create(builder, loc, 1, 64);
  Value zero = arith::ConstantIntOp::create(builder, loc, 0, 64);
  Value overflow = zero;
  Value nonNegative = arith::ConstantIntOp::create(builder, loc, 1, 1);
  unsigned dynamicDim = 0;
  for (int64_t dim : alloc.getType().getShape()) {
    Value extent;
    if (ShapedType::isDynamic(dim)) {
      extent =
          arith::IndexCastOp::create(builder, loc, builder.getI64Type(),
                                     alloc.getDynamicSizes()[dynamicDim++]);
      // A zero factor can hide a negative extent in the product.
      Value validDim = arith::CmpIOp::create(
          builder, loc, arith::CmpIPredicate::sge, extent, zero);
      nonNegative = arith::AndIOp::create(builder, loc, nonNegative, validDim);
    } else {
      extent = arith::ConstantIntOp::create(builder, loc, dim, 64);
    }
    auto product = arith::MulUIExtendedOp::create(builder, loc, count, extent);
    count = product.getLow();
    overflow = arith::OrIOp::create(builder, loc, overflow, product.getHigh());
  }
  Value expected = arith::ConstantIntOp::create(
      builder, loc, ShapedType::getNumElements(shape), 64);
  Value equal = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                      count, expected);
  Value fits = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                     overflow, zero);
  Value valid = arith::AndIOp::create(builder, loc, equal, fits);
  valid = arith::AndIOp::create(builder, loc, valid, nonNegative);
  cf::AssertOp::create(builder, loc, valid,
                       "invalid output reshape extent or element count");
}

static void stampAbiReshapeAttrs(AllocOutputOp allocOutput,
                                 const AbiReshapePlan &plan,
                                 OpBuilder &builder) {
  if (plan.kind != AbiReshapePlan::Kind::Stamp)
    return;
  allocOutput->setAttr(kAbiShapeAttrName,
                       builder.getDenseI64ArrayAttr(plan.shape));
  allocOutput->setAttr(kAbiGroupsAttrName,
                       builder.getDenseI64ArrayAttr(plan.groups));
}

/// Return the single rank-increasing expand_shape in the view chain from
/// \p retVal back to \p root. Casts are transparent; any other view shape, or
/// more than one reshape, is deliberately rejected.
static memref::ExpandShapeOp findSingleExpandShape(Value root, Value retVal) {
  memref::ExpandShapeOp expand;
  Value cur = retVal;
  while (cur != root) {
    Operation *def = cur.getDefiningOp();
    if (!def)
      return {};
    if (auto e = dyn_cast<memref::ExpandShapeOp>(def)) {
      if (expand)
        return {};
      expand = e;
      cur = e.getSrc();
      continue;
    }
    if (auto castOp = dyn_cast<memref::CastOp>(def)) {
      cur = castOp.getSource();
      continue;
    }
    return {};
  }
  return expand;
}

/// Whether some reassociation group of \p expand holds more than one dynamic
/// extent of its result.
static bool hasMultiDynamicGroup(memref::ExpandShapeOp expand) {
  auto externalType = expand.getResultType();
  return llvm::any_of(expand.getReassociationIndices(),
                      [&](ArrayRef<int64_t> group) {
                        return llvm::count_if(group, [&](int64_t dim) {
                                 return externalType.isDynamicDim(dim);
                               }) > 1;
                      });
}

/// The output-allocator callback can rebuild a rank-increasing expand when
/// every reassociation group holds at most one dynamic extent. A
/// memref.reshape that splits one runtime extent into several, such as
/// [?x4] viewed as [?x?x4], is not that case: its result sizes are only
/// known at the reshape, so the compute buffer must stay internal and the
/// returned view is copied into a graph-rank output.
static bool expandAbiCoversReturn(memref::AllocOp allocOp, Value retVal) {
  memref::ExpandShapeOp expand =
      findSingleExpandShape(allocOp.getResult(), retVal);
  if (!expand)
    return false;
  auto externalType = expand.getResultType();
  if (externalType.getRank() <= allocOp.getType().getRank())
    return false;
  return !hasMultiDynamicGroup(expand);
}

/// The expand_shape that the external-rank allocation (see
/// createExternalRankAllocation) applies to, or null when the ordinary
/// internal-rank allocation + abi_groups path remains sufficient.
static memref::ExpandShapeOp
findMultiDynExpandForExternalRank(memref::AllocOp allocOp, Value retVal) {
  memref::ExpandShapeOp expand =
      findSingleExpandShape(allocOp.getResult(), retVal);
  if (!expand ||
      expand.getResultType().getRank() <= allocOp.getType().getRank() ||
      !hasMultiDynamicGroup(expand))
    return {};
  return expand;
}

/// Check, without touching the IR, that the external-rank rewrite of \p expand
/// is valid. Run during planning so a failure leaves the function unchanged.
static LogicalResult
validateExternalRankAllocation(memref::AllocOp allocOp,
                               memref::ExpandShapeOp expand,
                               DominanceInfo &dominance) {
  auto internalType = allocOp.getType();
  auto externalType = expand.getResultType();

  ValueRange externalDynamicSizes = expand.getOutputShape();
  if (static_cast<int64_t>(externalDynamicSizes.size()) !=
      externalType.getNumDynamicDims()) {
    allocOp.emitError() << "rank-increasing graph output has "
                        << externalType.getNumDynamicDims()
                        << " dynamic dimensions but expand_shape carries "
                        << externalDynamicSizes.size() << " runtime sizes";
    return failure();
  }
  for (Value size : externalDynamicSizes) {
    if (!dominance.dominates(size, allocOp)) {
      allocOp.emitError()
          << "external graph-output dimension does not dominate allocation";
      return failure();
    }
  }

  auto collapsedType = expand.getSrcType();
  if (collapsedType != internalType &&
      !memref::CastOp::areCastCompatible(collapsedType, internalType)) {
    allocOp.emitError() << "cannot cast collapsed graph-output view from "
                        << collapsedType << " to allocation type "
                        << internalType;
    return failure();
  }
  return success();
}

/// A rank-increasing expand can split one internal dynamic dimension into
/// multiple external dynamic dimensions. The existing abi_groups lowering
/// cannot reconstruct those individual extents from their product. Allocate
/// the graph output at the external rank instead, then collapse it back to the
/// internal compute rank. Both descriptors alias the same contiguous storage:
///
///   alloc_output [B, S, H] -> collapse [B*S, H] -> compute -> expand [B,S,H]
///
/// Applies the rewrite validated by validateExternalRankAllocation; cannot
/// fail.
static Value createExternalRankAllocation(memref::AllocOp allocOp,
                                          memref::ExpandShapeOp expand,
                                          Value ctx, int64_t outIdx,
                                          OpBuilder &builder) {
  auto internalType = allocOp.getType();
  auto externalType = expand.getResultType();
  ValueRange externalDynamicSizes = expand.getOutputShape();
  auto collapsedType = expand.getSrcType();

  builder.setInsertionPoint(allocOp);
  auto allocOutput = AllocOutputOp::create(
      builder, allocOp.getLoc(), externalType, ctx, externalDynamicSizes,
      builder.getI64IntegerAttr(outIdx));
  auto internalView = memref::CollapseShapeOp::create(
      builder, allocOp.getLoc(), collapsedType, allocOutput.getResult(),
      expand.getReassociationIndices());
  Value replacement = internalView.getResult();
  if (collapsedType != internalType)
    replacement = memref::CastOp::create(builder, allocOp.getLoc(),
                                         internalType, replacement);
  assert(replacement.getType() == internalType &&
         "graph-output replacement must match the allocation type");
  return replacement;
}

/// Walk cast / reshape / subview chains back to the buffer they view.
static Value skipViews(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (isa<memref::CastOp, memref::CollapseShapeOp, memref::ExpandShapeOp,
            memref::SubViewOp, memref::ReshapeOp>(def) &&
        def->getNumOperands() >= 1) {
      value = def->getOperand(0);
      continue;
    }
    break;
  }
  return value;
}

/// The buffer the output allocator hands out has the identity layout, even when
/// the returned type carries a layout (for example after a cast).
static MemRefType identityAllocTypeFor(MemRefType returned) {
  return MemRefType::get(returned.getShape(), returned.getElementType(),
                         MemRefLayoutAttrInterface{},
                         returned.getMemorySpace());
}

/// Whether an output-allocator buffer can be returned as \p returned: either
/// it already has the identity layout, or a memref.cast converts to it. A view
/// with static non-identity strides (for example a subview) cannot be.
static LogicalResult checkReturnableFromAllocator(func::ReturnOp returnOp,
                                                  int64_t outIdx) {
  auto returned = dyn_cast<MemRefType>(returnOp.getOperand(outIdx).getType());
  if (!returned)
    return success();
  MemRefType allocType = identityAllocTypeFor(returned);
  if (allocType == returned ||
      memref::CastOp::areCastCompatible(allocType, returned))
    return success();
  return returnOp.emitError()
         << "cannot return output " << outIdx << " of type " << returned
         << " from an identity-layout output allocation";
}

/// Whether the value returned in slot \p outIdx is a view of that slot's own
/// `hip.alloc_output`, so the callback is already requested for it and phase 3
/// leaves it alone.
static bool isRequestedForSlot(Value returned, int64_t outIdx) {
  auto root = skipViews(returned).getDefiningOp<AllocOutputOp>();
  return root && root.getOutIdx() == outIdx;
}

/// How phase 2 treats one graph-output alloc. Decided once, before any rewrite,
/// so the slot pre-check and phase 2 cannot disagree about which slots end up
/// requested from the allocator, and so every failure is reported while the IR
/// is still unchanged.
struct OutputPlan {
  enum class Kind {
    Internal,     // hip.alloc_output at the alloc's own shape.
    ExternalRank, // hip.alloc_output at the external rank + collapse_shape.
    Keep,         // Stays a memref.alloc; phase 3 copies the returned views.
  };
  memref::AllocOp allocOp;
  int64_t outIdx = -1;
  Kind kind = Kind::Internal;
  memref::ExpandShapeOp expand; // ExternalRank only.
  AbiReshapePlan abi;           // Internal only.
};

static FailureOr<OutputPlan> planOutput(memref::AllocOp allocOp, int64_t outIdx,
                                        Value retVal,
                                        DominanceInfo &dominance) {
  OutputPlan plan;
  plan.allocOp = allocOp;
  plan.outIdx = outIdx;
  if (!retVal)
    return plan;

  if (memref::ExpandShapeOp expand =
          findMultiDynExpandForExternalRank(allocOp, retVal)) {
    if (failed(validateExternalRankAllocation(allocOp, expand, dominance)))
      return failure();
    plan.kind = OutputPlan::Kind::ExternalRank;
    plan.expand = expand;
    return plan;
  }

  plan.abi = planAbiReshape(allocOp.getResult(), retVal, outIdx);
  // The callback cannot describe the returned shape, or a rank-increasing view
  // has extents known only at the view: keep the compute buffer internal.
  auto retType = dyn_cast<MemRefType>(retVal.getType());
  if (plan.abi.kind == AbiReshapePlan::Kind::NeedsCopy ||
      (!plan.abi.hasStaticABI() && retType &&
       retType.getRank() > allocOp.getType().getRank() &&
       !expandAbiCoversReturn(allocOp, retVal)))
    plan.kind = OutputPlan::Kind::Keep;
  return plan;
}

/// Copy a returned buffer that is not this slot's `hip.alloc_output` into a new
/// one and return the copy. The source is typically a graph input returned
/// directly or through a view, or a view of another output's buffer (a buffer
/// returned in several slots is requested from the allocator only for its
/// lowest slot). The copy is what makes the output allocator run for this
/// output index.
static LogicalResult materializePassthroughOutput(func::ReturnOp returnOp,
                                                  Value ctx, int64_t outIdx,
                                                  OpBuilder &builder) {
  Value source = returnOp.getOperand(outIdx);
  if (isRequestedForSlot(source, outIdx))
    return success();

  auto sourceType = dyn_cast<MemRefType>(source.getType());
  if (!sourceType)
    return success();

  if (failed(checkReturnableFromAllocator(returnOp, outIdx)))
    return failure();
  MemRefType allocType = identityAllocTypeFor(sourceType);

  builder.setInsertionPoint(returnOp);
  Location loc = returnOp.getLoc();
  SmallVector<Value> dynamicSizes;
  for (int64_t dim = 0; dim < sourceType.getRank(); ++dim)
    if (sourceType.isDynamicDim(dim))
      dynamicSizes.push_back(memref::DimOp::create(builder, loc, source, dim));

  auto allocOutput =
      AllocOutputOp::create(builder, loc, allocType, ctx, dynamicSizes,
                            builder.getI64IntegerAttr(outIdx));
  memref::CopyOp::create(builder, loc, source, allocOutput.getResult());
  Value result = allocOutput.getResult();
  if (allocType != sourceType)
    result = memref::CastOp::create(builder, loc, sourceType, result);
  returnOp.setOperand(outIdx, result);
  return success();
}

struct UseOutputAllocatorPass
    : impl::UseOutputAllocatorPassBase<UseOutputAllocatorPass> {

  void getDependentDialects(DialectRegistry &registry) const override {
    // The pass creates hip.alloc_output (HipDialect). BufferViewFlowAnalysis
    // follows the memref view ops (cast, collapse_shape, expand_shape, subview)
    // through their ViewLikeOpInterface, which MemRefDialect provides.
    // memref.dim materializes an arith.constant for a static dimension index.
    registry.insert<hip::HipDialect, memref::MemRefDialect, arith::ArithDialect,
                    cf::ControlFlowDialect>();
    registerBufferViewFlowModels(registry);
  }

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();

    // Only public (graph-entry) functions own EP outputs. Private helper
    // functions may also carry a !hip.context arg 0 and return memref.allocs,
    // but their outputs are DLL-internal -> skip non-public.
    if (!funcOp.isPublic() || funcOp.empty())
      return;

    // Need !hip.context arg 0 to build hip.alloc_output.
    if (funcOp.getNumArguments() == 0 ||
        !isa<ContextType>(funcOp.getArgument(0).getType()))
      return;
    Value ctx = funcOp.getArgument(0);

    // Build the alias analysis once for the whole function.
    BufferViewFlowAnalysis aliasAnalysis(funcOp);

    // Phase 1 -- classify (analysis only, no IR mutation). For each alloc that
    // is a graph output, record (alloc, out_idx). resolve() gives back the
    // alloc plus every value derived from it through view ops (cast / collapse
    // / expand / subview / ...), so a returned alloc is found even when it was
    // reshaped on the way to the return. getOperandNumber() on a func.return
    // use of any alias IS the graph output index; if the buffer is returned in
    // more than one slot (aliased multi-output), take the first (lowest).
    // Keeping every analysis query here -- before any rewrite -- means the
    // analysis (which caches Value handles) is never read after the IR it
    // describes has been mutated. Walk order is program order, so out_idx
    // values print in order in phase 2.
    SmallVector<std::pair<memref::AllocOp, int64_t>> outputs;
    funcOp.walk([&](memref::AllocOp allocOp) {
      // An alloc inside a loop or branch region runs once per iteration (or
      // only on one path) and reaches the return through region results, so
      // it cannot be the graph output buffer itself. Phase 3 copies the
      // region result into a single hip.alloc_output after the region.
      if (allocOp->getParentRegion() != &funcOp.getBody())
        return;
      int64_t outIdx = -1;
      for (Value aliased : aliasAnalysis.resolve(allocOp.getResult()))
        for (OpOperand &use : aliased.getUses())
          if (isa<func::ReturnOp>(use.getOwner())) {
            int64_t idx = static_cast<int64_t>(use.getOperandNumber());
            if (outIdx < 0 || idx < outIdx)
              outIdx = idx;
          }
      if (outIdx >= 0)
        outputs.emplace_back(allocOp, outIdx);
    });

    // The single func.return of this graph-entry function. Used to recover the
    // returned graph value per output index for the collapse-shape ABI
    // adjustment below.
    func::ReturnOp returnOp;
    funcOp.walk([&](func::ReturnOp r) { returnOp = r; });

    // Plan every output before rewriting anything. This is where all failures
    // that depend on the input IR are reported, so a failed pass leaves the IR
    // unchanged.
    DominanceInfo dominance(funcOp);
    SmallVector<OutputPlan> plans;
    for (auto [allocOp, outIdx] : outputs) {
      Value retVal =
          returnOp && outIdx >= 0 &&
                  outIdx < static_cast<int64_t>(returnOp.getNumOperands())
              ? returnOp.getOperand(outIdx)
              : Value{};
      FailureOr<OutputPlan> plan =
          planOutput(allocOp, outIdx, retVal, dominance);
      if (failed(plan)) {
        signalPassFailure();
        return;
      }
      plans.push_back(std::move(*plan));
    }

    // Reject a slot that phase 3 is certain to copy but cannot return as an
    // allocator buffer. A slot is requested from the allocator, and so not
    // copied, exactly when a plan above rewrites an alloc into a
    // hip.alloc_output for it (or it already is one). A view chain that
    // needs a copy is also copied, but its type is identity-layout or
    // castable, so it cannot fail the check.
    if (returnOp)
      for (int64_t slot = 0;
           slot < static_cast<int64_t>(returnOp.getNumOperands()); ++slot) {
        Value returned = returnOp.getOperand(slot);
        Value root = skipViews(returned);
        bool requested = isRequestedForSlot(returned, slot) ||
                         llvm::any_of(plans, [&](OutputPlan &p) {
                           return p.kind != OutputPlan::Kind::Keep &&
                                  p.outIdx == slot &&
                                  root == p.allocOp.getResult();
                         });
        if (!requested &&
            failed(checkReturnableFromAllocator(returnOp, slot))) {
          signalPassFailure();
          return;
        }
      }

    // Phase 2 -- rewrite (IR mutation only; the analysis is no longer queried
    // and every failure was reported above).
    OpBuilder builder(funcOp.getContext());
    for (OutputPlan &plan : plans) {
      if (plan.kind == OutputPlan::Kind::Keep)
        continue;
      memref::AllocOp allocOp = plan.allocOp;
      int64_t outIdx = plan.outIdx;

      Value replacement;
      AllocOutputOp allocOutput;
      if (plan.kind == OutputPlan::Kind::ExternalRank) {
        replacement = createExternalRankAllocation(allocOp, plan.expand, ctx,
                                                   outIdx, builder);
      } else {
        builder.setInsertionPoint(allocOp);
        if (plan.abi.hasStaticABI() && !allocOp.getType().hasStaticShape())
          checkStaticOutputSize(allocOp, plan.abi.shape, builder);
        allocOutput = AllocOutputOp::create(
            builder, allocOp.getLoc(), allocOp.getType(), ctx,
            allocOp.getDynamicSizes(), builder.getI64IntegerAttr(outIdx));
        replacement = allocOutput.getResult();
      }

      // The EP owns this buffer now, so drop any dealloc of it. A returned
      // buffer normally has none, but remove one if present -- the EP-owned
      // output must never be freed by the graph.
      for (Operation *user : llvm::make_early_inc_range(allocOp->getUsers()))
        if (auto dealloc = dyn_cast<memref::DeallocOp>(user))
          dealloc.erase();

      allocOp.getResult().replaceAllUsesWith(replacement);

      // Keep the compute descriptor internal and report the view shape to ORT.
      if (allocOutput)
        stampAbiReshapeAttrs(allocOutput, plan.abi, builder);

      allocOp.erase();
    }

    // Phase 3 -- pass-through outputs. A returned input (or a view of one)
    // never went through memref.alloc, so phase 2 did not allocate it. Copy it
    // into an EP-owned buffer so the output-allocator callback still runs.
    if (returnOp)
      for (int64_t outIdx = 0;
           outIdx < static_cast<int64_t>(returnOp.getNumOperands()); ++outIdx)
        if (failed(
                materializePassthroughOutput(returnOp, ctx, outIdx, builder))) {
          signalPassFailure();
          return;
        }
  }
};

} // namespace

} // namespace hip
} // namespace mlir
