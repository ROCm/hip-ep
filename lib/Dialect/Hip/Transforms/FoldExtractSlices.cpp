/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- FoldExtractSlices.cpp - Resolve extract_slice through insert_slice -===//
//
// A tensor assembled from parts and read back in parts
//
//   %t0 = tensor.insert_slice %a into %e [0, 0]  [2, 8]  [1, 1]
//   %t1 = tensor.insert_slice %b into %t0[0, 8]  [2, 16] [1, 1]
//   %t2 = tensor.insert_slice %c into %t1[0, 24] [2, 8]  [1, 1]
//   %s  = tensor.extract_slice %t2[0, 8] [2, 16] [1, 1]
//   ... use of %s ...
//
// reads %b through a copy of all three parts. The upstream folder resolves an
// extract_slice only against the insert_slice that produced its source, and
// only when both name the same slice: here it would resolve a read of %c, the
// last part inserted, and no other. This pass walks the whole chain:
//
//   ... use of %b ...
//
// A slice that lies inside what one insert_slice wrote is read from the value
// that was inserted, and a slice that insert_slice did not touch is read from
// the tensor it wrote into. The walk ends in the value the slice reads
// (above), or in a smaller slice of it:
//
//   %s = tensor.extract_slice %t2[0, 12] [2, 4] [1, 1]
// becomes
//   %s = tensor.extract_slice %b[0, 4] [2, 4] [1, 1]
//
// The producers the rewrite leaves without a reader are erased with it, so the
// passes that follow do not see a dead chain as a reader of the parts.
//
// Only static, unit-stride, rank-preserving slices are resolved, and a slice
// that reads from more than one part is left as it is.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"

#define DEBUG_TYPE "hip-fold-extract-slices"

STATISTIC(NumSlicesResolved,
          "Number of tensor.extract_slice ops resolved through a "
          "tensor.insert_slice chain");

namespace mlir::hip {

#define GEN_PASS_DEF_FOLDEXTRACTSLICESPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// True when every offset and size of the slice is a compile-time constant
/// and every stride is 1.
static bool isStaticUnitStrideSlice(ArrayRef<int64_t> offsets,
                                    ArrayRef<int64_t> sizes,
                                    ArrayRef<int64_t> strides) {
  return llvm::none_of(offsets, ShapedType::isDynamic) &&
         llvm::none_of(sizes, ShapedType::isDynamic) &&
         llvm::all_of(strides, [](int64_t stride) { return stride == 1; });
}

/// Walks the insert_slice chain that produced `tensor` to the value the slice
/// [`offsets`, `offsets` + `sizes`) of it reads, and rebases `offsets` onto
/// that value. Stops at the first producer it cannot see through, which may
/// be `tensor` itself.
static Value resolveThroughInserts(Value tensor,
                                   SmallVectorImpl<int64_t> &offsets,
                                   ArrayRef<int64_t> sizes) {
  // Every step moves to an operand of the current producer, so the walk
  // terminates.
  while (auto insert = tensor.getDefiningOp<tensor::InsertSliceOp>()) {
    ArrayRef<int64_t> written = insert.getStaticOffsets();
    ArrayRef<int64_t> extents = insert.getStaticSizes();
    if (insert.getSourceType().getRank() != insert.getDestType().getRank() ||
        !isStaticUnitStrideSlice(written, extents, insert.getStaticStrides()))
      break;
    bool inside = true;
    bool disjoint = false;
    for (size_t i = 0; i < offsets.size(); ++i) {
      int64_t begin = offsets[i];
      int64_t end = begin + sizes[i];
      int64_t writtenEnd = written[i] + extents[i];
      if (begin < written[i] || end > writtenEnd)
        inside = false;
      if (end <= written[i] || begin >= writtenEnd)
        disjoint = true;
    }
    if (inside) {
      for (size_t i = 0; i < offsets.size(); ++i)
        offsets[i] -= written[i];
      tensor = insert.getSource();
    } else if (disjoint) {
      tensor = insert.getDest();
    } else {
      // The slice reads some elements this insert_slice wrote and some it
      // did not.
      break;
    }
  }
  return tensor;
}

/// Erases the producer of `value` when nothing reads it, and every producer
/// that erasing it leaves without uses. Code that was already dead is left
/// for the canonicalizer.
static void eraseDeadProducers(Value value, RewriterBase &rewriter) {
  llvm::SetVector<Operation *> worklist;
  if (Operation *def = value.getDefiningOp())
    worklist.insert(def);
  while (!worklist.empty()) {
    Operation *cur = worklist.pop_back_val();
    if (!isOpTriviallyDead(cur))
      continue;
    for (Value operand : cur->getOperands())
      if (Operation *def = operand.getDefiningOp())
        worklist.insert(def);
    rewriter.eraseOp(cur);
  }
}

/// Replaces `slice` by the value it reads, or by a slice of that value. Returns
/// false, leaving the IR unchanged, when the chain does not resolve it.
static bool resolveSlice(tensor::ExtractSliceOp slice, RewriterBase &rewriter) {
  RankedTensorType sliceType = slice.getType();
  ArrayRef<int64_t> sizes = slice.getStaticSizes();
  if (slice.getSourceType().getRank() != sliceType.getRank() ||
      !isStaticUnitStrideSlice(slice.getStaticOffsets(), sizes,
                               slice.getStaticStrides()))
    return false;
  // An empty slice reads nothing, so there is no part to read it from.
  if (llvm::is_contained(sizes, 0))
    return false;

  SmallVector<int64_t> offsets(slice.getStaticOffsets());
  Value chain = slice.getSource();
  Value read = resolveThroughInserts(chain, offsets, sizes);
  if (read == chain)
    return false;

  bool readsAll =
      read.getType() == sliceType &&
      llvm::all_of(offsets, [](int64_t offset) { return offset == 0; });
  if (readsAll) {
    rewriter.replaceOp(slice, read);
  } else {
    MLIRContext *context = slice.getContext();
    rewriter.setInsertionPoint(slice);
    rewriter.replaceOpWithNewOp<tensor::ExtractSliceOp>(
        slice, sliceType, read, getAsIndexOpFoldResult(context, offsets),
        getAsIndexOpFoldResult(context, sizes), slice.getMixedStrides());
  }

  eraseDeadProducers(chain, rewriter);
  return true;
}

struct FoldExtractSlicesPass final
    : public impl::FoldExtractSlicesPassBase<FoldExtractSlicesPass> {
  using Base::Base;
  void runOnOperation() override;
};

/// Records every operation the rewriter erases.
struct ErasedOps : public RewriterBase::Listener {
  llvm::SmallPtrSet<Operation *, 16> ops;
  void notifyOperationErased(Operation *op) override { ops.insert(op); }
};

void FoldExtractSlicesPass::runOnOperation() {
  SmallVector<tensor::ExtractSliceOp> slices;
  getOperation().walk([&](tensor::ExtractSliceOp op) { slices.push_back(op); });

  // The walk follows the block layout, not dominance, so a slice still in the
  // list may be a producer that resolving an earlier one erased.
  ErasedOps erased;
  IRRewriter rewriter(&getContext(), &erased);
  for (tensor::ExtractSliceOp slice : slices)
    if (!erased.ops.contains(slice) && resolveSlice(slice, rewriter))
      ++NumSlicesResolved;
}

} // namespace
} // namespace mlir::hip
