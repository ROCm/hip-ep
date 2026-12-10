/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Rewrites a concat of slices of one tensor as a view of that tensor, so a
// transpose that reads the concat can compose with it.
//
// Concat lowering builds a stack with a tensor.insert_slice chain: each piece
// is a unit-expanded chunk of one source tensor along one axis, and the pieces
// are inserted at consecutive indices along a new unit dimension. The stack is
// then the source with its chunk axis split into {count, chunk}, permuted so
// that count sits at the stack dimension. The rewrite replaces the insert chain
// with
//
//   expand_shape(source) -> hip.transpose(splitPerm)
//
// which is the same value. When that stack is read by a hip.transpose, the two
// transposes are adjacent and the existing TransposeOp canonicalization
// (FoldTransposeChain) composes them into one transpose of the split source.
// The slices, expansions and inserts are then dead.
//
// Before (count = 2, chunk = 3, stack dim = 2, source axis = 1, source
// %y : tensor<1x6x4x5xf32>, pieces are [1,3,4,5] expanded to [1,3,1,4,5]):
//   %p0 = tensor.extract_slice %y[0, 0, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
//   %e0 = tensor.expand_shape %p0 [[0], [1], [2, 3], [4]]
//   %p1 = tensor.extract_slice %y[0, 3, 0, 0] [1, 3, 4, 5] [1, 1, 1, 1]
//   %e1 = tensor.expand_shape %p1 [[0], [1], [2, 3], [4]]
//   %s0 = tensor.insert_slice %e0 into %empty[0, 0, 0, 0, 0] ...
//   %s1 = tensor.insert_slice %e1 into %s0[0, 0, 1, 0, 0] ...
//   %t  = hip.transpose(%ctx) ins(%s1) {perm = [0, 3, 4, 2, 1]}
//
// After the pass and the TransposeOp canonicalization:
//   %x = tensor.expand_shape %y [[0], [1, 2], [3], [4]]
//          : tensor<1x6x4x5xf32> into tensor<1x2x3x4x5xf32>
//   %t = hip.transpose(%ctx) ins(%x) {perm = [0, 3, 4, 1, 2]}
//
// The rewrite is valid only when every piece reads the same source, the pieces
// tile its chunk axis in order, every piece has the same unit-expanded shape,
// and the insert chain has no readers besides the next link. The stack may be
// read by any single user except as that user's destination (outs). A
// hip.transpose user composes with the new transpose through the
// canonicalization above; for other users the chain's per-piece copies become
// one transpose.

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_FOLDSLICESTACKTRANSPOSEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

// Highest rank the transpose runtime accepts (kTransposeMaxRank in
// lib/Runtime/Kernels/hip/transpose_kernel.hip).
constexpr int64_t kMaxTransposeRank = 8;

// The stack built by an insert_slice chain.
struct SliceStack {
  Value source;      // The tensor every piece is a chunk of.
  int64_t axis = 0;  // Axis of `source` that is cut into chunks.
  int64_t chunk = 0; // Extent of one chunk along `axis`.
  int64_t stackDim =
      0;             // Position of the stack dimension in the stacked tensor.
  int64_t count = 0; // Number of pieces.
};

// Static values of an offset, size or stride list, or nullopt if any is
// dynamic.
std::optional<SmallVector<int64_t>> staticValues(ArrayRef<int64_t> values) {
  SmallVector<int64_t> result(values.begin(), values.end());
  for (int64_t v : result)
    if (ShapedType::isDynamic(v))
      return std::nullopt;
  return result;
}

// Matches an insert_slice chain that builds `stacked` from a single source.
std::optional<SliceStack> matchSliceStack(Value stacked) {
  auto stackedType = dyn_cast<RankedTensorType>(stacked.getType());
  if (!stackedType || !stackedType.hasStaticShape() || !stacked.hasOneUse())
    return std::nullopt;

  SmallVector<tensor::InsertSliceOp> chain;
  Value cur = stacked;
  while (auto insert = cur.getDefiningOp<tensor::InsertSliceOp>()) {
    if (cur != stacked && !cur.hasOneUse())
      return std::nullopt;
    chain.push_back(insert);
    cur = insert.getDest();
  }
  if (chain.size() < 2 || !cur.getDefiningOp<tensor::EmptyOp>())
    return std::nullopt;

  const int64_t count = static_cast<int64_t>(chain.size());
  const int64_t rank = stackedType.getRank();
  ArrayRef<int64_t> stackedDims = stackedType.getShape();

  // Every piece has the stacked shape except at one dimension, which has
  // extent 1 in the piece and `count` in the stack. That dimension is the stack
  // dimension.
  auto pieceSizes = staticValues(chain.front().getStaticSizes());
  if (!pieceSizes)
    return std::nullopt;
  std::optional<int64_t> stackDim;
  for (int64_t d : llvm::seq<int64_t>(rank)) {
    if ((*pieceSizes)[d] == stackedDims[d])
      continue;
    if (stackDim)
      return std::nullopt;
    stackDim = d;
  }
  if (!stackDim || (*pieceSizes)[*stackDim] != 1 ||
      stackedDims[*stackDim] != count)
    return std::nullopt;

  // Index each piece by its offset along the stack dimension. The offsets must
  // be 0..count-1, each used once, with no other offsets and unit strides.
  SmallVector<tensor::InsertSliceOp> byIndex(count);
  for (tensor::InsertSliceOp insert : chain) {
    auto offsets = staticValues(insert.getStaticOffsets());
    auto sizes = staticValues(insert.getStaticSizes());
    auto strides = staticValues(insert.getStaticStrides());
    if (!offsets || !sizes || !strides || *sizes != *pieceSizes)
      return std::nullopt;
    if (!llvm::all_of(*strides, [](int64_t s) { return s == 1; }))
      return std::nullopt;
    for (int64_t d : llvm::seq<int64_t>(rank))
      if (d != *stackDim && (*offsets)[d] != 0)
        return std::nullopt;
    int64_t index = (*offsets)[*stackDim];
    if (index < 0 || index >= count || byIndex[index])
      return std::nullopt;
    byIndex[index] = insert;
  }

  // Each piece is a unit-expanded slice of the same source, and the slices
  // tile the source's chunk axis in piece order.
  std::optional<SliceStack> stack;
  for (int64_t index : llvm::seq<int64_t>(count)) {
    tensor::InsertSliceOp insert = byIndex[index];
    auto expand = insert.getSource().getDefiningOp<tensor::ExpandShapeOp>();
    if (!expand || !expand.getResult().hasOneUse())
      return std::nullopt;
    auto pieceType = cast<RankedTensorType>(expand.getResult().getType());
    if (ArrayRef<int64_t>(*pieceSizes) != pieceType.getShape())
      return std::nullopt;

    auto srcType = dyn_cast<RankedTensorType>(expand.getSrc().getType());
    if (!srcType || !srcType.hasStaticShape())
      return std::nullopt;
    SmallVector<int64_t> unitless(pieceType.getShape());
    unitless.erase(unitless.begin() + *stackDim);
    if (srcType.getShape() != ArrayRef<int64_t>(unitless))
      return std::nullopt;

    auto extract = expand.getSrc().getDefiningOp<tensor::ExtractSliceOp>();
    if (!extract || !extract.getResult().hasOneUse())
      return std::nullopt;
    Value source = extract.getSource();
    auto sourceType = dyn_cast<RankedTensorType>(source.getType());
    if (!sourceType || !sourceType.hasStaticShape() ||
        sourceType.getRank() != rank - 1)
      return std::nullopt;
    if (stack && stack->source != source)
      return std::nullopt;

    auto offsets = staticValues(extract.getStaticOffsets());
    auto sizes = staticValues(extract.getStaticSizes());
    auto strides = staticValues(extract.getStaticStrides());
    if (!offsets || !sizes || !strides)
      return std::nullopt;
    if (!llvm::all_of(*strides, [](int64_t s) { return s == 1; }))
      return std::nullopt;

    // The chunk axis is the one dimension the extract does not cover fully.
    std::optional<int64_t> axis;
    for (int64_t d : llvm::seq<int64_t>(rank - 1)) {
      if ((*sizes)[d] == sourceType.getDimSize(d))
        continue;
      if (axis)
        return std::nullopt;
      axis = d;
    }
    if (!axis)
      return std::nullopt;
    const int64_t chunk = (*sizes)[*axis];
    for (int64_t d : llvm::seq<int64_t>(rank - 1)) {
      int64_t expected = d == *axis ? index * chunk : 0;
      if ((*offsets)[d] != expected)
        return std::nullopt;
    }
    if (sourceType.getDimSize(*axis) != count * chunk)
      return std::nullopt;

    if (!stack) {
      stack = SliceStack{source, *axis, chunk, *stackDim, count};
    } else if (stack->axis != *axis || stack->chunk != chunk) {
      return std::nullopt;
    }
  }

  // The stacked tensor must be exactly the source with its chunk axis replaced
  // by `chunk` and the stack dimension inserted, so the rewrite reproduces it.
  ArrayRef<int64_t> sourceDims =
      cast<RankedTensorType>(stack->source.getType()).getShape();
  SmallVector<int64_t> expectedStacked;
  for (int64_t p : llvm::seq<int64_t>(rank)) {
    if (p == *stackDim) {
      expectedStacked.push_back(count);
      continue;
    }
    int64_t j = p < *stackDim ? p : p - 1;
    expectedStacked.push_back(j == stack->axis ? stack->chunk : sourceDims[j]);
  }
  if (ArrayRef<int64_t>(expectedStacked) != stackedDims)
    return std::nullopt;

  return stack;
}

// Replaces a concat-as-insert-chain with a view of its source followed by one
// hip.transpose, placed at the stack's user.
struct FoldSliceStackConcat : public OpRewritePattern<tensor::InsertSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::InsertSliceOp op,
                                PatternRewriter &rewriter) const override {
    auto stackedType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!stackedType || !stackedType.hasStaticShape() ||
        !op.getResult().hasOneUse())
      return rewriter.notifyMatchFailure(op, "expected a single-use stack");
    // The new transpose must be one the runtime lowers and runs correctly. The
    // transpose runtime accepts rank 1..8 (kTransposeMaxRank), and its
    // generated call discards the status, so an out-of-range transpose would
    // leave the output unwritten. It also has copy kernels only for 8, 16, 32
    // and 64-bit elements. The insert chain handles both cases, so keep it.
    if (stackedType.getRank() > kMaxTransposeRank)
      return rewriter.notifyMatchFailure(
          op, "stack rank exceeds the transpose runtime's limit");
    Type elemType = stackedType.getElementType();
    if (!elemType.isIntOrFloat() ||
        !llvm::is_contained({8, 16, 32, 64}, elemType.getIntOrFloatBitWidth()))
      return rewriter.notifyMatchFailure(
          op, "element type has no transpose copy kernel");

    // As a destination (outs) the stack only provides its user's result buffer;
    // replacing it with a transposed value would drop that buffer.
    OpOperand &use = *op.getResult().use_begin();
    Operation *user = use.getOwner();
    if (auto dps = dyn_cast<DestinationStyleOpInterface>(user);
        dps && dps.isDpsInit(&use))
      return rewriter.notifyMatchFailure(
          op, "stack is the destination of its user");
    // The replacement runs where the user is. In another block, such as a loop
    // body, that can run more often than the stack was built, so the single
    // stack copy would become a transpose per iteration. Keep the chain then.
    if (user->getBlock() != op->getBlock())
      return rewriter.notifyMatchFailure(op,
                                         "stack is used in a different block");

    std::optional<SliceStack> stack = matchSliceStack(op.getResult());
    if (!stack)
      return rewriter.notifyMatchFailure(
          op, "input is not a stack of slices of one tensor");

    // A hip.transpose user already names the context its transpose runs in.
    // Otherwise the transpose needs the function's context argument, which
    // dominates every operation in the function.
    Value ctx;
    if (auto consumer = dyn_cast<TransposeOp>(user)) {
      ctx = consumer.getCtx();
    } else {
      auto funcOp = op->getParentOfType<func::FuncOp>();
      if (!funcOp || funcOp.getNumArguments() == 0 ||
          !isa<ContextType>(funcOp.getArgument(0).getType()))
        return rewriter.notifyMatchFailure(
            op, "no context available for the transpose");
      ctx = funcOp.getArgument(0);
    }

    // Stacked dimension p is split dimension splitIndex(p) of the source after
    // the chunk axis is split into {count, chunk} with count first.
    const int64_t axis = stack->axis;
    const int64_t stackDim = stack->stackDim;
    auto splitIndex = [&](int64_t p) -> int64_t {
      if (p == stackDim)
        return axis;
      int64_t j = p < stackDim ? p : p - 1;
      if (j < axis)
        return j;
      if (j == axis)
        return axis + 1;
      return j + 1;
    };
    SmallVector<int64_t> perm;
    for (int64_t p : llvm::seq<int64_t>(stackedType.getRank()))
      perm.push_back(splitIndex(p));

    auto sourceType = cast<RankedTensorType>(stack->source.getType());
    SmallVector<int64_t> splitShape;
    SmallVector<ReassociationIndices> reassociation;
    for (int64_t j : llvm::seq<int64_t>(sourceType.getRank())) {
      int64_t first = static_cast<int64_t>(splitShape.size());
      if (j == axis) {
        reassociation.push_back({first, first + 1});
        splitShape.push_back(stack->count);
        splitShape.push_back(stack->chunk);
      } else {
        reassociation.push_back({first});
        splitShape.push_back(sourceType.getDimSize(j));
      }
    }

    Location loc = op.getLoc();
    auto splitType =
        RankedTensorType::get(splitShape, sourceType.getElementType());
    // Insert before the user, not the stack: a transpose context may be defined
    // between the inserts and the user, and the user is the only place that is
    // guaranteed to dominate both the context and the source.
    rewriter.setInsertionPoint(user);
    Value split = rewriter.create<tensor::ExpandShapeOp>(
        loc, splitType, stack->source, reassociation);
    Value init = rewriter.create<tensor::EmptyOp>(loc, stackedType.getShape(),
                                                  stackedType.getElementType());
    Value moved =
        rewriter
            .create<TransposeOp>(loc, TypeRange{stackedType}, ctx, split, init,
                                 rewriter.getI64ArrayAttr(perm))
            ->getResult(0);
    rewriter.replaceOp(op, moved);
    return success();
  }
};

struct FoldSliceStackTransposePass
    : public impl::FoldSliceStackTransposePassBase<
          FoldSliceStackTransposePass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldSliceStackConcat>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
