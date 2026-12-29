/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Collapse two Transposes separated by a reshape into one.
//
// A reshape (tensor.expand_shape or tensor.collapse_shape) between two
// Transposes hides the chain from FoldTransposeChain, which only sees adjacent
// pairs. When the reshape only splits or merges whole dimensions of the
// permuted tensor, it can be moved to the other side of one of the Transposes,
// the Transposes become adjacent, and they compose into one:
//
//   %t = hip.transpose(%x) perm = [0, 3, 1, 2]        // [1,H,W,C] -> [1,C,H,W]
//   %e = tensor.expand_shape %t [[0],[1],[2,3],[4,5]] // [1,C,h,4,w,4]
//   %y = hip.transpose(%e) perm = [0, 3, 5, 1, 2, 4]  // [1,4,4,C,h,w]
//
// becomes
//
//   %e = tensor.expand_shape %x [[0],[1,2],[3,4],[5]] // [1,h,4,w,4,C]
//   %y = hip.transpose(%e) perm = [0, 2, 4, 5, 1, 3]  // [1,4,4,C,h,w]
//
// The reshape moves in one of two directions:
//
//   * Up, onto the input of the first Transpose. A split of a permuted
//     dimension splits the input dimension it came from the same way, so an
//     expand_shape always moves. A merge only moves when the merged dimensions
//     are adjacent and in order in the first Transpose's input as well.
//   * Down, onto the result of the second Transpose. This is the mirror image:
//     a merge always moves; a split only moves when the second Transpose keeps
//     the split dimensions adjacent and in order.
//
// Up is tried first. Either way two Transposes become one (or none, when the
// composition is the identity), so the rewrite cannot cycle with the other
// Transpose patterns, which never add a Transpose either.
//
// Guards: tensor form, static shapes, both Transposes on the same context, the
// first Transpose and the reshape read only by the next op of the chain (else
// the intermediate stays and the rewrite adds a Transpose), and at most eight
// dimensions in the new Transpose (the HIP transpose limit). Every guard is
// checked before the IR is touched.
//===----------------------------------------------------------------------===//

#include "HipTransposeUtilsInternal.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::hip;

namespace {

using hip::detail::getPermutation;
using hip::detail::permutesIntoResultType;

constexpr int64_t kMaxTransposeRank = 8;

/// `perm` reads "result dim i is input dim perm[i]".
SmallVector<int64_t> invert(ArrayRef<int64_t> perm) {
  SmallVector<int64_t> inverse(perm.size());
  for (auto [i, dim] : llvm::enumerate(perm))
    inverse[dim] = i;
  return inverse;
}

bool isIdentity(ArrayRef<int64_t> perm) {
  return llvm::all_of(llvm::enumerate(perm), [](auto entry) {
    return entry.value() == static_cast<int64_t>(entry.index());
  });
}

/// `T(T(x, first), second)` == `T(x, first[second[i]])`.
SmallVector<int64_t> compose(ArrayRef<int64_t> first,
                             ArrayRef<int64_t> second) {
  return llvm::map_to_vector(second, [&](int64_t i) { return first[i]; });
}

/// A permutation of coarse dimensions whose result dimensions are split
/// (`resultGroups[i]` lists the fine result dimensions of coarse result dim i)
/// is the same data movement as a permutation of the fine dimensions. Returns
/// that fine permutation; `inputGroups[d]` receives the fine input dimensions
/// of coarse input dim d. Always succeeds: a split dimension moves as a block.
SmallVector<int64_t>
splitPermutation(ArrayRef<int64_t> perm,
                 ArrayRef<ReassociationIndices> resultGroups,
                 SmallVectorImpl<ReassociationIndices> &inputGroups) {
  SmallVector<int64_t> inverse = invert(perm);
  inputGroups.assign(perm.size(), {});
  int64_t next = 0;
  for (auto [dim, resultDim] : llvm::enumerate(inverse)) {
    int64_t size = resultGroups[resultDim].size();
    inputGroups[dim] = llvm::to_vector(llvm::seq<int64_t>(next, next + size));
    next += size;
  }
  SmallVector<int64_t> fine(next);
  for (auto [resultDim, dim] : llvm::enumerate(perm))
    for (auto [k, fineResultDim] : llvm::enumerate(resultGroups[resultDim]))
      fine[fineResultDim] = inputGroups[dim][k];
  return fine;
}

/// The converse: a permutation of fine dimensions whose result dimensions are
/// merged (`resultGroups[j]` lists the fine result dimensions of merged dim j)
/// is a permutation of the merged dimensions only when each group reads a run
/// of consecutive input dimensions in order. Then returns the coarse
/// permutation and the matching `inputGroups`; otherwise fails.
std::optional<SmallVector<int64_t>>
mergePermutation(ArrayRef<int64_t> perm,
                 ArrayRef<ReassociationIndices> resultGroups,
                 SmallVectorImpl<ReassociationIndices> &inputGroups) {
  for (const ReassociationIndices &group : resultGroups) {
    if (group.empty())
      return std::nullopt;
    for (auto [k, fineResultDim] : llvm::enumerate(group))
      if (perm[fineResultDim] != perm[group.front()] + static_cast<int64_t>(k))
        return std::nullopt;
  }
  // The runs partition the input dimensions; number them in input order.
  SmallVector<int64_t> order =
      llvm::to_vector(llvm::seq<int64_t>(0, resultGroups.size()));
  llvm::sort(order, [&](int64_t a, int64_t b) {
    return perm[resultGroups[a].front()] < perm[resultGroups[b].front()];
  });
  SmallVector<int64_t> coarse(resultGroups.size());
  inputGroups.assign(resultGroups.size(), {});
  for (auto [rank, group] : llvm::enumerate(order)) {
    coarse[group] = rank;
    int64_t start = perm[resultGroups[group].front()];
    inputGroups[rank] = llvm::to_vector(
        llvm::seq<int64_t>(start, start + resultGroups[group].size()));
  }
  return coarse;
}

bool hasStaticShape(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.hasStaticShape() && type.getRank() > 0;
}

RankedTensorType permutedType(RankedTensorType source, ArrayRef<int64_t> perm) {
  SmallVector<int64_t> shape = llvm::map_to_vector(
      perm, [&](int64_t dim) { return source.getDimSize(dim); });
  return RankedTensorType::get(shape, source.getElementType());
}

/// The reshape between the Transposes, as fine/coarse groups.
struct Reshape {
  Operation *op = nullptr;
  bool splits = false; // expand_shape: source coarse, result fine.
  SmallVector<ReassociationIndices> groups; // indexed by coarse dimension.
};

std::optional<Reshape> matchReshape(Value value) {
  Reshape reshape;
  if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>()) {
    reshape.op = expand;
    reshape.splits = true;
    reshape.groups = expand.getReassociationIndices();
  } else if (auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>()) {
    reshape.op = collapse;
    reshape.groups = collapse.getReassociationIndices();
  } else {
    return std::nullopt;
  }
  return reshape;
}

/// `T(reshape(T(x, p1)), p2)` -> `T(reshape'(x), p)` or `reshape'(T(x, p))`.
struct FoldTransposeReshapeTranspose : public OpRewritePattern<TransposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TransposeOp second,
                                PatternRewriter &rewriter) const override {
    if (second->getNumResults() != 1)
      return rewriter.notifyMatchFailure(second, "not in tensor form");

    std::optional<Reshape> reshape = matchReshape(second.getInput());
    if (!reshape)
      return rewriter.notifyMatchFailure(second, "input is not a reshape");
    Value reshaped = reshape->op->getResult(0);
    Value between = reshape->op->getOperand(0);
    auto first = between.getDefiningOp<TransposeOp>();
    if (!first || first->getNumResults() != 1 ||
        first->getResult(0) != between || first.getCtx() != second.getCtx())
      return rewriter.notifyMatchFailure(
          second, "reshape does not read a transpose on the same context");
    if (!between.hasOneUse() || !reshaped.hasOneUse())
      return rewriter.notifyMatchFailure(second,
                                         "intermediate has other readers");

    Value source = first.getInput();
    Value result = second->getResult(0);
    if (!hasStaticShape(source) || !hasStaticShape(between) ||
        !hasStaticShape(reshaped) || !hasStaticShape(result))
      return rewriter.notifyMatchFailure(second, "dynamic or rank-0 shapes");

    SmallVector<int64_t> firstPerm, secondPerm;
    if (!getPermutation(first, firstPerm) ||
        !getPermutation(second, secondPerm))
      return rewriter.notifyMatchFailure(second, "unreadable permutations");
    // Both permutations must describe their types, or the composed one would
    // be built from shapes that are not the tensors'.
    if (!permutesIntoResultType(source, between, firstPerm) ||
        !permutesIntoResultType(reshaped, result, secondPerm))
      return rewriter.notifyMatchFailure(
          second, "a permutation disagrees with its result type");

    auto sourceType = cast<RankedTensorType>(source.getType());
    auto reshapedType = cast<RankedTensorType>(reshaped.getType());
    auto resultType = cast<RankedTensorType>(result.getType());
    Location loc = second.getLoc();

    // Up: reshape the source, then one Transpose into `second`'s destination.
    SmallVector<ReassociationIndices> sourceGroups;
    std::optional<SmallVector<int64_t>> firstMoved;
    if (reshape->splits)
      firstMoved = splitPermutation(firstPerm, reshape->groups, sourceGroups);
    else
      firstMoved = mergePermutation(firstPerm, reshape->groups, sourceGroups);
    if (firstMoved) {
      SmallVector<int64_t> perm = compose(*firstMoved, secondPerm);
      // The reshaped source permutes into the reshaped intermediate.
      SmallVector<int64_t> shape(perm.size());
      for (auto [i, dim] : llvm::enumerate(*firstMoved))
        shape[dim] = reshapedType.getDimSize(i);
      auto newSourceType =
          RankedTensorType::get(shape, sourceType.getElementType());
      if (static_cast<int64_t>(perm.size()) <= kMaxTransposeRank &&
          permutedType(newSourceType, perm) == resultType) {
        Value newSource;
        if (reshape->splits)
          newSource = tensor::ExpandShapeOp::create(
              rewriter, loc, newSourceType, source, sourceGroups);
        else
          newSource = tensor::CollapseShapeOp::create(
              rewriter, loc, newSourceType, source, sourceGroups);
        if (isIdentity(perm))
          rewriter.replaceOp(second, newSource);
        else
          rewriter.replaceOpWithNewOp<TransposeOp>(
              second, second->getResultTypes(), second.getCtx(), newSource,
              second.getOutput(), rewriter.getI64ArrayAttr(perm));
        return success();
      }
    }

    // Down: one Transpose of the source, then reshape into the result. The
    // groups now sit on `second`'s input, so work on the inverse permutation,
    // whose result side that is.
    SmallVector<ReassociationIndices> resultGroups;
    std::optional<SmallVector<int64_t>> secondMovedInverse;
    if (reshape->splits)
      secondMovedInverse =
          mergePermutation(invert(secondPerm), reshape->groups, resultGroups);
    else
      secondMovedInverse =
          splitPermutation(invert(secondPerm), reshape->groups, resultGroups);
    if (!secondMovedInverse)
      return rewriter.notifyMatchFailure(
          second, "reshape regroups dimensions that a transpose separates");
    SmallVector<int64_t> perm = compose(firstPerm, invert(*secondMovedInverse));
    if (static_cast<int64_t>(perm.size()) > kMaxTransposeRank)
      return rewriter.notifyMatchFailure(second, "more than eight dimensions");
    auto movedType = permutedType(sourceType, perm);
    // The moved reshape must turn the new Transpose's result into `second`'s:
    // each group of fine dimensions multiplies out to its coarse dimension.
    bool resultIsFine = reshape->splits;
    auto fineType = resultIsFine ? resultType : movedType;
    auto coarseType = resultIsFine ? movedType : resultType;
    if (static_cast<int64_t>(resultGroups.size()) != coarseType.getRank())
      return rewriter.notifyMatchFailure(second, "regrouped ranks disagree");
    for (auto [coarseDim, group] : llvm::enumerate(resultGroups)) {
      int64_t size = 1;
      for (int64_t dim : group)
        size *= fineType.getDimSize(dim);
      if (size != coarseType.getDimSize(coarseDim))
        return rewriter.notifyMatchFailure(second, "regrouped sizes disagree");
    }

    Value moved = source;
    if (!isIdentity(perm)) {
      Value init = tensor::EmptyOp::create(rewriter, loc, movedType.getShape(),
                                           movedType.getElementType());
      moved = TransposeOp::create(rewriter, loc, TypeRange{movedType},
                                  second.getCtx(), source, init,
                                  rewriter.getI64ArrayAttr(perm))
                  ->getResult(0);
    }
    if (reshape->splits)
      rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(second, resultType,
                                                         moved, resultGroups);
    else
      rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(second, resultType,
                                                           moved, resultGroups);
    return success();
  }
};

} // namespace

void hip::detail::populateTransposeReshapePatterns(
    RewritePatternSet &patterns) {
  patterns.add<FoldTransposeReshapeTranspose>(patterns.getContext());
}
