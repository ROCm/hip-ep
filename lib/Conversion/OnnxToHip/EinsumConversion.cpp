/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"

#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <iterator>

namespace mlir {
namespace hip {
namespace {

// onnx.Einsum -> transpose / reshape / slice + hip.reduce_sum + hip.matmul or
// hip.mul.
//
// A binary einsum with one contraction is a batched matmul once each operand
// is permuted so the shared batch letters lead, the free letters form M or N,
// and the contracted letters form K:
//
//   Before:
//     %y = "onnx.Einsum"(%a, %b) {equation = "bhwc,hkc->bhwk"}
//            : (tensor<2x3x4x5xf16>, tensor<3x6x5xf16>) -> tensor<2x3x4x6xf16>
//   After:
//     %at = hip.transpose %a {perm = [1, 0, 2, 3]}  -> tensor<3x2x4x5xf16>
//     %ac = tensor.collapse_shape %at [[0], [1, 2], [3]] -> tensor<3x8x5xf16>
//     %m = hip.matmul ins(%ac, %b) {transB = 1} -> tensor<3x8x6xf16>
//     %e = tensor.expand_shape %m [[0], [1, 2], [3]] -> tensor<3x2x4x6xf16>
//     %y = hip.transpose %e {perm = [1, 0, 2, 3]} -> tensor<2x3x4x6xf16>
//
// With no contracted letter the same classification is an outer product:
// each operand is permuted into result-letter order and unit axes are
// inserted for the letters it does not carry, then hip.mul broadcasts.
// `bc,d->bcd` is `[1,3] -> [1,3,1]`, `[10] -> [1,1,10]`, multiply to
// `[1,3,10]`. hip.mul's shape ABI stops at rank 4, and its runtime multiply
// is f16 or f32.
//
// Any other einsum is brought to that form first:
// - An implicit equation (no `->`) outputs its ellipsis axes, then the
//   letters that occur once, a-z before A-Z, as ONNX Runtime orders them.
// - `...` stands for the leading axes an operand has beyond its letters;
//   those of different operands align at the right and broadcast.
// - A letter repeated in one operand reads its diagonal: the two axes are
//   moved last, merged, and sliced with a stride of extent + 1.
// - An axis of extent 1 whose letter is longer in another operand is the
//   broadcast of a single element and is dropped from the operand.
// - A letter that only one operand has and the output does not is summed
//   out of that operand (hip.reduce_sum).
// - Three or more operands are contracted left to right; each step keeps
//   the letters that the output or a later operand still uses.
// An operand of one term is only permuted, after the steps above.
// hip.reduce_sum and hip.mul take f16 or f32; a float einsum that needs
// neither lowers for any float type.
//
// A letter's extent may be dynamic. The same ops are built, with each dynamic
// size read from the operand axis that carries the letter:
//
//   Before:
//     %y = "onnx.Einsum"(%a, %b) {equation = "bhwc,hkc->bhwk"}
//            : (tensor<?x3x4x?xf16>, tensor<3x6x5xf16>) -> tensor<?x3x4x6xf16>
//   After:
//     %c = tensor.dim %a, 3
//     hip.check_extent(%c, 5)
//     %a5 = tensor.cast %a : tensor<?x3x4x?xf16> to tensor<?x3x4x5xf16>
//     %b0 = tensor.dim %a, 0
//     %at = hip.transpose %a5 {perm = [1, 0, 2, 3]}  -> tensor<3x?x4x5xf16>
//     %ac = tensor.collapse_shape %at [[0], [1, 2], [3]] -> tensor<3x?x5xf16>
//     %bw = arith.muli %b0, 4
//     %m = hip.matmul ins(%ac, %b) outs(tensor.empty(%bw)) {transB = 1}
//            -> tensor<3x?x6xf16>
//     %e = tensor.expand_shape %m [[0], [1, 2], [3]]
//            output_shape [3, %b0, 4, 6] -> tensor<3x?x4x6xf16>
//     %y = hip.transpose %e {perm = [1, 0, 2, 3]} -> tensor<?x3x4x6xf16>
//
// - A dynamic axis whose letter has a static extent on another operand, or
//   on the result, is cast to it. A letter that is dynamic on several
//   operands takes its extent from the first of them.
// - An axis only broadcasts when its extent is the constant 1, so a dynamic
//   axis has to have its letter's extent at run time. hip.check_extent
//   compares the two before the axis is used, and an input where they differ
//   fails the inference. The comparison is of host values: it adds no GPU
//   work.
// - A result type that says 1 for a letter which is 1 on one operand and
//   dynamic on another is not trusted, and the op is left alone: that 1 can
//   be copied from the broadcast axis.
// - A repeated letter needs a static extent, because the diagonal's slice
//   stride is extent + 1.

struct EinsumToMatmul : public mlir::RewritePattern {
  EinsumToMatmul(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Einsum", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

using Letters = llvm::SmallVector<char, 8>;

// The letters of each axis of a tensor: several when the axis is their
// product, none when it is a unit axis.
using AxisLetters = llvm::SmallVector<Letters, 4>;

static bool sameLetters(llvm::ArrayRef<char> a, llvm::ArrayRef<char> b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

static bool hasLetter(llvm::ArrayRef<char> letters, char c) {
  return llvm::is_contained(letters, c);
}

static Letters concatLetters(llvm::ArrayRef<char> a, llvm::ArrayRef<char> b,
                             llvm::ArrayRef<char> c = {}) {
  Letters out;
  out.append(a.begin(), a.end());
  out.append(b.begin(), b.end());
  out.append(c.begin(), c.end());
  return out;
}

// One axis per letter.
static AxisLetters oneAxisEach(llvm::ArrayRef<char> letters) {
  AxisLetters axes;
  for (char letter : letters)
    axes.push_back(Letters{letter});
  return axes;
}

// One operand during the lowering: a value and the letter of each axis.
struct Term {
  mlir::Value value;
  Letters letters;
};

// An operand axis whose extent is only known at run time.
struct DynamicAxis {
  mlir::Value operand;
  int64_t axis;
};

class EinsumBuilder {
public:
  EinsumBuilder(mlir::PatternRewriter &rewriter, mlir::Location loc,
                mlir::Value context, mlir::Type elem,
                const llvm::DenseMap<char, int64_t> &extent,
                const llvm::DenseMap<char, DynamicAxis> &dynamicAxis)
      : rewriter(rewriter), loc(loc), context(context), elem(elem),
        extent(extent), dynamicAxis(dynamicAxis) {}

  // The extent of the product of `letters`, kDynamic when one is dynamic.
  int64_t staticSizeOf(llvm::ArrayRef<char> letters) const {
    int64_t size = 1;
    for (char letter : letters) {
      int64_t dim = extent.lookup(letter);
      if (mlir::ShapedType::isDynamic(dim))
        return mlir::ShapedType::kDynamic;
      size *= dim;
    }
    return size;
  }

  llvm::SmallVector<int64_t> staticShapeOf(const AxisLetters &axes) const {
    llvm::SmallVector<int64_t> shape;
    for (const Letters &letters : axes)
      shape.push_back(staticSizeOf(letters));
    return shape;
  }

  // The extent of the product of `letters`: an attribute when every extent
  // is static, otherwise the product of the tensor.dim of each dynamic one.
  mlir::OpFoldResult sizeOf(llvm::ArrayRef<char> letters) {
    int64_t known = 1;
    mlir::Value dynamic;
    for (char letter : letters) {
      int64_t dim = extent.lookup(letter);
      if (!mlir::ShapedType::isDynamic(dim)) {
        known *= dim;
        continue;
      }
      mlir::Value size = dimOf(letter);
      dynamic = dynamic
                    ? mlir::arith::MulIOp::create(rewriter, loc, dynamic, size)
                          .getResult()
                    : size;
    }
    if (!dynamic)
      return rewriter.getIndexAttr(known);
    if (known != 1)
      dynamic = mlir::arith::MulIOp::create(
                    rewriter, loc, dynamic,
                    mlir::arith::ConstantIndexOp::create(rewriter, loc, known))
                    .getResult();
    return dynamic;
  }

  llvm::SmallVector<mlir::OpFoldResult> sizesOf(const AxisLetters &axes) {
    llvm::SmallVector<mlir::OpFoldResult> sizes;
    for (const Letters &letters : axes)
      sizes.push_back(sizeOf(letters));
    return sizes;
  }

  mlir::Value empty(llvm::ArrayRef<mlir::OpFoldResult> sizes) {
    return mlir::tensor::EmptyOp::create(rewriter, loc, sizes, elem);
  }

  mlir::Value permute(mlir::Value input, llvm::ArrayRef<char> from,
                      llvm::ArrayRef<char> to) {
    if (sameLetters(from, to))
      return input;
    llvm::SmallVector<int64_t> perm;
    for (char letter : to)
      perm.push_back(static_cast<int64_t>(
          std::distance(from.begin(), llvm::find(from, letter))));
    return mlir::hip::TransposeOp::create(rewriter, loc, context, input,
                                          empty(sizesOf(oneAxisEach(to))),
                                          rewriter.getI64ArrayAttr(perm))
        ->getResult(0);
  }

  // A view of `input`, whose axes are `from`, with the axes `to`: the same
  // letters in the same order, grouped differently.
  mlir::Value regroup(mlir::Value input, const AxisLetters &from,
                      const AxisLetters &to) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(input.getType());
    if (inputType.hasStaticShape())
      return reshape(input, staticShapeOf(to));
    if (from == to)
      return input;

    // With a dynamic extent the types do not say which axes merge, so the
    // letters do. `shared` is the coarsest grouping both sides split into:
    // an axis starts where one starts in `from` and in `to`, and there is no
    // unit axis. `from` collapses to it and it expands to `to`.
    auto starts = [](const AxisLetters &axes) {
      llvm::SmallVector<size_t> offsets;
      size_t offset = 0;
      for (const Letters &letters : axes) {
        offsets.push_back(offset);
        offset += letters.size();
      }
      offsets.push_back(offset);
      return offsets;
    };
    llvm::SmallVector<size_t> fromStarts = starts(from), toStarts = starts(to);
    Letters flat;
    for (const Letters &letters : from)
      flat.append(letters.begin(), letters.end());
    AxisLetters shared;
    for (size_t offset : llvm::seq<size_t>(flat.size())) {
      if (offset == 0 || (llvm::is_contained(fromStarts, offset) &&
                          llvm::is_contained(toStarts, offset)))
        shared.emplace_back();
      shared.back().push_back(flat[offset]);
    }

    // The axes of `fine` that make up each axis of `shared`. A unit axis
    // joins the axis being filled.
    auto reassociate = [&](const AxisLetters &fine) {
      llvm::SmallVector<mlir::ReassociationIndices> groups(shared.size());
      size_t group = 0, filled = 0;
      for (auto [axis, letters] : llvm::enumerate(fine)) {
        if (shared.empty())
          break;
        if (!letters.empty() && filled == shared[group].size()) {
          ++group;
          filled = 0;
        }
        groups[group].push_back(static_cast<int64_t>(axis));
        filled += letters.size();
      }
      return groups;
    };
    auto typeOf = [&](const AxisLetters &axes) {
      return mlir::RankedTensorType::get(staticShapeOf(axes), elem);
    };

    mlir::Value value = input;
    if (from != shared)
      value = mlir::tensor::CollapseShapeOp::create(
          rewriter, loc, typeOf(shared), value, reassociate(from));
    if (to != shared)
      value = mlir::tensor::ExpandShapeOp::create(
          rewriter, loc, typeOf(to), value, reassociate(to), sizesOf(to));
    return value;
  }

  // The diagonal of every letter that `term` repeats.
  Term takeDiagonals(Term term) {
    for (size_t i = 0; i < term.letters.size(); ++i) {
      char letter = term.letters[i];
      auto again =
          std::find(term.letters.begin() + i + 1, term.letters.end(), letter);
      if (again == term.letters.end())
        continue;
      size_t j = static_cast<size_t>(again - term.letters.begin());
      // Move the pair last, merge it and read every (n + 1)-th element.
      Letters others;
      for (size_t k = 0; k < term.letters.size(); ++k)
        if (k != i && k != j)
          others.push_back(term.letters[k]);
      // Two copies of one letter cannot be told apart by permute(); build
      // the permutation by position.
      llvm::SmallVector<int64_t> perm;
      for (size_t k = 0; k < term.letters.size(); ++k)
        if (k != i && k != j)
          perm.push_back(static_cast<int64_t>(k));
      perm.push_back(static_cast<int64_t>(i));
      perm.push_back(static_cast<int64_t>(j));
      // The operand's own extents: an axis of extent 1 that broadcasts
      // against a longer one is still 1 here (dropBroadcastAxes runs after).
      // The repeated letter's extent is static; the others may be dynamic.
      auto type = mlir::cast<mlir::RankedTensorType>(term.value.getType());
      int64_t n = type.getDimSize(i);
      llvm::SmallVector<int64_t> otherShape;
      llvm::SmallVector<mlir::OpFoldResult> otherSizes;
      for (size_t k = 0; k < term.letters.size(); ++k)
        if (k != i && k != j) {
          otherShape.push_back(type.getDimSize(k));
          otherSizes.push_back(axisSize(type, k, term.letters[k]));
        }
      llvm::SmallVector<mlir::OpFoldResult> moved(otherSizes);
      moved.push_back(rewriter.getIndexAttr(n));
      moved.push_back(rewriter.getIndexAttr(n));
      mlir::Value value = term.value;
      if (!llvm::equal(perm, llvm::seq<int64_t>(0, perm.size())))
        value = mlir::hip::TransposeOp::create(rewriter, loc, context, value,
                                               empty(moved),
                                               rewriter.getI64ArrayAttr(perm))
                    ->getResult(0);
      llvm::SmallVector<int64_t> merged(otherShape);
      merged.push_back(n * n);
      if (type.hasStaticShape()) {
        value = reshape(value, merged);
      } else {
        llvm::SmallVector<mlir::ReassociationIndices> groups;
        for (int64_t axis : llvm::seq<int64_t>(otherShape.size()))
          groups.push_back({axis});
        int64_t last = static_cast<int64_t>(otherShape.size());
        groups.push_back({last, last + 1});
        value = mlir::tensor::CollapseShapeOp::create(
            rewriter, loc, mlir::RankedTensorType::get(merged, elem), value,
            groups);
      }
      int64_t rank = static_cast<int64_t>(merged.size());
      llvm::SmallVector<mlir::OpFoldResult> offsets(rank,
                                                    rewriter.getIndexAttr(0));
      llvm::SmallVector<mlir::OpFoldResult> sizes(otherSizes), strides;
      llvm::SmallVector<int64_t> sliced(otherShape);
      sliced.push_back(n);
      sizes.push_back(rewriter.getIndexAttr(n));
      for (int64_t axis = 0; axis < rank; ++axis)
        strides.push_back(rewriter.getIndexAttr(axis + 1 == rank ? n + 1 : 1));
      value = mlir::tensor::ExtractSliceOp::create(
          rewriter, loc, mlir::RankedTensorType::get(sliced, elem), value,
          offsets, sizes, strides);
      others.push_back(letter);
      term = {value, others};
      i = static_cast<size_t>(-1); // Start over: positions moved.
    }
    return term;
  }

  // `term` without the axes of extent 1 whose letter is longer elsewhere.
  Term dropBroadcastAxes(Term term) {
    auto type = mlir::cast<mlir::RankedTensorType>(term.value.getType());
    Letters kept;
    AxisLetters axes;
    for (auto [axis, letter] : llvm::enumerate(term.letters)) {
      if (type.getDimSize(axis) == 1 && extent.lookup(letter) != 1) {
        axes.emplace_back();
        continue;
      }
      kept.push_back(letter);
      axes.push_back(Letters{letter});
    }
    if (kept.size() == term.letters.size())
      return term;
    return {regroup(term.value, axes, oneAxisEach(kept)), kept};
  }

  // `term` summed over `letters`: one hip.reduce_sum per run of adjacent
  // axes, which is what the reduce lowering takes. The last run goes first,
  // so the axes in front of it keep their positions.
  Term sumOut(Term term, llvm::ArrayRef<char> letters) {
    if (letters.empty())
      return term;
    for (size_t end = term.letters.size(); end > 0;) {
      if (!hasLetter(letters, term.letters[end - 1])) {
        --end;
        continue;
      }
      size_t begin = end - 1;
      while (begin > 0 && hasLetter(letters, term.letters[begin - 1]))
        --begin;
      llvm::SmallVector<int64_t> axes;
      for (size_t axis = begin; axis < end; ++axis)
        axes.push_back(static_cast<int64_t>(axis));
      auto type = mlir::cast<mlir::RankedTensorType>(term.value.getType());
      llvm::SmallVector<mlir::OpFoldResult> sizes;
      Letters kept;
      for (auto [axis, letter] : llvm::enumerate(term.letters)) {
        if (axis >= begin && axis < end)
          continue;
        kept.push_back(letter);
        sizes.push_back(axisSize(type, axis, letter));
      }
      auto axesType = mlir::RankedTensorType::get(
          {static_cast<int64_t>(axes.size())}, rewriter.getI64Type());
      mlir::Value axesValue = mlir::arith::ConstantOp::create(
          rewriter, loc, axesType,
          mlir::DenseIntElementsAttr::get(axesType, llvm::ArrayRef(axes)));
      mlir::Value sum =
          mlir::hip::ReduceSumOp::create(
              rewriter, loc, context, term.value, axesValue, empty(sizes),
              rewriter.getI64IntegerAttr(/*keepdims=*/0),
              rewriter.getI64IntegerAttr(/*noop_with_empty_axes=*/0),
              getConstantReducedAxesAttr(rewriter, term.value, axesValue,
                                         /*noopWithEmptyAxes=*/0))
              .getResult(0);
      term = {sum, kept};
      end = begin;
    }
    return term;
  }

  // a and b with the letters they share and `keep` lacks summed out; the
  // result letters are `order` when given (a permutation of them).
  Term multiply(const Term &a, const Term &b, llvm::ArrayRef<char> keep,
                llvm::ArrayRef<char> order) {
    Letters batch, mDims, nDims, kDims;
    for (char letter : a.letters) {
      if (!hasLetter(b.letters, letter))
        mDims.push_back(letter);
      else if (hasLetter(keep, letter))
        batch.push_back(letter);
      else
        kDims.push_back(letter);
    }
    for (char letter : b.letters)
      if (!hasLetter(a.letters, letter))
        nDims.push_back(letter);

    if (kDims.empty()) {
      // A broadcast multiply in result order: each operand permuted to the
      // letters it has, with unit axes for the others.
      Letters result =
          order.empty() ? concatLetters(batch, mDims, nDims) : Letters(order);
      auto align = [&](const Term &term) {
        Letters desired;
        AxisLetters aligned;
        for (char letter : result) {
          bool has = hasLetter(term.letters, letter);
          if (has)
            desired.push_back(letter);
          aligned.push_back(has ? Letters{letter} : Letters{});
        }
        return regroup(permute(term.value, term.letters, desired),
                       oneAxisEach(desired), aligned);
      };
      mlir::Value lhs = align(a);
      mlir::Value rhs = align(b);
      mlir::Value product =
          mlir::hip::MulOp::create(rewriter, loc, context, lhs, rhs,
                                   empty(sizesOf(oneAxisEach(result))))
              ->getResult(0);
      return {product, result};
    }

    // Batch letters stay separate so hip.matmul's batch count is their
    // product on both operands.
    auto withBatch = [&](llvm::ArrayRef<char> rows, llvm::ArrayRef<char> cols) {
      AxisLetters axes = oneAxisEach(batch);
      axes.push_back(Letters(rows.begin(), rows.end()));
      axes.push_back(Letters(cols.begin(), cols.end()));
      return axes;
    };

    Letters aAsMK = concatLetters(batch, mDims, kDims);
    mlir::Value aLayout = regroup(permute(a.value, a.letters, aAsMK),
                                  oneAxisEach(aAsMK), withBatch(mDims, kDims));
    Letters bAsNK = concatLetters(batch, nDims, kDims);
    Letters bAsKN = concatLetters(batch, kDims, nDims);
    int64_t transB = sameLetters(b.letters, bAsNK) && !nDims.empty() ? 1 : 0;
    mlir::Value bLayout =
        transB ? regroup(b.value, oneAxisEach(bAsNK), withBatch(nDims, kDims))
               : regroup(permute(b.value, b.letters, bAsKN), oneAxisEach(bAsKN),
                         withBatch(kDims, nDims));

    llvm::SmallVector<mlir::NamedAttribute> attrs = {
        rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(transB))};
    llvm::SmallVector<mlir::Value> operands = {
        context, aLayout, bLayout, empty(sizesOf(withBatch(mDims, nDims)))};
    mlir::Value matmul =
        mlir::hip::MatmulOp::create(rewriter, loc, operands, attrs)
            .getResult(0);
    Letters result = concatLetters(batch, mDims, nDims);
    // A scalar result is summed out of the 1x1 product rather than viewed
    // from it: a graph output that is a rank-0 view of a larger buffer keeps
    // the buffer's shape.
    if (result.empty())
      return sumOut({matmul, Letters{'\x01', '\x02'}}, {'\x01', '\x02'});
    return {regroup(matmul, withBatch(mDims, nDims), oneAxisEach(result)),
            result};
  }

  // End the inference unless axis `axis` of `operand` has the extent of
  // `letter` at run time.
  void checkExtent(mlir::Value operand, int64_t axis, char letter) {
    mlir::Value actual =
        mlir::tensor::DimOp::create(rewriter, loc, operand, axis);
    int64_t known = extent.lookup(letter);
    mlir::Value expected =
        mlir::ShapedType::isDynamic(known)
            ? dimOf(letter)
            : mlir::arith::ConstantIndexOp::create(rewriter, loc, known)
                  .getResult();
    mlir::hip::CheckExtentOp::create(rewriter, loc, actual, expected);
  }

private:
  // The size of one dynamic letter, read from the operand axis that has it.
  mlir::Value dimOf(char letter) {
    mlir::Value &size = dims[letter];
    if (!size) {
      DynamicAxis source = dynamicAxis.lookup(letter);
      size = mlir::tensor::DimOp::create(rewriter, loc, source.operand,
                                         source.axis);
    }
    return size;
  }

  // The size of axis `axis` of a tensor of `type`: its own static extent, or
  // its letter's when it is dynamic. An axis of extent 1 that broadcasts is 1
  // here, not its letter's extent.
  mlir::OpFoldResult axisSize(mlir::RankedTensorType type, size_t axis,
                              char letter) {
    if (!type.isDynamicDim(axis))
      return rewriter.getIndexAttr(type.getDimSize(axis));
    return sizeOf(letter);
  }

  // A view of `input` with the static `shape`, which has as many elements.
  mlir::Value reshape(mlir::Value input, llvm::ArrayRef<int64_t> shape) {
    auto inputType = mlir::cast<mlir::RankedTensorType>(input.getType());
    if (inputType.getShape() == shape)
      return input;
    auto outType = mlir::RankedTensorType::get(shape, elem);
    auto foldShape = [&](mlir::RankedTensorType type) {
      llvm::SmallVector<mlir::OpFoldResult> sizes;
      for (int64_t dim : type.getShape())
        sizes.push_back(rewriter.getIndexAttr(dim));
      return sizes;
    };
    if (inputType.getRank() == 0 || shape.empty()) {
      if (shape.empty())
        return mlir::tensor::CollapseShapeOp::create(
            rewriter, loc, outType, input,
            llvm::ArrayRef<mlir::ReassociationIndices>{});
      return mlir::tensor::ExpandShapeOp::create(
          rewriter, loc, outType, input,
          llvm::ArrayRef<mlir::ReassociationIndices>{}, foldShape(outType));
    }
    if (inputType.getRank() != outType.getRank()) {
      if (auto reassoc =
              mlir::getReassociationIndicesForReshape(inputType, outType)) {
        if (outType.getRank() < inputType.getRank())
          return mlir::tensor::CollapseShapeOp::create(rewriter, loc, outType,
                                                       input, *reassoc);
        return mlir::tensor::ExpandShapeOp::create(
            rewriter, loc, outType, input, *reassoc, foldShape(outType));
      }
    }
    auto flatType =
        mlir::RankedTensorType::get({inputType.getNumElements()}, elem);
    mlir::ReassociationIndices all;
    for (int64_t axis = 0; axis < inputType.getRank(); ++axis)
      all.push_back(axis);
    mlir::Value flat = input;
    if (inputType.getRank() != 1)
      flat = mlir::tensor::CollapseShapeOp::create(
          rewriter, loc, flatType, input,
          llvm::ArrayRef<mlir::ReassociationIndices>{all});
    if (outType.getRank() == 1)
      return flat;
    mlir::ReassociationIndices outAll;
    for (int64_t axis = 0; axis < outType.getRank(); ++axis)
      outAll.push_back(axis);
    return mlir::tensor::ExpandShapeOp::create(
        rewriter, loc, outType, flat,
        llvm::ArrayRef<mlir::ReassociationIndices>{outAll}, foldShape(outType));
  }

  mlir::PatternRewriter &rewriter;
  mlir::Location loc;
  mlir::Value context;
  mlir::Type elem;
  const llvm::DenseMap<char, int64_t> &extent;
  const llvm::DenseMap<char, DynamicAxis> &dynamicAxis;
  llvm::DenseMap<char, mlir::Value> dims;
};

mlir::LogicalResult
EinsumToMatmul::matchAndRewrite(mlir::Operation *op,
                                mlir::PatternRewriter &rewriter) const {
  if (op->getNumOperands() < 1 || op->getNumResults() != 1)
    return rewriter.notifyMatchFailure(op, "expected operands and one result");

  auto equationAttr = op->getAttrOfType<mlir::StringAttr>("equation");
  if (!equationAttr)
    return rewriter.notifyMatchFailure(op, "missing equation");

  llvm::SmallVector<mlir::RankedTensorType> types;
  llvm::SmallVector<int64_t> ranks;
  for (mlir::Value operand : op->getOperands()) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(operand.getType());
    if (!type)
      return rewriter.notifyMatchFailure(op, "unranked einsum operand");
    types.push_back(type);
    ranks.push_back(type.getRank());
  }
  auto outType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!outType)
    return rewriter.notifyMatchFailure(op, "unranked einsum result");
  mlir::Type elem = outType.getElementType();
  if (!mlir::isa<mlir::FloatType>(elem) ||
      llvm::any_of(types, [&](mlir::RankedTensorType type) {
        return type.getElementType() != elem;
      }))
    return rewriter.notifyMatchFailure(
        op, "einsum lowering requires one float element type");

  llvm::StringRef reason = "malformed einsum equation";
  mlir::FailureOr<EinsumLetters> letters =
      parseEinsumEquation(equationAttr.getValue(), ranks, &reason);
  if (mlir::failed(letters))
    return rewriter.notifyMatchFailure(op, reason);
  const Letters &outLetters = letters->result;
  if (static_cast<int64_t>(outLetters.size()) != outType.getRank())
    return rewriter.notifyMatchFailure(
        op, "einsum output does not match the result rank");

  // Each letter's extent; an extent of 1 broadcasts against a longer one,
  // and a dynamic one is kDynamic.
  llvm::SmallVector<llvm::ArrayRef<int64_t>> operandShapes;
  for (mlir::RankedTensorType type : types)
    operandShapes.push_back(type.getShape());
  mlir::FailureOr<llvm::DenseMap<char, int64_t>> extents =
      inferEinsumExtents(*letters, operandShapes);
  if (mlir::failed(extents))
    return rewriter.notifyMatchFailure(op, "einsum letter extents disagree");
  llvm::DenseMap<char, int64_t> &extent = *extents;
  auto hasUnitAxis = [&](char wanted) {
    for (auto [type, axes] : llvm::zip(types, letters->operands))
      for (auto [dim, letter] : llvm::zip(type.getShape(), axes))
        if (letter == wanted && dim == 1)
          return true;
    return false;
  };
  // The result type can name an extent the operands leave dynamic. A 1 is
  // not taken from it when an operand declares the letter as 1 as well:
  // ONNX shape inference copies a letter's extent from the first operand
  // that has it, so that 1 can be the broadcast axis and not the extent the
  // other operand has at run time.
  for (auto [axis, letter] : llvm::enumerate(outLetters)) {
    int64_t dim = outType.getDimSize(axis);
    int64_t &known = extent[letter];
    if (mlir::ShapedType::isDynamic(dim))
      continue;
    if (mlir::ShapedType::isDynamic(known)) {
      if (dim == 1 && hasUnitAxis(letter))
        return rewriter.notifyMatchFailure(
            op, "the result type fixes a broadcast einsum letter to 1");
      known = dim;
    } else if (known != dim) {
      return rewriter.notifyMatchFailure(op, "einsum result shape mismatch");
    }
  }

  // The operand shapes with each dynamic axis given its letter's extent.
  llvm::SmallVector<llvm::SmallVector<int64_t>> shapes;
  for (auto [type, axes] : llvm::zip(types, letters->operands)) {
    llvm::SmallVector<int64_t> &shape = shapes.emplace_back(type.getShape());
    for (auto [dim, letter] : llvm::zip(shape, axes))
      if (mlir::ShapedType::isDynamic(dim))
        dim = extent.lookup(letter);
  }

  // The repeated letters of a term must agree too, which the map does not
  // see when one copy has extent 1. Their diagonal needs a static extent.
  for (auto [shape, axes] : llvm::zip(shapes, letters->operands))
    for (auto [i, a] : llvm::enumerate(axes))
      for (auto [j, b] : llvm::enumerate(axes)) {
        if (i >= j || a != b)
          continue;
        if (mlir::ShapedType::isDynamic(shape[i]) ||
            mlir::ShapedType::isDynamic(shape[j]))
          return rewriter.notifyMatchFailure(
              op, "a repeated einsum letter needs a static extent");
        if (shape[i] != shape[j])
          return rewriter.notifyMatchFailure(
              op, "repeated einsum letter extents disagree");
      }

  // The letters each operand keeps after its diagonals and broadcast axes,
  // and the ones it sums out because no other operand or the output has them.
  llvm::SmallVector<Letters> plain;
  for (auto [shape, axes] : llvm::zip(shapes, letters->operands)) {
    Letters unique;
    for (auto [axis, letter] : llvm::enumerate(axes))
      if (!hasLetter(unique, letter) &&
          !(shape[axis] == 1 && extent.lookup(letter) != 1))
        unique.push_back(letter);
    plain.push_back(unique);
  }
  llvm::SmallVector<Letters> unused(plain.size());
  for (auto [index, axes] : llvm::enumerate(plain))
    for (char letter : axes) {
      bool elsewhere = hasLetter(outLetters, letter);
      for (auto [other, otherLetters] : llvm::enumerate(plain))
        if (other != index && hasLetter(otherLetters, letter))
          elsewhere = true;
      if (!elsewhere)
        unused[index].push_back(letter);
    }

  // Which ops the lowering needs, for the element-type and rank limits.
  bool needsSum =
      llvm::any_of(unused, [](const Letters &l) { return !l.empty(); });
  bool needsBroadcastProduct = false;
  {
    for (auto [axes, sum] : llvm::zip(plain, unused))
      llvm::erase_if(axes, [&](char c) { return hasLetter(sum, c); });
    // A contraction with no shared letter left to sum is a broadcast multiply.
    Letters acc = plain.front();
    for (size_t i = 1; i < plain.size(); ++i) {
      Letters needed(outLetters);
      for (size_t j = i + 1; j < plain.size(); ++j)
        llvm::append_range(needed, plain[j]);
      bool contracts = false;
      Letters next;
      for (char letter : acc) {
        if (hasLetter(plain[i], letter) && !hasLetter(needed, letter))
          contracts = true;
        else if (!hasLetter(next, letter))
          next.push_back(letter);
      }
      for (char letter : plain[i])
        if (!hasLetter(acc, letter) && !hasLetter(next, letter))
          next.push_back(letter);
      // A contraction to a scalar ends in hip.reduce_sum (see multiply).
      if (contracts && next.empty())
        needsSum = true;
      if (!contracts) {
        needsBroadcastProduct = true;
        if (next.size() > 4)
          return rewriter.notifyMatchFailure(
              op, "outer-product einsum rank exceeds hip.mul");
      }
      acc = next;
    }
  }
  if ((needsSum || needsBroadcastProduct) && !elem.isF16() && !elem.isF32())
    return rewriter.notifyMatchFailure(
        op, "einsum reduction or outer product requires f16 or f32");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return rewriter.notifyMatchFailure(op, "missing context argument");

  // Nothing below fails. Give each dynamic axis the static extent its letter
  // has, and remember where each remaining dynamic extent can be read.
  //
  // The types do not prove that a dynamic axis has its letter's extent: ONNX
  // lets an axis that is 1 at run time broadcast, which is not built here.
  // Each such axis is compared with the extent the ops below use, the static
  // one or the one read from the first operand that has the letter, so a
  // shorter or longer axis ends the inference instead of being read as if it
  // had that extent.
  mlir::Location loc = op->getLoc();
  llvm::DenseMap<char, DynamicAxis> dynamicAxis;
  for (auto [operand, shape, axes] :
       llvm::zip(op->getOperands(), shapes, letters->operands))
    for (auto [axis, letter] : llvm::enumerate(axes))
      if (mlir::ShapedType::isDynamic(shape[axis]))
        dynamicAxis.try_emplace(
            letter, DynamicAxis{operand, static_cast<int64_t>(axis)});
  EinsumBuilder builder(rewriter, loc, *ctxOrFailure, elem, extent,
                        dynamicAxis);

  llvm::SmallVector<Term> terms;
  for (auto [operand, type, shape, axes] :
       llvm::zip(op->getOperands(), types, shapes, letters->operands)) {
    for (auto [index, letter] : llvm::enumerate(axes)) {
      auto axis = static_cast<int64_t>(index);
      // The axis the letter's extent is read from needs no comparison.
      DynamicAxis source = dynamicAxis.lookup(letter);
      if (type.isDynamicDim(axis) &&
          !(source.operand == operand && source.axis == axis))
        builder.checkExtent(operand, axis, letter);
    }
    mlir::Value value = operand;
    if (type.getShape() != llvm::ArrayRef<int64_t>(shape))
      value = mlir::tensor::CastOp::create(
          rewriter, loc, mlir::RankedTensorType::get(shape, elem), operand);
    terms.push_back({value, axes});
  }

  for (auto [term, sum] : llvm::zip(terms, unused))
    term = builder.sumOut(
        builder.dropBroadcastAxes(builder.takeDiagonals(term)), sum);

  Term acc = terms.front();
  for (size_t i = 1; i < terms.size(); ++i) {
    bool last = i + 1 == terms.size();
    Letters needed(outLetters);
    for (size_t j = i + 1; j < terms.size(); ++j)
      llvm::append_range(needed, terms[j].letters);
    // The last step of an outer product lands in output order directly.
    acc = builder.multiply(acc, terms[i], needed,
                           last ? llvm::ArrayRef<char>(outLetters)
                                : llvm::ArrayRef<char>());
  }
  mlir::Value result = builder.permute(acc.value, acc.letters, outLetters);
  // The lowering's type has every extent the operands give; the stored result
  // type may leave some of them dynamic.
  if (result.getType() != outType) {
    assert(mlir::tensor::CastOp::areCastCompatible(result.getType(), outType) &&
           "einsum lowering changed the result shape");
    result = mlir::tensor::CastOp::create(rewriter, loc, outType, result);
  }
  rewriter.replaceOp(op, result);
  return mlir::success();
}

} // namespace

void populateEinsumConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx) {
  patterns.add<EinsumToMatmul>(ctx);
}

} // namespace hip
} // namespace mlir
