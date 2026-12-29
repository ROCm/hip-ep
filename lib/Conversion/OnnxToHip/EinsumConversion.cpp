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

// onnx.Einsum with static extents -> transpose / reshape / slice +
// hip.reduce_sum + hip.matmul or hip.mul.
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
// An operand of one term is only permuted, after the steps above. Every
// extent must be static. hip.reduce_sum and hip.mul take f16 or f32; a
// float einsum that needs neither lowers for any float type.

struct EinsumToMatmul : public mlir::RewritePattern {
  EinsumToMatmul(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Einsum", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

using Letters = llvm::SmallVector<char, 8>;

// Ellipsis axes get letters of their own, which no equation letter can be.
constexpr char kFirstEllipsisLetter = '0';
constexpr int64_t kMaxEllipsisRank = 10;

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

static bool isEquationLetter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

// The letters of one term, with `ellipsisRank` placeholders where `...`
// stands, aligned to the right of `maxEllipsisRank` ellipsis letters.
// `allowRepeats` is false for the output.
static mlir::FailureOr<Letters> expandTerm(llvm::StringRef term, int64_t rank,
                                           int64_t maxEllipsisRank,
                                           bool allowRepeats,
                                           mlir::Operation *op,
                                           mlir::PatternRewriter &rewriter) {
  size_t dots = term.find("...");
  if (dots != llvm::StringRef::npos &&
      term.find('.', dots + 3) != llvm::StringRef::npos)
    return rewriter.notifyMatchFailure(op, "more than one ellipsis in a term");
  llvm::StringRef before =
      dots == llvm::StringRef::npos ? term : term.take_front(dots);
  llvm::StringRef after = dots == llvm::StringRef::npos
                              ? llvm::StringRef()
                              : term.drop_front(dots + 3);
  Letters letters;
  auto append = [&](llvm::StringRef part) -> mlir::LogicalResult {
    for (char c : part) {
      if (!isEquationLetter(c) || (!allowRepeats && hasLetter(letters, c)))
        return rewriter.notifyMatchFailure(op, "bad einsum term letter");
      letters.push_back(c);
    }
    return mlir::success();
  };
  if (mlir::failed(append(before)))
    return mlir::failure();
  if (dots != llvm::StringRef::npos) {
    int64_t ellipsisRank =
        rank - static_cast<int64_t>(before.size() + after.size());
    if (ellipsisRank < 0 || ellipsisRank > maxEllipsisRank)
      return rewriter.notifyMatchFailure(op, "ellipsis rank does not fit");
    for (int64_t i = maxEllipsisRank - ellipsisRank; i < maxEllipsisRank; ++i)
      letters.push_back(static_cast<char>(kFirstEllipsisLetter + i));
  }
  if (mlir::failed(append(after)))
    return mlir::failure();
  if (static_cast<int64_t>(letters.size()) != rank)
    return rewriter.notifyMatchFailure(
        op, "equation rank does not match the tensor");
  return letters;
}

// One operand during the lowering: a value and the letter of each axis.
struct Term {
  mlir::Value value;
  Letters letters;
};

class EinsumBuilder {
public:
  EinsumBuilder(mlir::PatternRewriter &rewriter, mlir::Location loc,
                mlir::Value context, mlir::Type elem,
                const llvm::DenseMap<char, int64_t> &extent)
      : rewriter(rewriter), loc(loc), context(context), elem(elem),
        extent(extent) {}

  llvm::SmallVector<int64_t> shapeOf(llvm::ArrayRef<char> letters) const {
    llvm::SmallVector<int64_t> shape;
    for (char letter : letters)
      shape.push_back(extent.lookup(letter));
    return shape;
  }

  mlir::Value empty(llvm::ArrayRef<int64_t> shape) {
    return mlir::tensor::EmptyOp::create(rewriter, loc, shape, elem,
                                         mlir::ValueRange{});
  }

  mlir::Value permute(mlir::Value input, llvm::ArrayRef<char> from,
                      llvm::ArrayRef<char> to) {
    if (sameLetters(from, to))
      return input;
    llvm::SmallVector<int64_t> perm;
    for (char letter : to)
      perm.push_back(static_cast<int64_t>(
          std::distance(from.begin(), llvm::find(from, letter))));
    auto inputType = mlir::cast<mlir::RankedTensorType>(input.getType());
    llvm::SmallVector<int64_t> shape;
    for (int64_t axis : perm)
      shape.push_back(inputType.getDimSize(axis));
    return mlir::hip::TransposeOp::create(rewriter, loc, context, input,
                                          empty(shape),
                                          rewriter.getI64ArrayAttr(perm))
        ->getResult(0);
  }

  // A view of `input` with `shape`, which has as many elements.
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
      auto type = mlir::cast<mlir::RankedTensorType>(term.value.getType());
      int64_t n = type.getDimSize(i);
      llvm::SmallVector<int64_t> otherShape;
      for (size_t k = 0; k < term.letters.size(); ++k)
        if (k != i && k != j)
          otherShape.push_back(type.getDimSize(k));
      llvm::SmallVector<int64_t> moved(otherShape);
      moved.push_back(n);
      moved.push_back(n);
      mlir::Value value = term.value;
      if (!llvm::equal(perm, llvm::seq<int64_t>(0, perm.size())))
        value = mlir::hip::TransposeOp::create(rewriter, loc, context, value,
                                               empty(moved),
                                               rewriter.getI64ArrayAttr(perm))
                    ->getResult(0);
      llvm::SmallVector<int64_t> merged(otherShape);
      merged.push_back(n * n);
      value = reshape(value, merged);
      int64_t rank = static_cast<int64_t>(merged.size());
      llvm::SmallVector<mlir::OpFoldResult> offsets(rank,
                                                    rewriter.getIndexAttr(0));
      llvm::SmallVector<mlir::OpFoldResult> sizes, strides;
      llvm::SmallVector<int64_t> sliced(otherShape);
      sliced.push_back(n);
      for (int64_t dim : sliced)
        sizes.push_back(rewriter.getIndexAttr(dim));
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
    llvm::SmallVector<int64_t> shape;
    for (auto [axis, letter] : llvm::enumerate(term.letters)) {
      if (type.getDimSize(axis) == 1 && extent.lookup(letter) != 1)
        continue;
      kept.push_back(letter);
      shape.push_back(type.getDimSize(axis));
    }
    if (kept.size() == term.letters.size())
      return term;
    return {reshape(term.value, shape), kept};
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
      llvm::SmallVector<int64_t> shape;
      Letters kept;
      for (auto [axis, letter] : llvm::enumerate(term.letters)) {
        if (axis >= begin && axis < end)
          continue;
        kept.push_back(letter);
        shape.push_back(type.getDimSize(axis));
      }
      auto axesType = mlir::RankedTensorType::get(
          {static_cast<int64_t>(axes.size())}, rewriter.getI64Type());
      mlir::Value axesValue = mlir::arith::ConstantOp::create(
          rewriter, loc, axesType,
          mlir::DenseIntElementsAttr::get(axesType, llvm::ArrayRef(axes)));
      mlir::Value sum =
          mlir::hip::ReduceSumOp::create(
              rewriter, loc, context, term.value, axesValue, empty(shape),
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
        llvm::SmallVector<int64_t> aligned;
        for (char letter : result) {
          bool has = hasLetter(term.letters, letter);
          if (has)
            desired.push_back(letter);
          aligned.push_back(has ? extent.lookup(letter) : 1);
        }
        return reshape(permute(term.value, term.letters, desired), aligned);
      };
      mlir::Value lhs = align(a);
      mlir::Value rhs = align(b);
      mlir::Value product =
          mlir::hip::MulOp::create(rewriter, loc, context, lhs, rhs,
                                   empty(shapeOf(result)))
              ->getResult(0);
      return {product, result};
    }

    auto product = [&](llvm::ArrayRef<char> letters) {
      int64_t n = 1;
      for (char letter : letters)
        n *= extent.lookup(letter);
      return n;
    };
    int64_t mProd = product(mDims), nProd = product(nDims),
            kProd = product(kDims);
    // Batch letters stay separate so hip.matmul's batch count is their
    // product on both operands.
    llvm::SmallVector<int64_t> batchShape = shapeOf(batch);
    auto withBatch = [&](int64_t rows, int64_t cols) {
      llvm::SmallVector<int64_t> shape(batchShape);
      shape.push_back(rows);
      shape.push_back(cols);
      return shape;
    };

    mlir::Value aLayout =
        reshape(permute(a.value, a.letters, concatLetters(batch, mDims, kDims)),
                withBatch(mProd, kProd));
    Letters bAsNK = concatLetters(batch, nDims, kDims);
    int64_t transB = sameLetters(b.letters, bAsNK) && !nDims.empty() ? 1 : 0;
    mlir::Value bLayout =
        transB ? reshape(b.value, withBatch(nProd, kProd))
               : reshape(permute(b.value, b.letters,
                                 concatLetters(batch, kDims, nDims)),
                         withBatch(kProd, nProd));

    llvm::SmallVector<mlir::NamedAttribute> attrs = {
        rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(transB))};
    llvm::SmallVector<mlir::Value> operands = {context, aLayout, bLayout,
                                               empty(withBatch(mProd, nProd))};
    mlir::Value matmul =
        mlir::hip::MatmulOp::create(rewriter, loc, operands, attrs)
            .getResult(0);
    Letters result = concatLetters(batch, mDims, nDims);
    // A scalar result is summed out of the 1x1 product rather than viewed
    // from it: a graph output that is a rank-0 view of a larger buffer keeps
    // the buffer's shape.
    if (result.empty())
      return sumOut({matmul, Letters{'\x01', '\x02'}}, {'\x01', '\x02'});
    return {reshape(matmul, shapeOf(result)), result};
  }

private:
  mlir::PatternRewriter &rewriter;
  mlir::Location loc;
  mlir::Value context;
  mlir::Type elem;
  const llvm::DenseMap<char, int64_t> &extent;
};

mlir::LogicalResult
EinsumToMatmul::matchAndRewrite(mlir::Operation *op,
                                mlir::PatternRewriter &rewriter) const {
  if (op->getNumOperands() < 1 || op->getNumResults() != 1)
    return rewriter.notifyMatchFailure(op, "expected operands and one result");

  auto equationAttr = op->getAttrOfType<mlir::StringAttr>("equation");
  if (!equationAttr)
    return rewriter.notifyMatchFailure(op, "missing equation");
  std::string equation = equationAttr.getValue().str();
  equation.erase(std::remove(equation.begin(), equation.end(), ' '),
                 equation.end());
  size_t arrow = equation.find("->");
  llvm::StringRef lhs(equation.data(),
                      arrow == std::string::npos ? equation.size() : arrow);
  llvm::SmallVector<llvm::StringRef> inputTerms;
  lhs.split(inputTerms, ',');
  if (inputTerms.size() != op->getNumOperands())
    return rewriter.notifyMatchFailure(
        op, "einsum term count does not match the operands");

  llvm::SmallVector<mlir::RankedTensorType> types;
  for (mlir::Value operand : op->getOperands()) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(operand.getType());
    if (!type || !type.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "dynamic einsum extents are not "
                                             "lowered");
    types.push_back(type);
  }
  auto outType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!outType || !outType.hasStaticShape())
    return rewriter.notifyMatchFailure(op, "dynamic einsum result");
  mlir::Type elem = outType.getElementType();
  if (!mlir::isa<mlir::FloatType>(elem) ||
      llvm::any_of(types, [&](mlir::RankedTensorType type) {
        return type.getElementType() != elem;
      }))
    return rewriter.notifyMatchFailure(
        op, "einsum lowering requires one float element type");

  // The ellipsis axes, aligned at the right across the operands.
  int64_t maxEllipsisRank = 0;
  for (auto [term, type] : llvm::zip(inputTerms, types)) {
    if (term.find("...") == llvm::StringRef::npos)
      continue;
    int64_t named =
        static_cast<int64_t>(llvm::count_if(term, isEquationLetter));
    maxEllipsisRank = std::max(maxEllipsisRank, type.getRank() - named);
  }
  if (maxEllipsisRank > kMaxEllipsisRank)
    return rewriter.notifyMatchFailure(op, "ellipsis rank too large");

  llvm::SmallVector<Term> terms;
  for (auto [term, operand, type] :
       llvm::zip(inputTerms, op->getOperands(), types)) {
    mlir::FailureOr<Letters> letters =
        expandTerm(term, type.getRank(), maxEllipsisRank,
                   /*allowRepeats=*/true, op, rewriter);
    if (mlir::failed(letters))
      return mlir::failure();
    terms.push_back({operand, *letters});
  }

  Letters outLetters;
  if (arrow != std::string::npos) {
    mlir::FailureOr<Letters> letters = expandTerm(
        llvm::StringRef(equation).drop_front(arrow + 2), outType.getRank(),
        maxEllipsisRank, /*allowRepeats=*/false, op, rewriter);
    if (mlir::failed(letters))
      return mlir::failure();
    outLetters = *letters;
  } else {
    // Ellipsis axes, then the letters that occur once, a-z before A-Z.
    for (int64_t i = 0; i < maxEllipsisRank; ++i)
      outLetters.push_back(static_cast<char>(kFirstEllipsisLetter + i));
    llvm::DenseMap<char, int> count;
    for (const Term &term : terms)
      for (char letter : term.letters)
        if (isEquationLetter(letter))
          ++count[letter];
    for (llvm::StringRef range :
         {"abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"})
      for (char letter : range)
        if (count.lookup(letter) == 1)
          outLetters.push_back(letter);
    if (static_cast<int64_t>(outLetters.size()) != outType.getRank())
      return rewriter.notifyMatchFailure(
          op, "implicit einsum output does not match the result rank");
  }

  // Each letter's extent; an extent of 1 broadcasts against a longer one.
  llvm::DenseMap<char, int64_t> extent;
  for (const Term &term : terms) {
    auto type = mlir::cast<mlir::RankedTensorType>(term.value.getType());
    for (auto [axis, letter] : llvm::enumerate(term.letters)) {
      int64_t dim = type.getDimSize(axis);
      auto [it, inserted] = extent.try_emplace(letter, dim);
      if (inserted || it->second == dim || dim == 1)
        continue;
      if (it->second != 1)
        return rewriter.notifyMatchFailure(op,
                                           "einsum letter extents disagree");
      it->second = dim;
    }
  }
  for (auto [axis, letter] : llvm::enumerate(outLetters)) {
    auto it = extent.find(letter);
    if (it == extent.end())
      return rewriter.notifyMatchFailure(
          op, "output letter is not present on an input");
    if (it->second != outType.getDimSize(axis))
      return rewriter.notifyMatchFailure(op, "einsum result shape mismatch");
  }
  // The repeated letters of a term must agree too, which the map does not
  // see when one copy has extent 1.
  for (const Term &term : terms) {
    auto type = mlir::cast<mlir::RankedTensorType>(term.value.getType());
    for (auto [i, a] : llvm::enumerate(term.letters))
      for (auto [j, b] : llvm::enumerate(term.letters))
        if (i < j && a == b && type.getDimSize(i) != type.getDimSize(j))
          return rewriter.notifyMatchFailure(
              op, "repeated einsum letter extents disagree");
  }

  // The letters each operand keeps after its diagonals and broadcast axes,
  // and the ones it sums out because no other operand or the output has them.
  llvm::SmallVector<Letters> plain;
  for (const Term &term : terms) {
    Letters unique;
    auto type = mlir::cast<mlir::RankedTensorType>(term.value.getType());
    for (auto [axis, letter] : llvm::enumerate(term.letters))
      if (!hasLetter(unique, letter) &&
          !(type.getDimSize(axis) == 1 && extent.lookup(letter) != 1))
        unique.push_back(letter);
    plain.push_back(unique);
  }
  llvm::SmallVector<Letters> unused(plain.size());
  for (auto [index, letters] : llvm::enumerate(plain))
    for (char letter : letters) {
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
    for (auto [letters, sum] : llvm::zip(plain, unused))
      llvm::erase_if(letters, [&](char c) { return hasLetter(sum, c); });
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
  EinsumBuilder builder(rewriter, op->getLoc(), *ctxOrFailure, elem, extent);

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
  assert(result.getType() == outType && "einsum lowering changed the type");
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
