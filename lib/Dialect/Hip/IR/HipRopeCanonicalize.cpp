/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- HipRopeCanonicalize.cpp - hip.rope canonicalization ----------------===//
//
// Two forms around a hip.rope that the op covers itself:
//
// - Partial rotary embedding (GPT-NeoX, Phi): only the first r channels of
//   each head rotate, and the rest is concatenated back:
//
//     %lo = tensor.extract_slice %q[..., 0] [..., r]     // q: [b, n, s, d]
//     %hi = tensor.extract_slice %q[..., r] [..., d - r]
//     %y  = hip.rope(%ctx) ins(%lo, %cos, %sin) {rotary_embedding_dim = r}
//     %o  = concat(%y, %hi) on the last axis
//
//   is hip.rope of q with rotary_embedding_dim = r, which copies the
//   channels past r itself. With q in [b, s, n, d] the rope reads the slice
//   collapsed to [b, s, n * r], and the result is expanded back.
//
// - A scale of the rotated result by one constant, `hip.rope(q) * c`, when
//   every channel rotates and the tables are constants: each output element
//   is a sum of two products with cos and sin, so the scale is folded into
//   the tables at compile time and the multiply goes away. With tables known
//   only at run time the multiply stays: scaling them there would cost two
//   launches, where the multiply can ride in the kernel that reads it.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"

#include <optional>

using namespace mlir;
using namespace mlir::hip;

namespace {

// The rotated width of `rope`: its rotary_embedding_dim, or the head when
// that is 0. Nullopt for a non-static input.
std::optional<int64_t> getHeadDim(RopeOp rope) {
  auto type = dyn_cast<RankedTensorType>(rope.getInput().getType());
  if (!type || !type.hasStaticShape())
    return std::nullopt;
  if (type.getRank() == 4)
    return type.getShape().back();
  int64_t heads = rope.getNumHeads();
  if (type.getRank() != 3 || heads <= 0 || type.getShape().back() % heads)
    return std::nullopt;
  return type.getShape().back() / heads;
}

int64_t getRotaryDim(RopeOp rope, int64_t headDim) {
  int64_t dim = rope.getRotaryEmbeddingDim();
  return dim > 0 ? dim : headDim;
}

// Whether `slice` reads `source` whole except on the last axis, where it
// reads [offset, offset + size).
bool readsLastAxis(tensor::ExtractSliceOp slice, Value source, int64_t offset,
                   int64_t size) {
  if (!slice || slice.getSource() != source)
    return false;
  auto sourceType = dyn_cast<RankedTensorType>(source.getType());
  if (!sourceType || !sourceType.hasStaticShape() ||
      slice.getResultType().getRank() != sourceType.getRank())
    return false;
  int64_t rank = sourceType.getRank();
  for (auto [d, o, s, t] :
       llvm::enumerate(slice.getMixedOffsets(), slice.getMixedSizes(),
                       slice.getMixedStrides())) {
    std::optional<int64_t> ov = getConstantIntValue(o);
    std::optional<int64_t> sv = getConstantIntValue(s);
    std::optional<int64_t> tv = getConstantIntValue(t);
    bool last = static_cast<int64_t>(d) == rank - 1;
    if (!ov || !sv || !tv || *tv != 1 || *ov != (last ? offset : 0) ||
        *sv != (last ? size : sourceType.getDimSize(d)))
      return false;
  }
  return true;
}

// The two pieces of `value` along its last axis: a hip.concat of two inputs,
// or two tensor.insert_slice into an empty tensor that cover it.
std::optional<std::pair<Value, Value>> getLastAxisPieces(Operation *op) {
  if (auto concat = dyn_cast<ConcatOp>(op)) {
    // After bufferization a hip.concat writes into a buffer and has no result.
    if (concat->getNumResults() != 1)
      return std::nullopt;
    auto type = dyn_cast<RankedTensorType>(concat->getResult(0).getType());
    if (!type || concat.getInputs().size() != 2 ||
        concat.getAxis() != type.getRank() - 1)
      return std::nullopt;
    return std::make_pair(concat.getInputs()[0], concat.getInputs()[1]);
  }
  auto outer = dyn_cast<tensor::InsertSliceOp>(op);
  auto inner =
      outer ? outer.getDest().getDefiningOp<tensor::InsertSliceOp>() : nullptr;
  if (!inner || !inner.getDest().getDefiningOp<tensor::EmptyOp>() ||
      !inner->hasOneUse())
    return std::nullopt;
  RankedTensorType type = outer.getResultType();
  if (!type.hasStaticShape())
    return std::nullopt;
  int64_t rank = type.getRank();
  // Each piece spans all of every axis but the last, at stride 1; the two
  // cover the last axis.
  Value pieces[2];
  for (tensor::InsertSliceOp insert : {inner, outer}) {
    if (insert.getSourceType().getRank() != rank)
      return std::nullopt;
    int64_t begin = -1, size = -1;
    for (auto [d, o, s, t] :
         llvm::enumerate(insert.getMixedOffsets(), insert.getMixedSizes(),
                         insert.getMixedStrides())) {
      std::optional<int64_t> ov = getConstantIntValue(o);
      std::optional<int64_t> sv = getConstantIntValue(s);
      std::optional<int64_t> tv = getConstantIntValue(t);
      if (!ov || !sv || !tv || *tv != 1)
        return std::nullopt;
      if (static_cast<int64_t>(d) == rank - 1) {
        begin = *ov;
        size = *sv;
      } else if (*ov != 0 || *sv != type.getDimSize(d)) {
        return std::nullopt;
      }
    }
    if (begin == 0)
      pieces[0] = insert.getSource();
    else if (begin + size == type.getShape().back())
      pieces[1] = insert.getSource();
    else
      return std::nullopt;
  }
  if (!pieces[0] || !pieces[1] ||
      cast<RankedTensorType>(pieces[0].getType()).getShape().back() +
              cast<RankedTensorType>(pieces[1].getType()).getShape().back() !=
          type.getShape().back())
    return std::nullopt;
  return std::make_pair(pieces[0], pieces[1]);
}

// concat(rope(q[..., :r]), q[..., r:]) -> rope(q) rotating r channels.
LogicalResult absorbPassThrough(Operation *op, PatternRewriter &rewriter) {
  std::optional<std::pair<Value, Value>> pieces = getLastAxisPieces(op);
  if (!pieces)
    return rewriter.notifyMatchFailure(op, "not two pieces on the last axis");
  auto [rotated, rest] = *pieces;
  // The rope result, directly or expanded back from [b, s, n * r].
  auto expand = rotated.getDefiningOp<tensor::ExpandShapeOp>();
  Value ropeResult = expand ? expand.getSrc() : rotated;
  auto rope = ropeResult.getDefiningOp<RopeOp>();
  if (!rope || !ropeResult.hasOneUse() || (expand && !rotated.hasOneUse()))
    return rewriter.notifyMatchFailure(op, "first piece is not a hip.rope");
  std::optional<int64_t> headDim = getHeadDim(rope);
  if (!headDim)
    return rewriter.notifyMatchFailure(op, "rope head is not static");

  // The rope input: a slice of q, collapsed when it was expanded back.
  Value input = rope.getInput();
  auto collapse = input.getDefiningOp<tensor::CollapseShapeOp>();
  if (expand != nullptr) {
    if (!collapse || collapse.getSrcType() != expand.getResultType() ||
        collapse.getReassociationIndices() != expand.getReassociationIndices())
      return rewriter.notifyMatchFailure(op, "reshapes do not match");
    input = collapse.getSrc();
  }
  auto loSlice = input.getDefiningOp<tensor::ExtractSliceOp>();
  auto hiSlice = rest.getDefiningOp<tensor::ExtractSliceOp>();
  if (!loSlice || !hiSlice)
    return rewriter.notifyMatchFailure(op, "pieces are not slices of q");
  Value q = loSlice.getSource();
  auto qType = dyn_cast<RankedTensorType>(q.getType());
  if (!qType || !qType.hasStaticShape() || op->getResult(0).getType() != qType)
    return rewriter.notifyMatchFailure(op, "result is not the shape of q");
  int64_t width = qType.getShape().back();
  int64_t r = loSlice.getResultType().getShape().back();
  // The rope rotates within each head of the slice: without the reshapes its
  // head is the slice's last axis, with them it was n heads of r.
  if (*headDim != r || !readsLastAxis(loSlice, q, 0, r) ||
      !readsLastAxis(hiSlice, q, r, width - r))
    return rewriter.notifyMatchFailure(op, "slices do not split q's heads");
  if (!expand && qType.getRank() == 3 && rope.getNumHeads() != 1)
    return rewriter.notifyMatchFailure(op, "3-D slice across heads");

  Location loc = op->getLoc();
  Value newInput = q;
  RankedTensorType ropeType = qType;
  if (expand) {
    if (qType.getRank() != 4 ||
        collapse.getReassociationIndices() !=
            SmallVector<ReassociationIndices>{{0}, {1}, {2, 3}})
      return rewriter.notifyMatchFailure(op, "unexpected reshape");
    auto collapsedType =
        RankedTensorType::get({qType.getDimSize(0), qType.getDimSize(1),
                               qType.getDimSize(2) * qType.getDimSize(3)},
                              qType.getElementType());
    newInput = tensor::CollapseShapeOp::create(
        rewriter, loc, collapsedType, q, collapse.getReassociationIndices());
    ropeType = collapsedType;
  }
  Value init = tensor::EmptyOp::create(rewriter, loc, ropeType.getShape(),
                                       ropeType.getElementType());
  Value result =
      RopeOp::create(rewriter, loc, rope.getCtx(), newInput,
                     rope.getPositionIds(), rope.getCosCache(),
                     rope.getSinCache(), init, rope.getInterleavedAttr(),
                     rope.getNumHeadsAttr(),
                     rewriter.getI64IntegerAttr(getRotaryDim(rope, r)))
          ->getResult(0);
  if (expand)
    result = tensor::ExpandShapeOp::create(rewriter, loc, qType, result,
                                           expand.getReassociationIndices());
  rewriter.replaceOp(op, result);
  return success();
}

struct AbsorbConcatPassThrough : public OpRewritePattern<ConcatOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ConcatOp op,
                                PatternRewriter &rewriter) const override {
    return absorbPassThrough(op, rewriter);
  }
};

struct AbsorbInsertPassThrough
    : public OpRewritePattern<tensor::InsertSliceOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tensor::InsertSliceOp op,
                                PatternRewriter &rewriter) const override {
    return absorbPassThrough(op, rewriter);
  }
};

// The largest table the scale is folded into at compile time.
constexpr int64_t kMaxScaledTableElements = int64_t(1) << 22;

/// The elements of `table` in row-major order, when it is a constant whose
/// data can be read, or static slices and reshapes of one: the recognized
/// rotation reads the first half of each table row through such views.
std::optional<SmallVector<APFloat>> readTableData(Value table) {
  auto type = dyn_cast<RankedTensorType>(table.getType());
  if (!type || !type.hasStaticShape() ||
      type.getNumElements() > kMaxScaledTableElements)
    return std::nullopt;
  if (auto constant = table.getDefiningOp<ConstantOp>()) {
    FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
    if (failed(data))
      return std::nullopt;
    auto values = data->getValues<APFloat>();
    return SmallVector<APFloat>(values.begin(), values.end());
  }
  if (auto collapse = table.getDefiningOp<tensor::CollapseShapeOp>())
    return readTableData(collapse.getSrc());
  if (auto expand = table.getDefiningOp<tensor::ExpandShapeOp>())
    return readTableData(expand.getSrc());
  auto slice = table.getDefiningOp<tensor::ExtractSliceOp>();
  if (!slice)
    return std::nullopt;
  auto sourceType = dyn_cast<RankedTensorType>(slice.getSource().getType());
  ArrayRef<int64_t> offsets = slice.getStaticOffsets();
  ArrayRef<int64_t> sizes = slice.getStaticSizes();
  ArrayRef<int64_t> strides = slice.getStaticStrides();
  auto isDynamic = [](int64_t value) { return ShapedType::isDynamic(value); };
  if (!sourceType || !sourceType.hasStaticShape() ||
      llvm::any_of(offsets, isDynamic) || llvm::any_of(sizes, isDynamic) ||
      llvm::any_of(strides, isDynamic))
    return std::nullopt;
  std::optional<SmallVector<APFloat>> source = readTableData(slice.getSource());
  if (!source)
    return std::nullopt;
  // Row-major walk over the box of `sizes`; a rank-reducing slice drops unit
  // extents only, which leaves the order unchanged.
  int64_t rank = sourceType.getRank();
  SmallVector<int64_t> weights(rank, 1);
  for (int64_t axis = rank - 2; axis >= 0; --axis)
    weights[axis] = weights[axis + 1] * sourceType.getDimSize(axis + 1);
  SmallVector<APFloat> values;
  values.reserve(type.getNumElements());
  SmallVector<int64_t> index(rank, 0);
  for (int64_t count = type.getNumElements(); count > 0; --count) {
    int64_t flat = 0;
    for (int64_t axis = 0; axis < rank; ++axis)
      flat += (offsets[axis] + index[axis] * strides[axis]) * weights[axis];
    values.push_back((*source)[flat]);
    for (int64_t axis = rank - 1; axis >= 0; --axis) {
      if (++index[axis] < sizes[axis])
        break;
      index[axis] = 0;
    }
  }
  return values;
}

/// The elements of `table` times `factor`, when the table's data can be read
/// (readTableData) and every product is finite and, for a nonzero entry,
/// nonzero: an entry that underflows to zero would lose what the rope
/// multiplies it with, which the separate multiply keeps.
std::optional<SmallVector<APFloat>> scaleTableData(Value table,
                                                   const APFloat &factor) {
  std::optional<SmallVector<APFloat>> data = readTableData(table);
  if (!isa<RankedTensorType>(table.getType()) || !data)
    return std::nullopt;
  for (APFloat &value : *data) {
    bool wasZero = value.isZero();
    value.multiply(factor, APFloat::rmNearestTiesToEven);
    if (!value.isFinite() || (!wasZero && !factor.isZero() && value.isZero()))
      return std::nullopt;
  }
  return data;
}

// hip.mul(rope(q), c) with c one constant, every channel rotating and
// constant tables -> rope(q) with the tables cos * c and sin * c. The rope
// result may be expanded back from [b, s, n * d] first.
struct FoldScaleIntoRope : public OpRewritePattern<MulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(MulOp mul,
                                PatternRewriter &rewriter) const override {
    if (mul->getNumResults() != 1)
      return rewriter.notifyMatchFailure(mul, "not in tensor form");
    for (auto [data, scale] : {std::pair(mul.getLhs(), mul.getRhs()),
                               std::pair(mul.getRhs(), mul.getLhs())}) {
      auto scaleType = dyn_cast<RankedTensorType>(scale.getType());
      auto scaleConstant = scale.getDefiningOp<ConstantOp>();
      if (!scaleType || !scaleType.hasStaticShape() ||
          scaleType.getNumElements() != 1 || !scaleConstant ||
          !isa<FloatType>(scaleType.getElementType()) ||
          data.getType() != mul->getResult(0).getType() || !data.hasOneUse())
        continue;
      auto expand = data.getDefiningOp<tensor::ExpandShapeOp>();
      Value ropeResult = expand ? expand.getSrc() : data;
      auto rope = ropeResult.getDefiningOp<RopeOp>();
      if (!rope || !ropeResult.hasOneUse())
        continue;
      std::optional<int64_t> headDim = getHeadDim(rope);
      auto cosType = dyn_cast<RankedTensorType>(rope.getCosCache().getType());
      if (!headDim || getRotaryDim(rope, *headDim) != *headDim || !cosType ||
          !cosType.hasStaticShape() ||
          cosType != rope.getSinCache().getType() ||
          scaleType.getElementType() != cosType.getElementType())
        continue;
      FailureOr<DenseElementsAttr> factor =
          readConstantData(scaleConstant, scaleType);
      if (failed(factor))
        continue;

      Location loc = mul.getLoc();
      APFloat value = *factor->getValues<APFloat>().begin();
      // The rope stores its result in the element type. Narrower than fp32,
      // that result can overflow, and the separate multiply keeps the
      // infinity where a scale below one in the tables would bring the
      // value back into range. A scale of at least one overflows in the
      // same cases, so only that is folded for such a type.
      Type element = cosType.getElementType();
      if (!element.isF32() && !element.isF64()) {
        APFloat magnitude = value;
        magnitude.clearSign();
        if (magnitude < APFloat(value.getSemantics(), 1))
          continue;
      }
      // Both tables are scaled before either constant is created: a match
      // that fails must leave the IR as it was.
      std::optional<SmallVector<APFloat>> cosData =
          scaleTableData(rope.getCosCache(), value);
      std::optional<SmallVector<APFloat>> sinData =
          scaleTableData(rope.getSinCache(), value);
      if (!cosData || !sinData)
        continue;
      Value cos = ConstantOp::create(rewriter, loc, cosType,
                                     DenseElementsAttr::get(cosType, *cosData))
                      .getResult();
      Value sin = ConstantOp::create(rewriter, loc, cosType,
                                     DenseElementsAttr::get(cosType, *sinData))
                      .getResult();
      auto inputType = cast<RankedTensorType>(rope.getInput().getType());
      Value init = tensor::EmptyOp::create(rewriter, loc, inputType.getShape(),
                                           inputType.getElementType());
      Value result =
          RopeOp::create(rewriter, loc, rope.getCtx(), rope.getInput(),
                         rope.getPositionIds(), cos, sin, init,
                         rope.getInterleavedAttr(), rope.getNumHeadsAttr(),
                         rope.getRotaryEmbeddingDimAttr())
              ->getResult(0);
      if (expand)
        result = tensor::ExpandShapeOp::create(
            rewriter, loc, expand.getResultType(), result,
            expand.getReassociationIndices());
      rewriter.replaceOp(mul, result);
      return success();
    }
    return rewriter.notifyMatchFailure(
        mul, "not a rope with constant tables scaled by one constant");
  }
};

} // namespace

void RopeOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                         MLIRContext *context) {
  patterns
      .add<AbsorbConcatPassThrough, AbsorbInsertPassThrough, FoldScaleIntoRope>(
          context);
}
