/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- HeadRowsFusion.cpp - Attention heads made ready in one pass --------===//
//
// Before attention a layer's query and key heads may each be RMS-normalized
// by a weight, are rotated, and the keys (with the values) written into
// their caches; a query may be scaled by a constant. Each of those is a
// pass over the rows of its own. Here they become one:
//
//   - a hip.rope, and the per-head hip.rms_norm its rows alone are a
//     reshape of, become a hip.head_norm_rope;
//   - rows a hip.set_rows alone writes, reshaped from a hip.head_norm_rope or
//     a per-head hip.rms_norm, are made ready by the write itself;
//   - a query hip.token_major_gqa alone reads, a hip.mul of rows by a
//     constant, is the rows, the constant folded into the attention's scale.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

/// The value `value` is a reshape of, through reshapes, and those reshapes
/// (nearest first).
Value throughReshapes(Value value, SmallVectorImpl<Operation *> &reshapes) {
  while (Operation *op = value.getDefiningOp()) {
    Value source;
    if (auto reshape = dyn_cast<tensor::ReshapeOp>(op))
      source = reshape.getSource();
    else if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(op))
      source = collapse.getSrc();
    else if (auto expand = dyn_cast<tensor::ExpandShapeOp>(op))
      source = expand.getSrc();
    else if (auto cast = dyn_cast<tensor::CastOp>(op))
      source = cast.getSource();
    else
      break;
    reshapes.push_back(op);
    value = source;
  }
  return value;
}

/// Whether `value`'s only readers are `reader` and shape queries of it.
bool onlyReadBy(Value value, Operation *reader) {
  for (Operation *user : value.getUsers())
    if (user != reader && !isa<tensor::DimOp>(user))
      return false;
  return true;
}

/// A producer of `value`'s rows through reshapes no one else reads.
struct Chain {
  Value source;
  SmallVector<Operation *> reshapes;
};

std::optional<Chain> exclusiveChain(Value value, Operation *reader) {
  Chain chain;
  chain.source = throughReshapes(value, chain.reshapes);
  Operation *next = reader;
  for (Operation *reshape : chain.reshapes) {
    if (!onlyReadBy(reshape->getResult(0), next))
      return std::nullopt;
    next = reshape;
  }
  if (!onlyReadBy(chain.source, next))
    return std::nullopt;
  return chain;
}

/// The product of `type`'s static extents.
int64_t staticProduct(RankedTensorType type) {
  int64_t product = 1;
  for (int64_t extent : type.getShape())
    if (!ShapedType::isDynamic(extent))
      product *= extent;
  return product;
}

/// Points the shape queries of a chain about to go at `base`, the value its
/// rows came from: each of the chain's values holds `base`'s elements, so
/// its one dynamic extent is their count over its static ones'.
void redirectExtents(PatternRewriter &rewriter, const Chain &chain,
                     Value base) {
  auto baseType = cast<RankedTensorType>(base.getType());
  std::optional<int64_t> baseDynamic;
  for (int64_t i : llvm::seq<int64_t>(baseType.getRank()))
    if (baseType.isDynamicDim(i))
      baseDynamic = i;
  SmallVector<Value> values{chain.source};
  for (Operation *reshape : llvm::reverse(chain.reshapes))
    values.push_back(reshape->getResult(0));
  for (Value value : values) {
    auto type = cast<RankedTensorType>(value.getType());
    for (Operation *user : llvm::make_early_inc_range(value.getUsers())) {
      auto dim = dyn_cast<tensor::DimOp>(user);
      if (!dim)
        continue;
      std::optional<int64_t> index = dim.getConstantIndex();
      if (!index || *index >= type.getRank())
        continue;
      Location loc = dim.getLoc();
      rewriter.setInsertionPoint(dim);
      if (!type.isDynamicDim(*index)) {
        rewriter.replaceOp(dim, arith::ConstantIndexOp::create(
                                    rewriter, loc, type.getDimSize(*index)));
        continue;
      }
      if (type.getNumDynamicDims() != 1 || baseType.getNumDynamicDims() > 1)
        continue;
      // The base's element count, then this value's dynamic share of it.
      Value elements = arith::ConstantIndexOp::create(rewriter, loc,
                                                      staticProduct(baseType));
      if (baseDynamic)
        elements = arith::MulIOp::create(
            rewriter, loc,
            tensor::DimOp::create(rewriter, loc, base, *baseDynamic), elements);
      Value extent = arith::DivUIOp::create(
          rewriter, loc, elements,
          arith::ConstantIndexOp::create(rewriter, loc, staticProduct(type)));
      rewriter.replaceOp(dim, extent);
    }
  }
}

/// The rows [T, W] `base` holds: T, its element count over W.
Value rowCount(PatternRewriter &rewriter, Location loc, Value base,
               int64_t width) {
  auto type = cast<RankedTensorType>(base.getType());
  Value elements =
      arith::ConstantIndexOp::create(rewriter, loc, staticProduct(type));
  for (int64_t i : llvm::seq<int64_t>(type.getRank()))
    if (type.isDynamicDim(i))
      elements = arith::MulIOp::create(
          rewriter, loc, tensor::DimOp::create(rewriter, loc, base, i),
          elements);
  return arith::DivUIOp::create(
      rewriter, loc, elements,
      arith::ConstantIndexOp::create(rewriter, loc, width));
}

void eraseChain(PatternRewriter &rewriter, const Chain &chain) {
  for (Operation *reshape : chain.reshapes)
    if (reshape->use_empty())
      rewriter.eraseOp(reshape);
  if (Operation *producer = chain.source.getDefiningOp())
    if (producer->use_empty())
      rewriter.eraseOp(producer);
}

/// The rows [T, W] `value` (F32, T * W elements, W static) holds: T static
/// when `value`'s extents all are, `tokens` otherwise.
RankedTensorType rowsTypeOf(Value value, int64_t width) {
  auto type = cast<RankedTensorType>(value.getType());
  const int64_t tokens = type.hasStaticShape() ? type.getNumElements() / width
                                               : ShapedType::kDynamic;
  return RankedTensorType::get({tokens, width}, type.getElementType());
}

/// `value` as its rows [T, W], T `tokens`.
Value asRows(PatternRewriter &rewriter, Location loc, Value value, Value tokens,
             int64_t width) {
  auto type = cast<RankedTensorType>(value.getType());
  const RankedTensorType rowsType = rowsTypeOf(value, width);
  if (type == rowsType)
    return value;
  ReassociationIndices all;
  for (int64_t i : llvm::seq<int64_t>(type.getRank()))
    all.push_back(i);
  Value flat = tensor::CollapseShapeOp::create(
      rewriter, loc, value, ArrayRef<ReassociationIndices>{all});
  const OpFoldResult rowCount =
      rowsType.isDynamicDim(0)
          ? OpFoldResult(tokens)
          : OpFoldResult(rewriter.getIndexAttr(rowsType.getDimSize(0)));
  return tensor::ExpandShapeOp::create(
      rewriter, loc, rowsType, flat, ArrayRef<ReassociationIndices>{{0, 1}},
      ArrayRef<OpFoldResult>{rowCount, rewriter.getIndexAttr(width)});
}

/// Rows [T, W] whose leading extents are 1 but for one, the rows' T.
bool rowShaped(RankedTensorType type, int64_t width) {
  if (!type || !type.getElementType().isF32() || type.getRank() < 1)
    return false;
  int64_t fixed = 1;
  for (int64_t extent : type.getShape())
    if (!ShapedType::isDynamic(extent))
      fixed *= extent;
  return type.getNumDynamicDims() <= 1 && fixed % width == 0;
}

/// A per-head RMS norm: over the last extent D of its F32 input, by an F32
/// weight of D values; D divides W.
bool isHeadNorm(RmsNormOp norm, int64_t width) {
  auto inputType = dyn_cast<RankedTensorType>(norm.getInput().getType());
  auto scaleType = dyn_cast<RankedTensorType>(norm.getScale().getType());
  if (!inputType || !scaleType || !inputType.getElementType().isF32() ||
      !scaleType.getElementType().isF32() || !scaleType.hasStaticShape() ||
      norm.getResultTensors().size() != 1)
    return false;
  const int64_t rank = inputType.getRank();
  // (The attribute's getter is unsigned; -1 is the last axis.)
  const int64_t requested = static_cast<int64_t>(norm.getAxis());
  const int64_t axis = requested < 0 ? requested + rank : requested;
  if (axis != rank - 1 || inputType.isDynamicDim(rank - 1))
    return false;
  const int64_t heads = inputType.getDimSize(rank - 1);
  return scaleType.getNumElements() == heads && width % heads == 0 &&
         rowShaped(inputType, width);
}

/// The weight of a per-head norm as F32 [D].
Value headNormWeight(PatternRewriter &rewriter, Location loc, RmsNormOp norm) {
  auto type = cast<RankedTensorType>(norm.getScale().getType());
  if (type.getRank() == 1)
    return norm.getScale();
  ReassociationIndices all;
  for (int64_t i : llvm::seq<int64_t>(type.getRank()))
    all.push_back(i);
  return tensor::CollapseShapeOp::create(rewriter, loc, norm.getScale(),
                                         ArrayRef<ReassociationIndices>{all});
}

/// hip.rope [1, T, W] by its own tokens' angles, and the per-head RMS norm
/// its rows alone are a reshape of, as one hip.head_norm_rope.
struct FormHeadNormRope final : OpRewritePattern<RopeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(RopeOp rope,
                                PatternRewriter &rewriter) const override {
    if (rope.getPositionIds() || !rope.hasPureTensorSemantics() ||
        rope.getResultTensors().size() != 1)
      return rewriter.notifyMatchFailure(rope, "requires a tensor rotation by "
                                               "its tokens' angles");
    auto inputType = dyn_cast<RankedTensorType>(rope.getInput().getType());
    if (!inputType || inputType.getRank() != 3 ||
        inputType.getDimSize(0) != 1 || inputType.isDynamicDim(2) ||
        !inputType.getElementType().isF32())
      return rewriter.notifyMatchFailure(rope, "requires F32 rows [1, T, W]");
    const int64_t width = inputType.getDimSize(2);
    const int64_t heads = rope.getNumHeads();
    const int64_t rotary = rope.getRotaryEmbeddingDim();
    if (heads <= 0 || width % heads != 0 || rotary <= 0 || rotary % 2 != 0 ||
        rotary > width / heads)
      return rewriter.notifyMatchFailure(rope, "unsupported rotation");
    for (Value angles : {rope.getCosCache(), rope.getSinCache()}) {
      auto type = dyn_cast<RankedTensorType>(angles.getType());
      if (!type || !type.getElementType().isF32())
        return rewriter.notifyMatchFailure(rope, "requires F32 angles");
    }

    Location loc = rope.getLoc();
    rewriter.setInsertionPoint(rope);
    // The norm of the rotated heads its rows are, when nothing else reads it.
    std::optional<Chain> chain = exclusiveChain(rope.getInput(), rope);
    RmsNormOp norm =
        chain ? chain->source.getDefiningOp<RmsNormOp>() : RmsNormOp();
    if (norm &&
        (!norm.hasPureTensorSemantics() || !isHeadNorm(norm, width) ||
         cast<RankedTensorType>(norm.getInput().getType()).getShape().back() !=
             width / heads))
      norm = RmsNormOp();
    const Value base = norm ? norm.getInput() : rope.getInput();
    Value tokens = rowCount(rewriter, loc, base, width);
    Value rows = asRows(rewriter, loc, base, tokens, width);
    Value weight = norm ? headNormWeight(rewriter, loc, norm) : Value();
    auto rowsType = cast<RankedTensorType>(rows.getType());
    Value init =
        rowsType.isDynamicDim(0)
            ? tensor::EmptyOp::create(rewriter, loc, rowsType,
                                      ValueRange{tokens})
            : tensor::EmptyOp::create(rewriter, loc, rowsType, ValueRange{});
    auto head = HeadNormRopeOp::create(
        rewriter, loc, TypeRange{rows.getType()}, rope.getCtx(), rows,
        rope.getCosCache(), rope.getSinCache(), weight, init,
        rope.getInterleaved(), heads, rotary,
        norm ? norm.getEpsilon() : APFloat(0.0f), APFloat(1.0f));
    const OpFoldResult rowCount =
        inputType.isDynamicDim(1)
            ? OpFoldResult(tokens)
            : OpFoldResult(rewriter.getIndexAttr(inputType.getDimSize(1)));
    Value rotated = tensor::ExpandShapeOp::create(
        rewriter, loc, inputType, head.getResultTensors().front(),
        ArrayRef<ReassociationIndices>{{0, 1}, {2}},
        ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1), rowCount,
                               rewriter.getIndexAttr(width)});
    if (rotated.getType() != rope.getResultTensors().front().getType())
      rotated = tensor::CastOp::create(
          rewriter, loc, rope.getResultTensors().front().getType(), rotated);
    rewriter.replaceOp(rope, rotated);
    if (norm) {
      redirectExtents(rewriter, *chain, norm.getInput());
      eraseChain(rewriter, *chain);
    }
    return success();
  }
};

/// Rows a hip.set_rows alone writes, reshaped from a hip.head_norm_rope of
/// scale one or from a per-head hip.rms_norm, made ready by the write.
struct FuseHeadRowsIntoSetRows final : OpRewritePattern<SetRowsOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SetRowsOp write,
                                PatternRewriter &rewriter) const override {
    if (write.getCos() || write.getNorm() || !write.hasPureTensorSemantics())
      return rewriter.notifyMatchFailure(write, "requires a plain write");
    std::optional<Chain> chain = exclusiveChain(write.getRows(), write);
    if (!chain)
      return rewriter.notifyMatchFailure(write, "the rows have other readers");
    const int64_t width =
        cast<RankedTensorType>(write.getRows().getType()).getDimSize(1);
    Location loc = write.getLoc();
    rewriter.setInsertionPoint(write);

    Value rows, base, cos, sin, weight;
    int64_t interleaved = 0, heads = 1, rotary = 0;
    APFloat epsilon(0.0f);
    if (auto head = chain->source.getDefiningOp<HeadNormRopeOp>()) {
      if (!head.hasPureTensorSemantics() ||
          head.getScale().convertToFloat() != 1.0f)
        return rewriter.notifyMatchFailure(write, "requires a scale of one");
      rows = base = head.getRows();
      cos = head.getCos();
      sin = head.getSin();
      weight = head.getNorm();
      interleaved = head.getInterleaved();
      heads = head.getRopeHeads();
      rotary = head.getRotaryDim();
      epsilon = head.getEpsilon();
    } else if (auto norm = chain->source.getDefiningOp<RmsNormOp>()) {
      if (!norm.hasPureTensorSemantics() || !isHeadNorm(norm, width))
        return rewriter.notifyMatchFailure(write, "requires a per-head norm");
      base = norm.getInput();
      rows = asRows(rewriter, loc, base, rowCount(rewriter, loc, base, width),
                    width);
      weight = headNormWeight(rewriter, loc, norm);
      epsilon = norm.getEpsilon();
    } else {
      return rewriter.notifyMatchFailure(write, "nothing to fold");
    }
    if (rows.getType() != write.getRows().getType())
      rows = tensor::CastOp::create(rewriter, loc, write.getRows().getType(),
                                    rows);
    auto fused = SetRowsOp::create(
        rewriter, loc, write.getResultTypes(), write.getCtx(), rows,
        write.getIndices(), write.getDestination(), cos, sin, weight,
        write.getOutput(), interleaved, heads, rotary, epsilon);
    rewriter.replaceOp(write, fused.getResults());
    redirectExtents(rewriter, *chain, base);
    eraseChain(rewriter, *chain);
    return success();
  }
};

/// The F32 value of a splat constant, if `value` is one.
std::optional<float> splatConstant(Value value) {
  auto constant = value.getDefiningOp<ConstantOp>();
  if (!constant || !constant.getValue())
    return std::nullopt;
  auto dense = dyn_cast<DenseElementsAttr>(*constant.getValue());
  if (!dense || !dense.isSplat() || !dense.getElementType().isF32())
    return std::nullopt;
  return dense.getSplatValue<float>();
}

/// A query the attention alone reads that is rows times a constant: the
/// rows, the constant folded into the attention's scale.
struct FoldQueryScale final : OpRewritePattern<TokenMajorGqaOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TokenMajorGqaOp attention,
                                PatternRewriter &rewriter) const override {
    auto mul = attention.getQuery().getDefiningOp<MulOp>();
    if (!mul || !mul.hasPureTensorSemantics() ||
        mul.getResultTensors().size() != 1 ||
        !onlyReadBy(attention.getQuery(), attention))
      return rewriter.notifyMatchFailure(attention, "requires a scaled query");
    Value lhs = mul.getLhs(), rhs = mul.getRhs();
    std::optional<float> factor = splatConstant(rhs);
    Value rows = lhs;
    if (!factor) {
      factor = splatConstant(lhs);
      rows = rhs;
    }
    if (!factor || rows.getType() != attention.getQuery().getType())
      return rewriter.notifyMatchFailure(attention, "requires rows times a "
                                                    "constant");
    rewriter.modifyOpInPlace(attention, [&] {
      attention.getQueryMutable().assign(rows);
      attention.setScale(
          APFloat(attention.getScale().convertToFloat() * *factor));
    });
    // The product's extents are the rows'.
    for (Operation *user :
         llvm::make_early_inc_range(mul.getResultTensors().front().getUsers()))
      if (auto dim = dyn_cast<tensor::DimOp>(user))
        rewriter.modifyOpInPlace(dim,
                                 [&] { dim.getSourceMutable().assign(rows); });
    if (mul->use_empty())
      rewriter.eraseOp(mul);
    return success();
  }
};

} // namespace

void populateHipHeadRowsFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FormHeadNormRope, FuseHeadRowsIntoSetRows, FoldQueryScale>(
      patterns.getContext());
}

} // namespace hip
} // namespace mlir
