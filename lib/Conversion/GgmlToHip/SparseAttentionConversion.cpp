/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- SparseAttentionConversion.cpp - GGML sparse attention to HIP -------===//
//
// GGML's LIGHTNING_INDEXER and TOP_K_MASK (the indexer of DeepSeek-V3.2/V4's
// and Qwen3.8's sparse attention, and the mask it leaves the attention) as
// hip-ep's general operations: products, a rectifier, gathers and a scatter.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include <limits>

namespace mlir::hip {
namespace {

/// `value` reshaped to `sizes`, static or not.
Value reshapeTo(PatternRewriter &rewriter, Location loc, Value value,
                ArrayRef<OpFoldResult> sizes) {
  SmallVector<int64_t> shape;
  for (OpFoldResult size : sizes)
    shape.push_back(getConstantIntValue(size).value_or(ShapedType::kDynamic));
  auto type = RankedTensorType::get(
      shape, cast<RankedTensorType>(value.getType()).getElementType());
  // (Two types alike say the extents are only when every one is a number.)
  if (type == value.getType() && type.hasStaticShape())
    return value;
  return reshapeTensor(rewriter, loc, value, type, sizes);
}

/// `size` times `factor`, plus `bias`: folded when `size` is static.
OpFoldResult affineOf(PatternRewriter &rewriter, Location loc,
                      OpFoldResult size, int64_t factor, int64_t bias = 0) {
  if (std::optional<int64_t> value = getConstantIntValue(size))
    return rewriter.getIndexAttr(*value * factor + bias);
  Value result = arith::MulIOp::create(
      rewriter, loc, getValueOrCreateConstantIndexOp(rewriter, loc, size),
      arith::ConstantIndexOp::create(rewriter, loc, factor));
  if (bias != 0)
    result = arith::AddIOp::create(
        rewriter, loc, result,
        arith::ConstantIndexOp::create(rewriter, loc, bias));
  return result;
}

/// `lhs` times `rhs`, and `lhs` plus `rhs`: folded when both are static.
OpFoldResult productOf(PatternRewriter &rewriter, Location loc,
                       OpFoldResult lhs, OpFoldResult rhs) {
  std::optional<int64_t> a = getConstantIntValue(lhs);
  std::optional<int64_t> b = getConstantIntValue(rhs);
  if (a && b)
    return rewriter.getIndexAttr(*a * *b);
  return arith::MulIOp::create(
             rewriter, loc, getValueOrCreateConstantIndexOp(rewriter, loc, lhs),
             getValueOrCreateConstantIndexOp(rewriter, loc, rhs))
      .getResult();
}
OpFoldResult sumOf(PatternRewriter &rewriter, Location loc, OpFoldResult lhs,
                   OpFoldResult rhs) {
  std::optional<int64_t> a = getConstantIntValue(lhs);
  std::optional<int64_t> b = getConstantIntValue(rhs);
  if (a && b)
    return rewriter.getIndexAttr(*a + *b);
  return arith::AddIOp::create(
             rewriter, loc, getValueOrCreateConstantIndexOp(rewriter, loc, lhs),
             getValueOrCreateConstantIndexOp(rewriter, loc, rhs))
      .getResult();
}

Value emptyOf(PatternRewriter &rewriter, Location loc,
              ArrayRef<OpFoldResult> sizes, Type element) {
  return tensor::EmptyOp::create(rewriter, loc, sizes, element);
}

/// A device constant of `shape` holding `value`.
Value splat(PatternRewriter &rewriter, Location loc, ArrayRef<int64_t> shape,
            Type element, double value) {
  auto type = RankedTensorType::get(shape, element);
  Attribute scalar = isa<FloatType>(element)
                         ? Attribute(rewriter.getFloatAttr(element, value))
                         : Attribute(rewriter.getIntegerAttr(
                               element, static_cast<int64_t>(value)));
  return hip::ConstantOp::create(rewriter, loc, type,
                                 DenseElementsAttr::get(type, scalar))
      .getResult();
}

/// The indexer's scores: per token, the sum over its heads of each head's
/// weight times the rectified dot product of the head's query and the key,
/// plus the mask.
///
///   qk     = hip.matmul(q : S x (T*H) x D, k : S x N x D, transB)
///   scores = hip.matmul(w : S x T x 1 x H, relu(qk) : S x T x H x N)
///   result = scores + cast(mask)
struct LightningIndexerToHip final
    : OpRewritePattern<ggml::LightningIndexerOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::LightningIndexerOp op,
                                PatternRewriter &rewriter) const override {
    auto qType = cast<RankedTensorType>(op.getQ().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    // Tensor types spell GGML's dimensions outermost first: q [S, T, H, D],
    // k [S, N, 1, D], weights [S, 1, T, H], mask [S', 1, T, N].
    const int64_t streams = qType.getDimSize(0);
    const int64_t heads = qType.getDimSize(2);
    const int64_t width = qType.getDimSize(3);
    if (ShapedType::isDynamic(streams) || ShapedType::isDynamic(heads) ||
        ShapedType::isDynamic(width))
      return op.emitOpError(
          "HIP lowering requires static streams, heads and width");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    Type f32 = rewriter.getF32Type();
    const OpFoldResult s = rewriter.getIndexAttr(streams);
    const OpFoldResult h = rewriter.getIndexAttr(heads);
    const OpFoldResult d = rewriter.getIndexAttr(width);
    const OpFoldResult one = rewriter.getIndexAttr(1);
    const OpFoldResult tokens =
        tensor::getMixedSize(rewriter, loc, op.getQ(), 1);
    const OpFoldResult keys = tensor::getMixedSize(rewriter, loc, op.getK(), 1);
    const OpFoldResult rows = affineOf(rewriter, loc, tokens, heads);

    Value q = reshapeTo(rewriter, loc, op.getQ(), {s, rows, d});
    Value k = castTensor(rewriter, loc, *context, op.getK(), f32);
    k = reshapeTo(rewriter, loc, k, {s, keys, d});
    Value qk = MatmulOp::create(rewriter, loc, *context, q, k,
                                emptyOf(rewriter, loc, {s, rows, keys}, f32),
                                /*transA=*/0, /*transB=*/1)
                   .getResultTensors()
                   .front();
    Value rectified =
        LeakyReluOp::create(rewriter, loc, TypeRange{qk.getType()}, *context,
                            qk, emptyOf(rewriter, loc, {s, rows, keys}, f32),
                            rewriter.getF64FloatAttr(0.0))
            .getResultTensors()
            .front();
    rectified = reshapeTo(rewriter, loc, rectified, {s, tokens, h, keys});
    Value weights =
        reshapeTo(rewriter, loc, op.getWeights(), {s, tokens, one, h});
    Value scores =
        MatmulOp::create(rewriter, loc, *context, weights, rectified,
                         emptyOf(rewriter, loc, {s, tokens, one, keys}, f32),
                         /*transA=*/0, /*transB=*/0)
            .getResultTensors()
            .front();
    scores = reshapeTo(rewriter, loc, scores, {s, one, tokens, keys});
    Value mask = castTensor(rewriter, loc, *context, op.getMask(), f32);
    Value init = createGgmlEmptyTensor(rewriter, loc, resultType, scores);
    if (!init)
      return failure();
    rewriter.replaceOp(
        op, AddOp::create(rewriter, loc, *context, scores, mask, init)
                .getResultTensors()
                .front());
    return success();
  }
};

/// A mask that keeps only the picked cells, in a row of each of the picks'
/// rows: which cells to keep is a scatter of ones (the cells of dead picks
/// and those outside the row zeros); the kept cells take the mask's values
/// and the rest minus infinity.
struct TopKMaskToHip final : OpRewritePattern<ggml::TopKMaskOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::TopKMaskOp op,
                                PatternRewriter &rewriter) const override {
    auto maskType = cast<RankedTensorType>(op.getMask().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    // Tensor types, outermost first: mask [1, 1, 1|R, N], top_k [1, 1, R,
    // P], score [1, 1, R, Q], blocks [1, 1, Q, L], extra [1, 1, R, E].
    const auto leadingOnes = [](Value value) {
      if (!value)
        return true;
      auto type = cast<RankedTensorType>(value.getType());
      return type.getDimSize(0) == 1 && type.getDimSize(1) == 1;
    };
    const int64_t maskRows = maskType.getDimSize(2);
    Value blocks = op.getBlocks();
    Value extra = op.getExtra();
    if (!leadingOnes(op.getMask()) || !leadingOnes(op.getTopK()) ||
        !leadingOnes(op.getScore()) || !leadingOnes(blocks) ||
        !leadingOnes(extra) ||
        (maskRows != 1 &&
         !haveEquivalentGgmlDimensionExtent(op.getMask(), 2, op.getTopK(), 2)))
      return op.emitOpError("HIP lowering takes one plane of rows and a mask "
                            "of one row or one a row");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    Type i32 = rewriter.getI32Type();
    Type i1 = rewriter.getI1Type();
    Type f32 = rewriter.getF32Type();
    const OpFoldResult one = rewriter.getIndexAttr(1);
    const OpFoldResult rows =
        tensor::getMixedSize(rewriter, loc, op.getTopK(), 2);
    const OpFoldResult cells =
        tensor::getMixedSize(rewriter, loc, op.getMask(), 3);

    // The column past the last, where what is not kept goes, and the count
    // of picks, as device tensors.
    const auto scalar = [&](Value index) -> Value {
      Value value = arith::IndexCastOp::create(rewriter, loc,
                                               rewriter.getI64Type(), index);
      return tensor::FromElementsOp::create(
          rewriter, loc, RankedTensorType::get({}, rewriter.getI64Type()),
          ValueRange{value});
    };
    const auto deviceIndex = [&](OpFoldResult size) -> Value {
      Value index = getValueOrCreateConstantIndexOp(rewriter, loc, size);
      Value next = arith::AddIOp::create(
          rewriter, loc, index,
          arith::ConstantIndexOp::create(rewriter, loc, 1));
      Value value =
          RangeOp::create(
              rewriter, loc,
              TypeRange{RankedTensorType::get({1}, rewriter.getI64Type())},
              *context, scalar(index), scalar(next),
              scalar(arith::ConstantIndexOp::create(rewriter, loc, 1)),
              emptyOf(rewriter, loc, {one}, rewriter.getI64Type()))
              ->getResult(0);
      value = castTensor(rewriter, loc, *context, value, i32);
      return reshapeTo(rewriter, loc, value, {one, one});
    };
    Value dump = deviceIndex(cells);
    const auto select = [&](Value condition, Value indices, Value otherwise,
                            ArrayRef<OpFoldResult> sizes) {
      return WhereOp::create(rewriter, loc, *context, condition, indices,
                             otherwise, emptyOf(rewriter, loc, sizes, i32))
          ->getResult(0);
    };
    const auto keepWhere = [&](Value condition, Value indices,
                               ArrayRef<OpFoldResult> sizes) {
      return select(condition, indices, dump, sizes);
    };
    const auto less = [&](Value lhs, Value rhs, ArrayRef<OpFoldResult> sizes) {
      return LessOp::create(rewriter, loc, *context, lhs, rhs,
                            emptyOf(rewriter, loc, sizes, i1))
          ->getResult(0);
    };

    // A pick outside the picks keeps nothing (and is read as pick zero); nor
    // does one whose score is minus infinity.
    const OpFoldResult pickRow =
        tensor::getMixedSize(rewriter, loc, op.getTopK(), 3);
    const OpFoldResult members =
        blocks ? tensor::getMixedSize(rewriter, loc, blocks, 3) : one;
    const OpFoldResult pickCells = productOf(rewriter, loc, pickRow, members);
    Value chosen = reshapeTo(rewriter, loc, op.getTopK(), {rows, pickRow});
    SmallVector<Value> pickConditions;
    if (blocks || op.getScore()) {
      const OpFoldResult pickCount =
          blocks ? tensor::getMixedSize(rewriter, loc, blocks, 2)
                 : tensor::getMixedSize(rewriter, loc, op.getScore(), 3);
      pickConditions.push_back(
          less(chosen, deviceIndex(pickCount), {rows, pickRow}));
      pickConditions.push_back(
          less(splat(rewriter, loc, {1, 1}, i32, -1), chosen, {rows, pickRow}));
      Value zero = splat(rewriter, loc, {1, 1}, i32, 0);
      for (Value condition : pickConditions)
        chosen = select(condition, chosen, zero, {rows, pickRow});
    }
    if (Value score = op.getScore()) {
      Value scores =
          reshapeTo(rewriter, loc, score,
                    {rows, tensor::getMixedSize(rewriter, loc, score, 3)});
      Value picked =
          GatherElementsOp::create(rewriter, loc, *context, scores, chosen,
                                   emptyOf(rewriter, loc, {rows, pickRow}, f32),
                                   rewriter.getI64IntegerAttr(1))
              ->getResult(0);
      pickConditions.push_back(
          less(splat(rewriter, loc, {1, 1}, f32,
                     -std::numeric_limits<double>::infinity()),
               picked, {rows, pickRow}));
    }

    // The cells of each pick: the pick, or the members of its block.
    Value cellsOfPicks = chosen;
    if (blocks) {
      const OpFoldResult flatPicks = productOf(rewriter, loc, rows, pickRow);
      Value table =
          reshapeTo(rewriter, loc, blocks,
                    {tensor::getMixedSize(rewriter, loc, blocks, 2), members});
      Value flat = reshapeTo(rewriter, loc, chosen, {flatPicks});
      Value members2 =
          GatherOp::create(rewriter, loc, *context, table, flat,
                           emptyOf(rewriter, loc, {flatPicks, members}, i32),
                           rewriter.getI64IntegerAttr(0))
              ->getResult(0);
      cellsOfPicks = reshapeTo(rewriter, loc, members2, {rows, pickCells});
    }
    for (Value condition : pickConditions) {
      if (blocks) {
        // A pick's condition for each of its members.
        condition = reshapeTo(rewriter, loc, condition, {rows, pickRow, one});
        const SmallVector<OpFoldResult> sizes = {rows, pickRow, members};
        condition = ExpandOp::create(rewriter, loc, *context, condition,
                                     shapeTensor(rewriter, loc, sizes),
                                     emptyOf(rewriter, loc, sizes, i1))
                        ->getResult(0);
        condition = reshapeTo(rewriter, loc, condition, {rows, pickCells});
      }
      cellsOfPicks = keepWhere(condition, cellsOfPicks, {rows, pickCells});
    }

    // Ones at the kept cells, zeros elsewhere: scatters of the larger of what
    // lands on a cell - a one at each kept cell, a zero at cell zero for a
    // cell outside the row (a column past the row would leave a strided slice
    // of the marks) - the picks' cells, then the extra cells.
    const auto filled = [&](ArrayRef<OpFoldResult> sizes, double value) {
      Value shape = shapeTensor(rewriter, loc, sizes);
      return ExpandOp::create(rewriter, loc, *context,
                              splat(rewriter, loc, {1, 1}, f32, value), shape,
                              emptyOf(rewriter, loc, sizes, f32))
          ->getResult(0);
    };
    const auto mark = [&](Value marks, Value kept, OpFoldResult count) {
      const SmallVector<OpFoldResult> sizes = {rows, count};
      // A cell before the row is past it too.
      kept = keepWhere(less(splat(rewriter, loc, {1, 1}, i32, -1), kept, sizes),
                       kept, sizes);
      Value alive = less(kept, dump, sizes);
      Value cellsOfKept =
          select(alive, kept, splat(rewriter, loc, {1, 1}, i32, 0), sizes);
      Value ones = WhereOp::create(rewriter, loc, *context, alive,
                                   splat(rewriter, loc, {1, 1}, f32, 1.0),
                                   splat(rewriter, loc, {1, 1}, f32, 0.0),
                                   emptyOf(rewriter, loc, sizes, f32))
                       ->getResult(0);
      return ScatterElementsOp::create(
                 rewriter, loc, *context, marks, cellsOfKept, ones,
                 emptyOf(rewriter, loc, {rows, cells}, f32),
                 rewriter.getI64IntegerAttr(1), rewriter.getStringAttr("max"))
          ->getResult(0);
    };
    Value marks = mark(filled({rows, cells}, 0.0), cellsOfPicks, pickCells);
    if (extra) {
      const OpFoldResult extraCells =
          tensor::getMixedSize(rewriter, loc, extra, 3);
      marks = mark(marks, reshapeTo(rewriter, loc, extra, {rows, extraCells}),
                   extraCells);
    }
    Value keep =
        less(splat(rewriter, loc, {1, 1}, f32, 0.5), marks, {rows, cells});

    Type element = resultType.getElementType();
    Value mask = reshapeTo(
        rewriter, loc, op.getMask(),
        {tensor::getMixedSize(rewriter, loc, op.getMask(), 2), cells});
    Value masked =
        WhereOp::create(rewriter, loc, *context, keep, mask,
                        splat(rewriter, loc, {1, 1}, element,
                              -std::numeric_limits<double>::infinity()),
                        emptyOf(rewriter, loc, {rows, cells}, element))
            ->getResult(0);
    rewriter.replaceOp(
        op, reshapeTo(rewriter, loc, masked, {one, one, rows, cells}));
    return success();
  }
};

} // namespace

void populateGgmlSparseAttentionConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<LightningIndexerToHip, TopKMaskToHip>(patterns.getContext());
}

} // namespace mlir::hip
