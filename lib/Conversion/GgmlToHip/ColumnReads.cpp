/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ColumnReads.cpp - Column windows read where they are --------------===//
//
// A projection's rows often hold several parts side by side (a latent
// query: each head's part the attention's latent product reads, then its
// rotated part). Taking a part is a slice of the rows' last extent, which
// bufferizes to a strided view the kernels after it cannot read: a copy
// makes it dense first. Here the kernels that can read a column window of
// wider rows read the part where the projection wrote it:
//
//   - a plain hip.quantize_q8_1 of a slice of rows' columns quantizes the
//     columns of the rows (input_offset);
//   - a hip.head_norm_rope of heads each a slice of rows' columns reads
//     each head from its share of the wider rows (input_offset).
//
// A transpose and its inverse, left by GGML's PERMUTE of a part and the
// per-head product's own permute back, are first folded away.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

/// The value `value` is a reshape of, through reshapes. Reshapes keep the
/// elements' order: a value and what it reshapes whose last extents are one
/// width hold the same rows, in order.
Value throughReshapes(Value value) {
  while (Operation *op = value.getDefiningOp()) {
    if (auto reshape = dyn_cast<tensor::ReshapeOp>(op))
      value = reshape.getSource();
    else if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(op))
      value = collapse.getSrc();
    else if (auto expand = dyn_cast<tensor::ExpandShapeOp>(op))
      value = expand.getSrc();
    else if (auto cast = dyn_cast<tensor::CastOp>(op))
      value = cast.getSource();
    else
      break;
  }
  return value;
}

/// Whether two index values are the same: equal constants, one value, or
/// one operation of the same operands (an extent computed twice).
bool sameIndex(OpFoldResult a, OpFoldResult b) {
  std::optional<int64_t> ca = getConstantIntValue(a);
  std::optional<int64_t> cb = getConstantIntValue(b);
  if (ca || cb)
    return ca == cb;
  auto va = dyn_cast<Value>(a), vb = dyn_cast<Value>(b);
  if (va == vb)
    return true;
  Operation *oa = va.getDefiningOp(), *ob = vb.getDefiningOp();
  return oa && ob && isMemoryEffectFree(oa) &&
         OperationEquivalence::isEquivalentTo(
             oa, ob, OperationEquivalence::ignoreValueEquivalence, nullptr,
             OperationEquivalence::IgnoreLocations) &&
         oa->getOperands() == ob->getOperands();
}

/// Whether `size` is `source`'s whole extent `dimension`.
bool wholeExtent(Value source, int64_t dimension, OpFoldResult size) {
  auto type = cast<RankedTensorType>(source.getType());
  if (!type.isDynamicDim(dimension))
    return getConstantIntValue(size) == type.getDimSize(dimension);
  if (auto dim = dyn_cast_or_null<tensor::DimOp>(
          dyn_cast<Value>(size) ? cast<Value>(size).getDefiningOp() : nullptr))
    if (dim.getSource() == source &&
        dim.getConstantIndex() == std::optional<int64_t>(dimension))
      return true;
  if (auto expand = source.getDefiningOp<tensor::ExpandShapeOp>())
    return sameIndex(expand.getMixedOutputShape()[dimension], size);
  return false;
}

/// A slice of the columns [offset, offset + width) of `source`'s rows, all of
/// them: a unit-stride slice of the last extent alone.
struct ColumnSlice {
  Value source;
  int64_t rowWidth = 0;
  int64_t offset = 0;
  int64_t width = 0;
};

std::optional<ColumnSlice> columnSliceOf(Value value) {
  auto slice = throughReshapes(value).getDefiningOp<tensor::ExtractSliceOp>();
  if (!slice || !slice.hasUnitStride())
    return std::nullopt;
  auto sourceType = slice.getSourceType();
  auto resultType = slice.getResultType();
  const int64_t rank = sourceType.getRank();
  if (resultType.getRank() != rank || !sourceType.getElementType().isF32() ||
      sourceType.isDynamicDim(rank - 1) || resultType.isDynamicDim(rank - 1))
    return std::nullopt;
  SmallVector<OpFoldResult> offsets = slice.getMixedOffsets();
  SmallVector<OpFoldResult> sizes = slice.getMixedSizes();
  for (int64_t d : llvm::seq<int64_t>(rank - 1))
    if (getConstantIntValue(offsets[d]) != 0 ||
        !wholeExtent(slice.getSource(), d, sizes[d]))
      return std::nullopt;
  std::optional<int64_t> offset = getConstantIntValue(offsets.back());
  if (!offset)
    return std::nullopt;
  return ColumnSlice{slice.getSource(), sourceType.getShape().back(), *offset,
                     resultType.getShape().back()};
}

/// `type` with its last extent `width`.
RankedTensorType withRowWidth(RankedTensorType type, int64_t width) {
  SmallVector<int64_t> shape(type.getShape());
  shape.back() = width;
  return RankedTensorType::get(shape, type.getElementType());
}

/// A transpose of a transpose that undoes it: the inner one's input.
struct FoldInverseTransposes final : OpRewritePattern<TransposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TransposeOp outer,
                                PatternRewriter &rewriter) const override {
    auto inner = outer.getInput().getDefiningOp<TransposeOp>();
    if (!inner || !outer.hasPureTensorSemantics() ||
        !inner.hasPureTensorSemantics() ||
        outer.getResultTensors().size() != 1 ||
        inner.getInput().getType() != outer.getResultTensors()[0].getType())
      return rewriter.notifyMatchFailure(outer, "not a tensor transpose pair");
    ArrayAttr innerPerm = inner.getPerm(), outerPerm = outer.getPerm();
    if (innerPerm.size() != outerPerm.size())
      return rewriter.notifyMatchFailure(outer, "ranks differ");
    for (auto [index, axis] : llvm::enumerate(outerPerm)) {
      const int64_t through = cast<IntegerAttr>(axis).getInt();
      if (through < 0 || through >= static_cast<int64_t>(innerPerm.size()) ||
          cast<IntegerAttr>(innerPerm[through]).getInt() !=
              static_cast<int64_t>(index))
        return rewriter.notifyMatchFailure(outer, "not the inverse");
    }
    rewriter.replaceOp(outer, inner.getInput());
    return success();
  }
};

/// A plain quantization of a slice of rows' columns: the quantization of the
/// rows' columns.
struct QuantizeColumns final : OpRewritePattern<QuantizeQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeQ8_1Op quantize,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<RankedTensorType>(quantize.getActivation().getType());
    if (!quantize.hasPureTensorSemantics() || !type ||
        type.getNumDynamicDims() > 1 || !isPlainQuantize(quantize) ||
        quantize.getInputOffset() != 0 ||
        type.getShape().back() != static_cast<int64_t>(quantize.getK()))
      return rewriter.notifyMatchFailure(quantize, "not a plain quantization");
    std::optional<ColumnSlice> slice = columnSliceOf(quantize.getActivation());
    if (!slice || slice->width != static_cast<int64_t>(quantize.getK()))
      return rewriter.notifyMatchFailure(quantize, "not a slice of columns");
    Location loc = quantize.getLoc();
    Value rows = reshapeElementsTo(rewriter, loc, slice->source,
                                   withRowWidth(type, slice->rowWidth));
    rewriter.modifyOpInPlace(quantize, [&] {
      quantize.getActivationMutable().assign(rows);
      quantize.setInputOffset(slice->offset);
    });
    return success();
  }
};

/// Heads each a slice of rows' columns, made ready: each read from its share
/// of the rows.
struct HeadColumns final : OpRewritePattern<HeadNormRopeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(HeadNormRopeOp head,
                                PatternRewriter &rewriter) const override {
    auto rowsType = dyn_cast<RankedTensorType>(head.getRows().getType());
    auto outputType = dyn_cast<RankedTensorType>(head.getOutput().getType());
    if (!head.hasPureTensorSemantics() || !rowsType || !outputType ||
        head.getInputOffset() != 0 || rowsType != outputType)
      return rewriter.notifyMatchFailure(head, "not heads of their own rows");
    const int64_t width = rowsType.getDimSize(1);
    int64_t headWidth = width;
    if (head.getCos())
      headWidth = width / head.getRopeHeads();
    else if (Value norm = head.getNorm())
      headWidth = cast<RankedTensorType>(norm.getType()).getNumElements();
    std::optional<ColumnSlice> slice = columnSliceOf(head.getRows());
    // A slice's row is then one head: row t's head h its row t * H + h.
    if (!slice || slice->width != headWidth)
      return rewriter.notifyMatchFailure(head, "not heads sliced from rows");
    const int64_t heads = width / headWidth;
    Location loc = head.getLoc();
    Value rows =
        reshapeElementsTo(rewriter, loc, slice->source,
                          withRowWidth(rowsType, heads * slice->rowWidth));
    rewriter.modifyOpInPlace(head, [&] {
      head.getRowsMutable().assign(rows);
      head.setInputOffset(slice->offset);
    });
    return success();
  }
};

} // namespace

void populateHipColumnReadPatterns(RewritePatternSet &patterns) {
  patterns.add<FoldInverseTransposes, QuantizeColumns, HeadColumns>(
      patterns.getContext());
}

} // namespace hip
} // namespace mlir
