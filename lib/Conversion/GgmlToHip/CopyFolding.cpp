/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- CopyFolding.cpp - Copies of values already dense -------*- C++ -*-===//
//
// GGML's CONT of a view becomes an identity hip.transpose: a copy that makes
// the view's elements dense for the kernels after it. A value a HIP operation
// produced (reshaped or not) is dense already, so the copy of it is the value
// itself.
//
// Copies of a whole state the IR would otherwise make for a few rows of it:
// a row write into a state an earlier write of the graph made writes that
// state in place (GGML's SET_ROWS writes its destination's storage), and rows
// gathered from a range of a state's columns are gathered whole and then
// narrowed, so that the range is never copied out of the state.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

#include <cstdlib>

namespace mlir {
namespace hip {
namespace {

/// `value` through reshapes to the value they reshape.
Value throughReshapes(Value value) {
  while (Operation *op = value.getDefiningOp()) {
    if (auto reshape = dyn_cast<tensor::ReshapeOp>(op))
      value = reshape.getSource();
    else if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(op))
      value = collapse.getSrc();
    else if (auto expand = dyn_cast<tensor::ExpandShapeOp>(op))
      value = expand.getSrc();
    else
      break;
  }
  return value;
}

/// Whether `value` is laid out densely as it is: a HIP operation's result,
/// through reshapes.
bool isDenseResult(Value value) {
  Operation *op = throughReshapes(value).getDefiningOp();
  return op && isa<HipDialect>(op->getDialect()) &&
         isa<DestinationStyleOpInterface>(op);
}

struct FoldDenseIdentityTranspose final : OpRewritePattern<TransposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TransposeOp transpose,
                                PatternRewriter &rewriter) const override {
    if (!transpose.hasPureTensorSemantics() ||
        transpose.getResultTensors().size() != 1 ||
        transpose.getInput().getType() !=
            transpose.getResultTensors().front().getType())
      return rewriter.notifyMatchFailure(transpose, "not a tensor copy");
    for (auto [index, axis] : llvm::enumerate(transpose.getPerm()))
      if (cast<IntegerAttr>(axis).getInt() != static_cast<int64_t>(index))
        return rewriter.notifyMatchFailure(transpose, "not the identity");
    if (!isDenseResult(transpose.getInput()))
      return rewriter.notifyMatchFailure(transpose, "the input may be a view");
    rewriter.replaceOp(transpose, transpose.getInput());
    return success();
  }
};

/// A row write whose state an earlier write of the graph made: its output
/// is that state, not a fresh one the state is copied into. (The first write
/// of a state the graph takes in keeps its own output, which the output
/// allocator hands the state's buffer when the state is donated.)
struct WriteRowsInPlace final : OpRewritePattern<SetRowsOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SetRowsOp write,
                                PatternRewriter &rewriter) const override {
    if (!write.hasPureTensorSemantics() ||
        write.getOutput() == write.getDestination())
      return rewriter.notifyMatchFailure(write, "already in place");
    if (!throughReshapes(write.getOutput())
             .getDefiningOp<bufferization::AllocTensorOp>())
      return rewriter.notifyMatchFailure(write, "the output is not fresh");
    if (!throughReshapes(write.getDestination()).getDefiningOp<SetRowsOp>())
      return rewriter.notifyMatchFailure(write,
                                         "the state is not an earlier write's");
    rewriter.modifyOpInPlace(write, [&] {
      write.getOutputMutable().assign(write.getDestination());
    });
    return success();
  }
};

/// Rows gathered from a slice that keeps the gathered dimension whole: the
/// rows gathered from the sliced value, then sliced. The gather reads the
/// rows it takes; the slice of the state would have been copied whole.
struct GatherRowsBeforeSlice final : OpRewritePattern<GatherOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(GatherOp gather,
                                PatternRewriter &rewriter) const override {
    auto dataType = dyn_cast<RankedTensorType>(gather.getData().getType());
    auto indicesType =
        dyn_cast<RankedTensorType>(gather.getIndices().getType());
    if (!gather.hasPureTensorSemantics() ||
        gather.getResultTensors().size() != 1 || !dataType || !indicesType ||
        indicesType.getRank() != 1)
      return rewriter.notifyMatchFailure(gather, "not a gather of rows");
    const int64_t rank = dataType.getRank();
    const int64_t axis =
        gather.getAxis() < 0 ? gather.getAxis() + rank : gather.getAxis();
    // The slice, as a slice of the data's rank: directly, or rank-reduced and
    // expanded back to the extents it kept.
    Value data = gather.getData();
    if (auto expand = data.getDefiningOp<tensor::ExpandShapeOp>())
      data = expand.getSrc();
    auto slice = data.getDefiningOp<tensor::ExtractSliceOp>();
    if (!slice)
      return rewriter.notifyMatchFailure(gather, "the data is not a slice");
    auto sourceType = slice.getSourceType();
    SmallVector<OpFoldResult> sizes = slice.getMixedSizes();
    if (sourceType.getRank() != rank ||
        static_cast<int64_t>(sizes.size()) != rank || !slice.hasUnitStride())
      return rewriter.notifyMatchFailure(gather, "not a strided-free slice");
    for (int64_t d : llvm::seq<int64_t>(rank)) {
      std::optional<int64_t> size = getConstantIntValue(sizes[d]);
      if (dataType.isDynamicDim(d) ? size.has_value()
                                   : size != dataType.getDimSize(d))
        return rewriter.notifyMatchFailure(gather,
                                           "the slice's extents differ");
    }
    std::optional<int64_t> offset =
        getConstantIntValue(slice.getMixedOffsets()[axis]);
    if (offset != 0 || sourceType.isDynamicDim(axis) ||
        dataType.getDimSize(axis) != sourceType.getDimSize(axis))
      return rewriter.notifyMatchFailure(
          gather, "the slice does not keep the gathered dimension whole");

    Location loc = gather.getLoc();
    auto resultType =
        cast<RankedTensorType>(gather.getResultTensors().front().getType());
    // As many rows as the gather's result has, as static as it has them: the
    // slice replaces the gather with the gather's own type, which a dynamic
    // size would not match where the result's row count is static.
    OpFoldResult rows =
        resultType.isDynamicDim(axis)
            ? OpFoldResult(
                  tensor::DimOp::create(rewriter, loc, gather.getIndices(), 0)
                      .getResult())
            : OpFoldResult(rewriter.getIndexAttr(resultType.getDimSize(axis)));
    SmallVector<OpFoldResult> wholeSizes =
        tensor::getMixedSizes(rewriter, loc, slice.getSource());
    wholeSizes[axis] = rows;
    Value init = tensor::EmptyOp::create(rewriter, loc, wholeSizes,
                                         sourceType.getElementType());
    Value whole =
        GatherOp::create(rewriter, loc, TypeRange{init.getType()},
                         gather.getCtx(), slice.getSource(),
                         gather.getIndices(), init, gather.getAxisAttr())
            .getResultTensors()
            .front();
    SmallVector<OpFoldResult> offsets = slice.getMixedOffsets();
    sizes[axis] = rows;
    SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
    rewriter.replaceOpWithNewOp<tensor::ExtractSliceOp>(
        gather, resultType, whole, offsets, sizes, strides);
    return success();
  }
};

/// F16 rows gathered whole, narrowed to a range of their innermost columns
/// and widened to f32 (GGML's GET_ROWS of a column view of an f16 cache, after
/// GatherRowsBeforeSlice) as one hip.gather carrying `hip.row_window` =
/// [col_offset, col_count]: one launch that reads only the window, instead of
/// a gather of whole rows, a strided copy of the window and a cast. The values
/// are the same: f16 -> f32 is exact. On unless HIPEP_FUSE_GATHER_CAST=0.
struct FuseGatherSliceCast final : OpRewritePattern<CastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(CastOp widen,
                                PatternRewriter &rewriter) const override {
    if (!widen.hasPureTensorSemantics() || widen.getResultTensors().size() != 1)
      return rewriter.notifyMatchFailure(widen, "not a tensor cast");
    auto inType = dyn_cast<RankedTensorType>(widen.getInput().getType());
    auto outType =
        dyn_cast<RankedTensorType>(widen.getResultTensors().front().getType());
    if (!inType || !outType || !inType.getElementType().isF16() ||
        !outType.getElementType().isF32())
      return rewriter.notifyMatchFailure(widen, "not an f16 -> f32 cast");
    auto slice = widen.getInput().getDefiningOp<tensor::ExtractSliceOp>();
    if (!slice || !slice.getResult().hasOneUse() || !slice.hasUnitStride())
      return rewriter.notifyMatchFailure(widen, "not a cast of a slice");
    auto gather = slice.getSource().getDefiningOp<GatherOp>();
    if (!gather || !gather.hasPureTensorSemantics() ||
        gather.getResultTensors().size() != 1 ||
        !gather.getResultTensors().front().hasOneUse() ||
        gather->hasAttr("hip.row_window") || gather.getCtx() != widen.getCtx())
      return rewriter.notifyMatchFailure(widen, "not a slice of a gather");
    if (throughReshapes(gather.getData()).getDefiningOp<GetConstantOp>())
      return rewriter.notifyMatchFailure(widen, "constant rows");
    auto dataType = dyn_cast<RankedTensorType>(gather.getData().getType());
    auto indicesType =
        dyn_cast<RankedTensorType>(gather.getIndices().getType());
    auto wholeType = dyn_cast<RankedTensorType>(slice.getSourceType());
    if (!dataType || !indicesType || !wholeType || indicesType.getRank() != 1 ||
        !dataType.getElementType().isF16() ||
        !(indicesType.getElementType().isInteger(32) ||
          indicesType.getElementType().isInteger(64)))
      return rewriter.notifyMatchFailure(widen, "not f16 rows by one vector");
    const int64_t rank = dataType.getRank();
    const int64_t axis =
        gather.getAxis() < 0 ? gather.getAxis() + rank : gather.getAxis();
    if (rank < 2 || axis != rank - 2 || wholeType.getRank() != rank ||
        slice.getType().getRank() != rank)
      return rewriter.notifyMatchFailure(widen, "not rows of the inner axis");
    const int64_t width = dataType.getDimSize(rank - 1);
    if (ShapedType::isDynamic(width))
      return rewriter.notifyMatchFailure(widen, "dynamic row width");
    // Every dimension but the innermost kept whole from offset 0.
    SmallVector<OpFoldResult> offsets = slice.getMixedOffsets();
    SmallVector<OpFoldResult> sizes = slice.getMixedSizes();
    for (int64_t d : llvm::seq<int64_t>(0, rank - 1)) {
      if (getConstantIntValue(offsets[d]) != std::optional<int64_t>(0))
        return rewriter.notifyMatchFailure(widen, "an outer offset");
      if (std::optional<int64_t> size = getConstantIntValue(sizes[d])) {
        if (wholeType.isDynamicDim(d) || *size != wholeType.getDimSize(d))
          return rewriter.notifyMatchFailure(widen, "an outer dim narrowed");
        continue;
      }
      // A dynamic extent: the gathered rows, as GatherRowsBeforeSlice spells
      // them (the indices' extent).
      tensor::DimOp dim;
      if (auto extent = llvm::dyn_cast_if_present<Value>(sizes[d]))
        dim = extent.getDefiningOp<tensor::DimOp>();
      const bool rows =
          d == axis && dim && dim.getSource() == gather.getIndices() &&
          getConstantIntValue(dim.getIndex()) == std::optional<int64_t>(0);
      if (!rows)
        return rewriter.notifyMatchFailure(widen, "an outer extent unproven");
    }
    std::optional<int64_t> colOffset = getConstantIntValue(offsets[rank - 1]);
    std::optional<int64_t> colCount = getConstantIntValue(sizes[rank - 1]);
    if (!colOffset || !colCount || *colOffset < 0 || *colCount <= 0 ||
        *colOffset > width || *colCount > width - *colOffset)
      return rewriter.notifyMatchFailure(widen, "not a static column window");
    // Only where the fused kernel reads 4 halves and writes 4 floats a thread
    // (hip_gather_rows_window's wide path, taken for 8-byte-aligned data and a
    // 16-byte-aligned output). A window or row of other widths keeps the
    // three launches.
    if (*colOffset % 4 != 0 || *colCount % 4 != 0 || width % 4 != 0)
      return rewriter.notifyMatchFailure(widen, "a window not 4-aligned");

    auto fused =
        GatherOp::create(rewriter, gather.getLoc(), TypeRange{outType},
                         gather.getCtx(), gather.getData(), gather.getIndices(),
                         widen.getOutput(), gather.getAxisAttr());
    fused->setAttr("hip.row_window",
                   rewriter.getDenseI64ArrayAttr({*colOffset, *colCount}));
    rewriter.replaceOp(widen, fused.getResultTensors());
    return success();
  }
};

} // namespace

void populateHipCopyFoldingPatterns(RewritePatternSet &patterns) {
  patterns
      .add<FoldDenseIdentityTranspose, WriteRowsInPlace, GatherRowsBeforeSlice>(
          patterns.getContext());
  // On by default (the values do not change); HIPEP_FUSE_GATHER_CAST=0 keeps
  // the three
  // ops.
  const char *fuse = std::getenv("HIPEP_FUSE_GATHER_CAST");
  if (!fuse || fuse[0] != '0')
    patterns.add<FuseGatherSliceCast>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
