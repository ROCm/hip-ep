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

} // namespace

void populateHipCopyFoldingPatterns(RewritePatternSet &patterns) {
  patterns
      .add<FoldDenseIdentityTranspose, WriteRowsInPlace, GatherRowsBeforeSlice>(
          patterns.getContext());
}

} // namespace hip
} // namespace mlir
