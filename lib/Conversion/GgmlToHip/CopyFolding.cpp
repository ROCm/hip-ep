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
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

/// Whether `value` is laid out densely as it is: a HIP operation's result,
/// through reshapes.
bool isDenseResult(Value value) {
  while (Operation *op = value.getDefiningOp()) {
    if (auto reshape = dyn_cast<tensor::ReshapeOp>(op))
      value = reshape.getSource();
    else if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(op))
      value = collapse.getSrc();
    else if (auto expand = dyn_cast<tensor::ExpandShapeOp>(op))
      value = expand.getSrc();
    else
      return isa<HipDialect>(op->getDialect()) &&
             isa<DestinationStyleOpInterface>(op);
  }
  return false;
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

} // namespace

void populateHipCopyFoldingPatterns(RewritePatternSet &patterns) {
  patterns.add<FoldDenseIdentityTranspose>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
