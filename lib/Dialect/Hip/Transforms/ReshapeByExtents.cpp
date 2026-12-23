/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- ReshapeByExtents.cpp - Reshapes sized by SSA extents ---------------===//
//
// A reshape to a dynamic shape whose extents are scalars of the function
//
//   %shape = tensor.from_elements %c1, %n, %c4, %c2048 : tensor<4xi64>
//   %r = tensor.reshape %x(%shape)
//       : (tensor<1x?x1x8192xf32>, tensor<4xi64>) -> tensor<1x?x4x2048xf32>
//
// bufferizes to a memref.reshape of a shape buffer: the host stores the
// extents into it and the reshape's lowering loads them back. The buffer is
// host-mapped scratch, so when queued GPU work uses it the load must wait for
// the stream first (hip-materialize-host-scalars), and a graph whose layers
// share one shape vector waits once per layer.
//
// The extents need no memory: the reshape becomes a collapse to one dimension
// and an expansion sized by them,
//
//   %flat = tensor.collapse_shape %x [[0, 1, 2, 3]]
//       : tensor<1x?x1x8192xf32> into tensor<?xf32>
//   %r = tensor.expand_shape %flat [[0, 1, 2, 3]] output_shape [1, %n, 4, 2048]
//       : tensor<?xf32> into tensor<1x?x4x2048xf32>
//
// which bufferizes to views sized by SSA values. Both orders the elements
// row-major, as tensor.reshape does. A shape vector built any other way, or a
// static result (whose lowering reads no extent), keeps its reshape.
//
// Pipeline placement: before `--hip-resolve-tensor-dims`, whose tensor
// canonicalizers merge the collapse and expansion where their groups allow
// and which resolves `tensor.dim` of the expansion to its extents.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/Statistic.h"

#define DEBUG_TYPE "hip-reshape-by-extents"

STATISTIC(NumReshapesRewritten,
          "Number of tensor.reshape ops sized by SSA extents rewritten as a "
          "collapse and an expansion");

namespace mlir::hip {

#define GEN_PASS_DEF_RESHAPEBYEXTENTSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// One reassociation group of all `rank` dimensions.
static SmallVector<ReassociationIndices> wholeGroup(int64_t rank) {
  return {llvm::to_vector(llvm::seq<int64_t>(0, rank))};
}

/// `reshape`'s result extents: the static ones from its type, the dynamic
/// ones from `elements` as index values.
static SmallVector<OpFoldResult> resultExtents(tensor::ReshapeOp reshape,
                                               ValueRange elements,
                                               PatternRewriter &rewriter) {
  auto resultType = cast<RankedTensorType>(reshape.getResult().getType());
  SmallVector<OpFoldResult> extents;
  for (auto [dim, element] : llvm::enumerate(elements)) {
    if (!resultType.isDynamicDim(dim)) {
      extents.push_back(rewriter.getIndexAttr(resultType.getDimSize(dim)));
      continue;
    }
    Value extent = element;
    if (!extent.getType().isIndex())
      extent = arith::IndexCastOp::create(rewriter, reshape.getLoc(),
                                          rewriter.getIndexType(), extent);
    extents.push_back(extent);
  }
  return extents;
}

struct ReshapeByExtents final : OpRewritePattern<tensor::ReshapeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ReshapeOp reshape,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(reshape.getResult().getType());
    if (!resultType || resultType.hasStaticShape())
      return rewriter.notifyMatchFailure(reshape,
                                         "unranked or static result shape");
    auto sourceType = dyn_cast<RankedTensorType>(reshape.getSource().getType());
    if (!sourceType || sourceType.getRank() == 0)
      return rewriter.notifyMatchFailure(reshape, "unranked or rank-0 source");
    auto shape = reshape.getShape().getDefiningOp<tensor::FromElementsOp>();
    if (!shape)
      return rewriter.notifyMatchFailure(reshape, "shape is not assembled");

    Location loc = reshape.getLoc();
    Value flat = reshape.getSource();
    if (sourceType.getRank() != 1)
      flat = tensor::CollapseShapeOp::create(rewriter, loc, flat,
                                             wholeGroup(sourceType.getRank()));
    // An expansion to dynamic extents takes a dynamic dimension.
    auto dynamicFlat = RankedTensorType::get({ShapedType::kDynamic},
                                             sourceType.getElementType(),
                                             sourceType.getEncoding());
    if (flat.getType() != dynamicFlat)
      flat = tensor::CastOp::create(rewriter, loc, dynamicFlat, flat);
    Value result;
    if (resultType.getRank() == 1) {
      result = flat;
      if (result.getType() != resultType)
        result = tensor::CastOp::create(rewriter, loc, resultType, result);
    } else {
      result = tensor::ExpandShapeOp::create(
          rewriter, loc, resultType, flat, wholeGroup(resultType.getRank()),
          resultExtents(reshape, shape.getElements(), rewriter));
    }
    rewriter.replaceOp(reshape, result);
    ++NumReshapesRewritten;
    return success();
  }
};

struct ReshapeByExtentsPass final
    : public impl::ReshapeByExtentsPassBase<ReshapeByExtentsPass> {
  using Base::Base;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ReshapeByExtents>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
