/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Forward the input of a reduction over single elements.
//
// When every reduced axis has extent 1, each output element reduces one input
// element, and the sum, mean, maximum, minimum and product of one element are
// that element. The op verifies, and it launches a kernel that reads and
// writes the whole tensor:
//
//   %e = tensor.empty() : tensor<8x256x1x1xf16>
//   %y = hip.reduce_mean(%ctx) ins(%x, %axes : tensor<8x256x1x1xf16>,
//                                  tensor<2xi64>)
//                              outs(%e : tensor<8x256x1x1xf16>)
//        {reduced_axes = array<i64: 2, 3>}
//
// %y is %x. Without `keepdims` the result is %x with the reduced unit
// dimensions collapsed, which is a view:
//
//   %y = tensor.collapse_shape %x [[0], [1, 2, 3]]
//          : tensor<8x256x1x1xf16> into tensor<8x256xf16>
//
// Exporters emit such a reduction when a global pooling runs on a feature map
// that the network has already brought down to 1x1.
//
// A reduction of every dimension without `keepdims` is not included: its
// result is rank 0, and a graph output that is a rank-0 view of a larger
// buffer keeps the buffer's shape.
//
// hip.reduce_l2 is not included: the L2 norm of one element is its absolute
// value.
//
// The patterns run in the tensor domain, on the canonicalizer Pipelines.cpp
// schedules before bufferization and CompilerDriver.cpp schedules before the
// rocMLIR fusion. In memref form a reduction has no result, so they fail
// closed.
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipQdqIo.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

using namespace mlir;
using namespace mlir::hip;

namespace {

/// How to produce the result of a reduction over single elements from its
/// input: the reassociation that collapses the reduced unit dimensions, or
/// nothing when the result keeps them and is the input itself.
struct SingleElementReduction {
  bool keepsDims;
  SmallVector<ReassociationIndices> reassociation;
};

/// Matches a tensor-form reduction whose reduced axes are compile-time
/// constants (`reduced_axes`, set by the conversion) and all have a static
/// extent of 1, and whose result type is the input type with those axes kept
/// or dropped.
template <typename OpTy>
std::optional<SingleElementReduction> matchSingleElementReduction(OpTy op) {
  auto dataType = dyn_cast<RankedTensorType>(op.getData().getType());
  DenseI64ArrayAttr reducedAxes = op.getReducedAxesAttr();
  // An empty `reduced_axes` reduces every axis or none, depending on
  // `noop_with_empty_axes`; neither form is handled here.
  if (!dataType || op->getNumResults() != 1 || !reducedAxes ||
      reducedAxes.empty())
    return std::nullopt;
  // With quantized I/O the result is requantized: it is not the input even
  // when each slice holds one element.
  if (getQdqIo(op.getOperation()))
    return std::nullopt;
  auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
  if (resultType.getElementType() != dataType.getElementType())
    return std::nullopt;

  int64_t rank = dataType.getRank();
  SmallVector<bool> reduced(rank, false);
  for (int64_t axis : reducedAxes.asArrayRef()) {
    if (axis < 0 || axis >= rank || dataType.getDimSize(axis) != 1)
      return std::nullopt;
    reduced[axis] = true;
  }

  SingleElementReduction match;
  match.keepsDims = op.getKeepdims() != 0;
  if (match.keepsDims) {
    if (resultType != dataType)
      return std::nullopt;
    return match;
  }

  // With no kept dimension the result would be a rank-0 view of the input. A
  // graph output that is such a view keeps the shape of the buffer it views
  // (a [1, 1] result where the model declares a scalar), so that reduction
  // stays: its kernel writes a rank-0 tensor of its own.
  if (resultType.getRank() == 0)
    return std::nullopt;

  // Each kept dimension closes a group that also holds the reduced dimensions
  // in front of it; reduced dimensions after the last kept one join its group.
  SmallVector<int64_t> keptShape;
  ReassociationIndices group;
  for (int64_t dim : llvm::seq<int64_t>(0, rank)) {
    group.push_back(dim);
    if (reduced[dim])
      continue;
    keptShape.push_back(dataType.getDimSize(dim));
    match.reassociation.push_back(std::move(group));
    group.clear();
  }
  if (!match.reassociation.empty())
    llvm::append_range(match.reassociation.back(), group);
  if (ArrayRef<int64_t>(keptShape) != resultType.getShape())
    return std::nullopt;
  return match;
}

template <typename OpTy>
struct ForwardSingleElementReduction : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    std::optional<SingleElementReduction> match =
        matchSingleElementReduction(op);
    if (!match)
      return rewriter.notifyMatchFailure(op, "may reduce several elements");
    if (match->keepsDims) {
      rewriter.replaceOp(op, op.getData());
      return success();
    }
    rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(
        op, op->getResult(0).getType(), op.getData(), match->reassociation);
    return success();
  }
};

} // namespace

void ReduceSumOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                              MLIRContext *context) {
  patterns.add<ForwardSingleElementReduction<ReduceSumOp>>(context);
}

void ReduceMeanOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                               MLIRContext *context) {
  patterns.add<ForwardSingleElementReduction<ReduceMeanOp>>(context);
}

void ReduceMaxOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                              MLIRContext *context) {
  patterns.add<ForwardSingleElementReduction<ReduceMaxOp>>(context);
}

void ReduceMinOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                              MLIRContext *context) {
  patterns.add<ForwardSingleElementReduction<ReduceMinOp>>(context);
}

void ReduceProdOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                               MLIRContext *context) {
  patterns.add<ForwardSingleElementReduction<ReduceProdOp>>(context);
}
