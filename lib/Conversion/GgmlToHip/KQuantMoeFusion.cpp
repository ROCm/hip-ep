/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- KQuantMoeFusion.cpp - Packed routed MoE fusions ---------*- C++ -*-===//
//
// A mixture of experts' down projections, each route times its routing
// weight, and the routes added in order, as hip.kquant_mul_mat_id_weighted_
// sum_q8_1: one call instead of a projection, a product and a chain of sums
// over planes of it.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

namespace mlir {
namespace hip {
namespace {

/// The routing weights [1, 1, T, S] the product reads as [1, T, S, 1]: the
/// value a reshape-like op made that from, else that value regrouped.
static Value routeWeightsOf(PatternRewriter &rewriter, Value reshaped,
                            RankedTensorType idsType) {
  auto wanted =
      RankedTensorType::get(idsType.getShape(), rewriter.getF32Type());
  Operation *producer = reshaped.getDefiningOp();
  if (producer &&
      isa<tensor::ReshapeOp, tensor::ExpandShapeOp, tensor::CollapseShapeOp>(
          producer) &&
      producer->getOperand(0).getType() == wanted)
    return producer->getOperand(0);
  auto type = cast<RankedTensorType>(reshaped.getType());
  Location loc = reshaped.getLoc();
  // [1, T, S, 1] -> [T, S] -> [1, 1, T, S]: the same elements in order.
  auto flat = RankedTensorType::get({type.getDimSize(1), type.getDimSize(2)},
                                    rewriter.getF32Type());
  Value collapsed = tensor::CollapseShapeOp::create(
      rewriter, loc, flat, reshaped,
      SmallVector<ReassociationIndices>{{0, 1}, {2, 3}});
  SmallVector<OpFoldResult> shape = {rewriter.getIndexAttr(1),
                                     rewriter.getIndexAttr(1)};
  shape.push_back(
      type.isDynamicDim(1)
          ? OpFoldResult(
                tensor::DimOp::create(rewriter, loc, reshaped, 1).getResult())
          : OpFoldResult(rewriter.getIndexAttr(type.getDimSize(1))));
  shape.push_back(rewriter.getIndexAttr(type.getDimSize(2)));
  return tensor::ExpandShapeOp::create(
      rewriter, loc, wanted, collapsed,
      SmallVector<ReassociationIndices>{{0, 1, 2}, {3}}, shape);
}

} // namespace

} // namespace hip
} // namespace mlir
