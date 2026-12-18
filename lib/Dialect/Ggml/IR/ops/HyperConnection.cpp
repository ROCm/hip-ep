/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- HyperConnection.cpp - ggml.dsv4_hc_pre, ggml.dsv4_hc_post -===//
//
// What the operations are and what shape their results have.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"
#include "llvm/ADT/Sequence.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// The weights are a stream's (and, gated, a feature's) of each token.
void Dsv4HcPreOp::constrainOperands(ShapeConstraints &constraints) {
  if (getGated()) {
    for (unsigned dimension : llvm::seq<unsigned>(3))
      equateCaptured(getX(), 0, dimension, getWeights(), 1, dimension,
                     constraints);
    return;
  }
  equateCaptured(getX(), 0, 1, getWeights(), 1, 0, constraints);
  equateCaptured(getX(), 0, 2, getWeights(), 1, 1, constraints);
}

/// One row of features a token.
LogicalResult Dsv4HcPreOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0))
    return emitOpError() << "expects the streams";
  const Shape &x = derivation.operandShape(0);
  derivation.setResultShape(
      {x[0], x[2], derivation.constant(1), derivation.constant(1)});
  return success();
}

LogicalResult Dsv4HcPreOp::verify() {
  RankedTensorType xType = cast<RankedTensorType>(getX().getType());
  RankedTensorType weightsType = cast<RankedTensorType>(getWeights().getType());
  RankedTensorType resultType = cast<RankedTensorType>(getResult().getType());
  if (xType.getRank() != kShapeRank || weightsType.getRank() != kShapeRank ||
      resultType.getRank() != kShapeRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (!xType.getElementType().isF32() ||
      !weightsType.getElementType().isF32() ||
      !resultType.getElementType().isF32())
    return emitOpError("requires f32 streams, weights and result");
  // GGML dimensions, outermost first in the tensor types: x [E, C, T, 1],
  // weights [E, C, T, 1] gated or [C, T, 1, 1], result [E, T, 1, 1].
  const bool alike =
      getGated() ? compatibleDimensions(xType.getDimSize(1),
                                        weightsType.getDimSize(1)) &&
                       compatibleDimensions(xType.getDimSize(2),
                                            weightsType.getDimSize(2)) &&
                       compatibleDimensions(xType.getDimSize(3),
                                            weightsType.getDimSize(3))
                 : weightsType.getDimSize(1) == 1 &&
                       compatibleDimensions(xType.getDimSize(1),
                                            weightsType.getDimSize(2)) &&
                       compatibleDimensions(xType.getDimSize(2),
                                            weightsType.getDimSize(3));
  if (xType.getDimSize(0) != 1 || weightsType.getDimSize(0) != 1 || !alike)
    return emitOpError("requires streams [E, C, T] and weights [C, T], or "
                       "[E, C, T] gated");
  return verifyFiniteFloat(getOperation(), getScaleAttr(), "scale");
}

/// The block's output, the post weights and the mix are of the streams'
/// features, streams and tokens.
void Dsv4HcPostOp::constrainOperands(ShapeConstraints &constraints) {
  equateCaptured(getX(), 0, 0, getResidual(), 1, 0, constraints);
  equateCaptured(getX(), 0, 1, getResidual(), 1, 2, constraints);
  equateCaptured(getPost(), 2, 0, getResidual(), 1, 1, constraints);
  equateCaptured(getPost(), 2, 1, getResidual(), 1, 2, constraints);
  if (Value comb = getComb()) {
    equateCaptured(comb, 3, 0, getResidual(), 1, 1, constraints);
    equateCaptured(comb, 3, 1, getResidual(), 1, 1, constraints);
    equateCaptured(comb, 3, 2, getResidual(), 1, 2, constraints);
  }
}

GGML_SAME_SHAPE_AS(Dsv4HcPostOp, 1)

LogicalResult Dsv4HcPostOp::verify() {
  SmallVector<RankedTensorType> types = {
      cast<RankedTensorType>(getX().getType()),
      cast<RankedTensorType>(getResidual().getType()),
      cast<RankedTensorType>(getPost().getType()),
      cast<RankedTensorType>(getResult().getType())};
  if (Value comb = getComb())
    types.push_back(cast<RankedTensorType>(comb.getType()));
  for (RankedTensorType type : types)
    if (type.getRank() != kShapeRank || !type.getElementType().isF32())
      return emitOpError("requires rank-4 f32 tensors in the raw GGML layout");
  // GGML dimensions, outermost first: x [E, T, 1, 1], residual and result
  // [E, C, T, 1], post [C, T, 1, 1], comb [C, C, T, 1].
  RankedTensorType xType = types[0], residualType = types[1],
                   postType = types[2], resultType = types[3];
  if (resultType.getShape() != residualType.getShape() ||
      !compatibleDimensions(xType.getDimSize(3), residualType.getDimSize(3)) ||
      !compatibleDimensions(xType.getDimSize(2), residualType.getDimSize(1)) ||
      !compatibleDimensions(postType.getDimSize(3),
                            residualType.getDimSize(2)) ||
      !compatibleDimensions(postType.getDimSize(2), residualType.getDimSize(1)))
    return emitOpError("requires x [E, T], residual [E, C, T], post [C, T] "
                       "and the residual's shape as the result's");
  return success();
}
