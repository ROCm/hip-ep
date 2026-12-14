/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- SparseAttention.cpp - ggml.lightning_indexer, ggml.top_k_mask -===//
//
// What the operations are and what shape their results have.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"
#include "llvm/ADT/Sequence.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// The queries and keys are of one width, there is a weight a head and token,
/// and the mask is the keys' by the tokens.
void LightningIndexerOp::constrainOperands(ShapeConstraints &constraints) {
  equateCaptured(getQ(), 0, 0, getK(), 1, 0, constraints);
  equateCaptured(getQ(), 0, 1, getWeights(), 2, 0, constraints);
  equateCaptured(getQ(), 0, 2, getWeights(), 2, 1, constraints);
  equateCaptured(getMask(), 3, 0, getK(), 1, 2, constraints);
  equateCaptured(getMask(), 3, 1, getQ(), 0, 2, constraints);
}

/// A score a key and token.
LogicalResult
LightningIndexerOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0) || !derivation.hasOperand(1))
    return emitOpError() << "expects the queries and keys";
  const Shape &q = derivation.operandShape(0);
  const Shape &k = derivation.operandShape(1);
  derivation.setResultShape({k[2], q[2], derivation.constant(1), q[3]});
  return success();
}

LogicalResult LightningIndexerOp::verify() {
  auto qType = cast<RankedTensorType>(getQ().getType());
  auto kType = cast<RankedTensorType>(getK().getType());
  auto weightsType = cast<RankedTensorType>(getWeights().getType());
  auto maskType = cast<RankedTensorType>(getMask().getType());
  auto resultType = cast<RankedTensorType>(getResult().getType());
  for (RankedTensorType type :
       {qType, kType, weightsType, maskType, resultType})
    if (type.getRank() != kShapeRank)
      return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (!qType.getElementType().isF32() ||
      !weightsType.getElementType().isF32() ||
      !maskType.getElementType().isF16() ||
      !resultType.getElementType().isF32() ||
      !isa<FloatType>(kType.getElementType()))
    return emitOpError("requires f32 queries, weights and result, float keys "
                       "and an f16 mask");
  // GGML dimensions, outermost first: q [D, H, T, S], k [D, 1, N, S],
  // weights [H, T, 1, S], mask [N, T, 1, S'], result [N, T, 1, S].
  if (kType.getDimSize(2) != 1 || weightsType.getDimSize(1) != 1 ||
      maskType.getDimSize(1) != 1 ||
      !compatibleDimensions(qType.getDimSize(3), kType.getDimSize(3)) ||
      !compatibleDimensions(qType.getDimSize(2), weightsType.getDimSize(3)) ||
      !compatibleDimensions(qType.getDimSize(1), weightsType.getDimSize(2)) ||
      !compatibleDimensions(kType.getDimSize(1), maskType.getDimSize(3)) ||
      !compatibleDimensions(qType.getDimSize(1), maskType.getDimSize(2)))
    return emitOpError("requires q [D, H, T], k [D, 1, N], weights [H, T] and "
                       "mask [N, T]");
  return success();
}

/// The scores and the extra cells are the picks' rows, and a block a pick.
void TopKMaskOp::constrainOperands(ShapeConstraints &constraints) {
  for (unsigned dimension : llvm::seq<unsigned>(1, 4)) {
    if (Value score = getScore())
      equateCaptured(score, 2, dimension, getTopK(), 1, dimension, constraints);
    if (Value extra = getExtra())
      equateCaptured(extra, 4, dimension, getTopK(), 1, dimension, constraints);
  }
  if (getScore() && getBlocks())
    equateCaptured(getBlocks(), 3, 1, getScore(), 2, 0, constraints);
}

/// The mask's cells, for each row of picks.
LogicalResult TopKMaskOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0) || !derivation.hasOperand(1))
    return emitOpError() << "expects the mask and the picks";
  const Shape &mask = derivation.operandShape(0);
  const Shape &picks = derivation.operandShape(1);
  derivation.setResultShape({mask[0], picks[1], picks[2], picks[3]});
  return success();
}

LogicalResult TopKMaskOp::verify() {
  auto maskType = cast<RankedTensorType>(getMask().getType());
  auto topKType = cast<RankedTensorType>(getTopK().getType());
  auto resultType = cast<RankedTensorType>(getResult().getType());
  if (maskType.getRank() != kShapeRank || topKType.getRank() != kShapeRank ||
      resultType.getRank() != kShapeRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  Type element = maskType.getElementType();
  if ((!element.isF16() && !element.isF32()) ||
      resultType.getElementType() != element ||
      !topKType.getElementType().isInteger(32))
    return emitOpError("requires an f16 or f32 mask and result and i32 picks");
  if (Value score = getScore())
    if (!cast<RankedTensorType>(score.getType()).getElementType().isF32())
      return emitOpError("requires f32 scores");
  for (Value indices : {getBlocks(), getExtra()})
    if (indices && !cast<RankedTensorType>(indices.getType())
                        .getElementType()
                        .isInteger(32))
      return emitOpError("requires i32 blocks and extra cells");
  if (!compatibleDimensions(resultType.getDimSize(3), maskType.getDimSize(3)))
    return emitOpError("requires a row of the mask's cells");
  return success();
}
