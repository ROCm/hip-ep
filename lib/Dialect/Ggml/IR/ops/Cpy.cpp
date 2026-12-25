/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Cpy.cpp - ggml.cpy -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"
#include "llvm/ADT/Sequence.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// The destination's shape and strides - the result is the destination - or,
/// made by the copy itself, the extents it was given.
LogicalResult CpyOp::deriveResultShape(ShapeDerivation &derivation) {
  if (derivation.hasOperand(1)) {
    derivation.setResultStrides(derivation.operandStrides(1));
    return sameShapeAs(*this, derivation, 1);
  }
  return redrawBoundaries(*this, derivation);
}

/// What GGML asserts of a copy into a destination of the source's shape: its
/// extents are the source's, where the capture saw them so.
void CpyOp::constrainOperands(ShapeConstraints &constraints) {
  // `ggml_cpy` asserts as many elements on both sides.
  if (getDestination())
    constraints.equateElements(/*slot=*/0, /*otherSlot=*/1);
  if (!getDestination() ||
      cast<RankedTensorType>(getSource().getType()).getShape() !=
          cast<RankedTensorType>(getDestination().getType()).getShape())
    return;
  for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank))
    equateCaptured(getSource(), /*slot=*/0, dimension, getDestination(),
                   /*otherSlot=*/1, dimension, constraints);
}

LogicalResult CpyOp::verify() {
  Value destination = getDestination();
  if (getImplicitDestination() == static_cast<bool>(destination))
    return emitOpError("requires exactly one of an explicit destination or "
                       "`implicit_destination = true`");
  auto sourceType = cast<RankedTensorType>(getSource().getType());
  auto resultType = cast<RankedTensorType>(getResult().getType());
  if (sourceType.getRank() != kGgmlRank || resultType.getRank() != kGgmlRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (destination &&
      !haveSameShapeAndElementType(
          cast<RankedTensorType>(destination.getType()), resultType))
    return emitOpError("requires the result shape and element type to equal "
                       "the explicit destination");
  if (sourceType.hasStaticShape() && resultType.hasStaticShape() &&
      sourceType.getNumElements() != resultType.getNumElements())
    return emitOpError("requires source and result element counts to match");
  return success();
}
