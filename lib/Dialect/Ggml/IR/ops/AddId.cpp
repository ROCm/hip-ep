/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- AddId.cpp - ggml.add_id -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// The bias rows are as wide as the input's, and there is an index for each
/// route of each token.
void AddIdOp::constrainOperands(ShapeConstraints &constraints) {
  equateCaptured(getInput(), 0, 0, getBias(), 1, 0, constraints);
  equateCaptured(getInput(), 0, 1, getIndices(), 2, 0, constraints);
  equateCaptured(getInput(), 0, 2, getIndices(), 2, 1, constraints);
}

GGML_SAME_SHAPE_AS(AddIdOp, 0)

LogicalResult AddIdOp::verify() {
  auto inputType = getInput().getType();
  auto biasType = getBias().getType();
  auto indicesType = getIndices().getType();
  auto resultType = getResult().getType();
  if (inputType.getRank() != 4 || biasType.getRank() != 4 ||
      indicesType.getRank() != 4 || resultType != inputType)
    return emitOpError("requires rank-4 tensors in the raw GGML layout and "
                       "the input's type as the result's");
  if (biasType.getElementType() != inputType.getElementType())
    return emitOpError("requires the bias to have the input's element type");
  if (!indicesType.getElementType().isInteger(32))
    return emitOpError("requires i32 indices");
  // GGML dimensions: input [N, routes, tokens], bias [N, experts], indices
  // [routes, tokens]; the tensor types spell them outermost first.
  if (!compatibleDimensions(inputType.getDimSize(3), biasType.getDimSize(3)) ||
      !compatibleDimensions(inputType.getDimSize(2),
                            indicesType.getDimSize(3)) ||
      !compatibleDimensions(inputType.getDimSize(1), indicesType.getDimSize(2)))
    return emitOpError("requires bias rows as wide as the input and an index "
                       "per route of each token");
  return success();
}
