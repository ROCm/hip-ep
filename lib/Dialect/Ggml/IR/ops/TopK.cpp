/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- TopK.cpp - ggml.top_k -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// Each row becomes its k indices, k fixed by the graph.
LogicalResult TopKOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0))
    return emitOpError() << "expects an operand";
  const Shape &input = derivation.operandShape(0);
  derivation.setResultShape(
      {derivation.constant(derivation.observedResultExtents()[0]), input[1],
       input[2], input[3]});
  return success();
}

LogicalResult TopKOp::verify() {
  RankedTensorType input = getInput().getType();
  RankedTensorType result = getResult().getType();
  if (!input.getElementType().isF32())
    return emitOpError("requires an f32 input");
  if (!result.getElementType().isInteger(32))
    return emitOpError("requires an i32 result");
  if (input.getRank() == 0 || input.getRank() != result.getRank())
    return emitOpError("requires matching nonzero input and result ranks");
  const int64_t innermost = result.getRank() - 1;
  const int64_t k = result.getDimSize(innermost);
  const int64_t count = input.getDimSize(innermost);
  if (ShapedType::isDynamic(k) || k <= 0 ||
      (!ShapedType::isDynamic(count) && k > count))
    return emitOpError("requires a static k of at most the row's length");
  for (int64_t dimension = 0; dimension < innermost; ++dimension)
    if (input.getDimSize(dimension) != result.getDimSize(dimension))
      return emitOpError("requires the other dimensions to match the input");
  return success();
}
