/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- SumRows.cpp - ggml.sum_rows -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// Each innermost row is reduced to one element.
LogicalResult SumRowsOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0))
    return emitOpError() << "expects an operand";
  const Shape &input = derivation.operandShape(0);
  derivation.setResultShape(
      {derivation.constant(1), input[1], input[2], input[3]});
  return success();
}

LogicalResult SumRowsOp::verify() {
  auto inputType = getInput().getType();
  auto resultType = getResult().getType();
  if (inputType.getRank() == 0 || inputType.getRank() != resultType.getRank()) {
    return emitOpError("requires matching nonzero input and result ranks");
  }
  if (inputType.getElementType() != resultType.getElementType()) {
    return emitOpError("requires input and result element types to match");
  }
  const int64_t innermost = resultType.getRank() - 1;
  if (resultType.getDimSize(innermost) != 1) {
    return emitOpError(
        "requires result innermost dimension to be one (GGML dimension zero)");
  }
  for (int64_t dimension = 0; dimension < innermost; ++dimension) {
    if (inputType.getDimSize(dimension) != resultType.getDimSize(dimension)) {
      return emitOpError(
          "requires non-reduced result dimensions to match input");
    }
  }
  return success();
}
