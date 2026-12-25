/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Cont.cpp - ggml.cont -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

LogicalResult ContOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0))
    return emitOpError() << "expects an operand";
  std::optional<Shape> result = derivation.redrawOpen(
      derivation.operandShape(0), derivation.observedResultExtents());
  if (!result)
    return emitOpError() << "cannot recover its extents: "
                         << derivation.arithmetic().getFailure();
  derivation.setResultShape(std::move(*result));
  return success();
}

LogicalResult ContOp::verify() {
  auto inputType = cast<RankedTensorType>(getInput().getType());
  auto resultType = cast<RankedTensorType>(getResult().getType());
  if (inputType.getRank() != kGgmlRank || resultType.getRank() != kGgmlRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (inputType.getElementType() != resultType.getElementType())
    return emitOpError("requires input and result element types to match");
  // Elements are copied one by one: a packed block is no element.
  std::optional<BlockLayout> storage = getStorageLayout(getInput());
  if (storage && storage->blockElements != 1)
    return emitOpError("does not support a packed source encoding");
  CardinalitySummary input = summarizeCardinality(inputType);
  CardinalitySummary result = summarizeCardinality(resultType);
  if (input.overflow || result.overflow)
    return emitOpError("has a static element count that overflows int64");
  if (input.dynamicDimensions == 0 && result.dynamicDimensions == 0 &&
      input.staticProduct != result.staticProduct)
    return emitOpError("requires equal input and result element counts");
  return success();
}
