/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Fill.cpp - ggml.fill -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

GGML_SAME_SHAPE_AS(FillOp, 0)

LogicalResult FillOp::verify() {
  auto inputType = cast<RankedTensorType>(getInput().getType());
  if (inputType.getRank() != kGgmlRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (!haveSameShapeAndElementType(
          inputType, cast<RankedTensorType>(getResult().getType())))
    return emitOpError(
        "requires the result to have the operand's shape and element type");
  if (!inputType.getElementType().isF32() &&
      !inputType.getElementType().isF16())
    return emitOpError("requires an f32 or f16 tensor, which is what GGML "
                       "fills");
  // An infinity masks (a fill with negative infinity), so only a value that
  // is no number is refused.
  if (getValueAttr().getValue().isNaN())
    return emitOpError("requires `value` to be a number");
  return success();
}
