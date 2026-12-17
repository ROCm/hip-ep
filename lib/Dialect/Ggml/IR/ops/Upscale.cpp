/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Upscale.cpp - ggml.upscale -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// The result's extents are the ones whoever built the graph asked for (a
/// position table resized to the request's grid): what the operations that
/// read it require decides which of them vary.
LogicalResult UpscaleOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0))
    return emitOpError() << "expects an input operand";
  derivation.setResultShape(
      {derivation.chosenExtent(0), derivation.chosenExtent(1),
       derivation.chosenExtent(2), derivation.chosenExtent(3)});
  return success();
}

LogicalResult UpscaleOp::verify() {
  auto input = cast<RankedTensorType>(getInput().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  if (input.getRank() != kShapeRank || result.getRank() != kShapeRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (input.getElementType() != result.getElementType())
    return emitOpError("requires input and result element types to match");
  // GGML_SCALE_MODE_NEAREST, _BILINEAR and _BICUBIC.
  if ((getMode() & 0xff) > 2)
    return emitOpError("requires a GGML scale mode");
  return success();
}
