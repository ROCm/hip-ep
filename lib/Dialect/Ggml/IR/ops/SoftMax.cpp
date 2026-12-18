/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- SoftMax.cpp - ggml.soft_max -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// A mask spans the input's rows, and the sinks are one per head.
void SoftMaxOp::constrainOperands(ShapeConstraints &constraints) {
  equateCaptured(getInput(), 0, 0, getMask(), 1, 0, constraints);
  equateCaptured(getInput(), 0, 2, getSinks(), 2, 0, constraints);
}

GGML_SAME_SHAPE_AS(SoftMaxOp, 0)

LogicalResult SoftMaxOp::verify() {
  if (!haveSameShapeAndElementType(getInput().getType(),
                                   getResult().getType())) {
    return emitOpError("requires input and result shapes and element types to "
                       "match");
  }
  if (!getInput().getType().getElementType().isF32()) {
    return emitOpError("requires an f32 input and result");
  }
  if (getMask() && !getMask().getType().getElementType().isF16() &&
      !getMask().getType().getElementType().isF32()) {
    return emitOpError("requires an f16 or f32 mask");
  }
  if (getSinks() && !getSinks().getType().getElementType().isF32()) {
    return emitOpError("requires f32 attention sinks");
  }
  if (failed(verifyFiniteFloat(*this, getScaleAttr(), "scale")) ||
      failed(verifyFiniteFloat(*this, getMaxBiasAttr(), "max_bias"))) {
    return failure();
  }
  if (getMaxBias().convertToDouble() > 0.0 && !getMask()) {
    return emitOpError("positive `max_bias` requires a mask operand");
  }
  return success();
}
