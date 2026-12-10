/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Argsort.cpp - ggml.argsort -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

// Sorting a row yields one index per element: the extents are the input's even
// though the elements are not.
GGML_SAME_SHAPE_AS(ArgsortOp, 0)

LogicalResult ArgsortOp::verify() {
  if (!getInput().getType().getElementType().isF32()) {
    return emitOpError("requires an f32 input");
  }
  if (!getResult().getType().getElementType().isInteger(32)) {
    return emitOpError("requires an i32 result");
  }
  if (getInput().getType().getShape() != getResult().getType().getShape()) {
    return emitOpError("requires input and result shapes to match");
  }
  return success();
}
