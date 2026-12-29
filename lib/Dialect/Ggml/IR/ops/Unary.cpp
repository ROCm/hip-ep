/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Unary.cpp - ggml.unary -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

GGML_SAME_SHAPE_AS(UnaryOp, 0)

LogicalResult UnaryOp::verify() {
  return verifyElementwiseUnary(*this, getInput(), getResult());
}
