/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Math.cpp - ggml.sqr, ggml.sqrt, ggml.log -===//
//
// What the operations are and what shape their results have.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

GGML_SAME_SHAPE_AS(SqrOp, 0)
GGML_SAME_SHAPE_AS(SqrtOp, 0)
GGML_SAME_SHAPE_AS(LogOp, 0)

LogicalResult SqrOp::verify() {
  return verifyElementwiseUnary(*this, getInput(), getResult());
}

LogicalResult SqrtOp::verify() {
  return verifyElementwiseUnary(*this, getInput(), getResult());
}

LogicalResult LogOp::verify() {
  return verifyElementwiseUnary(*this, getInput(), getResult());
}
