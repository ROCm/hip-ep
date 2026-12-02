/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Arange.cpp - ggml.arange -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

#include <cmath>

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

namespace {

/// ggml_arange's count: ceilf((stop - start) / step).
int64_t stepCount(ArangeOp op) {
  return static_cast<int64_t>(
      std::ceil((op.getStop().convertToFloat() -
                 op.getStart().convertToFloat()) /
                op.getStep().convertToFloat()));
}

} // namespace

LogicalResult ArangeOp::deriveResultShape(ShapeDerivation &derivation) {
  derivation.setResultShape({derivation.constant(stepCount(*this)),
                             derivation.constant(1), derivation.constant(1),
                             derivation.constant(1)});
  return success();
}

LogicalResult ArangeOp::verify() {
  auto type = cast<RankedTensorType>(getResult().getType());
  if (type.getRank() != kGgmlRank || !type.getElementType().isF32())
    return emitOpError("requires a rank-4 f32 result");
  const float start = getStart().convertToFloat();
  const float stop = getStop().convertToFloat();
  const float step = getStep().convertToFloat();
  if (!std::isfinite(start) || !std::isfinite(stop) || !std::isfinite(step) ||
      !(stop > start) || !(step > 0.0f))
    return emitOpError("requires finite start < stop and a positive step");
  if (type.getShape() != ArrayRef<int64_t>{1, 1, 1, stepCount(*this)})
    return emitOpError("requires ceil((stop - start) / step) values");
  return success();
}
