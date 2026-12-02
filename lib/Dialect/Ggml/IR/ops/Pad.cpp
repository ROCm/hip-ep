/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Pad.cpp - ggml.pad -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// Each extent grows by what is added before it and after it.
LogicalResult PadOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0))
    return emitOpError() << "expects an input operand";
  ArrayAttr padding = getPaddingAttr();
  if (padding.size() != 2 * kShapeRank)
    return emitOpError("requires two paddings for each of four dimensions");
  const Shape &input = derivation.operandShape(0);
  Shape result;
  for (unsigned axis = 0; axis < kShapeRank; ++axis) {
    const int64_t before = cast<IntegerAttr>(padding[2 * axis]).getInt();
    const int64_t after = cast<IntegerAttr>(padding[2 * axis + 1]).getInt();
    result.push_back(derivation.arithmetic().add(
        input[axis], derivation.constant(before + after)));
  }
  derivation.setResultShape(std::move(result));
  return success();
}

LogicalResult PadOp::verify() {
  auto input = cast<RankedTensorType>(getInput().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  if (input.getRank() != kShapeRank || result.getRank() != kShapeRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (input.getElementType() != result.getElementType())
    return emitOpError("requires input and result element types to match");
  ArrayAttr padding = getPaddingAttr();
  if (padding.size() != 2 * kShapeRank) {
    return emitOpError("requires two paddings for each of four dimensions, "
                       "before and after");
  }
  if (getCircular())
    return emitOpError("requires zeroes: a circular pad is not supported");
  // In GGML's order dimension zero is the fastest-varying, and the shape is
  // that reversed.
  for (unsigned axis = 0; axis < kShapeRank; ++axis) {
    const int64_t before = cast<IntegerAttr>(padding[2 * axis]).getInt();
    const int64_t after = cast<IntegerAttr>(padding[2 * axis + 1]).getInt();
    if (before < 0 || after < 0)
      return emitOpError("requires non-negative paddings");
    const int64_t dimension = kShapeRank - axis - 1;
    const int64_t from = input.getDimSize(dimension);
    const int64_t to = result.getDimSize(dimension);
    if (ShapedType::isDynamic(from) || ShapedType::isDynamic(to))
      continue;
    if (to != from + before + after) {
      return emitOpError("requires GGML dimension ")
             << axis << " to grow by its two paddings";
    }
  }
  return success();
}
