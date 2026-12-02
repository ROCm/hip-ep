/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Concat.cpp - ggml.concat -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

void ConcatOp::constrainOperands(ShapeConstraints &constraints) {
  for (unsigned dimension = 0; dimension < kGgmlRank; ++dimension) {
    if (static_cast<int64_t>(dimension) != getDimension())
      equateCaptured(getLhs(), /*slot=*/0, dimension, getRhs(),
                     /*otherSlot=*/1, dimension, constraints);
  }
}

/// The joined dimension is the two extents added; every other one is the
/// first operand's.
LogicalResult ConcatOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0) || !derivation.hasOperand(1))
    return emitOpError() << "expects two operands";
  const Shape &lhs = derivation.operandShape(0);
  const Shape &rhs = derivation.operandShape(1);
  Shape result = lhs;
  const auto joined = static_cast<size_t>(getDimension());
  result[joined] = derivation.arithmetic().add(lhs[joined], rhs[joined]);
  derivation.setResultShape(std::move(result));
  return success();
}

LogicalResult ConcatOp::verify() {
  auto lhsType = cast<RankedTensorType>(getLhs().getType());
  auto rhsType = cast<RankedTensorType>(getRhs().getType());
  auto resultType = cast<RankedTensorType>(getResult().getType());
  if (lhsType.getRank() != kGgmlRank || rhsType.getRank() != kGgmlRank ||
      resultType.getRank() != kGgmlRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (lhsType.getElementType() != rhsType.getElementType() ||
      lhsType.getElementType() != resultType.getElementType())
    return emitOpError("requires one element type");
  const int64_t dim = getDimension();
  if (dim < 0 || dim >= static_cast<int64_t>(kGgmlRank))
    return emitOpError("requires a GGML dimension in [0, 4)");
  // The tensor type spells GGML's dimensions outermost first.
  const int64_t joined = kGgmlRank - 1 - dim;
  for (int64_t axis = 0; axis < static_cast<int64_t>(kGgmlRank); ++axis) {
    const int64_t lhs = lhsType.getDimSize(axis);
    const int64_t rhs = rhsType.getDimSize(axis);
    const int64_t result = resultType.getDimSize(axis);
    if (ShapedType::isDynamic(lhs) || ShapedType::isDynamic(rhs) ||
        ShapedType::isDynamic(result))
      continue;
    if (axis == joined ? result != lhs + rhs : (lhs != rhs || result != lhs))
      return emitOpError("requires the result to join the operands along "
                         "dimension ")
             << dim;
  }
  return success();
}
