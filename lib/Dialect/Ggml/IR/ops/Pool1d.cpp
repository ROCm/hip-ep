/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Pool1d.cpp - ggml.pool_1d -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// GGML dimension zero becomes `(extent + 2 * padding - kernel) / stride + 1`
/// windows; the others are the input's.
LogicalResult Pool1dOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0))
    return emitOpError() << "expects an input operand";
  Shape result = derivation.operandShape(0);
  shape_expr::Arithmetic &arithmetic = derivation.arithmetic();
  const shape_expr::Expr reach = arithmetic.add(
      result[0], derivation.constant(2 * static_cast<int64_t>(getPadding()) -
                                     static_cast<int64_t>(getKernel())));
  result[0] = arithmetic.add(
      arithmetic.divide(reach, static_cast<int64_t>(getStride())),
      derivation.constant(1));
  derivation.setResultShape(std::move(result));
  return success();
}

LogicalResult Pool1dOp::verify() {
  auto input = cast<RankedTensorType>(getInput().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  if (input.getRank() != kShapeRank || result.getRank() != kShapeRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (input.getElementType() != result.getElementType())
    return emitOpError("requires input and result element types to match");
  if (getKernel() <= 0 || getStride() <= 0 || getPadding() < 0)
    return emitOpError(
        "requires a positive kernel and stride and a non-negative padding");
  // The tensor type spells GGML's dimensions outermost first.
  for (int64_t dimension = 0; dimension + 1 < kShapeRank; ++dimension) {
    const int64_t from = input.getDimSize(dimension);
    const int64_t to = result.getDimSize(dimension);
    if (!ShapedType::isDynamic(from) && !ShapedType::isDynamic(to) &&
        from != to)
      return emitOpError("requires GGML dimension ")
             << kShapeRank - 1 - dimension << " carried through";
  }
  const int64_t extent = input.getDimSize(kShapeRank - 1);
  const int64_t windows = result.getDimSize(kShapeRank - 1);
  if (!ShapedType::isDynamic(extent) && !ShapedType::isDynamic(windows) &&
      windows != (extent + 2 * getPadding() - getKernel()) / getStride() + 1)
    return emitOpError("requires GGML dimension 0 to be its windows' count");
  return success();
}
