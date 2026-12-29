/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Conv2dDw.cpp - ggml.conv_2d_dw -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

void Conv2dDwOp::constrainOperands(ShapeConstraints &constraints) {
  equateCaptured(getKernel(), 0, 3, getInput(), 1, 2, constraints);
}

/// [W, H, C, N] by [KW, KH, 1, C] is [OW, OH, C, N].
LogicalResult Conv2dDwOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0) || !derivation.hasOperand(1))
    return emitOpError() << "expects kernel and input operands";
  const Shape &kernel = derivation.operandShape(0);
  Shape result = derivation.operandShape(1);
  shape_expr::Arithmetic &arithmetic = derivation.arithmetic();
  const auto outputExtent = [&](int dimension, int64_t stride, int64_t pad,
                                int64_t dilation) {
    // (extent + 2 pad - dilation (k - 1) - 1) / stride + 1
    const shape_expr::Expr reach = arithmetic.add(
        arithmetic.add(result[dimension],
                       arithmetic.scale(kernel[dimension], -dilation)),
        derivation.constant(2 * pad + dilation - 1));
    return arithmetic.add(arithmetic.divide(reach, stride),
                          derivation.constant(1));
  };
  result[0] = outputExtent(0, static_cast<int64_t>(getStrideW()),
                           static_cast<int64_t>(getPadW()),
                           static_cast<int64_t>(getDilationW()));
  result[1] = outputExtent(1, static_cast<int64_t>(getStrideH()),
                           static_cast<int64_t>(getPadH()),
                           static_cast<int64_t>(getDilationH()));
  derivation.setResultShape(std::move(result));
  return success();
}

LogicalResult Conv2dDwOp::verify() {
  auto kernel = cast<RankedTensorType>(getKernel().getType());
  auto input = cast<RankedTensorType>(getInput().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  if (kernel.getRank() != kGgmlRank || input.getRank() != kGgmlRank ||
      result.getRank() != kGgmlRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (input.getElementType() != result.getElementType())
    return emitOpError("requires input and result element types to match");
  if (getStrideW() <= 0 || getStrideH() <= 0 || getDilationW() <= 0 ||
      getDilationH() <= 0 || getPadW() < 0 || getPadH() < 0)
    return emitOpError("requires positive strides and dilations and "
                       "non-negative paddings");
  // The tensor type spells GGML's dimensions outermost first: the kernel
  // [C, 1, KH, KW], the input [N, C, H, W].
  if (kernel.getDimSize(1) != 1 ||
      !compatibleDimensions(kernel.getDimSize(0), input.getDimSize(1)) ||
      !compatibleDimensions(input.getDimSize(0), result.getDimSize(0)) ||
      !compatibleDimensions(input.getDimSize(1), result.getDimSize(1)))
    return emitOpError("requires a kernel [KW, KH, 1, C] of the input's "
                       "channels and the input's channels and batch carried "
                       "through");
  return success();
}
