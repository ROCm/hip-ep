/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- SsmConv.cpp - ggml.ssm_conv -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// The input's channels are the kernel's (ggml_ssm_conv asserts it).
void SsmConvOp::constrainOperands(ShapeConstraints &constraints) {
  constraints.equate(/*slot=*/0, /*dimension=*/1, /*otherSlot=*/1,
                     /*otherDimension=*/1);
}

/// [L, C, B, 1] by [K, C, 1, 1] is [C, L - K + 1, B, 1].
LogicalResult SsmConvOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0) || !derivation.hasOperand(1))
    return emitOpError() << "expects input and kernel operands";
  const Shape &input = derivation.operandShape(0);
  const Shape &kernel = derivation.operandShape(1);
  shape_expr::Arithmetic &arithmetic = derivation.arithmetic();
  const shape_expr::Expr tokens =
      arithmetic.add(arithmetic.add(input[0], arithmetic.scale(kernel[0], -1)),
                     derivation.constant(1));
  derivation.setResultShape({input[1], tokens, input[2], input[3]});
  return success();
}

LogicalResult SsmConvOp::verify() {
  auto inputType = cast<RankedTensorType>(getInput().getType());
  auto kernelType = cast<RankedTensorType>(getKernel().getType());
  auto resultType = cast<RankedTensorType>(getResult().getType());
  if (inputType.getRank() != kGgmlRank || kernelType.getRank() != kGgmlRank ||
      resultType.getRank() != kGgmlRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (!inputType.getElementType().isF32() ||
      !kernelType.getElementType().isF32() ||
      !resultType.getElementType().isF32())
    return emitOpError("requires f32 input, kernel, and result tensors");
  // The tensor type spells GGML's [x, channel, sequence, 1] reversed.
  if (inputType.getDimSize(0) != 1 || kernelType.getDimSize(0) != 1 ||
      kernelType.getDimSize(1) != 1 || resultType.getDimSize(0) != 1 ||
      !compatibleDimensions(inputType.getDimSize(1),
                            resultType.getDimSize(1)) ||
      !compatibleDimensions(inputType.getDimSize(2),
                            kernelType.getDimSize(2)) ||
      !compatibleDimensions(inputType.getDimSize(2), resultType.getDimSize(3)))
    return emitOpError("requires GGML input [L,C,B,1], kernel [K,C,1,1], and "
                       "result [C,T,B,1] geometry");
  const int64_t inputLength = inputType.getDimSize(3);
  const int64_t kernelSize = kernelType.getDimSize(3);
  const int64_t tokens = resultType.getDimSize(2);
  if (!ShapedType::isDynamic(kernelSize) && kernelSize <= 0)
    return emitOpError("requires a positive convolution kernel size");
  if (!ShapedType::isDynamic(inputLength) &&
      !ShapedType::isDynamic(kernelSize) && !ShapedType::isDynamic(tokens) &&
      (inputLength < kernelSize || tokens != inputLength - kernelSize + 1))
    return emitOpError(
        "requires result token count to equal input length - kernel size + 1");
  return success();
}
