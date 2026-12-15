/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Im2col.cpp - ggml.im2col -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// GGML's `ggml_calc_conv_output_size`: `(extent + 2 * padding - dilation *
/// (kernel - 1) - 1) / stride + 1` windows.
static shape_expr::Expr windowCount(ShapeDerivation &derivation,
                                    const shape_expr::Expr &extent,
                                    const shape_expr::Expr &kernel,
                                    int64_t stride, int64_t padding,
                                    int64_t dilation) {
  shape_expr::Arithmetic &arithmetic = derivation.arithmetic();
  const shape_expr::Expr span =
      arithmetic.multiply(derivation.constant(dilation),
                          arithmetic.add(kernel, derivation.constant(-1)));
  const shape_expr::Expr reach = arithmetic.add(
      extent,
      arithmetic.add(derivation.constant(2 * padding - 1),
                     arithmetic.multiply(derivation.constant(-1), span)));
  return arithmetic.add(arithmetic.divide(reach, stride),
                        derivation.constant(1));
}

/// A 2-D unfold of [W, H, C, N] by a [KW, KH, C, OC] kernel is [C * KH * KW,
/// OW, OH, N]; a 1-D one of [W, C, N, 1] by [KW, C, OC, 1] is [C * KW, OW, N,
/// 1].
LogicalResult Im2colOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0) || !derivation.hasOperand(1))
    return emitOpError() << "expects a kernel and an input operand";
  const Shape &kernel = derivation.operandShape(0);
  const Shape &input = derivation.operandShape(1);
  shape_expr::Arithmetic &arithmetic = derivation.arithmetic();
  const bool twoDimensional = getTwoDimensional() != 0;
  const shape_expr::Expr width =
      windowCount(derivation, input[0], kernel[0], getStride0(), getPadding0(),
                  getDilation0());
  if (!twoDimensional) {
    derivation.setResultShape({arithmetic.multiply(kernel[1], kernel[0]), width,
                               input[2], derivation.constant(1)});
    return success();
  }
  const shape_expr::Expr height =
      windowCount(derivation, input[1], kernel[1], getStride1(), getPadding1(),
                  getDilation1());
  derivation.setResultShape(
      {arithmetic.multiply(arithmetic.multiply(kernel[2], kernel[1]),
                           kernel[0]),
       width, height, input[3]});
  return success();
}

LogicalResult Im2colOp::verify() {
  auto kernel = cast<RankedTensorType>(getKernel().getType());
  auto input = cast<RankedTensorType>(getInput().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  if (kernel.getRank() != kShapeRank || input.getRank() != kShapeRank ||
      result.getRank() != kShapeRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (!result.getElementType().isF16() && !result.getElementType().isF32())
    return emitOpError("requires an f16 or f32 result");
  if (getStride0() <= 0 || getStride1() <= 0 || getDilation0() <= 0 ||
      getDilation1() <= 0 || getPadding0() < 0 || getPadding1() < 0)
    return emitOpError("requires positive strides and dilations and "
                       "non-negative paddings");
  // GGML holds them as int32 op params; within that range the result-shape
  // arithmetic (2 * padding - 1, dilation * (kernel - 1)) cannot overflow.
  constexpr int64_t kInt32Max = 0x7fffffff;
  for (int64_t parameter : {getStride0(), getStride1(), getDilation0(),
                            getDilation1(), getPadding0(), getPadding1()})
    if (parameter > kInt32Max)
      return emitOpError("requires strides, dilations and paddings that fit "
                         "GGML's int32 op params");
  if (getTwoDimensional() != 0 && getTwoDimensional() != 1)
    return emitOpError("requires `two_dimensional` to be 0 or 1");
  // The tensor type spells GGML's dimensions outermost first: GGML dimension
  // d is tensor dimension 3 - d. A 2-D window's channels are the input's.
  const int64_t kernelChannels = kernel.getDimSize(kShapeRank - 3);
  const int64_t inputChannels = input.getDimSize(kShapeRank - 3);
  if (getTwoDimensional() != 0 && !ShapedType::isDynamic(kernelChannels) &&
      !ShapedType::isDynamic(inputChannels) && kernelChannels != inputChannels)
    return emitOpError("requires the kernel's and the input's channels to "
                       "match");
  return success();
}
