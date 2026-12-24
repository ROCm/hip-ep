/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Pool2d.cpp - ggml.pool_2d, ggml.upscale, ggml.im2col -===//
//
// What the operations an image's encoder reads it with are and what shape
// their results have.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// GGML's `(extent + 2 * padding - dilation * (kernel - 1) - 1) / stride +
/// 1` windows of a convolution or a pooling, as the one quotient `(extent +
/// 2 * padding - dilation * (kernel - 1) - 1 + stride) / stride`: an image of
/// whole patches is its patches times the stride.
static shape_expr::Expr windows(ShapeDerivation &derivation,
                                const shape_expr::Expr &extent, int64_t kernel,
                                int64_t stride, int64_t padding,
                                int64_t dilation) {
  shape_expr::Arithmetic &arithmetic = derivation.arithmetic();
  const shape_expr::Expr reach = arithmetic.add(
      extent,
      derivation.constant(2 * padding - dilation * (kernel - 1) - 1 + stride));
  if (stride > 0 && shape_expr::isConstant(reach) && reach.offset >= 0)
    return derivation.constant(reach.offset / stride);
  return arithmetic.divide(reach, stride);
}

static int64_t windowCount(int64_t extent, int64_t kernel, int64_t stride,
                           int64_t padding, int64_t dilation) {
  return (extent + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1;
}

/// Dimensions zero and one become their windows; two and three are the
/// input's.
LogicalResult Pool2dOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0))
    return emitOpError() << "expects an input operand";
  Shape result = derivation.operandShape(0);
  result[0] = windows(derivation, result[0], getKernel0(), getStride0(),
                      getPadding0(), 1);
  result[1] = windows(derivation, result[1], getKernel1(), getStride1(),
                      getPadding1(), 1);
  derivation.setResultShape(std::move(result));
  return success();
}

LogicalResult Pool2dOp::verify() {
  auto input = cast<RankedTensorType>(getInput().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  if (input.getRank() != kShapeRank || result.getRank() != kShapeRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (!result.getElementType().isF32())
    return emitOpError("requires an f32 result");
  if (getKernel0() <= 0 || getKernel1() <= 0 || getStride0() <= 0 ||
      getStride1() <= 0 || getPadding0() < 0 || getPadding1() < 0)
    return emitOpError(
        "requires positive kernels and strides and non-negative paddings");
  // The tensor type spells GGML's dimensions outermost first.
  for (int64_t dimension : {0, 1}) {
    const int64_t from = input.getDimSize(dimension);
    const int64_t to = result.getDimSize(dimension);
    if (!ShapedType::isDynamic(from) && !ShapedType::isDynamic(to) &&
        from != to)
      return emitOpError("requires GGML dimension ")
             << kShapeRank - 1 - dimension << " carried through";
  }
  const std::pair<int64_t, int64_t> axes[] = {
      {kShapeRank - 1,
       windowCount(input.getDimSize(kShapeRank - 1), getKernel0(), getStride0(),
                   getPadding0(), 1)},
      {kShapeRank - 2,
       windowCount(input.getDimSize(kShapeRank - 2), getKernel1(), getStride1(),
                   getPadding1(), 1)}};
  for (auto [dimension, expected] : axes)
    if (!input.isDynamicDim(dimension) && !result.isDynamicDim(dimension) &&
        result.getDimSize(dimension) != expected)
      return emitOpError("requires GGML dimension ")
             << kShapeRank - 1 - dimension << " to be its windows' count";
  return success();
}

/// Every extent is the one whoever built the graph asked for, the channels
/// and batch the input's where they are alike.
LogicalResult UpscaleOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0))
    return emitOpError() << "expects an input operand";
  // Channels and batch the capture kept are the input's: what is resized is
  // an image's width and height (hip.resize keeps the others).
  auto input = cast<RankedTensorType>(getInput().getType());
  ArrayRef<int64_t> observed = derivation.observedResultExtents();
  const Shape &source = derivation.operandShape(0);
  Shape result;
  for (unsigned dimension : llvm::seq<unsigned>(kShapeRank)) {
    const unsigned axis = kShapeRank - 1 - dimension;
    if (dimension >= 2 && input.getRank() == kShapeRank &&
        !input.isDynamicDim(axis) &&
        input.getDimSize(axis) == observed[dimension])
      result.push_back(source[dimension]);
    else
      result.push_back(derivation.chosenExtent(dimension));
  }
  derivation.setResultShape(std::move(result));
  return success();
}

LogicalResult UpscaleOp::verify() {
  auto input = cast<RankedTensorType>(getInput().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  if (input.getRank() != kShapeRank || result.getRank() != kShapeRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (!input.getElementType().isF32() || !result.getElementType().isF32())
    return emitOpError("requires f32 input and result tensors");
  return success();
}

/// kernel[kernel width, kernel height, channels, outputs], image[width,
/// height, channels, batch]: as many channels in both (ggml_im2col asserts
/// it of a 2-D one).
void Im2colOp::constrainOperands(ShapeConstraints &constraints) {
  if (getTwoD())
    equateCaptured(getKernel(), /*slot=*/0, 2, getImage(), /*otherSlot=*/1, 2,
                   constraints);
}

/// [kernel width * kernel height * channels, output width, output height,
/// batch] of a 2-D im2col.
LogicalResult Im2colOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0) || !derivation.hasOperand(1))
    return emitOpError() << "expects kernel and image operands";
  if (!getTwoD())
    return emitOpError() << "derives only a 2-D im2col";
  const Shape &kernel = derivation.operandShape(0);
  const Shape &image = derivation.operandShape(1);
  shape_expr::Arithmetic &arithmetic = derivation.arithmetic();
  if (!shape_expr::isConstant(kernel[0]) || !shape_expr::isConstant(kernel[1]))
    return emitOpError() << "requires a kernel of a fixed width and height";
  const int64_t kernelWidth = kernel[0].offset, kernelHeight = kernel[1].offset;
  derivation.setResultShape(
      {arithmetic.multiply(kernel[2],
                           derivation.constant(kernelWidth * kernelHeight)),
       windows(derivation, image[0], kernelWidth, getStride0(), getPadding0(),
               getDilation0()),
       windows(derivation, image[1], kernelHeight, getStride1(), getPadding1(),
               getDilation1()),
       image[3]});
  return success();
}

LogicalResult Im2colOp::verify() {
  auto kernel = cast<RankedTensorType>(getKernel().getType());
  auto image = cast<RankedTensorType>(getImage().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  if (kernel.getRank() != kShapeRank || image.getRank() != kShapeRank ||
      result.getRank() != kShapeRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (!result.getElementType().isF32() && !result.getElementType().isF16())
    return emitOpError("requires an f32 or f16 result");
  if (getStride0() <= 0 || getStride1() <= 0 || getDilation0() <= 0 ||
      getDilation1() <= 0 || getPadding0() < 0 || getPadding1() < 0)
    return emitOpError("requires positive strides and dilations and "
                       "non-negative paddings");
  return success();
}
