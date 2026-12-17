/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Patterns.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"

#include <limits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

FailureOr<SmallVector<int64_t>> readWindow(Value value, int64_t minimum) {
  auto list = value.getDefiningOp<Torch::PrimListConstructOp>();
  if (!list || list.getElements().size() != 2)
    return failure();
  SmallVector<int64_t> result;
  for (Value element : list.getElements()) {
    auto constant = element.getDefiningOp<Torch::ConstantIntOp>();
    if (!constant)
      return failure();
    int64_t integer = constant.getValueAttr().getValue().getSExtValue();
    if (integer < minimum || integer > std::numeric_limits<int32_t>::max())
      return failure();
    result.push_back(integer);
  }
  return result;
}

bool isStaticNchw(RankedTensorType type) {
  return type && type.getRank() == 4 && type.hasStaticShape() &&
         llvm::all_of(type.getShape(), [](int64_t dim) {
           return dim > 0 && dim <= std::numeric_limits<int32_t>::max();
         });
}

class ConvolutionLowering
    : public OpConversionPattern<Torch::AtenConvolutionOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenConvolutionOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return op.emitOpError("requires a leading HIP context argument");

    Value input = adaptor.getInput().front();
    Value weight = adaptor.getWeight().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto weightType = dyn_cast<RankedTensorType>(weight.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!isStaticNchw(inputType) || !isStaticNchw(weightType) ||
        !isStaticNchw(resultType))
      return op.emitOpError("requires static, positive NCHW tensors");

    Type element = inputType.getElementType();
    auto transposed = op.getTransposed().getDefiningOp<Torch::ConstantBoolOp>();
    if (!transposed)
      return op.emitOpError("requires a constant transposed flag");
    const bool isTransposed = transposed.getValue();
    if ((!element.isF32() && !element.isF16() && !element.isBF16()) ||
        weightType.getElementType() != element ||
        resultType.getElementType() != element)
      return op.emitOpError(
          "requires matching FP16, BF16, or FP32 tensor types");

    auto groups = op.getGroups().getDefiningOp<Torch::ConstantIntOp>();
    if (!groups)
      return op.emitOpError("requires constant groups");
    int64_t group = groups.getValueAttr().getValue().getSExtValue();
    if (group < 1 || inputType.getDimSize(1) % group ||
        (isTransposed
             ? inputType.getDimSize(1) != weightType.getDimSize(0)
             : inputType.getDimSize(1) / group != weightType.getDimSize(1)) ||
        (!isTransposed && weightType.getDimSize(0) % group))
      return op.emitOpError("has incompatible convolution groups or channels");

    auto strides = readWindow(op.getStride(), 1);
    auto padding = readWindow(op.getPadding(), 0);
    auto dilations = readWindow(op.getDilation(), 1);
    if (failed(strides) || failed(padding) || failed(dilations))
      return op.emitOpError(
          "requires constant 2D strides, padding, and dilation");

    auto outputPadding = readWindow(op.getOutputPadding(), 0);
    if (isTransposed && (failed(outputPadding) || (*outputPadding)[0] != 0 ||
                         (*outputPadding)[1] != 0))
      return op.emitOpError(
          "requires zero output padding for transposed convolution");
    ArrayRef<int64_t> kernel = weightType.getShape().drop_front(2);
    if (isTransposed &&
        (weightType.getDimSize(1) >
             std::numeric_limits<int32_t>::max() / group ||
         llvm::any_of(inputType.getShape(),
                      [](int64_t d) { return d > 1048576; }) ||
         llvm::any_of(weightType.getShape(),
                      [](int64_t d) { return d > 1048576; }) ||
         llvm::any_of(*strides, [](int64_t d) { return d > 1048576; }) ||
         llvm::any_of(*dilations, [](int64_t d) { return d > 1048576; })))
      return op.emitOpError(
          "transposed convolution dimensions exceed safe bounds");
    int64_t outputChannels = isTransposed ? weightType.getDimSize(1) * group
                                          : weightType.getDimSize(0);
    if (resultType.getDimSize(0) != inputType.getDimSize(0) ||
        resultType.getDimSize(1) != outputChannels)
      return op.emitOpError("has an inconsistent convolution result shape");
    for (int64_t axis = 0; axis < 2; ++axis) {
      int64_t effectiveKernel = 1 + (kernel[axis] - 1) * (*dilations)[axis];
      int64_t paddedExtent =
          inputType.getDimSize(axis + 2) + 2 * (*padding)[axis];
      int64_t expected =
          isTransposed
              ? (inputType.getDimSize(axis + 2) - 1) * (*strides)[axis] -
                    2 * (*padding)[axis] + effectiveKernel
              : (paddedExtent < effectiveKernel
                     ? -1
                     : 1 + (paddedExtent - effectiveKernel) / (*strides)[axis]);
      if (resultType.getDimSize(axis + 2) != expected)
        return op.emitOpError("has an inconsistent convolution spatial extent");
    }

    SmallVector<Value> operands{function.getArgument(0), input, weight};
    if (!adaptor.getBias().empty()) {
      Value bias = adaptor.getBias().front();
      auto type = dyn_cast<RankedTensorType>(bias.getType());
      if (!type || type.getRank() != 1 ||
          type.getDimSize(0) != outputChannels ||
          type.getElementType() != element)
        return op.emitOpError(
            "requires a bias vector matching the output channels");
      operands.push_back(bias);
    }

    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(),
                                         resultType.getShape(), element);
    operands.push_back(init);
    SmallVector<int64_t> pads{(*padding)[0], (*padding)[1], (*padding)[0],
                              (*padding)[1]};
    SmallVector<NamedAttribute> attrs{
        rewriter.getNamedAttr("kernel_shape", rewriter.getI64ArrayAttr(kernel)),
        rewriter.getNamedAttr("strides", rewriter.getI64ArrayAttr(*strides)),
        rewriter.getNamedAttr("pads", rewriter.getI64ArrayAttr(pads)),
        rewriter.getNamedAttr("dilations",
                              rewriter.getI64ArrayAttr(*dilations)),
        rewriter.getNamedAttr("group", rewriter.getI64IntegerAttr(group))};
    if (isTransposed) {
      attrs.push_back(rewriter.getNamedAttr(
          "output_padding", rewriter.getI64ArrayAttr(*outputPadding)));
      auto convolution = hip::ConvTransposeOp::create(
          rewriter, op.getLoc(), TypeRange{resultType}, operands, attrs);
      rewriter.replaceOp(op, convolution->getResults());
    } else {
      auto convolution =
          hip::ConvOp::create(rewriter, op.getLoc(), operands, attrs);
      rewriter.replaceOpWithMultiple(op, {convolution->getResults()});
    }
    return success();
  }
};

} // namespace

void hip::pytorch::populateConvolutionPatterns(RewritePatternSet &patterns,
                                               const TypeConverter &converter) {
  patterns.add<ConvolutionLowering>(converter, patterns.getContext());
}
