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
    if ((!element.isF32() && !element.isF16()) ||
        weightType.getElementType() != element ||
        resultType.getElementType() != element)
      return op.emitOpError("requires matching FP16 or FP32 tensor types");

    auto transposed = op.getTransposed().getDefiningOp<Torch::ConstantBoolOp>();
    auto groups = op.getGroups().getDefiningOp<Torch::ConstantIntOp>();
    if (!transposed || transposed.getValue() || !groups)
      return op.emitOpError(
          "requires a non-transposed convolution and constant groups");
    int64_t group = groups.getValueAttr().getValue().getSExtValue();
    if (group < 1 || inputType.getDimSize(1) % group ||
        inputType.getDimSize(1) / group != weightType.getDimSize(1) ||
        weightType.getDimSize(0) % group)
      return op.emitOpError("has incompatible convolution groups or channels");

    auto strides = readWindow(op.getStride(), 1);
    auto padding = readWindow(op.getPadding(), 0);
    auto dilations = readWindow(op.getDilation(), 1);
    if (failed(strides) || failed(padding) || failed(dilations))
      return op.emitOpError(
          "requires constant 2D strides, padding, and dilation");

    ArrayRef<int64_t> kernel = weightType.getShape().drop_front(2);
    if (resultType.getDimSize(0) != inputType.getDimSize(0) ||
        resultType.getDimSize(1) != weightType.getDimSize(0))
      return op.emitOpError("has an inconsistent convolution result shape");
    for (int64_t axis = 0; axis < 2; ++axis) {
      int64_t effectiveKernel = 1 + (kernel[axis] - 1) * (*dilations)[axis];
      int64_t paddedExtent =
          inputType.getDimSize(axis + 2) + 2 * (*padding)[axis];
      if (paddedExtent < effectiveKernel ||
          resultType.getDimSize(axis + 2) !=
              1 + (paddedExtent - effectiveKernel) / (*strides)[axis])
        return op.emitOpError("has an inconsistent convolution spatial extent");
    }

    SmallVector<Value> operands{function.getArgument(0), input, weight};
    if (!adaptor.getBias().empty()) {
      Value bias = adaptor.getBias().front();
      auto type = dyn_cast<RankedTensorType>(bias.getType());
      if (!type || type.getRank() != 1 ||
          type.getDimSize(0) != weightType.getDimSize(0) ||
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
    auto convolution =
        hip::ConvOp::create(rewriter, op.getLoc(), operands, attrs);
    rewriter.replaceOpWithMultiple(op, {convolution->getResults()});
    return success();
  }
};

} // namespace

void hip::pytorch::populateConvolutionPatterns(RewritePatternSet &patterns,
                                               const TypeConverter &converter) {
  patterns.add<ConvolutionLowering>(converter, patterns.getContext());
}
