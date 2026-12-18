/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/Patterns.h"

#include "hip/Conversion/HipConversionUtils.h"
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

/// A rank-4 tensor with positive int32 extents. Only the batch dim may be
/// dynamic, and only when `allowDynamicBatch`: every other extent feeds
/// compile-time kernel selection.
bool isNchw(RankedTensorType type, bool allowDynamicBatch) {
  if (!type || type.getRank() != 4)
    return false;
  if (!allowDynamicBatch && !type.hasStaticShape())
    return false;
  return llvm::all_of(llvm::enumerate(type.getShape()), [&](auto entry) {
    if (entry.index() == 0 && ShapedType::isDynamic(entry.value()))
      return true;
    return entry.value() > 0 &&
           entry.value() <= std::numeric_limits<int32_t>::max();
  });
}

class ConvolutionLowering
    : public OpConversionPattern<Torch::AtenConvolutionOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenConvolutionOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Value input = adaptor.getInput().front();
    Value weight = adaptor.getWeight().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto weightType = dyn_cast<RankedTensorType>(weight.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!isNchw(inputType, true) || !isNchw(weightType, false) ||
        !isNchw(resultType, true) ||
        inputType.isDynamicDim(0) != resultType.isDynamicDim(0))
      return rewriter.notifyMatchFailure(
          op, "requires positive NCHW tensors with at most a dynamic batch");

    Type element = inputType.getElementType();
    auto transposed = op.getTransposed().getDefiningOp<Torch::ConstantBoolOp>();
    if (!transposed)
      return rewriter.notifyMatchFailure(op,
                                         "requires a constant transposed flag");
    const bool isTransposed = transposed.getValue();
    if ((!element.isF32() && !element.isF16() && !element.isBF16()) ||
        weightType.getElementType() != element ||
        resultType.getElementType() != element)
      return rewriter.notifyMatchFailure(
          op, "requires matching FP16, BF16, or FP32 tensor types");

    auto groups = op.getGroups().getDefiningOp<Torch::ConstantIntOp>();
    if (!groups)
      return rewriter.notifyMatchFailure(op, "requires constant groups");
    int64_t group = groups.getValueAttr().getValue().getSExtValue();
    if (group < 1 || inputType.getDimSize(1) % group ||
        (isTransposed
             ? inputType.getDimSize(1) != weightType.getDimSize(0)
             : inputType.getDimSize(1) / group != weightType.getDimSize(1)) ||
        (!isTransposed && weightType.getDimSize(0) % group))
      return rewriter.notifyMatchFailure(
          op, "has incompatible convolution groups or channels");

    auto strides = readWindow(op.getStride(), 1);
    auto padding = readWindow(op.getPadding(), 0);
    auto dilations = readWindow(op.getDilation(), 1);
    if (failed(strides) || failed(padding) || failed(dilations))
      return rewriter.notifyMatchFailure(
          op, "requires constant 2D strides, padding, and dilation");

    auto outputPadding = readWindow(op.getOutputPadding(), 0);
    // ATen requires output padding to stay below the stride or the dilation of
    // its axis; it only extends the result, so it is validated, not clamped.
    if (isTransposed &&
        (failed(outputPadding) ||
         llvm::any_of(llvm::seq<int64_t>(0, 2), [&](int64_t axis) {
           return (*outputPadding)[axis] < 0 ||
                  (*outputPadding)[axis] >=
                      std::max((*strides)[axis], (*dilations)[axis]);
         })))
      return rewriter.notifyMatchFailure(
          op, "requires constant output padding below the stride or dilation");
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
    // A dynamic batch is the input's own, so the two agree by construction.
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
                    2 * (*padding)[axis] + effectiveKernel +
                    (*outputPadding)[axis]
              : (paddedExtent < effectiveKernel
                     ? -1
                     : 1 + (paddedExtent - effectiveKernel) / (*strides)[axis]);
      if (resultType.getDimSize(axis + 2) != expected)
        return op.emitOpError("has an inconsistent convolution spatial extent");
    }

    SmallVector<Value> operands{*ctxOrFailure, input, weight};
    if (!adaptor.getBias().empty()) {
      Value bias = adaptor.getBias().front();
      auto type = dyn_cast<RankedTensorType>(bias.getType());
      if (!type || type.getRank() != 1 ||
          type.getDimSize(0) != outputChannels ||
          type.getElementType() != element)
        return rewriter.notifyMatchFailure(
            op, "requires a bias vector matching the output channels");
      operands.push_back(bias);
    }

    // The batch is the only dim that can be dynamic; it is the input's.
    SmallVector<OpFoldResult> sizes;
    for (int64_t dim : llvm::seq<int64_t>(0, 4))
      sizes.push_back(
          resultType.isDynamicDim(dim)
              ? tensor::getMixedSize(rewriter, op.getLoc(), input, dim)
              : OpFoldResult(
                    rewriter.getIndexAttr(resultType.getDimSize(dim))));
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(), sizes, element);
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
