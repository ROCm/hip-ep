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
#include <string>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

/// Reads a constant per-axis list of `spatialRank` entries as a 2D window. A 1D
/// convolution runs as a 2D one over a unit height, so its single entry gains a
/// leading neutral one: `minimum` is the neutral value of every window
/// (stride and dilation 1, padding and output padding 0).
FailureOr<SmallVector<int64_t>> readWindow(Value value, int64_t minimum,
                                           int64_t spatialRank) {
  auto list = value.getDefiningOp<Torch::PrimListConstructOp>();
  if (!list || list.getElements().size() != static_cast<size_t>(spatialRank))
    return failure();
  SmallVector<int64_t> result;
  if (spatialRank == 1)
    result.push_back(minimum);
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

struct Padding {
  SmallVector<int64_t> begin, end;
};

/// Reads a padding that is a per-axis list, or the word "valid" or "same".
/// "same" puts the odd element of a total padding at the end, as ATen does.
FailureOr<Padding> readPadding(Value value, ArrayRef<int64_t> kernel,
                               ArrayRef<int64_t> strides,
                               ArrayRef<int64_t> dilations,
                               int64_t spatialRank) {
  std::string word;
  if (!matchPattern(value, Torch::m_TorchConstantStr(word))) {
    auto window = readWindow(value, 0, spatialRank);
    if (failed(window))
      return failure();
    return Padding{*window, *window};
  }
  Padding padding{SmallVector<int64_t>(kernel.size(), 0),
                  SmallVector<int64_t>(kernel.size(), 0)};
  if (word == "valid")
    return padding;
  if (word != "same" ||
      llvm::any_of(strides, [](int64_t stride) { return stride != 1; }))
    return failure();
  for (size_t axis = 0; axis < kernel.size(); ++axis) {
    int64_t total = dilations[axis] * (kernel[axis] - 1);
    padding.begin[axis] = total / 2;
    padding.end[axis] = total - total / 2;
    if (padding.end[axis] > std::numeric_limits<int32_t>::max())
      return failure();
  }
  return padding;
}

/// A rank-4 tensor with positive int32 extents. Only the batch dim may be
/// dynamic, and only when `allowDynamicBatch`: every other extent feeds
/// compile-time kernel selection.
bool isNchw(RankedTensorType type, bool allowDynamicBatch, int64_t rank = 4) {
  if (!type || type.getRank() != rank)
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

/// [N, C, L] -> [N, C, 1, L]: the 1D form as a 2D tensor of unit height.
RankedTensorType withUnitHeight(RankedTensorType type) {
  SmallVector<int64_t> shape(type.getShape());
  shape.insert(shape.begin() + 2, 1);
  return RankedTensorType::get(shape, type.getElementType());
}

Value expandUnitHeight(OpBuilder &builder, Location loc, Value value,
                       RankedTensorType liftedType) {
  return tensor::ExpandShapeOp::create(
      builder, loc, liftedType, value,
      ArrayRef<ReassociationIndices>{{0}, {1}, {2, 3}});
}

/// Lowers aten.convolution, and aten.conv{1,2,3}d.padding, whose padding is a
/// word.
template <typename TorchOp>
class ConvolutionLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Value input = adaptor.getInput().front();
    Value weight = adaptor.getWeight().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto weightType = dyn_cast<RankedTensorType>(weight.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    // A 1D convolution (NCL input, OIK weight) is the 2D one over a unit
    // height: the operands gain that axis here, and the result loses it again.
    const bool is1d = inputType && inputType.getRank() == 3;
    const RankedTensorType collapsedResultType = resultType;
    if (is1d) {
      if (!weightType || weightType.getRank() != 3 || !resultType ||
          resultType.getRank() != 3)
        return rewriter.notifyMatchFailure(
            op, "requires 1D input, weight and result of one rank");
      inputType = withUnitHeight(inputType);
      weightType = withUnitHeight(weightType);
      resultType = withUnitHeight(resultType);
    }
    // A 3D convolution (NCDHW) is carried by the kernel directly.
    const bool is3d = inputType && inputType.getRank() == 5;
    const int64_t rank = is3d ? 5 : 4;
    if (!isNchw(inputType, true, rank) || !isNchw(weightType, false, rank) ||
        !isNchw(resultType, true, rank) ||
        inputType.isDynamicDim(0) != resultType.isDynamicDim(0))
      return rewriter.notifyMatchFailure(
          op, "requires positive NCHW, NCDHW or NCL tensors with at most a "
              "dynamic batch");

    Type element = inputType.getElementType();
    bool isTransposed = false;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenConvolutionOp>)
      if (!matchPattern(op.getTransposed(),
                        Torch::m_TorchConstantBool(&isTransposed)))
        return rewriter.notifyMatchFailure(
            op, "requires a constant transposed flag");
    if (is3d && isTransposed)
      return rewriter.notifyMatchFailure(
          op, "3D transposed convolution has no kernel");
    if ((!element.isF32() && !element.isF16() && !element.isBF16()) ||
        weightType.getElementType() != element ||
        resultType.getElementType() != element)
      return rewriter.notifyMatchFailure(
          op, "requires matching FP16, BF16, or FP32 tensor types");

    auto groups = op.getGroups().template getDefiningOp<Torch::ConstantIntOp>();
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

    const int64_t spatialRank = is1d ? 1 : is3d ? 3 : 2;
    ArrayRef<int64_t> kernel = weightType.getShape().drop_front(2);
    auto strides = readWindow(op.getStride(), 1, spatialRank);
    auto dilations = readWindow(op.getDilation(), 1, spatialRank);
    if (failed(strides) || failed(dilations))
      return rewriter.notifyMatchFailure(
          op, "requires constant strides and dilation per axis");
    FailureOr<Padding> padding =
        readPadding(op.getPadding(), kernel, *strides, *dilations, spatialRank);
    if (failed(padding))
      return rewriter.notifyMatchFailure(
          op, "requires a constant padding per axis, \"valid\", or \"same\" "
              "with unit strides");

    FailureOr<SmallVector<int64_t>> outputPadding = failure();
    if constexpr (std::is_same_v<TorchOp, Torch::AtenConvolutionOp>)
      outputPadding = readWindow(op.getOutputPadding(), 0, spatialRank);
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
    for (int64_t axis = 0; axis < spatialRank + (is1d ? 1 : 0); ++axis) {
      int64_t effectiveKernel = 1 + (kernel[axis] - 1) * (*dilations)[axis];
      int64_t totalPadding = padding->begin[axis] + padding->end[axis];
      int64_t paddedExtent = inputType.getDimSize(axis + 2) + totalPadding;
      int64_t expected =
          isTransposed
              ? (inputType.getDimSize(axis + 2) - 1) * (*strides)[axis] -
                    totalPadding + effectiveKernel + (*outputPadding)[axis]
              : (paddedExtent < effectiveKernel
                     ? -1
                     : 1 + (paddedExtent - effectiveKernel) / (*strides)[axis]);
      if (resultType.getDimSize(axis + 2) != expected)
        return op.emitOpError("has an inconsistent convolution spatial extent");
    }

    if (is1d) {
      input = expandUnitHeight(rewriter, op.getLoc(), input, inputType);
      weight = expandUnitHeight(rewriter, op.getLoc(), weight, weightType);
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
    for (int64_t dim : llvm::seq<int64_t>(0, rank))
      sizes.push_back(
          resultType.isDynamicDim(dim)
              ? tensor::getMixedSize(rewriter, op.getLoc(), input, dim)
              : OpFoldResult(
                    rewriter.getIndexAttr(resultType.getDimSize(dim))));
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(), sizes, element);
    operands.push_back(init);
    SmallVector<int64_t> pads(padding->begin);
    pads.append(padding->end);
    SmallVector<NamedAttribute> attrs{
        rewriter.getNamedAttr("kernel_shape", rewriter.getI64ArrayAttr(kernel)),
        rewriter.getNamedAttr("strides", rewriter.getI64ArrayAttr(*strides)),
        rewriter.getNamedAttr("pads", rewriter.getI64ArrayAttr(pads)),
        rewriter.getNamedAttr("dilations",
                              rewriter.getI64ArrayAttr(*dilations)),
        rewriter.getNamedAttr("group", rewriter.getI64IntegerAttr(group))};
    Operation *convolution;
    if (isTransposed) {
      attrs.push_back(rewriter.getNamedAttr(
          "output_padding", rewriter.getI64ArrayAttr(*outputPadding)));
      convolution = hip::ConvTransposeOp::create(
          rewriter, op.getLoc(), TypeRange{resultType}, operands, attrs);
    } else {
      convolution = hip::ConvOp::create(rewriter, op.getLoc(), operands, attrs);
    }
    SmallVector<Value> results(convolution->getResults());
    if (is1d)
      results.front() = tensor::CollapseShapeOp::create(
          rewriter, op.getLoc(), collapsedResultType, results.front(),
          ArrayRef<ReassociationIndices>{{0}, {1}, {2, 3}});
    rewriter.replaceOpWithMultiple(op, {results});
    return success();
  }
};

/// aten.conv1d / aten.conv2d are aten.convolution with transposed = false and
/// no output padding. Rewriting to that op keeps every shape and dtype check in
/// ConvolutionLowering, so the conversion is rolled back if it rejects them.
template <typename TorchOp>
class PlainConvolutionLowering : public OpConversionPattern<TorchOp> {
  using OpConversionPattern<TorchOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TorchOp op,
                  typename OpConversionPattern<TorchOp>::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    int64_t spatialRank = std::is_same_v<TorchOp, Torch::AtenConv1dOp>   ? 1
                          : std::is_same_v<TorchOp, Torch::AtenConv3dOp> ? 3
                                                                         : 2;
    Value transposed = Torch::ConstantBoolOp::create(
        rewriter, loc, rewriter.getBoolAttr(false));
    SmallVector<Value> zeros(spatialRank,
                             Torch::ConstantIntOp::create(
                                 rewriter, loc, rewriter.getI64IntegerAttr(0)));
    Value outputPadding = Torch::PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(rewriter.getContext())),
        zeros);
    rewriter.replaceOpWithNewOp<Torch::AtenConvolutionOp>(
        op, op.getType(), op.getInput(), op.getWeight(), op.getBias(),
        op.getStride(), op.getPadding(), op.getDilation(), transposed,
        outputPadding, op.getGroups());
    return success();
  }
};

/// aten.conv_transpose1d / aten.conv_transpose2d.input are aten.convolution
/// with transposed = true; their operands differ only in order (dilation is
/// last).
template <typename TorchOp>
class TransposedConvolutionLowering : public OpConversionPattern<TorchOp> {
  using OpConversionPattern<TorchOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TorchOp op,
                  typename OpConversionPattern<TorchOp>::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value transposed = Torch::ConstantBoolOp::create(
        rewriter, op.getLoc(), rewriter.getBoolAttr(true));
    rewriter.replaceOpWithNewOp<Torch::AtenConvolutionOp>(
        op, op.getType(), op.getInput(), op.getWeight(), op.getBias(),
        op.getStride(), op.getPadding(), op.getDilation(), transposed,
        op.getOutputPadding(), op.getGroups());
    return success();
  }
};

} // namespace

void hip::pytorch::populateConvolutionPatterns(RewritePatternSet &patterns,
                                               const TypeConverter &converter) {
  patterns
      .add<ConvolutionLowering<Torch::AtenConvolutionOp>,
           ConvolutionLowering<Torch::AtenConv1dPaddingOp>,
           ConvolutionLowering<Torch::AtenConv2dPaddingOp>,
           ConvolutionLowering<Torch::AtenConv3dPaddingOp>,
           PlainConvolutionLowering<Torch::AtenConv1dOp>,
           PlainConvolutionLowering<Torch::AtenConv2dOp>,
           PlainConvolutionLowering<Torch::AtenConv3dOp>,
           TransposedConvolutionLowering<Torch::AtenConvTranspose1dOp>,
           TransposedConvolutionLowering<Torch::AtenConvTranspose2dInputOp>>(
          converter, patterns.getContext());
}
