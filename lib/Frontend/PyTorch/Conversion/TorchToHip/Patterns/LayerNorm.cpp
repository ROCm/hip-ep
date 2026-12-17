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

#include <cmath>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

template <typename TorchOp>
class LayerNormLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = op->template getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return op.emitOpError("requires a leading HIP context argument");

    constexpr bool isNative =
        std::is_same_v<TorchOp, Torch::AtenNativeLayerNormOp>;
    if constexpr (isNative) {
      if (!op.getResult1().use_empty() || !op.getResult2().use_empty())
        return op.emitOpError("requires unused mean and inverse std results");
    }

    Value input = adaptor.getInput().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op->getResult(0));
    if (!inputType || !inputType.hasStaticShape() || inputType.getRank() == 0 ||
        inputType != resultType ||
        llvm::any_of(inputType.getShape(),
                     [](int64_t size) { return size <= 0; }))
      return op.emitOpError(
          "requires matching, positive static input and output tensors");

    Type elementType = inputType.getElementType();
    if (!elementType.isF16() && !elementType.isF32())
      return op.emitOpError("requires FP16 or FP32 tensors");

    auto shape = op.getNormalizedShape()
                     .template getDefiningOp<Torch::PrimListConstructOp>();
    if (!shape || shape.getElements().empty() ||
        static_cast<int64_t>(shape.getElements().size()) > inputType.getRank())
      return op.emitOpError("requires a nonempty constant normalized shape");

    ArrayRef<int64_t> trailingShape =
        inputType.getShape().take_back(shape.getElements().size());
    for (auto [dim, extent] : llvm::zip(shape.getElements(), trailingShape)) {
      auto constant = dim.template getDefiningOp<Torch::ConstantIntOp>();
      if (!constant || constant.getValue() != extent)
        return op.emitOpError(
            "requires normalization over the trailing input shape");
    }

    if (adaptor.getWeight().size() != 1)
      return op.emitOpError("requires a layer norm weight");
    Value weight = adaptor.getWeight().front();
    auto affineType = RankedTensorType::get(trailingShape, elementType);
    Value bias =
        adaptor.getBias().empty() ? Value{} : adaptor.getBias().front();
    if (weight.getType() != affineType ||
        (bias && bias.getType() != affineType))
      return op.emitOpError("requires weight and bias matching the normalized "
                            "shape and input dtype");

    auto eps = op.getEps().template getDefiningOp<Torch::ConstantFloatOp>();
    if (!eps)
      return op.emitOpError("requires constant epsilon");
    const float epsilon = eps.getValueAttr().getValue().convertToFloat();
    if (!std::isfinite(epsilon) || epsilon < 0)
      return op.emitOpError("requires a finite, nonnegative FP32 epsilon");

    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(),
                                         resultType.getShape(), elementType);
    int64_t axis = inputType.getRank() - trailingShape.size();
    auto norm = hip::LayerNormOp::create(
        rewriter, op.getLoc(), TypeRange{resultType}, function.getArgument(0),
        input, weight, bias, ValueRange{init}, rewriter.getI64IntegerAttr(axis),
        rewriter.getF32FloatAttr(epsilon), rewriter.getI64IntegerAttr(1));
    if constexpr (isNative)
      rewriter.replaceOpWithMultiple(op, {norm->getResults(), {}, {}});
    else
      rewriter.replaceOpWithMultiple(op, {norm->getResults()});
    return success();
  }
};

class BatchNormLowering
    : public OpConversionPattern<Torch::AtenNativeBatchNormOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenNativeBatchNormOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getResult1().use_empty() || !op.getResult2().use_empty() ||
        adaptor.getInput().size() != 1 || adaptor.getWeight().size() != 1 ||
        adaptor.getBias().size() != 1 || adaptor.getRunningMean().size() != 1 ||
        adaptor.getRunningVar().size() != 1)
      return rewriter.notifyMatchFailure(
          op,
          "requires affine and running statistics, with unused saved results");
    bool training;
    if (!matchPattern(op.getTraining(),
                      Torch::m_TorchConstantBool(&training)) ||
        training)
      return rewriter.notifyMatchFailure(op, "requires inference mode");
    Value input = adaptor.getInput().front();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    if (!type || !type.hasStaticShape() || type != result ||
        type.getRank() < 2 || !type.getElementType().isF32() ||
        llvm::any_of(type.getShape(), [](int64_t dim) { return dim <= 0; }))
      return rewriter.notifyMatchFailure(op,
                                         "requires positive static FP32 input");
    auto paramType =
        RankedTensorType::get({type.getDimSize(1)}, type.getElementType());
    Value weight = adaptor.getWeight().front(),
          bias = adaptor.getBias().front();
    Value mean = adaptor.getRunningMean().front(),
          variance = adaptor.getRunningVar().front();
    if (weight.getType() != paramType || bias.getType() != paramType ||
        mean.getType() != paramType || variance.getType() != paramType)
      return rewriter.notifyMatchFailure(
          op, "requires FP32 channel-sized parameters");
    auto eps = op.getEps().getDefiningOp<Torch::ConstantFloatOp>();
    if (!eps)
      return rewriter.notifyMatchFailure(op, "requires constant epsilon");
    float epsilon = eps.getValueAttr().getValue().convertToFloat();
    if (!std::isfinite(epsilon) || epsilon < 0)
      return rewriter.notifyMatchFailure(op,
                                         "requires finite nonnegative epsilon");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(), type.getShape(),
                                         type.getElementType());
    auto norm = hip::BatchNormOp::create(
        rewriter, op.getLoc(), function.getArgument(0), input, weight, bias,
        mean, variance, init, rewriter.getF32FloatAttr(epsilon));
    rewriter.replaceOpWithMultiple(op, {norm->getResults(), {}, {}});
    return success();
  }
};
class RmsNormLowering : public OpConversionPattern<Torch::AtenRmsNormOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenRmsNormOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getInput().size() != 1 || adaptor.getWeight().size() != 1)
      return rewriter.notifyMatchFailure(op, "requires an explicit weight");
    Value input = adaptor.getInput().front();
    Value weight = adaptor.getWeight().front();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!type || !type.hasStaticShape() || type != result ||
        type.getRank() == 0 || !type.getElementType().isF32() ||
        llvm::any_of(type.getShape(), [](int64_t dim) { return dim <= 0; }))
      return rewriter.notifyMatchFailure(op,
                                         "requires positive static FP32 input");
    auto shape =
        op.getNormalizedShape().getDefiningOp<Torch::PrimListConstructOp>();
    if (!shape || shape.getElements().empty() ||
        static_cast<int64_t>(shape.getElements().size()) > type.getRank())
      return rewriter.notifyMatchFailure(
          op, "requires a constant normalized shape");
    ArrayRef<int64_t> tail =
        type.getShape().take_back(shape.getElements().size());
    for (auto [dim, extent] : llvm::zip(shape.getElements(), tail)) {
      auto constant = dim.getDefiningOp<Torch::ConstantIntOp>();
      if (!constant || constant.getValue() != extent)
        return rewriter.notifyMatchFailure(
            op, "normalized shape must match input tail");
    }
    if (weight.getType() != RankedTensorType::get(tail, type.getElementType()))
      return rewriter.notifyMatchFailure(op,
                                         "weight must match normalized shape");
    auto eps = op.getEps().getDefiningOp<Torch::ConstantFloatOp>();
    if (!eps)
      return rewriter.notifyMatchFailure(op,
                                         "requires explicit constant epsilon");
    float epsilon = eps.getValueAttr().getValue().convertToFloat();
    if (!std::isfinite(epsilon) || epsilon < 0)
      return rewriter.notifyMatchFailure(op,
                                         "requires finite nonnegative epsilon");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(), type.getShape(),
                                         type.getElementType());
    auto norm = hip::RmsNormOp::create(
        rewriter, op.getLoc(), function.getArgument(0), input, weight, init,
        rewriter.getI64IntegerAttr(type.getRank() - tail.size()),
        rewriter.getF32FloatAttr(epsilon), rewriter.getI64IntegerAttr(1));
    rewriter.replaceOp(op, norm->getResult(0));
    return success();
  }
};
class GroupNormLowering : public OpConversionPattern<Torch::AtenGroupNormOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenGroupNormOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getInput().size() != 1 || adaptor.getWeight().size() != 1 ||
        adaptor.getBias().size() != 1)
      return rewriter.notifyMatchFailure(op, "requires affine weight and bias");
    Value input = adaptor.getInput().front();
    Value weight = adaptor.getWeight().front();
    Value bias = adaptor.getBias().front();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto output =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!type || !type.hasStaticShape() || type != output ||
        type.getRank() < 3 ||
        llvm::any_of(type.getShape(), [](int64_t dim) { return dim <= 0; }) ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op, "requires positive static FP16 or FP32 tensor");
    auto affine =
        RankedTensorType::get({type.getDimSize(1)}, type.getElementType());
    if (weight.getType() != affine || bias.getType() != affine)
      return rewriter.notifyMatchFailure(
          op, "affine tensors must match channels and dtype");
    auto groups = op.getNumGroups().getDefiningOp<Torch::ConstantIntOp>();
    auto eps = op.getEps().getDefiningOp<Torch::ConstantFloatOp>();
    if (!groups || groups.getValue() <= 0 ||
        type.getDimSize(1) % groups.getValue() || !eps)
      return rewriter.notifyMatchFailure(
          op, "requires valid groups and constant epsilon");
    float epsilon = eps.getValueAttr().getValue().convertToFloat();
    if (!std::isfinite(epsilon) || epsilon < 0)
      return rewriter.notifyMatchFailure(op,
                                         "requires finite nonnegative epsilon");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(), type.getShape(),
                                         type.getElementType());
    auto result = hip::GroupNormOp::create(
        rewriter, op.getLoc(), function.getArgument(0), input, weight, bias,
        Value{}, init, rewriter.getI64IntegerAttr(groups.getValue()),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(0),
        rewriter.getF32FloatAttr(epsilon), rewriter.getF32FloatAttr(0.01f));
    rewriter.replaceOp(op, result.getResultTensors());
    return success();
  }
};
} // namespace

namespace mlir::hip::pytorch {

void populateLayerNormPatterns(RewritePatternSet &patterns,
                               const TypeConverter &converter) {
  patterns.add<BatchNormLowering, RmsNormLowering, GroupNormLowering,
               LayerNormLowering<Torch::AtenLayerNormOp>,
               LayerNormLowering<Torch::AtenNativeLayerNormOp>>(
      converter, patterns.getContext());
}

} // namespace mlir::hip::pytorch
