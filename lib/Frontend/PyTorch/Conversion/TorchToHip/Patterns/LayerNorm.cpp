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

#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

// A constant stands in for an omitted scale or shift: it is folded into the
// kernel's operand and launches nothing.
Value filledConstant(OpBuilder &builder, Location loc, ArrayRef<int64_t> shape,
                     Type element, double value) {
  auto type = RankedTensorType::get(shape, element);
  return hip::ConstantOp::create(
             builder, loc, type,
             DenseElementsAttr::get(type, FloatAttr::get(element, value)))
      .getResult();
}

bool isOmitted(Value operand) {
  return isa<Torch::NoneType>(operand.getType());
}

template <typename TorchOp>
class LayerNormLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    constexpr bool isNative =
        std::is_same_v<TorchOp, Torch::AtenNativeLayerNormOp>;
    // The kernel writes the mean and inverse standard deviation itself when
    // they are asked for, so a use of those results costs no extra launch.
    bool wantsStats = false;
    if constexpr (isNative)
      wantsStats = !op.getResult1().use_empty() || !op.getResult2().use_empty();

    Value input = adaptor.getInput().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op->getResult(0));
    if (!inputType || !inputType.hasStaticShape() || inputType.getRank() == 0 ||
        inputType != resultType ||
        llvm::any_of(inputType.getShape(),
                     [](int64_t size) { return size <= 0; }))
      return rewriter.notifyMatchFailure(
          op, "requires matching, positive static input and output tensors");

    Type elementType = inputType.getElementType();
    if (!elementType.isF16() && !elementType.isF32())
      return rewriter.notifyMatchFailure(op, "requires FP16 or FP32 tensors");

    auto shape = op.getNormalizedShape()
                     .template getDefiningOp<Torch::PrimListConstructOp>();
    if (!shape || shape.getElements().empty() ||
        static_cast<int64_t>(shape.getElements().size()) > inputType.getRank())
      return rewriter.notifyMatchFailure(
          op, "requires a nonempty constant normalized shape");

    ArrayRef<int64_t> trailingShape =
        inputType.getShape().take_back(shape.getElements().size());
    for (auto [dim, extent] : llvm::zip(shape.getElements(), trailingShape)) {
      auto constant = dim.template getDefiningOp<Torch::ConstantIntOp>();
      if (!constant || constant.getValue() != extent)
        return rewriter.notifyMatchFailure(
            op, "requires normalization over the trailing input shape");
    }

    // A layer norm without elementwise affine parameters has no weight; its
    // scale is one.
    Value weight =
        adaptor.getWeight().empty() ? Value{} : adaptor.getWeight().front();
    auto affineType = RankedTensorType::get(trailingShape, elementType);
    Value bias =
        adaptor.getBias().empty() ? Value{} : adaptor.getBias().front();
    if ((weight && weight.getType() != affineType) ||
        (bias && bias.getType() != affineType))
      return rewriter.notifyMatchFailure(
          op, "requires weight and bias matching the normalized "
              "shape and input dtype");

    auto eps = op.getEps().template getDefiningOp<Torch::ConstantFloatOp>();
    if (!eps)
      return rewriter.notifyMatchFailure(op, "requires constant epsilon");
    const float epsilon =
        static_cast<float>(eps.getValueAttr().getValueAsDouble());
    if (!std::isfinite(epsilon) || epsilon < 0)
      return rewriter.notifyMatchFailure(
          op, "requires a finite, nonnegative FP32 epsilon");

    if (!weight)
      weight = hip::ConstantOp::create(
                   rewriter, op.getLoc(), affineType,
                   DenseElementsAttr::get(
                       affineType, rewriter.getFloatAttr(elementType, 1.0)))
                   .getResult();
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(),
                                         resultType.getShape(), elementType);
    SmallVector<Type> resultTypes{resultType};
    SmallVector<Value> outputs{init};
    if (wantsStats) {
      if constexpr (isNative) {
        auto meanType =
            this->getTypeConverter()->template convertType<RankedTensorType>(
                op->getResult(1));
        auto rstdType =
            this->getTypeConverter()->template convertType<RankedTensorType>(
                op->getResult(2));
        if (!meanType || !rstdType || !meanType.hasStaticShape() ||
            meanType != rstdType || !meanType.getElementType().isF32())
          return rewriter.notifyMatchFailure(
              op, "requires static FP32 mean and inverse std results");
        resultTypes.push_back(meanType);
        resultTypes.push_back(rstdType);
        outputs.push_back(tensor::EmptyOp::create(rewriter, op.getLoc(),
                                                  meanType.getShape(),
                                                  meanType.getElementType()));
        outputs.push_back(tensor::EmptyOp::create(rewriter, op.getLoc(),
                                                  rstdType.getShape(),
                                                  rstdType.getElementType()));
      }
    }
    int64_t axis = inputType.getRank() - trailingShape.size();
    auto norm = hip::LayerNormOp::create(
        rewriter, op.getLoc(), resultTypes, *ctxOrFailure, input, weight, bias,
        outputs, rewriter.getI64IntegerAttr(axis),
        rewriter.getF32FloatAttr(epsilon), rewriter.getI64IntegerAttr(1),
        // No quantized input or output: the float form of the op.
        /*qdq_input_scale=*/FloatAttr{}, /*qdq_input_zp=*/IntegerAttr{},
        /*qdq_output_scale=*/FloatAttr{}, /*qdq_output_zp=*/IntegerAttr{});
    if constexpr (isNative) {
      if (wantsStats)
        rewriter.replaceOpWithMultiple(op, {norm->getResults().take_front(1),
                                            norm->getResults().slice(1, 1),
                                            norm->getResults().slice(2, 1)});
      else
        rewriter.replaceOpWithMultiple(op, {norm->getResults(), {}, {}});
    } else {
      rewriter.replaceOpWithMultiple(op, {norm->getResults()});
    }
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
        adaptor.getInput().size() != 1 ||
        (!isOmitted(op.getWeight()) && adaptor.getWeight().size() != 1) ||
        (!isOmitted(op.getBias()) && adaptor.getBias().size() != 1) ||
        adaptor.getRunningMean().size() != 1 ||
        adaptor.getRunningVar().size() != 1)
      return rewriter.notifyMatchFailure(
          op, "requires running statistics, with unused saved results");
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
    Value weight =
        isOmitted(op.getWeight())
            ? filledConstant(rewriter, op.getLoc(), paramType.getShape(),
                             type.getElementType(), 1.0)
            : adaptor.getWeight().front();
    Value bias =
        isOmitted(op.getBias())
            ? filledConstant(rewriter, op.getLoc(), paramType.getShape(),
                             type.getElementType(), 0.0)
            : adaptor.getBias().front();
    Value mean = adaptor.getRunningMean().front(),
          variance = adaptor.getRunningVar().front();
    if (weight.getType() != paramType || bias.getType() != paramType ||
        mean.getType() != paramType || variance.getType() != paramType)
      return rewriter.notifyMatchFailure(
          op, "requires FP32 channel-sized parameters");
    auto eps = op.getEps().getDefiningOp<Torch::ConstantFloatOp>();
    if (!eps)
      return rewriter.notifyMatchFailure(op, "requires constant epsilon");
    float epsilon = static_cast<float>(eps.getValueAttr().getValueAsDouble());
    if (!std::isfinite(epsilon) || epsilon < 0)
      return rewriter.notifyMatchFailure(op,
                                         "requires finite nonnegative epsilon");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(), type.getShape(),
                                         type.getElementType());
    auto norm = hip::BatchNormOp::create(
        rewriter, op.getLoc(), *ctxOrFailure, input, weight, bias, mean,
        variance, init, rewriter.getF32FloatAttr(epsilon));
    rewriter.replaceOpWithMultiple(op, {norm->getResults(), {}, {}});
    return success();
  }
};
class RmsNormLowering : public OpConversionPattern<Torch::AtenRmsNormOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenRmsNormOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const bool noWeight = isOmitted(op.getWeight());
    if (adaptor.getInput().size() != 1 ||
        (!noWeight && adaptor.getWeight().size() != 1))
      return rewriter.notifyMatchFailure(op, "requires one input and weight");
    Value input = adaptor.getInput().front();
    Value weight = noWeight ? Value() : adaptor.getWeight().front();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    // The kernel accumulates in FP32 for both types. It tells them apart by
    // element width, so BF16 would be read as FP16.
    if (!type || !type.hasStaticShape() || type != result ||
        type.getRank() == 0 ||
        !(type.getElementType().isF32() || type.getElementType().isF16()) ||
        llvm::any_of(type.getShape(), [](int64_t dim) { return dim <= 0; }))
      return rewriter.notifyMatchFailure(
          op, "requires positive static FP32 or FP16 input");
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
    if (noWeight)
      weight = filledConstant(rewriter, op.getLoc(), tail,
                              type.getElementType(), 1.0);
    if (weight.getType() != RankedTensorType::get(tail, type.getElementType()))
      return rewriter.notifyMatchFailure(op,
                                         "weight must match normalized shape");
    // An omitted epsilon is the machine epsilon of PyTorch's computation type,
    // which is FP32 for FP16 inputs too.
    float epsilon = std::numeric_limits<float>::epsilon();
    if (!isOmitted(op.getEps())) {
      auto eps = op.getEps().getDefiningOp<Torch::ConstantFloatOp>();
      if (!eps)
        return rewriter.notifyMatchFailure(op, "requires a constant epsilon");
      epsilon = static_cast<float>(eps.getValueAttr().getValueAsDouble());
    }
    if (!std::isfinite(epsilon) || epsilon < 0)
      return rewriter.notifyMatchFailure(op,
                                         "requires finite nonnegative epsilon");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(), type.getShape(),
                                         type.getElementType());
    auto norm = hip::RmsNormOp::create(
        rewriter, op.getLoc(), *ctxOrFailure, input, weight, init,
        rewriter.getI64IntegerAttr(type.getRank() - tail.size()),
        rewriter.getF32FloatAttr(epsilon), rewriter.getI64IntegerAttr(1));
    rewriter.replaceOp(op, norm->getResult(0));
    return success();
  }
};
// aten.group_norm, and aten.native_group_norm whose saved mean and inverse std
// are unused. The native form is what an exported program carries when it keeps
// the op undecomposed.
template <typename TorchOp>
class GroupNormLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr bool isNative =
        std::is_same_v<TorchOp, Torch::AtenNativeGroupNormOp>;
    if constexpr (isNative) {
      if (!op.getResult1().use_empty() || !op.getResult2().use_empty())
        return rewriter.notifyMatchFailure(
            op, "requires unused mean and inverse std results");
    }
    const bool noWeight = isOmitted(op.getWeight());
    const bool noBias = isOmitted(op.getBias());
    if (adaptor.getInput().size() != 1 ||
        (!noWeight && adaptor.getWeight().size() != 1) ||
        (!noBias && adaptor.getBias().size() != 1))
      return rewriter.notifyMatchFailure(op,
                                         "requires one input, weight, bias");
    Value input = adaptor.getInput().front();
    Value weight = noWeight ? Value() : adaptor.getWeight().front();
    Value bias = noBias ? Value() : adaptor.getBias().front();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto output =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op->getResult(0));
    if (!type || !type.hasStaticShape() || type != output ||
        type.getRank() < 3 ||
        llvm::any_of(type.getShape(), [](int64_t dim) { return dim <= 0; }) ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op, "requires positive static FP16 or FP32 tensor");
    auto affine =
        RankedTensorType::get({type.getDimSize(1)}, type.getElementType());
    if (noWeight)
      weight = filledConstant(rewriter, op.getLoc(), affine.getShape(),
                              type.getElementType(), 1.0);
    if (noBias)
      bias = filledConstant(rewriter, op.getLoc(), affine.getShape(),
                            type.getElementType(), 0.0);
    if (weight.getType() != affine || bias.getType() != affine)
      return rewriter.notifyMatchFailure(
          op, "affine tensors must match channels and dtype");
    Value groupCount;
    if constexpr (isNative)
      groupCount = op.getGroup();
    else
      groupCount = op.getNumGroups();
    auto groups = groupCount.template getDefiningOp<Torch::ConstantIntOp>();
    auto eps = op.getEps().template getDefiningOp<Torch::ConstantFloatOp>();
    if (!groups || groups.getValue() <= 0 ||
        type.getDimSize(1) % groups.getValue() || !eps)
      return rewriter.notifyMatchFailure(
          op, "requires valid groups and constant epsilon");
    if constexpr (isNative) {
      // The op restates the batch, channel and spatial extents it normalizes
      // over; a disagreement with the input means the graph is not the one the
      // group_norm kernel computes.
      int64_t spatial = 1;
      for (int64_t dim : type.getShape().drop_front(2))
        spatial *= dim;
      auto extent = [](Value value) -> std::optional<int64_t> {
        auto constant = value.getDefiningOp<Torch::ConstantIntOp>();
        if (!constant)
          return std::nullopt;
        return constant.getValue();
      };
      if (extent(op.getN()) != type.getDimSize(0) ||
          extent(op.getC()) != type.getDimSize(1) ||
          extent(op.getHxW()) != spatial)
        return rewriter.notifyMatchFailure(
            op, "requires constant extents matching the input");
    }
    float epsilon = static_cast<float>(eps.getValueAttr().getValueAsDouble());
    if (!std::isfinite(epsilon) || epsilon < 0)
      return rewriter.notifyMatchFailure(op,
                                         "requires finite nonnegative epsilon");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(), type.getShape(),
                                         type.getElementType());
    auto result = hip::GroupNormOp::create(
        rewriter, op.getLoc(), *ctxOrFailure, input, weight, bias, Value{},
        init, rewriter.getI64IntegerAttr(groups.getValue()),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(0),
        rewriter.getF32FloatAttr(epsilon), rewriter.getF32FloatAttr(0.01f));
    if constexpr (isNative)
      rewriter.replaceOpWithMultiple(op, {result.getResultTensors(), {}, {}});
    else
      rewriter.replaceOp(op, result.getResultTensors());
    return success();
  }
};
} // namespace

namespace mlir::hip::pytorch {

void populateLayerNormPatterns(RewritePatternSet &patterns,
                               const TypeConverter &converter) {
  patterns.add<BatchNormLowering, RmsNormLowering,
               GroupNormLowering<Torch::AtenGroupNormOp>,
               GroupNormLowering<Torch::AtenNativeGroupNormOp>,
               LayerNormLowering<Torch::AtenLayerNormOp>,
               LayerNormLowering<Torch::AtenNativeLayerNormOp>>(
      converter, patterns.getContext());
}

} // namespace mlir::hip::pytorch
