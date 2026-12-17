/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/Patterns.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/STLExtras.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

Value enforceBound(ConversionPatternRewriter &rewriter, Location loc,
                   Value context, Value input, RankedTensorType type,
                   double value, bool lower) {
  Type element = type.getElementType();
  auto scalarType = RankedTensorType::get({}, element);
  auto payload =
      DenseElementsAttr::get(scalarType, rewriter.getFloatAttr(element, value));
  Value bound =
      hip::ConstantOp::create(rewriter, loc, scalarType, payload).getResult();
  auto mask = tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                      rewriter.getI1Type());
  // Ordered comparison retains NaN and signed zero whenever the bound does
  // not apply. The same lower-bound rule implements ReLU.
  Value outside =
      hip::LessOp::create(rewriter, loc, context, lower ? input : bound,
                          lower ? bound : input, mask)
          ->getResult(0);
  Value init = tensor::EmptyOp::create(rewriter, loc, type.getShape(), element);
  return hip::WhereOp::create(rewriter, loc, context, outside, bound, input,
                              init)
      ->getResult(0);
}

FailureOr<std::optional<double>> readBound(Value bound) {
  if (isa<Torch::NoneType>(bound.getType()))
    return std::optional<double>{};
  if (auto floating = bound.getDefiningOp<Torch::ConstantFloatOp>()) {
    double value = floating.getValueAttr().getValueAsDouble();
    if (!std::isnan(value))
      return std::optional<double>(value);
  }
  if (auto integer = bound.getDefiningOp<Torch::ConstantIntOp>())
    return std::optional<double>(integer.getValueAttr().getInt());
  return failure();
}

template <typename TorchOp, typename HipOp>
class ActivationLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using typename Base::OpAdaptor;

  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = op->template getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return op.emitOpError("requires a leading HIP context argument");

    Value input = adaptor.getSelf();
    auto type =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!type || !type.hasStaticShape() || type != input.getType())
      return op.emitOpError("requires matching static input and result shapes");
    Type element = type.getElementType();
    const bool isBFloatActivation =
        element.isBF16() && (std::is_same_v<TorchOp, Torch::AtenSigmoidOp> ||
                             std::is_same_v<TorchOp, Torch::AtenReluOp>);
    if (!element.isF16() && !element.isF32() && !isBFloatActivation)
      return op.emitOpError("unsupported activation tensor dtype");
    Location loc = op.getLoc();
    Value context = function.getArgument(0);
    if constexpr (std::is_same_v<TorchOp, Torch::AtenReluOp>) {
      if (type.getRank() > 4)
        return op.emitOpError("requires a ReLU tensor of rank up to four");
      if (element.isBF16()) {
        // BF16 to FP32 is exact. Compare in FP32, then select the original
        // BF16 input so NaN payloads and signed zero are retained.
        auto floatType =
            RankedTensorType::get(type.getShape(), rewriter.getF32Type());
        Value floatInit = tensor::EmptyOp::create(
            rewriter, loc, type.getShape(), rewriter.getF32Type());
        Value wide =
            hip::CastOp::create(rewriter, loc, context, input, floatInit,
                                rewriter.getI64IntegerAttr(1))
                .getResult(0);
        auto floatScalar = RankedTensorType::get({}, rewriter.getF32Type());
        Value floatZero = hip::ConstantOp::create(
                              rewriter, loc, floatScalar,
                              DenseElementsAttr::get(
                                  floatScalar, rewriter.getF32FloatAttr(0)))
                              .getResult();
        Value maskInit = tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                                 rewriter.getI1Type());
        Value negative = hip::LessOp::create(rewriter, loc, context, wide,
                                             floatZero, maskInit)
                             .getResult(0);
        auto bfloatScalar = RankedTensorType::get({}, element);
        Value zero = hip::ConstantOp::create(
                         rewriter, loc, bfloatScalar,
                         DenseElementsAttr::get(
                             bfloatScalar, rewriter.getFloatAttr(element, 0)))
                         .getResult();
        Value init =
            tensor::EmptyOp::create(rewriter, loc, type.getShape(), element);
        rewriter.replaceOp(op, hip::WhereOp::create(rewriter, loc, context,
                                                    negative, zero, input, init)
                                   .getResult(0));
        return success();
      }
      rewriter.replaceOp(op, enforceBound(rewriter, loc, context, input, type,
                                          0, /*lower=*/true));
    } else {
      Value init =
          tensor::EmptyOp::create(rewriter, loc, type.getShape(), element);
      rewriter.template replaceOpWithNewOp<HipOp>(op, TypeRange{type}, context,
                                                  input, init);
    }
    return success();
  }
};

class SiluLowering : public OpConversionPattern<Torch::AtenSiluOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenSiluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!inputType || !resultType || !inputType.hasStaticShape() ||
        inputType != resultType || inputType.getRank() > 4 ||
        (!inputType.getElementType().isF16() &&
         !inputType.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op,
          "requires matching static FP16 or FP32 tensors of rank at most four");
    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");

    Location loc = op.getLoc();
    Value context = function.getArgument(0);
    auto computeType =
        RankedTensorType::get(inputType.getShape(), rewriter.getF32Type());
    auto empty = [&]() -> Value {
      return tensor::EmptyOp::create(rewriter, loc, computeType.getShape(),
                                     computeType.getElementType());
    };
    bool half = inputType.getElementType().isF16();
    if (half)
      input = hip::CastOp::create(rewriter, loc, context, input, empty(),
                                  rewriter.getI64IntegerAttr(1))
                  .getResult(0);
    Value activation =
        hip::SwishOp::create(rewriter, loc, computeType, context, input,
                             empty(), rewriter.getF64FloatAttr(1.0),
                             rewriter.getF64FloatAttr(1.0))
            .getResult(0);
    if (half) {
      Value output = tensor::EmptyOp::create(
          rewriter, loc, resultType.getShape(), resultType.getElementType());
      activation = hip::CastOp::create(rewriter, loc, context, activation,
                                       output, rewriter.getI64IntegerAttr(10))
                       .getResult(0);
    }
    rewriter.replaceOp(op, activation);
    return success();
  }
};
class ClampLowering : public OpConversionPattern<Torch::AtenClampOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenClampOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1)
      return failure();
    Value input = adaptor.getSelf().front();
    auto function = op->getParentOfType<func::FuncOp>();
    auto type =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    auto lower = readBound(op.getMin());
    auto upper = readBound(op.getMax());
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()) || !type ||
        !type.hasStaticShape() || type != input.getType() ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()) ||
        type.getRank() > 4 || failed(lower) || failed(upper) ||
        (!*lower && !*upper))
      return rewriter.notifyMatchFailure(
          op, "requires static FP16 or FP32 tensors and scalar bounds");

    Value context = function.getArgument(0);
    if (*lower)
      input = enforceBound(rewriter, op.getLoc(), context, input, type, **lower,
                           /*lower=*/true);
    if (*upper)
      input = enforceBound(rewriter, op.getLoc(), context, input, type, **upper,
                           /*lower=*/false);
    rewriter.replaceOp(op, input);
    return success();
  }
};

class HardtanhLowering : public OpConversionPattern<Torch::AtenHardtanhOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenHardtanhOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = op->getParentOfType<func::FuncOp>();
    auto type =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    auto lower = readBound(op.getMinVal());
    auto upper = readBound(op.getMaxVal());
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()) || !type ||
        !type.hasStaticShape() || type != adaptor.getSelf().getType() ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()) ||
        type.getRank() > 4 || failed(lower) || failed(upper) || !*lower ||
        !*upper)
      return rewriter.notifyMatchFailure(
          op, "requires static FP16 or FP32 and constant bounds");
    Value context = function.getArgument(0);
    Value input = enforceBound(rewriter, op.getLoc(), context,
                               adaptor.getSelf(), type, **lower, true);
    input = enforceBound(rewriter, op.getLoc(), context, input, type, **upper,
                         false);
    rewriter.replaceOp(op, input);
    return success();
  }
};

class LeakyReluLowering : public OpConversionPattern<Torch::AtenLeakyReluOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenLeakyReluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = op->getParentOfType<func::FuncOp>();
    auto type =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    auto slope = readBound(op.getNegativeSlope());
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()) || !type ||
        !type.hasStaticShape() || type != adaptor.getSelf().getType() ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()) ||
        failed(slope) || !*slope || !std::isfinite(**slope) || **slope < 0)
      return rewriter.notifyMatchFailure(
          op, "requires static FP16/FP32 and a finite nonnegative slope");
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(), type.getShape(),
                                         type.getElementType());
    auto result = hip::LeakyReluOp::create(
        rewriter, op.getLoc(), type, function.getArgument(0), adaptor.getSelf(),
        init, rewriter.getF64FloatAttr(**slope));
    rewriter.replaceOp(op, result->getResults());
    return success();
  }
};

} // namespace

void hip::pytorch::populateActivationPatterns(RewritePatternSet &patterns,
                                              const TypeConverter &converter) {
  patterns.add<ActivationLowering<Torch::AtenReluOp, hip::WhereOp>>(
      converter, patterns.getContext());
  patterns.add<SiluLowering,
               ActivationLowering<Torch::AtenSigmoidOp, hip::SigmoidOp>,
               ActivationLowering<Torch::AtenFloorOp, hip::FloorOp>,
               ActivationLowering<Torch::AtenCeilOp, hip::CeilOp>,
               ActivationLowering<Torch::AtenReciprocalOp, hip::ReciprocalOp>,
               ActivationLowering<Torch::AtenLogOp, hip::LogOp>, ClampLowering,
               HardtanhLowering, LeakyReluLowering>(converter,
                                                    patterns.getContext());
}
