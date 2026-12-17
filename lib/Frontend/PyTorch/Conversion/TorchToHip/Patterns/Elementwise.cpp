/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/BroadcastShape.h"
#include "Conversion/TorchToHip/CastCodes.h"
#include "Conversion/TorchToHip/Patterns.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"

#include <type_traits>
#include <utility>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

bool isStaticBooleanTensor(RankedTensorType type) {
  return type && type.hasStaticShape() && type.getElementType().isInteger(1);
}

Value makeEmpty(ConversionPatternRewriter &rewriter, Location loc,
                RankedTensorType type) {
  return tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                 type.getElementType());
}

template <typename TorchOp>
class BooleanNotLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OpAdaptor;

  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    auto type =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!isStaticBooleanTensor(type) || adaptor.getSelf().getType() != type)
      return rewriter.notifyMatchFailure(
          op, "requires matching static Boolean tensors");

    auto init = makeEmpty(rewriter, op.getLoc(), type);
    auto lowered = hip::NotOp::create(rewriter, op.getLoc(), context,
                                      adaptor.getSelf(), init);
    rewriter.replaceOp(op, lowered->getResults());
    return success();
  }
};

template <typename TorchOp, typename HipOp>
class BooleanBinaryLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OpAdaptor;

  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    auto lhs = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto rhs = dyn_cast<RankedTensorType>(adaptor.getOther().getType());
    auto output =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    FailureOr<SmallVector<int64_t>> broadcast = failure();
    if (!isStaticBooleanTensor(lhs) || !isStaticBooleanTensor(rhs) ||
        !isStaticBooleanTensor(output) || output.getRank() > 4 ||
        failed(broadcast = hip::pytorch::inferBroadcast(
                   op.getLoc(), lhs.getShape(), rhs.getShape())) ||
        *broadcast != output.getShape())
      return rewriter.notifyMatchFailure(
          op, "requires static Boolean broadcast shapes of rank up to four");

    auto init = makeEmpty(rewriter, op.getLoc(), output);
    auto lowered = HipOp::create(rewriter, op.getLoc(), context,
                                 adaptor.getSelf(), adaptor.getOther(), init);
    rewriter.replaceOp(op, lowered->getResults());
    return success();
  }
};

// i1 holds 0/1, so A xor B is not(A == B), the same rule as the ONNX Xor
// decomposition.
template <typename TorchOp>
class BooleanXorLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OpAdaptor;

  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    auto lhs = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto rhs = dyn_cast<RankedTensorType>(adaptor.getOther().getType());
    auto output =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    FailureOr<SmallVector<int64_t>> broadcast = failure();
    if (!isStaticBooleanTensor(lhs) || !isStaticBooleanTensor(rhs) ||
        !isStaticBooleanTensor(output) || output.getRank() > 4 ||
        failed(broadcast = hip::pytorch::inferBroadcast(
                   op.getLoc(), lhs.getShape(), rhs.getShape())) ||
        *broadcast != output.getShape())
      return rewriter.notifyMatchFailure(
          op, "requires static Boolean broadcast shapes of rank up to four");

    auto equal = hip::EqualOp::create(rewriter, op.getLoc(), context,
                                      adaptor.getSelf(), adaptor.getOther(),
                                      makeEmpty(rewriter, op.getLoc(), output));
    auto lowered =
        hip::NotOp::create(rewriter, op.getLoc(), context, equal->getResult(0),
                           makeEmpty(rewriter, op.getLoc(), output));
    rewriter.replaceOp(op, lowered->getResults());
    return success();
  }
};

enum class ScalarComparison {
  Equal,
  NotEqual,
  Less,
  LessEqual,
  Greater,
  GreaterEqual
};

template <typename TorchOp, bool Maximum>
class IntegerExtremumLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OpAdaptor;
  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    auto lhsType = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto rhsType = dyn_cast<RankedTensorType>(adaptor.getOther().getType());
    auto output =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    FailureOr<SmallVector<int64_t>> broadcast = failure();
    if (failed(ctxOrFailure) || !lhsType || !rhsType || !output ||
        !lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
        !output.hasStaticShape() || output.getRank() > 4 ||
        lhsType.getElementType() != rhsType.getElementType() ||
        lhsType.getElementType() != output.getElementType() ||
        !(output.getElementType().isSignlessInteger(32) ||
          output.getElementType().isSignlessInteger(64)) ||
        failed(broadcast = hip::pytorch::inferBroadcast(
                   op.getLoc(), lhsType.getShape(), rhsType.getShape())) ||
        *broadcast != output.getShape())
      return rewriter.notifyMatchFailure(
          op, "requires same-dtype static I32/I64 broadcast tensors of rank at "
              "most four");
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    auto maskType =
        RankedTensorType::get(output.getShape(), rewriter.getI1Type());
    Value lhs = adaptor.getSelf(), rhs = adaptor.getOther();
    Value mask = hip::LessOp::create(rewriter, loc, context, lhs, rhs,
                                     makeEmpty(rewriter, loc, maskType))
                     ->getResult(0);
    Value result = hip::WhereOp::create(
                       rewriter, loc, context, mask, Maximum ? rhs : lhs,
                       Maximum ? lhs : rhs, makeEmpty(rewriter, loc, output))
                       ->getResult(0);
    rewriter.replaceOp(op, result);
    return success();
  }
};

class IsFiniteLowering : public OpConversionPattern<Torch::AtenIsfiniteOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenIsfiniteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    auto input = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto output =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (failed(ctxOrFailure) || !input || !input.hasStaticShape() ||
        !isStaticBooleanTensor(output) ||
        input.getShape() != output.getShape() || input.getRank() > 4 ||
        (!input.getElementType().isF16() && !input.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op, "requires static FP16/FP32 input of rank at most four");
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    Value absolute =
        hip::AbsOp::create(rewriter, loc, context, adaptor.getSelf(),
                           makeEmpty(rewriter, loc, input))
            ->getResult(0);
    auto scalar = RankedTensorType::get({}, input.getElementType());
    APFloat infinity = APFloat::getInf(
        cast<FloatType>(input.getElementType()).getFloatSemantics());
    Value bound =
        hip::ConstantOp::create(rewriter, loc, scalar,
                                DenseElementsAttr::get(scalar, infinity))
            .getResult();
    Value result = hip::LessOp::create(rewriter, loc, context, absolute, bound,
                                       makeEmpty(rewriter, loc, output))
                       ->getResult(0);
    rewriter.replaceOp(op, result);
    return success();
  }
};

class SignLowering : public OpConversionPattern<Torch::AtenSignOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenSignOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    auto input = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto output =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (failed(ctxOrFailure) || !input || !input.hasStaticShape() ||
        input != output || input.getRank() > 4)
      return rewriter.notifyMatchFailure(
          op, "requires matching static tensors of rank at most four");
    Value context = *ctxOrFailure;
    Type element = input.getElementType();
    bool floating = element.isF16() || element.isF32();
    if (!floating && !element.isSignlessInteger(32) &&
        !element.isSignlessInteger(64))
      return rewriter.notifyMatchFailure(op, "requires FP16, FP32, I32 or I64");
    Location loc = op.getLoc();
    Value result =
        hip::SignOp::create(rewriter, loc, context, adaptor.getSelf(),
                            makeEmpty(rewriter, loc, output))
            ->getResult(0);
    if (floating) {
      // torch.sign(NaN) is 0, so zero the NaN lanes explicitly rather than
      // relying on hip.sign to propagate or clear them. Integers have no NaN.
      auto maskType =
          RankedTensorType::get(input.getShape(), rewriter.getI1Type());
      Value mask =
          hip::IsNaNOp::create(rewriter, loc, context, adaptor.getSelf(),
                               makeEmpty(rewriter, loc, maskType))
              ->getResult(0);
      auto scalar = RankedTensorType::get({}, element);
      Value zero = hip::ConstantOp::create(
                       rewriter, loc, scalar,
                       DenseElementsAttr::get(
                           scalar, rewriter.getFloatAttr(element, 0.0)))
                       .getResult();
      result = hip::WhereOp::create(rewriter, loc, context, mask, zero, result,
                                    makeEmpty(rewriter, loc, output))
                   ->getResult(0);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

template <typename TorchOp, ScalarComparison Predicate>
class TensorComparisonLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OpAdaptor;

  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    auto lhsType = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto rhsType = dyn_cast<RankedTensorType>(adaptor.getOther().getType());
    auto output =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    FailureOr<SmallVector<int64_t>> broadcast = failure();
    if (failed(ctxOrFailure) || !lhsType || !rhsType ||
        !lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
        !isStaticBooleanTensor(output) || output.getRank() > 4 ||
        lhsType.getElementType() != rhsType.getElementType() ||
        !(lhsType.getElementType().isF16() ||
          lhsType.getElementType().isF32() ||
          lhsType.getElementType().isSignlessInteger(32) ||
          lhsType.getElementType().isSignlessInteger(64)) ||
        failed(broadcast = hip::pytorch::inferBroadcast(
                   op.getLoc(), lhsType.getShape(), rhsType.getShape())) ||
        *broadcast != output.getShape())
      return rewriter.notifyMatchFailure(
          op,
          "requires same-dtype static broadcast tensors of rank at most four");
    Value context = *ctxOrFailure;
    Value lhs = adaptor.getSelf(), rhs = adaptor.getOther();
    if constexpr (Predicate == ScalarComparison::Greater ||
                  Predicate == ScalarComparison::GreaterEqual)
      std::swap(lhs, rhs);
    using HipOp =
        std::conditional_t<Predicate == ScalarComparison::Equal ||
                               Predicate == ScalarComparison::NotEqual,
                           hip::EqualOp, hip::LessOp>;
    Value result = HipOp::create(rewriter, op.getLoc(), context, lhs, rhs,
                                 makeEmpty(rewriter, op.getLoc(), output))
                       ->getResult(0);
    if constexpr (Predicate == ScalarComparison::NotEqual)
      result = hip::NotOp::create(rewriter, op.getLoc(), context, result,
                                  makeEmpty(rewriter, op.getLoc(), output))
                   ->getResult(0);
    if constexpr (Predicate == ScalarComparison::LessEqual ||
                  Predicate == ScalarComparison::GreaterEqual) {
      Value equal =
          hip::EqualOp::create(rewriter, op.getLoc(), context, lhs, rhs,
                               makeEmpty(rewriter, op.getLoc(), output))
              ->getResult(0);
      result = hip::OrOp::create(rewriter, op.getLoc(), context, result, equal,
                                 makeEmpty(rewriter, op.getLoc(), output))
                   ->getResult(0);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

template <typename TorchOp, ScalarComparison Predicate>
class ScalarComparisonLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OpAdaptor;

  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    auto input = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto output =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!isStaticBooleanTensor(output) || !input ||
        input.getShape() != output.getShape() || output.getRank() > 4)
      return rewriter.notifyMatchFailure(
          op,
          "requires a static comparison result of matching rank up to four");

    // Torch promotes an integer tensor to FP32 when its scalar is floating.
    Value comparedInput = adaptor.getSelf();
    Type element = input.getElementType();
    auto floatingScalar =
        op.getOther().template getDefiningOp<Torch::ConstantFloatOp>();
    if (floatingScalar && element.isSignlessInteger(64)) {
      auto floatType =
          RankedTensorType::get(input.getShape(), rewriter.getF32Type());
      Value init = makeEmpty(rewriter, op.getLoc(), floatType);
      comparedInput =
          hip::CastOp::create(
              rewriter, op.getLoc(), context, comparedInput, init,
              rewriter.getI64IntegerAttr(hip::pytorch::kCastFloat32))
              .getResult(0);
      element = rewriter.getF32Type();
    }
    auto scalarType = RankedTensorType::get({}, element);
    auto integer = op.getOther().template getDefiningOp<Torch::ConstantIntOp>();
    DenseElementsAttr payload;
    if (element.isF16() || element.isF32()) {
      const auto &semantics = cast<FloatType>(element).getFloatSemantics();
      APFloat value(semantics);
      if (auto number =
              op.getOther().template getDefiningOp<Torch::ConstantFloatOp>()) {
        value = number.getValueAttr().getValue();
        bool losesInfo;
        value.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
      } else if (integer) {
        value.convertFromAPInt(integer.getValueAttr().getValue(),
                               /*IsSigned=*/true, APFloat::rmNearestTiesToEven);
      } else {
        return rewriter.notifyMatchFailure(
            op, "requires a constant comparison scalar");
      }
      payload = DenseElementsAttr::get(scalarType, value);
    } else if (integer && (element.isSignlessInteger(32) ||
                           element.isSignlessInteger(64))) {
      auto width = cast<IntegerType>(element).getWidth();
      const APInt &value = integer.getValueAttr().getValue();
      if (!value.isSignedIntN(width))
        return rewriter.notifyMatchFailure(
            op, "comparison scalar does not fit the tensor dtype");
      payload = DenseElementsAttr::get(scalarType, value.sextOrTrunc(width));
    } else {
      return rewriter.notifyMatchFailure(
          op, "requires a compatible constant comparison scalar");
    }

    const Location loc = op.getLoc();
    Value lhs = comparedInput;
    Value rhs =
        hip::ConstantOp::create(rewriter, loc, scalarType, payload).getResult();
    if constexpr (Predicate == ScalarComparison::Greater ||
                  Predicate == ScalarComparison::GreaterEqual)
      std::swap(lhs, rhs);
    using HipOp =
        std::conditional_t<Predicate == ScalarComparison::Equal ||
                               Predicate == ScalarComparison::NotEqual,
                           hip::EqualOp, hip::LessOp>;
    auto lowered = HipOp::create(rewriter, loc, context, lhs, rhs,
                                 makeEmpty(rewriter, loc, output));
    Value result = lowered->getResult(0);
    if constexpr (Predicate == ScalarComparison::NotEqual) {
      auto inverted = hip::NotOp::create(rewriter, loc, context, result,
                                         makeEmpty(rewriter, loc, output));
      result = inverted->getResult(0);
    }
    if constexpr (Predicate == ScalarComparison::GreaterEqual ||
                  Predicate == ScalarComparison::LessEqual) {
      // Ordered greater or equal is false when either operand is NaN.
      Value equal = hip::EqualOp::create(rewriter, loc, context, lhs, rhs,
                                         makeEmpty(rewriter, loc, output))
                        ->getResult(0);
      result = hip::OrOp::create(rewriter, loc, context, result, equal,
                                 makeEmpty(rewriter, loc, output))
                   ->getResult(0);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

} // namespace

namespace mlir::hip::pytorch {

void populateElementwisePatterns(RewritePatternSet &patterns,
                                 const TypeConverter &converter) {
  patterns.add<
      IsFiniteLowering, SignLowering,
      IntegerExtremumLowering<Torch::AtenMaximumOp, true>,
      IntegerExtremumLowering<Torch::AtenMinimumOp, false>,
      BooleanNotLowering<Torch::AtenBitwiseNotOp>,
      BooleanNotLowering<Torch::AtenLogicalNotOp>,
      BooleanBinaryLowering<Torch::AtenLogicalOrOp, hip::OrOp>,
      BooleanBinaryLowering<Torch::AtenLogicalAndOp, hip::AndOp>,
      BooleanBinaryLowering<Torch::AtenBitwiseOrTensorOp, hip::OrOp>,
      BooleanBinaryLowering<Torch::AtenBitwiseAndTensorOp, hip::AndOp>,
      BooleanBinaryLowering<Torch::Aten__And__TensorOp, hip::AndOp>,
      BooleanXorLowering<Torch::AtenLogicalXorOp>,
      BooleanXorLowering<Torch::AtenBitwiseXorTensorOp>,
      TensorComparisonLowering<Torch::AtenEqTensorOp, ScalarComparison::Equal>,
      TensorComparisonLowering<Torch::AtenNeTensorOp,
                               ScalarComparison::NotEqual>,
      TensorComparisonLowering<Torch::AtenLtTensorOp, ScalarComparison::Less>,
      TensorComparisonLowering<Torch::AtenLeTensorOp,
                               ScalarComparison::LessEqual>,
      TensorComparisonLowering<Torch::AtenGtTensorOp,
                               ScalarComparison::Greater>,
      TensorComparisonLowering<Torch::AtenGeTensorOp,
                               ScalarComparison::GreaterEqual>,
      ScalarComparisonLowering<Torch::AtenEqScalarOp, ScalarComparison::Equal>,
      ScalarComparisonLowering<Torch::AtenNeScalarOp,
                               ScalarComparison::NotEqual>,
      ScalarComparisonLowering<Torch::AtenLtScalarOp, ScalarComparison::Less>,
      ScalarComparisonLowering<Torch::AtenLeScalarOp,
                               ScalarComparison::LessEqual>,
      ScalarComparisonLowering<Torch::AtenGtScalarOp,
                               ScalarComparison::Greater>,
      ScalarComparisonLowering<Torch::AtenGeScalarOp,
                               ScalarComparison::GreaterEqual>>(
      converter, patterns.getContext());
}

} // namespace mlir::hip::pytorch
