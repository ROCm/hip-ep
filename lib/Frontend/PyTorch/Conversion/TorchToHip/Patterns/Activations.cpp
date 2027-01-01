/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/CastCodes.h"
#include "Conversion/TorchToHip/Patterns.h"
#include "Conversion/TorchToHip/TorchShape.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/STLExtras.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

// A Torch scalar bound. Integer bounds stay integers until they reach the
// destination float type, so they round once instead of via double first.
struct Bound {
  double asDouble;
  std::optional<APInt> integer;
};

Value enforceBound(ConversionPatternRewriter &rewriter, Location loc,
                   Value context, Value input, RankedTensorType type,
                   const Bound &value, bool lower) {
  Type element = type.getElementType();
  auto scalarType = RankedTensorType::get({}, element);
  TypedAttr boundAttr;
  if (element.isSignlessInteger(64)) {
    // An integer tensor takes integer bounds only; the callers check that.
    boundAttr = rewriter.getIntegerAttr(element, *value.integer);
  } else if (value.integer) {
    APFloat exact(cast<FloatType>(element).getFloatSemantics());
    exact.convertFromAPInt(*value.integer, /*IsSigned=*/true,
                           APFloat::rmNearestTiesToEven);
    boundAttr = rewriter.getFloatAttr(element, exact);
  } else {
    boundAttr = rewriter.getFloatAttr(element, value.asDouble);
  }
  auto payload = DenseElementsAttr::get(scalarType, boundAttr);
  Value bound =
      hip::ConstantOp::create(rewriter, loc, scalarType, payload).getResult();
  Value mask =
      hip::pytorch::emptyLike(rewriter, loc, input, rewriter.getI1Type());
  // Ordered comparison retains NaN and signed zero whenever the bound does
  // not apply. The same lower-bound rule implements ReLU.
  Value outside =
      hip::LessOp::create(rewriter, loc, context, lower ? input : bound,
                          lower ? bound : input, mask)
          ->getResult(0);
  Value init = hip::pytorch::emptyLike(rewriter, loc, input, element);
  return hip::WhereOp::create(rewriter, loc, context, outside, bound, input,
                              init)
      ->getResult(0);
}

FailureOr<std::optional<Bound>> readBound(Value bound) {
  if (isa<Torch::NoneType>(bound.getType()))
    return std::optional<Bound>{};
  if (auto floating = bound.getDefiningOp<Torch::ConstantFloatOp>()) {
    double value = floating.getValueAttr().getValueAsDouble();
    if (!std::isnan(value))
      return std::optional<Bound>(Bound{value, std::nullopt});
  }
  if (auto integer = bound.getDefiningOp<Torch::ConstantIntOp>())
    return std::optional<Bound>(
        Bound{static_cast<double>(integer.getValueAttr().getInt()),
              integer.getValueAttr().getValue()});
  return failure();
}

// HipOp is the op a plain unary activation lowers to. ReLU is expanded through
// enforceBound instead and leaves it at its default.
template <typename TorchOp, typename HipOp = void>
class ActivationLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using typename Base::OpAdaptor;

  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Value input = adaptor.getSelf();
    auto type =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!type || type != input.getType())
      return rewriter.notifyMatchFailure(
          op, "requires matching input and result shapes");
    Type element = type.getElementType();
    const bool isBFloatActivation =
        element.isBF16() && (std::is_same_v<TorchOp, Torch::AtenSigmoidOp> ||
                             std::is_same_v<TorchOp, Torch::AtenReluOp>);
    if (!element.isF16() && !element.isF32() && !isBFloatActivation)
      return rewriter.notifyMatchFailure(op,
                                         "unsupported activation tensor dtype");
    Location loc = op.getLoc();
    Value context = *ctxOrFailure;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenReluOp>) {
      if (type.getRank() > 4)
        return rewriter.notifyMatchFailure(
            op, "requires a ReLU tensor of rank up to four");
      if (element.isBF16()) {
        // BF16 to FP32 is exact. Compare in FP32, then select the original
        // BF16 input so NaN payloads and signed zero are retained.
        auto floatType =
            RankedTensorType::get(type.getShape(), rewriter.getF32Type());
        Value floatInit = hip::pytorch::emptyLike(rewriter, loc, input,
                                                  rewriter.getF32Type());
        Value wide = hip::CastOp::create(
                         rewriter, loc, context, input, floatInit,
                         rewriter.getI64IntegerAttr(hip::pytorch::kCastFloat32))
                         .getResult(0);
        auto floatScalar = RankedTensorType::get({}, rewriter.getF32Type());
        Value floatZero = hip::ConstantOp::create(
                              rewriter, loc, floatScalar,
                              DenseElementsAttr::get(
                                  floatScalar, rewriter.getF32FloatAttr(0)))
                              .getResult();
        Value maskInit =
            hip::pytorch::emptyLike(rewriter, loc, input, rewriter.getI1Type());
        Value negative = hip::LessOp::create(rewriter, loc, context, wide,
                                             floatZero, maskInit)
                             .getResult(0);
        auto bfloatScalar = RankedTensorType::get({}, element);
        Value zero = hip::ConstantOp::create(
                         rewriter, loc, bfloatScalar,
                         DenseElementsAttr::get(
                             bfloatScalar, rewriter.getFloatAttr(element, 0)))
                         .getResult();
        Value init = hip::pytorch::emptyLike(rewriter, loc, input, element);
        rewriter.replaceOp(op, hip::WhereOp::create(rewriter, loc, context,
                                                    negative, zero, input, init)
                                   .getResult(0));
        return success();
      }
      rewriter.replaceOp(op, enforceBound(rewriter, loc, context, input, type,
                                          Bound{0.0, std::nullopt},
                                          /*lower=*/true));
    } else {
      Value init = hip::pytorch::emptyLike(rewriter, loc, input, element);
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
    if (!inputType || !resultType || inputType != resultType ||
        (!inputType.getElementType().isF16() &&
         !inputType.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op, "requires matching FP16 or FP32 tensors");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Location loc = op.getLoc();
    Value context = *ctxOrFailure;
    auto computeType =
        RankedTensorType::get(inputType.getShape(), rewriter.getF32Type());
    Value source = input;
    auto empty = [&]() -> Value {
      return hip::pytorch::emptyLike(rewriter, loc, source,
                                     computeType.getElementType());
    };
    // Evaluate x * sigmoid(x) in FP32 and round to FP16 once at the end, as
    // PyTorch does for half inputs; an FP16 intermediate would round
    // sigmoid(x) before the multiply.
    bool half = inputType.getElementType().isF16();
    if (half)
      input = hip::CastOp::create(
                  rewriter, loc, context, input, empty(),
                  rewriter.getI64IntegerAttr(hip::pytorch::kCastFloat32))
                  .getResult(0);
    Value activation =
        hip::SwishOp::create(rewriter, loc, computeType, context, input,
                             empty(), rewriter.getF64FloatAttr(1.0),
                             rewriter.getF64FloatAttr(1.0))
            .getResult(0);
    if (half) {
      Value output = hip::pytorch::emptyLike(rewriter, loc, source,
                                             resultType.getElementType());
      activation = hip::CastOp::create(
                       rewriter, loc, context, activation, output,
                       rewriter.getI64IntegerAttr(hip::pytorch::kCastFloat16))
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
    auto type =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    auto lower = readBound(op.getMin());
    auto upper = readBound(op.getMax());
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    // INT64 position arithmetic clamps with integer bounds: the comparison and
    // the select both have INT64 kernels.
    const bool integerTensor =
        type && type.getElementType().isSignlessInteger(64) &&
        succeeded(lower) && succeeded(upper) &&
        (!*lower || (*lower)->integer) && (!*upper || (*upper)->integer);
    if (failed(ctxOrFailure) || !type || type != input.getType() ||
        (!type.getElementType().isF16() && !type.getElementType().isF32() &&
         !integerTensor) ||
        type.getRank() > 4 || failed(lower) || failed(upper) ||
        (!*lower && !*upper))
      return rewriter.notifyMatchFailure(
          op, "requires FP16, FP32 or INT64 tensors and scalar bounds");

    Value context = *ctxOrFailure;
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

// torch.maximum / torch.minimum of a tensor and a rank-0 constant, which is how
// a ReLU6 is written after export, is the lower / upper bound of a clamp. The
// bound rule keeps NaN, as torch.maximum does.
template <typename TorchOp, bool Maximum>
class ConstantExtremumLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1)
      return failure();
    // Either operand may be the constant: maximum and minimum are symmetric.
    Value input = adaptor.getSelf().front();
    Value constant = op.getOther();
    if (op.getSelf().template getDefiningOp<Torch::ValueTensorLiteralOp>() &&
        !op.getOther().template getDefiningOp<Torch::ValueTensorLiteralOp>()) {
      if (adaptor.getOther().size() != 1)
        return failure();
      input = adaptor.getOther().front();
      constant = op.getSelf();
    }
    auto type =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    auto literal =
        constant.template getDefiningOp<Torch::ValueTensorLiteralOp>();
    auto values = literal ? dyn_cast<DenseFPElementsAttr>(literal.getValue())
                          : DenseFPElementsAttr();
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure) || !type || type != input.getType() ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()) ||
        type.getRank() > 4 || !values || values.getType().getRank() != 0 ||
        values.getElementType() != type.getElementType())
      return rewriter.notifyMatchFailure(
          op, "requires an FP16 or FP32 tensor and a rank-0 constant");
    double bound = values.template getSplatValue<APFloat>().convertToDouble();
    if (!std::isfinite(bound))
      return rewriter.notifyMatchFailure(op, "requires a finite bound");
    rewriter.replaceOp(op, enforceBound(rewriter, op.getLoc(), *ctxOrFailure,
                                        input, type, Bound{bound, std::nullopt},
                                        /*lower=*/Maximum));
    return success();
  }
};

class HardtanhLowering : public OpConversionPattern<Torch::AtenHardtanhOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenHardtanhOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    auto lower = readBound(op.getMinVal());
    auto upper = readBound(op.getMaxVal());
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure) || !type || type != adaptor.getSelf().getType() ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()) ||
        type.getRank() > 4 || failed(lower) || failed(upper) || !*lower ||
        !*upper)
      return rewriter.notifyMatchFailure(
          op, "requires FP16 or FP32 and constant bounds");
    Value context = *ctxOrFailure;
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
    auto type =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    auto slope = readBound(op.getNegativeSlope());
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure) || !type || type != adaptor.getSelf().getType() ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()) ||
        failed(slope) || !*slope || !std::isfinite((*slope)->asDouble))
      return rewriter.notifyMatchFailure(
          op, "requires FP16/FP32 and a finite slope");
    Value init = hip::pytorch::emptyLike(
        rewriter, op.getLoc(), adaptor.getSelf(), type.getElementType());
    auto result = hip::LeakyReluOp::create(
        rewriter, op.getLoc(), type, *ctxOrFailure, adaptor.getSelf(), init,
        rewriter.getF64FloatAttr((*slope)->asDouble));
    rewriter.replaceOp(op, result->getResults());
    return success();
  }
};

// Ops that are another op with constant operands. Each is rewritten to that op
// and the dialect conversion legalizes it with its own lowering, so the dtype
// and shape checks live in one place and a rejected rewrite is rolled back.
Value torchFloat(ConversionPatternRewriter &rewriter, Location loc,
                 double value) {
  return Torch::ConstantFloatOp::create(rewriter, loc,
                                        rewriter.getF64FloatAttr(value));
}

Value torchInt(ConversionPatternRewriter &rewriter, Location loc,
               int64_t value) {
  return Torch::ConstantIntOp::create(rewriter, loc,
                                      rewriter.getI64IntegerAttr(value));
}

bool constantNumber(Value value, double &out) {
  int64_t integer;
  if (matchPattern(value, Torch::m_TorchConstantInt(&integer))) {
    out = static_cast<double>(integer);
    return true;
  }
  return matchPattern(value, Torch::m_TorchConstantFloat(&out));
}

Torch::ValueTensorType withDtype(Torch::ValueTensorType type, Type dtype) {
  return Torch::ValueTensorType::get(type.getContext(), type.getOptionalSizes(),
                                     dtype);
}

// hardsigmoid(x) = relu6(x + 3) / 6 and hardswish(x) = x * relu6(x + 3) / 6,
// the form PyTorch evaluates them in.
template <typename TorchOp>
class HardSigmoidFamilyLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Value shifted = Torch::AtenAddScalarOp::create(
        rewriter, loc, type, op.getSelf(), torchFloat(rewriter, loc, 3.0),
        torchInt(rewriter, loc, 1));
    Value bounded = Torch::AtenHardtanhOp::create(
        rewriter, loc, type, shifted, torchFloat(rewriter, loc, 0.0),
        torchFloat(rewriter, loc, 6.0));
    if constexpr (std::is_same_v<TorchOp, Torch::AtenHardswishOp>)
      bounded = Torch::AtenMulTensorOp::create(rewriter, loc, type,
                                               op.getSelf(), bounded);
    rewriter.template replaceOpWithNewOp<Torch::AtenDivScalarOp>(
        op, type, bounded, torchFloat(rewriter, loc, 6.0));
    return success();
  }
};

// elu(x) = scale * x for x > 0, else scale * alpha * (exp(x * input_scale) -
// 1). Both branches are computed and one selected, so no value is read from a
// branch the other one rules out; exp overflow in the unselected branch is
// harmless. exp(v) - 1 stands in for expm1, which has no HIP op.
class EluLowering : public OpConversionPattern<Torch::AtenEluOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenEluOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    double alpha, scale, inputScale;
    if (!constantNumber(op.getAlpha(), alpha) ||
        !constantNumber(op.getScale(), scale) ||
        !constantNumber(op.getInputScale(), inputScale))
      return rewriter.notifyMatchFailure(op, "requires constant elu scalars");
    Location loc = op.getLoc();
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Value x = op.getSelf();
    Value positive = x;
    if (scale != 1.0)
      positive = Torch::AtenMulScalarOp::create(
          rewriter, loc, type, x, torchFloat(rewriter, loc, scale));
    Value exponent = x;
    if (inputScale != 1.0)
      exponent = Torch::AtenMulScalarOp::create(
          rewriter, loc, type, x, torchFloat(rewriter, loc, inputScale));
    Value grown = Torch::AtenExpOp::create(rewriter, loc, type, exponent);
    Value shifted = Torch::AtenSubScalarOp::create(
        rewriter, loc, type, grown, torchFloat(rewriter, loc, 1.0),
        torchInt(rewriter, loc, 1));
    Value negative = Torch::AtenMulScalarOp::create(
        rewriter, loc, type, shifted, torchFloat(rewriter, loc, alpha * scale));
    Value isPositive = Torch::AtenGtScalarOp::create(
        rewriter, loc, withDtype(type, rewriter.getI1Type()), x,
        torchInt(rewriter, loc, 0));
    rewriter.replaceOpWithNewOp<Torch::AtenWhereSelfOp>(op, type, isPositive,
                                                        positive, negative);
    return success();
  }
};

// selu is elu with the fixed constants of the self-normalizing network paper.
class SeluLowering : public OpConversionPattern<Torch::AtenSeluOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenSeluOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    rewriter.replaceOpWithNewOp<Torch::AtenEluOp>(
        op, op.getType(), op.getSelf(),
        torchFloat(rewriter, loc, 1.6732632423543772848170429916717),
        torchFloat(rewriter, loc, 1.0507009873554804934193349852946),
        torchFloat(rewriter, loc, 1.0));
    return success();
  }
};

// mish(x) = x * tanh(softplus(x)).
class MishLowering : public OpConversionPattern<Torch::AtenMishOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenMishOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Value softplus = Torch::AtenSoftplusOp::create(
        rewriter, loc, type, op.getSelf(), torchFloat(rewriter, loc, 1.0),
        torchFloat(rewriter, loc, 20.0));
    Value gate = Torch::AtenTanhOp::create(rewriter, loc, type, softplus);
    rewriter.replaceOpWithNewOp<Torch::AtenMulTensorOp>(op, type, op.getSelf(),
                                                        gate);
    return success();
  }
};

// log_sigmoid(x) = -softplus(-x), which stays finite for large |x|.
class LogSigmoidLowering : public OpConversionPattern<Torch::AtenLogSigmoidOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenLogSigmoidOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Value negated = Torch::AtenNegOp::create(rewriter, loc, type, op.getSelf());
    Value softplus = Torch::AtenSoftplusOp::create(
        rewriter, loc, type, negated, torchFloat(rewriter, loc, 1.0),
        torchFloat(rewriter, loc, 20.0));
    rewriter.replaceOpWithNewOp<Torch::AtenNegOp>(op, type, softplus);
    return success();
  }
};

// glu(x, dim) = a * sigmoid(b) for the two halves a and b of dim. The halves
// are slice views, so only the sigmoid and the product launch kernels.
class GluLowering : public OpConversionPattern<Torch::AtenGluOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenGluOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<Torch::ValueTensorType>(op.getSelf().getType());
    auto type = cast<Torch::ValueTensorType>(op.getType());
    int64_t dim;
    if (!inputType || !inputType.hasSizes() ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&dim)))
      return rewriter.notifyMatchFailure(op, "requires a constant dim");
    int64_t rank = inputType.getSizes().size();
    if (dim < 0)
      dim += rank;
    if (dim < 0 || dim >= rank ||
        inputType.getSizes()[dim] == Torch::kUnknownSize ||
        inputType.getSizes()[dim] % 2 != 0)
      return rewriter.notifyMatchFailure(op, "requires an even static extent");
    int64_t half = inputType.getSizes()[dim] / 2;
    Location loc = op.getLoc();
    auto slice = [&](int64_t begin, int64_t end) -> Value {
      return Torch::AtenSliceTensorOp::create(
          rewriter, loc, type, op.getSelf(), torchInt(rewriter, loc, dim),
          torchInt(rewriter, loc, begin), torchInt(rewriter, loc, end),
          torchInt(rewriter, loc, 1));
    };
    Value gate = Torch::AtenSigmoidOp::create(rewriter, loc, type,
                                              slice(half, 2 * half));
    rewriter.replaceOpWithNewOp<Torch::AtenMulTensorOp>(op, type,
                                                        slice(0, half), gate);
    return success();
  }
};

// threshold(x, t, v) keeps x where x > t and is v elsewhere, which is a masked
// fill. A NaN is not <= t, so it passes through as it does in PyTorch.
class ThresholdLowering : public OpConversionPattern<Torch::AtenThresholdOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenThresholdOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Value below = Torch::AtenLeScalarOp::create(
        rewriter, loc, withDtype(type, rewriter.getI1Type()), op.getSelf(),
        op.getThreshold());
    rewriter.replaceOpWithNewOp<Torch::AtenMaskedFillScalarOp>(
        op, type, op.getSelf(), below, op.getValue());
    return success();
  }
};

// Base-2 and base-10 logarithms and the exponential forms scale or shift the
// natural ones. exp(v) - 1 stands in for expm1 and so loses the digits that
// expm1 keeps for small |v|.
enum class MathForm { Log2, Log10, Exp2, Expm1, Tan, Sinh, Cosh };

template <typename TorchOp, MathForm Form>
class MathFormLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr double kLn2 = 0.69314718055994530942;
    constexpr double kLn10 = 2.30258509299404568402;
    Location loc = op.getLoc();
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Value x = op.getSelf();
    auto scale = [&](Value value, double factor) -> Value {
      return Torch::AtenMulScalarOp::create(rewriter, loc, type, value,
                                            torchFloat(rewriter, loc, factor));
    };
    if constexpr (Form == MathForm::Log2 || Form == MathForm::Log10) {
      Value natural = Torch::AtenLogOp::create(rewriter, loc, type, x);
      rewriter.replaceOp(
          op,
          scale(natural, Form == MathForm::Log2 ? 1.0 / kLn2 : 1.0 / kLn10));
    } else if constexpr (Form == MathForm::Exp2) {
      rewriter.replaceOpWithNewOp<Torch::AtenExpOp>(op, type, scale(x, kLn2));
    } else if constexpr (Form == MathForm::Expm1) {
      Value grown = Torch::AtenExpOp::create(rewriter, loc, type, x);
      rewriter.replaceOpWithNewOp<Torch::AtenSubScalarOp>(
          op, type, grown, torchFloat(rewriter, loc, 1.0),
          torchInt(rewriter, loc, 1));
    } else if constexpr (Form == MathForm::Tan) {
      Value sine = Torch::AtenSinOp::create(rewriter, loc, type, x);
      Value cosine = Torch::AtenCosOp::create(rewriter, loc, type, x);
      rewriter.replaceOpWithNewOp<Torch::AtenDivTensorOp>(op, type, sine,
                                                          cosine);
    } else {
      // sinh and cosh are half the difference and the sum of exp(x), exp(-x).
      Value up = Torch::AtenExpOp::create(rewriter, loc, type, x);
      Value down = Torch::AtenExpOp::create(
          rewriter, loc, type,
          Torch::AtenNegOp::create(rewriter, loc, type, x));
      Value combined =
          Form == MathForm::Sinh
              ? Value(Torch::AtenSubTensorOp::create(
                    rewriter, loc, type, up, down, torchInt(rewriter, loc, 1)))
              : Value(Torch::AtenAddTensorOp::create(
                    rewriter, loc, type, up, down, torchInt(rewriter, loc, 1)));
      rewriter.replaceOp(op, scale(combined, 0.5));
    }
    return success();
  }
};

// isinf(x) is isposinf(x) or isneginf(x).
class IsInfLowering : public OpConversionPattern<Torch::AtenIsinfOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenIsinfOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Value positive =
        Torch::AtenIsposinfOp::create(rewriter, loc, type, op.getSelf());
    Value negative =
        Torch::AtenIsneginfOp::create(rewriter, loc, type, op.getSelf());
    rewriter.replaceOpWithNewOp<Torch::AtenLogicalOrOp>(op, type, positive,
                                                        negative);
    return success();
  }
};

// nan_to_num replaces NaN, +inf and -inf, by default with 0 and the largest
// finite values of the dtype. All three masks come from the input, so a
// replacement is never mistaken for a value to replace.
class NanToNumLowering : public OpConversionPattern<Torch::AtenNanToNumOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenNanToNumOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Type element = type.getDtype();
    double largest = element.isF16()    ? 65504.0
                     : element.isBF16() ? 3.3895313892515355e+38
                                        : 3.4028234663852886e+38;
    if (!isa<FloatType>(element))
      return rewriter.notifyMatchFailure(op, "requires a floating-point input");
    auto read = [&](Value operand, double fallback, double &out) {
      if (isa<Torch::NoneType>(operand.getType())) {
        out = fallback;
        return true;
      }
      return matchPattern(operand, Torch::m_TorchConstantFloat(&out));
    };
    double nan, positive, negative;
    if (!read(op.getNan(), 0.0, nan) ||
        !read(op.getPosinf(), largest, positive) ||
        !read(op.getNeginf(), -largest, negative))
      return rewriter.notifyMatchFailure(op, "requires constant replacements");
    Location loc = op.getLoc();
    Type bool1 = rewriter.getI1Type();
    Value x = op.getSelf();
    auto fill = [&](Value value, Value mask, double with) -> Value {
      return Torch::AtenMaskedFillScalarOp::create(
          rewriter, loc, type, value, mask, torchFloat(rewriter, loc, with));
    };
    Value isNan =
        Torch::AtenIsnanOp::create(rewriter, loc, withDtype(type, bool1), x);
    Value isPositive =
        Torch::AtenIsposinfOp::create(rewriter, loc, withDtype(type, bool1), x);
    Value isNegative =
        Torch::AtenIsneginfOp::create(rewriter, loc, withDtype(type, bool1), x);
    Value result = fill(fill(fill(x, isNan, nan), isPositive, positive),
                        isNegative, negative);
    rewriter.replaceOp(op, result);
    return success();
  }
};

// where(c, x, s) and where(c, s, x) with a Python scalar s are masked fills of
// x, so the scalar is never expanded to a tensor.
template <typename TorchOp, bool ScalarOther>
class WhereScalarLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Value tensor, scalar;
    if constexpr (ScalarOther) {
      tensor = op.getSelf();
      scalar = op.getOther();
    } else {
      tensor = op.getOther();
      scalar = op.getSelf();
    }
    // The mask may only broadcast to the tensor, not the other way round.
    if (tensor.getType() != Type(type))
      return rewriter.notifyMatchFailure(
          op, "requires the tensor operand to have the result shape");
    Value mask = op.getCondition();
    if constexpr (ScalarOther)
      mask = Torch::AtenLogicalNotOp::create(
          rewriter, loc, cast<Torch::ValueTensorType>(mask.getType()), mask);
    rewriter.template replaceOpWithNewOp<Torch::AtenMaskedFillScalarOp>(
        op, type, tensor, mask, scalar);
    return success();
  }
};

// maximum and minimum keep a NaN of either operand, as PyTorch does, which
// the kernel's compare-and-select does not for the first one. fmax and fmin
// ignore a NaN instead and return the other operand.
enum class Extremum { Maximum, Minimum, FMax, FMin };

template <typename TorchOp, Extremum Kind>
class TensorExtremumLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<Torch::ValueTensorType>(op.getType());
    auto operandType = dyn_cast<Torch::ValueTensorType>(op.getSelf().getType());
    if (!type.hasDtype() || !isa<FloatType>(type.getDtype()) || !operandType ||
        !operandType.hasDtype())
      return rewriter.notifyMatchFailure(op, "requires floating-point tensors");
    Value a = op.getSelf(), b = op.getOther();
    constexpr bool greater =
        Kind == Extremum::Maximum || Kind == Extremum::FMax;
    auto bool1 = withDtype(type, rewriter.getI1Type());
    Value preferFirst =
        greater
            ? Value(Torch::AtenGtTensorOp::create(rewriter, loc, bool1, a, b))
            : Value(Torch::AtenLtTensorOp::create(rewriter, loc, bool1, a, b));
    Value chosen =
        Torch::AtenWhereSelfOp::create(rewriter, loc, type, preferFirst, a, b);
    // chosen is b when a is NaN. maximum and minimum need that NaN back; fmax
    // and fmin need the other operand where b is NaN.
    if constexpr (Kind == Extremum::Maximum || Kind == Extremum::Minimum) {
      Value aNaN = Torch::AtenIsnanOp::create(
          rewriter, loc, withDtype(operandType, rewriter.getI1Type()), a);
      rewriter.replaceOpWithNewOp<Torch::AtenWhereSelfOp>(op, type, aNaN, a,
                                                          chosen);
    } else {
      auto otherType = dyn_cast<Torch::ValueTensorType>(b.getType());
      if (!otherType || !otherType.hasDtype())
        return rewriter.notifyMatchFailure(op, "requires typed operands");
      Value bNaN = Torch::AtenIsnanOp::create(
          rewriter, loc, withDtype(otherType, rewriter.getI1Type()), b);
      rewriter.replaceOpWithNewOp<Torch::AtenWhereSelfOp>(op, type, bNaN, a,
                                                          chosen);
    }
    return success();
  }
};

// clamp(x, min, max) with tensor bounds is a maximum with min, then a minimum
// with max.
class ClampTensorLowering
    : public OpConversionPattern<Torch::AtenClampTensorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenClampTensorOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Value result = op.getSelf();
    if (!isa<Torch::NoneType>(op.getMin().getType()))
      result = Torch::AtenMaximumOp::create(rewriter, op.getLoc(), type, result,
                                            op.getMin());
    if (!isa<Torch::NoneType>(op.getMax().getType()))
      result = Torch::AtenMinimumOp::create(rewriter, op.getLoc(), type, result,
                                            op.getMax());
    if (result == op.getSelf())
      return rewriter.notifyMatchFailure(op, "requires a bound");
    rewriter.replaceOp(op, result);
    return success();
  }
};

// lerp(x, end, w) = x + w * (end - x).
template <typename TorchOp>
class LerpLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Value one = torchInt(rewriter, loc, 1);
    Value difference = Torch::AtenSubTensorOp::create(
        rewriter, loc, type, op.getEnd(), op.getSelf(), one);
    Value scaled;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenLerpScalarOp>)
      scaled = Torch::AtenMulScalarOp::create(rewriter, loc, type, difference,
                                              op.getWeight());
    else
      scaled = Torch::AtenMulTensorOp::create(rewriter, loc, type, difference,
                                              op.getWeight());
    rewriter.template replaceOpWithNewOp<Torch::AtenAddTensorOp>(
        op, type, op.getSelf(), scaled, one);
    return success();
  }
};

// addcmul(x, a, b, v) = x + v * a * b and addcdiv(x, a, b, v) = x + v * a / b.
template <typename TorchOp, bool Divide>
class AddcLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<Torch::ValueTensorType>(op.getType());
    Value product =
        Divide ? Value(Torch::AtenDivTensorOp::create(
                     rewriter, loc, type, op.getTensor1(), op.getTensor2()))
               : Value(Torch::AtenMulTensorOp::create(
                     rewriter, loc, type, op.getTensor1(), op.getTensor2()));
    int64_t unit;
    if (!matchPattern(op.getValue(), Torch::m_TorchConstantInt(&unit)) ||
        unit != 1)
      product = Torch::AtenMulScalarOp::create(rewriter, loc, type, product,
                                               op.getValue());
    rewriter.template replaceOpWithNewOp<Torch::AtenAddTensorOp>(
        op, type, op.getSelf(), product, torchInt(rewriter, loc, 1));
    return success();
  }
};

// relu6(x) = hardtanh(x, 0, 6).
class Relu6Lowering : public OpConversionPattern<Torch::AtenRelu6Op> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenRelu6Op op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<Torch::AtenHardtanhOp>(
        op, op.getType(), op.getSelf(), torchFloat(rewriter, op.getLoc(), 0.0),
        torchFloat(rewriter, op.getLoc(), 6.0));
    return success();
  }
};

// square(x) = x * x.
class SquareLowering : public OpConversionPattern<Torch::AtenSquareOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenSquareOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<Torch::AtenMulTensorOp>(
        op, op.getType(), op.getSelf(), op.getSelf());
    return success();
  }
};

// rad2deg and deg2rad scale by a constant.
template <typename TorchOp>
class AngleScaleLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double scale = std::is_same_v<TorchOp, Torch::AtenRad2degOp>
                                 ? 180.0 / kPi
                                 : kPi / 180.0;
    rewriter.template replaceOpWithNewOp<Torch::AtenMulScalarOp>(
        op, op.getType(), op.getSelf(),
        torchFloat(rewriter, op.getLoc(), scale));
    return success();
  }
};

// round with zero decimals is round.
class RoundDecimalsLowering
    : public OpConversionPattern<Torch::AtenRoundDecimalsOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenRoundDecimalsOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    int64_t decimals;
    if (!matchPattern(op.getDecimals(), Torch::m_TorchConstantInt(&decimals)) ||
        decimals != 0)
      return rewriter.notifyMatchFailure(op, "requires zero decimals");
    rewriter.replaceOpWithNewOp<Torch::AtenRoundOp>(op, op.getType(),
                                                    op.getSelf());
    return success();
  }
};

// clamp_min(x, lo) and clamp_max(x, hi) are clamp with one bound.
template <typename TorchOp, bool Lower>
class OneSidedClampLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value none = Torch::ConstantNoneOp::create(rewriter, op.getLoc());
    Value bound;
    if constexpr (Lower)
      bound = op.getMin();
    else
      bound = op.getMax();
    rewriter.template replaceOpWithNewOp<Torch::AtenClampOp>(
        op, op.getType(), op.getSelf(), Lower ? bound : none,
        Lower ? none : bound);
    return success();
  }
};

// prelu(x, w) = x >= 0 ? x : w * x, with one slope per channel (dim 1) or a
// single shared slope. A per-channel slope is viewed as [1, C, 1, ...] so the
// kernel broadcasts it; that is a reshape, not a kernel.
class PreluLowering : public OpConversionPattern<Torch::AtenPreluOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenPreluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    Value slope = adaptor.getWeight();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto slopeType = dyn_cast<RankedTensorType>(slope.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!type || !slopeType || type != result || !type.hasStaticShape() ||
        type.getRank() > 4 || type.getRank() < 1 ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()) ||
        slopeType.getElementType() != type.getElementType() ||
        !slopeType.hasStaticShape() || slopeType.getRank() > 1)
      return rewriter.notifyMatchFailure(
          op, "requires a static FP16/FP32 input and a vector or scalar slope");
    const int64_t slopes =
        slopeType.getRank() == 0 ? 1 : slopeType.getDimSize(0);
    const int64_t channels = type.getRank() > 1 ? type.getDimSize(1) : 1;
    if (slopes != 1 && slopes != channels)
      return rewriter.notifyMatchFailure(
          op, "slope count is neither one nor the channel count");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Location loc = op.getLoc();
    if (slopes != 1 && type.getRank() > 1) {
      SmallVector<int64_t> shape(type.getRank(), 1);
      shape[1] = slopes;
      // Dim 0 and the trailing dims are unit axes around the channel axis.
      SmallVector<ReassociationIndices> groups;
      ReassociationIndices all;
      for (int64_t axis = 0; axis < type.getRank(); ++axis)
        all.push_back(axis);
      groups.push_back(all);
      slope = tensor::ExpandShapeOp::create(
          rewriter, loc, RankedTensorType::get(shape, type.getElementType()),
          slope, groups);
    }
    Value init =
        hip::pytorch::emptyLike(rewriter, loc, input, type.getElementType());
    rewriter.replaceOp(op,
                       hip::PReluOp::create(rewriter, loc, type, *ctxOrFailure,
                                            input, slope, init)
                           ->getResults());
    return success();
  }
};

} // namespace

void hip::pytorch::populateActivationPatterns(RewritePatternSet &patterns,
                                              const TypeConverter &converter) {
  patterns.add<ActivationLowering<Torch::AtenReluOp>>(converter,
                                                      patterns.getContext());
  patterns.add<
      SiluLowering, ActivationLowering<Torch::AtenSigmoidOp, hip::SigmoidOp>,
      ActivationLowering<Torch::AtenFloorOp, hip::FloorOp>,
      ActivationLowering<Torch::AtenCeilOp, hip::CeilOp>,
      ActivationLowering<Torch::AtenRoundOp, hip::RoundOp>,
      ActivationLowering<Torch::AtenReciprocalOp, hip::ReciprocalOp>,
      ActivationLowering<Torch::AtenLogOp, hip::LogOp>, ClampLowering,
      Relu6Lowering, SquareLowering, PreluLowering, EluLowering, SeluLowering,
      MishLowering, LogSigmoidLowering, GluLowering, ThresholdLowering,
      MathFormLowering<Torch::AtenLog2Op, MathForm::Log2>,
      MathFormLowering<Torch::AtenLog10Op, MathForm::Log10>,
      MathFormLowering<Torch::AtenExp2Op, MathForm::Exp2>,
      MathFormLowering<Torch::AtenExpm1Op, MathForm::Expm1>,
      MathFormLowering<Torch::AtenTanOp, MathForm::Tan>,
      MathFormLowering<Torch::AtenSinhOp, MathForm::Sinh>,
      MathFormLowering<Torch::AtenCoshOp, MathForm::Cosh>, IsInfLowering,
      NanToNumLowering, ClampTensorLowering,
      WhereScalarLowering<Torch::AtenWhereScalarOtherOp, true>,
      WhereScalarLowering<Torch::AtenWhereScalarSelfOp, false>,
      LerpLowering<Torch::AtenLerpScalarOp>,
      LerpLowering<Torch::AtenLerpTensorOp>,
      AddcLowering<Torch::AtenAddcmulOp, false>,
      AddcLowering<Torch::AtenAddcdivOp, true>,
      HardSigmoidFamilyLowering<Torch::AtenHardsigmoidOp>,
      HardSigmoidFamilyLowering<Torch::AtenHardswishOp>,
      AngleScaleLowering<Torch::AtenRad2degOp>,
      AngleScaleLowering<Torch::AtenDeg2radOp>, RoundDecimalsLowering,
      OneSidedClampLowering<Torch::AtenClampMinOp, true>,
      OneSidedClampLowering<Torch::AtenClampMaxOp, false>, HardtanhLowering,
      LeakyReluLowering, ConstantExtremumLowering<Torch::AtenMaximumOp, true>,
      ConstantExtremumLowering<Torch::AtenMinimumOp, false>>(
      converter, patterns.getContext());
  // Lower benefit so the constant-bound forms above, which take a single
  // kernel, are tried first.
  patterns.add<TensorExtremumLowering<Torch::AtenMaximumOp, Extremum::Maximum>,
               TensorExtremumLowering<Torch::AtenMinimumOp, Extremum::Minimum>,
               TensorExtremumLowering<Torch::AtenFmaxOp, Extremum::FMax>,
               TensorExtremumLowering<Torch::AtenFminOp, Extremum::FMin>>(
      converter, patterns.getContext(), PatternBenefit(0));
}
