/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/Patterns.h"
#include "Conversion/TorchToHip/TorchShape.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"

#include <cmath>
#include <limits>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

class FloatMath {
public:
  /// `like` supplies the run-time extents of a dynamic dim.
  FloatMath(ConversionPatternRewriter &builder, Location loc, Value context,
            Value like, RankedTensorType type)
      : builder(builder), loc(loc), context(context), like(like), type(type),
        maskType(RankedTensorType::get(type.getShape(), builder.getI1Type())) {}

  Value scalar(float value) {
    auto scalarType = RankedTensorType::get({}, type.getElementType());
    return hip::ConstantOp::create(
               builder, loc, scalarType,
               DenseElementsAttr::get(scalarType,
                                      builder.getF32FloatAttr(value)))
        ->getResult(0);
  }

  template <typename Op> Value unary(Value value) {
    return Op::create(builder, loc, type, context, value, empty(type))
        ->getResult(0);
  }

  template <typename Op> Value binary(Value lhs, Value rhs) {
    return Op::create(builder, loc, context, lhs, rhs, empty(type))
        ->getResult(0);
  }

  template <typename Op> Value mask(Value lhs, Value rhs) {
    return Op::create(builder, loc, context, lhs, rhs, empty(maskType))
        ->getResult(0);
  }

  Value isNaN(Value value) {
    return hip::IsNaNOp::create(builder, loc, context, value, empty(maskType))
        ->getResult(0);
  }

  Value select(Value condition, Value yes, Value no) {
    return hip::WhereOp::create(builder, loc, context, condition, yes, no,
                                empty(type))
        ->getResult(0);
  }

  Value log1p(Value x) {
    Value one = scalar(1.0f);
    Value u = binary<hip::AddOp>(one, x);
    // Correct the rounding error introduced by forming 1 + x. The u == 1
    // branch preserves signed zero and values lost in the rounded add.
    Value log = unary<hip::LogOp>(u);
    Value denominator = binary<hip::SubOp>(u, one);
    Value ratio = binary<hip::DivOp>(x, denominator);
    Value corrected = binary<hip::MulOp>(log, ratio);
    Value positive = mask<hip::LessOp>(scalar(0.0f), u);
    Value finite =
        mask<hip::LessOp>(u, scalar(std::numeric_limits<float>::infinity()));
    Value regular = mask<hip::AndOp>(positive, finite);
    // Named locals fix the emission order; nested builder calls would leave it
    // to the compiler's argument evaluation order.
    Value fallback = select(regular, corrected, log);
    Value unchanged = mask<hip::EqualOp>(u, one);
    return select(unchanged, x, fallback);
  }

private:
  Value empty(RankedTensorType result) {
    return hip::pytorch::emptyLike(builder, loc, like, result.getElementType());
  }

  ConversionPatternRewriter &builder;
  Location loc;
  Value context;
  Value like;
  RankedTensorType type;
  RankedTensorType maskType;
};

bool getFiniteScalar(Value value, float &scalar) {
  double real;
  int64_t integer;
  if (matchPattern(value, Torch::m_TorchConstantInt(&integer)))
    real = static_cast<double>(integer);
  else if (!matchPattern(value, Torch::m_TorchConstantFloat(&real)))
    return false;
  scalar = static_cast<float>(real);
  return std::isfinite(scalar);
}

template <typename TorchOp>
class StableMathLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    constexpr bool close = std::is_same_v<TorchOp, Torch::AtenIscloseOp>;
    if (!type || !result || type.getRank() > 4 ||
        !type.getElementType().isF32() ||
        type.getShape() != result.getShape() ||
        (close ? !result.getElementType().isSignlessInteger(1)
               : type != result))
      return rewriter.notifyMatchFailure(
          op, "requires an FP32 tensor of rank at most four");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    FloatMath math(rewriter, op.getLoc(), *ctxOrFailure, input, type);

    if constexpr (std::is_same_v<TorchOp, Torch::AtenLog1pOp>) {
      rewriter.replaceOp(op, math.log1p(input));
    } else if constexpr (std::is_same_v<TorchOp, Torch::AtenSoftplusOp>) {
      float beta, threshold;
      if (!getFiniteScalar(op.getBeta(), beta) || beta <= 0.0f ||
          !getFiniteScalar(op.getThreshold(), threshold))
        return rewriter.notifyMatchFailure(
            op, "requires a positive finite beta and finite threshold");
      Value betaTensor = math.scalar(beta);
      Value scaled = math.binary<hip::MulOp>(input, betaTensor);
      Value zero = math.scalar(0.0f);
      Value positive =
          math.select(math.mask<hip::LessOp>(scaled, zero), zero, scaled);
      Value magnitude = math.unary<hip::AbsOp>(scaled);
      Value exponential =
          math.unary<hip::ExpOp>(math.unary<hip::NegOp>(magnitude));
      Value stable = math.binary<hip::DivOp>(
          math.binary<hip::AddOp>(positive, math.log1p(exponential)),
          betaTensor);
      Value useLinear = math.mask<hip::LessOp>(math.scalar(threshold), scaled);
      rewriter.replaceOp(op, math.select(useLinear, input, stable));
    } else {
      Value other = adaptor.getOther();
      if (other.getType() != type)
        return rewriter.notifyMatchFailure(op,
                                           "requires identical FP32 inputs");
      // Equal dynamic types do not imply equal run-time extents.
      for (int64_t dim : llvm::seq<int64_t>(0, type.getRank()))
        if (type.isDynamicDim(dim) &&
            failed(hip::pytorch::requireEqualDims(
                rewriter, op,
                tensor::getMixedSize(rewriter, op.getLoc(), input, dim),
                tensor::getMixedSize(rewriter, op.getLoc(), other, dim),
                "operand")))
          return failure();
      if constexpr (close) {
        float rtol, atol;
        bool equalNaN;
        if (!getFiniteScalar(op.getRtol(), rtol) || rtol < 0.0f ||
            !getFiniteScalar(op.getAtol(), atol) || atol < 0.0f ||
            !matchPattern(op.getEqualNan(),
                          Torch::m_TorchConstantBool(&equalNaN)))
          return rewriter.notifyMatchFailure(
              op, "requires nonnegative constant tolerances and constant "
                  "equal_nan");
        Value equal = math.mask<hip::EqualOp>(input, other);
        if (equalNaN) {
          Value inputNaN = math.isNaN(input);
          Value otherNaN = math.isNaN(other);
          equal = math.mask<hip::OrOp>(
              equal, math.mask<hip::AndOp>(inputNaN, otherNaN));
        }
        Value delta =
            math.unary<hip::AbsOp>(math.binary<hip::SubOp>(input, other));
        Value relative = math.unary<hip::AbsOp>(
            math.binary<hip::MulOp>(math.scalar(rtol), other));
        Value tolerance = math.binary<hip::AddOp>(math.scalar(atol), relative);
        Value atTolerance = math.mask<hip::EqualOp>(delta, tolerance);
        Value belowTolerance = math.mask<hip::LessOp>(delta, tolerance);
        Value within = math.mask<hip::OrOp>(belowTolerance, atTolerance);
        Value finite = math.mask<hip::LessOp>(
            delta, math.scalar(std::numeric_limits<float>::infinity()));
        rewriter.replaceOp(
            op,
            math.mask<hip::OrOp>(equal, math.mask<hip::AndOp>(finite, within)));
      } else {
        Value maximum =
            math.select(math.mask<hip::LessOp>(input, other), other, input);
        Value distance =
            math.unary<hip::AbsOp>(math.binary<hip::SubOp>(input, other));
        constexpr bool baseTwo =
            std::is_same_v<TorchOp, Torch::AtenLogaddexp2Op>;
        Value ln2;
        if constexpr (baseTwo) {
          ln2 = math.scalar(0.6931471805599453f);
          distance = math.binary<hip::MulOp>(distance, ln2);
        }
        Value exponential =
            math.unary<hip::ExpOp>(math.unary<hip::NegOp>(distance));
        Value correction = math.log1p(exponential);
        if constexpr (baseTwo)
          correction = math.binary<hip::DivOp>(correction, ln2);
        Value combined = math.binary<hip::AddOp>(maximum, correction);
        Value infinity = math.scalar(std::numeric_limits<float>::infinity());
        Value inputInfinite =
            math.mask<hip::EqualOp>(math.unary<hip::AbsOp>(input), infinity);
        Value sameInfinity = math.mask<hip::AndOp>(
            inputInfinite, math.mask<hip::EqualOp>(input, other));
        combined = math.select(sameInfinity, input, combined);
        combined = math.select(math.isNaN(other), other, combined);
        rewriter.replaceOp(op, math.select(math.isNaN(input), input, combined));
      }
    }
    return success();
  }
};

} // namespace

void hip::pytorch::populateStableMathPatterns(RewritePatternSet &patterns,
                                              const TypeConverter &converter) {
  patterns.add<StableMathLowering<Torch::AtenLog1pOp>,
               StableMathLowering<Torch::AtenLogaddexpOp>,
               StableMathLowering<Torch::AtenLogaddexp2Op>,
               StableMathLowering<Torch::AtenSoftplusOp>,
               StableMathLowering<Torch::AtenIscloseOp>>(converter,
                                                         patterns.getContext());
}
