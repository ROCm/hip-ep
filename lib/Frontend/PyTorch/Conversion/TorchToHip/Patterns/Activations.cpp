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
      Relu6Lowering, SquareLowering, PreluLowering,
      AngleScaleLowering<Torch::AtenRad2degOp>,
      AngleScaleLowering<Torch::AtenDeg2radOp>, RoundDecimalsLowering,
      OneSidedClampLowering<Torch::AtenClampMinOp, true>,
      OneSidedClampLowering<Torch::AtenClampMaxOp, false>, HardtanhLowering,
      LeakyReluLowering, ConstantExtremumLowering<Torch::AtenMaximumOp, true>,
      ConstantExtremumLowering<Torch::AtenMinimumOp, false>>(
      converter, patterns.getContext());
}
