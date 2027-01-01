/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/BroadcastShape.h"
#include "Conversion/TorchToHip/CastCodes.h"
#include "Conversion/TorchToHip/Patterns.h"
#include "Conversion/TorchToHip/TorchShape.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

bool isBooleanTensor(RankedTensorType type) {
  return type && type.getElementType().isInteger(1);
}

/// The destination of an op whose result has the shape of `like`. Static
/// shapes give the plain tensor.empty; a dynamic dim is read from `like`.
Value emptyOf(ConversionPatternRewriter &rewriter, Location loc, Value like,
              Type element) {
  return hip::pytorch::emptyLike(rewriter, loc, like, element);
}

/// The destination of a broadcasting op over `operands`, or failure if the
/// shapes conflict. Static shapes are checked with inferBroadcast and give the
/// plain tensor.empty. With a dynamic dim, createBroadcastEmptyTensor takes
/// each dynamic extent from the operands with the result-shape reification
/// rule and rejects known conflicts. The IR is unchanged on failure.
FailureOr<Value> broadcastEmpty(ConversionPatternRewriter &rewriter,
                                Location loc, RankedTensorType output,
                                ValueRange operands) {
  bool isStatic = output.hasStaticShape();
  SmallVector<int64_t> broadcast;
  for (Value operand : operands) {
    auto type = dyn_cast<RankedTensorType>(operand.getType());
    if (!type)
      return failure();
    isStatic &= type.hasStaticShape();
  }
  if (!isStatic)
    return hip::createBroadcastEmptyTensor(rewriter, loc, output, operands);
  auto shape = cast<RankedTensorType>(operands.front().getType()).getShape();
  FailureOr<SmallVector<int64_t>> result = SmallVector<int64_t>(shape);
  for (Value operand : operands.drop_front()) {
    result = hip::pytorch::inferBroadcast(
        loc, *result, cast<RankedTensorType>(operand.getType()).getShape());
    if (failed(result))
      return failure();
  }
  if (*result != output.getShape())
    return failure();
  return Value(tensor::EmptyOp::create(rewriter, loc, output.getShape(),
                                       output.getElementType()));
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
    if (!isBooleanTensor(type) || adaptor.getSelf().getType() != type)
      return rewriter.notifyMatchFailure(op,
                                         "requires matching Boolean tensors");

    auto init = emptyOf(rewriter, op.getLoc(), adaptor.getSelf(),
                        type.getElementType());
    auto lowered = hip::NotOp::create(rewriter, op.getLoc(), context,
                                      adaptor.getSelf(), init);
    rewriter.replaceOp(op, lowered->getResults());
    return success();
  }
};

// The structural check of the Boolean binary lowerings: Boolean operands and
// result. Returns the converted result type. The broadcast is validated when
// the destination is built by broadcastEmpty, and which ranks have a kernel is
// the runtime's to report.
template <typename TorchOp>
FailureOr<RankedTensorType>
matchBooleanBinary(TorchOp op, Value lhs, Value rhs,
                   const TypeConverter &converter,
                   ConversionPatternRewriter &rewriter) {
  auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
  auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
  auto output = converter.convertType<RankedTensorType>(op.getResult());
  if (!isBooleanTensor(lhsType) || !isBooleanTensor(rhsType) ||
      !isBooleanTensor(output))
    return rewriter.notifyMatchFailure(op, "requires Boolean tensors");
  return output;
}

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
    FailureOr<RankedTensorType> output =
        matchBooleanBinary(op, adaptor.getSelf(), adaptor.getOther(),
                           *this->getTypeConverter(), rewriter);
    if (failed(output))
      return failure();
    FailureOr<Value> init =
        broadcastEmpty(rewriter, op.getLoc(), *output,
                       {adaptor.getSelf(), adaptor.getOther()});
    if (failed(init))
      return rewriter.notifyMatchFailure(op, "incompatible broadcast shapes");
    auto lowered = HipOp::create(rewriter, op.getLoc(), context,
                                 adaptor.getSelf(), adaptor.getOther(), *init);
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
    FailureOr<RankedTensorType> output =
        matchBooleanBinary(op, adaptor.getSelf(), adaptor.getOther(),
                           *this->getTypeConverter(), rewriter);
    if (failed(output))
      return failure();
    FailureOr<Value> init =
        broadcastEmpty(rewriter, op.getLoc(), *output,
                       {adaptor.getSelf(), adaptor.getOther()});
    if (failed(init))
      return rewriter.notifyMatchFailure(op, "incompatible broadcast shapes");

    auto equal =
        hip::EqualOp::create(rewriter, op.getLoc(), context, adaptor.getSelf(),
                             adaptor.getOther(), *init);
    auto lowered = hip::NotOp::create(
        rewriter, op.getLoc(), context, equal->getResult(0),
        emptyOf(rewriter, op.getLoc(), *init, output->getElementType()));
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
    if (failed(ctxOrFailure) || !lhsType || !rhsType || !output ||
        output.getRank() > 4 ||
        lhsType.getElementType() != rhsType.getElementType() ||
        lhsType.getElementType() != output.getElementType() ||
        !(output.getElementType().isSignlessInteger(32) ||
          output.getElementType().isSignlessInteger(64)))
      return rewriter.notifyMatchFailure(
          op, "requires same-dtype I32/I64 broadcast tensors of rank at most "
              "four");
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    Value lhs = adaptor.getSelf(), rhs = adaptor.getOther();
    FailureOr<Value> init = broadcastEmpty(rewriter, loc, output, {lhs, rhs});
    if (failed(init))
      return rewriter.notifyMatchFailure(op, "incompatible broadcast shapes");
    using HipOp = std::conditional_t<Maximum, hip::MaxOp, hip::MinOp>;
    auto result = HipOp::create(rewriter, loc, context, lhs, rhs, *init);
    rewriter.replaceOp(op, result->getResult(0));
    return success();
  }
};

/// torch.min(a, b) and torch.max(a, b) are torch.minimum and torch.maximum.
template <typename TorchOp, typename ExtremumOp>
class BinaryMinMaxLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<ExtremumOp>(op, op.getType(), op.getSelf(),
                                            op.getOther());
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
    if (failed(ctxOrFailure) || !input || !isBooleanTensor(output) ||
        input.getShape() != output.getShape() || input.getRank() > 4 ||
        (!input.getElementType().isF16() && !input.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op, "requires FP16/FP32 input of rank at most four");
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    Value absolute =
        hip::AbsOp::create(
            rewriter, loc, context, adaptor.getSelf(),
            emptyOf(rewriter, loc, adaptor.getSelf(), input.getElementType()))
            ->getResult(0);
    auto scalar = RankedTensorType::get({}, input.getElementType());
    APFloat infinity = APFloat::getInf(
        cast<FloatType>(input.getElementType()).getFloatSemantics());
    Value bound =
        hip::ConstantOp::create(rewriter, loc, scalar,
                                DenseElementsAttr::get(scalar, infinity))
            .getResult();
    Value result = hip::LessOp::create(rewriter, loc, context, absolute, bound,
                                       emptyOf(rewriter, loc, adaptor.getSelf(),
                                               output.getElementType()))
                       ->getResult(0);
    rewriter.replaceOp(op, result);
    return success();
  }
};

// isnan, isposinf and isneginf: one kernel each. The infinities compare equal
// to a rank-0 literal, which is exact and false for NaN, as in ATen.
enum class FloatTest { NaN, PosInf, NegInf };

template <typename TorchOp, FloatTest Test>
class FloatTestLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OpAdaptor;
  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    auto input = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto output =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (failed(ctxOrFailure) || !input || !isBooleanTensor(output) ||
        input.getShape() != output.getShape() || input.getRank() > 4 ||
        (!input.getElementType().isF16() && !input.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op, "requires FP16/FP32 input of rank at most four");
    Location loc = op.getLoc();
    Value init =
        emptyOf(rewriter, loc, adaptor.getSelf(), output.getElementType());
    Value result;
    if constexpr (Test == FloatTest::NaN) {
      result = hip::IsNaNOp::create(rewriter, loc, *ctxOrFailure,
                                    adaptor.getSelf(), init)
                   ->getResult(0);
    } else {
      auto scalar = RankedTensorType::get({}, input.getElementType());
      APFloat infinity = APFloat::getInf(
          cast<FloatType>(input.getElementType()).getFloatSemantics(),
          /*Negative=*/Test == FloatTest::NegInf);
      Value bound =
          hip::ConstantOp::create(rewriter, loc, scalar,
                                  DenseElementsAttr::get(scalar, infinity))
              .getResult();
      result = hip::EqualOp::create(rewriter, loc, *ctxOrFailure,
                                    adaptor.getSelf(), bound, init)
                   ->getResult(0);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

// aten.sgn is aten.sign for the real dtypes hip-ep has; complex tensors are
// not representable.
template <typename TorchOp>
class SignLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OpAdaptor;
  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    auto input = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto output =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (failed(ctxOrFailure) || !input || input != output ||
        input.getRank() > 4)
      return rewriter.notifyMatchFailure(
          op, "requires matching tensors of rank at most four");
    Value context = *ctxOrFailure;
    Type element = input.getElementType();
    bool floating = element.isF16() || element.isF32();
    if (!floating && !element.isSignlessInteger(32) &&
        !element.isSignlessInteger(64))
      return rewriter.notifyMatchFailure(op, "requires FP16, FP32, I32 or I64");
    Location loc = op.getLoc();
    Value result =
        hip::SignOp::create(
            rewriter, loc, context, adaptor.getSelf(),
            emptyOf(rewriter, loc, adaptor.getSelf(), output.getElementType()))
            ->getResult(0);
    if (floating) {
      // torch.sign(NaN) is 0, so zero the NaN lanes explicitly rather than
      // relying on hip.sign to propagate or clear them. Integers have no NaN.
      auto maskType =
          RankedTensorType::get(input.getShape(), rewriter.getI1Type());
      Value mask =
          hip::IsNaNOp::create(rewriter, loc, context, adaptor.getSelf(),
                               emptyOf(rewriter, loc, adaptor.getSelf(),
                                       maskType.getElementType()))
              ->getResult(0);
      auto scalar = RankedTensorType::get({}, element);
      Value zero = hip::ConstantOp::create(
                       rewriter, loc, scalar,
                       DenseElementsAttr::get(
                           scalar, rewriter.getFloatAttr(element, 0.0)))
                       .getResult();
      result = hip::WhereOp::create(rewriter, loc, context, mask, zero, result,
                                    emptyOf(rewriter, loc, adaptor.getSelf(),
                                            output.getElementType()))
                   ->getResult(0);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

// The triangle of a constant, such as the causal mask ones(t, t).triu(1), is
// itself a constant: folding it needs no kernel and works for every element
// type, including the boolean masks hip.trilu does not take.
DenseElementsAttr foldConstantTriangle(Value input, RankedTensorType type,
                                       int64_t diagonal, bool upper) {
  auto constant = input.getDefiningOp<hip::ConstantOp>();
  auto value =
      constant ? dyn_cast_or_null<DenseElementsAttr>(constant.getValueAttr())
               : DenseElementsAttr();
  if (!value || !type.hasStaticShape() || type.getNumElements() > (1 << 20))
    return {};
  int64_t rows = type.getDimSize(type.getRank() - 2);
  int64_t cols = type.getDimSize(type.getRank() - 1);
  Type element = type.getElementType();
  Attribute zero = isa<FloatType>(element)
                       ? Attribute(FloatAttr::get(element, 0.0))
                       : Attribute(IntegerAttr::get(element, 0));
  SmallVector<Attribute> data(value.getValues<Attribute>());
  for (auto [index, entry] : llvm::enumerate(data)) {
    int64_t col = static_cast<int64_t>(index) % cols;
    int64_t row = (static_cast<int64_t>(index) / cols) % rows;
    if (upper ? col - row < diagonal : col - row > diagonal)
      entry = zero;
  }
  return DenseElementsAttr::get(type, data);
}

// tril and triu keep one triangle of the last two dimensions and zero the rest,
// which is hip.trilu (ONNX Trilu) with k the constant diagonal offset.
template <typename TorchOp, bool Upper>
class TriluLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OpAdaptor;
  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    auto input = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto output =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (failed(ctxOrFailure) || !input || input != output ||
        input.getRank() < 2)
      return rewriter.notifyMatchFailure(
          op, "requires matching tensors of rank at least two");
    int64_t diagonal;
    if (!matchPattern(op.getDiagonal(), Torch::m_TorchConstantInt(&diagonal)))
      return rewriter.notifyMatchFailure(op, "requires a constant diagonal");
    if (DenseElementsAttr folded =
            foldConstantTriangle(adaptor.getSelf(), input, diagonal, Upper)) {
      rewriter.replaceOpWithNewOp<hip::ConstantOp>(op, input, folded);
      return success();
    }
    Type element = input.getElementType();
    if (!element.isF16() && !element.isBF16() && !element.isF32())
      return rewriter.notifyMatchFailure(op, "requires FP16, BF16 or FP32");
    Location loc = op.getLoc();
    // SI64Attr is signed; a signless attribute fails the op's constraint.
    auto si64 = rewriter.getIntegerType(64, /*isSigned=*/true);
    auto result = hip::TriluOp::create(
        rewriter, loc, output, *ctxOrFailure, adaptor.getSelf(),
        emptyOf(rewriter, loc, adaptor.getSelf(), element),
        rewriter.getIntegerAttr(si64, diagonal),
        rewriter.getIntegerAttr(si64, Upper ? 1 : 0));
    rewriter.replaceOp(op, result->getResult(0));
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
    if (failed(ctxOrFailure) || !lhsType || !rhsType ||
        !isBooleanTensor(output) || output.getRank() > 4 ||
        lhsType.getElementType() != rhsType.getElementType() ||
        !(lhsType.getElementType().isF16() ||
          lhsType.getElementType().isF32() ||
          lhsType.getElementType().isSignlessInteger(32) ||
          lhsType.getElementType().isSignlessInteger(64)))
      return rewriter.notifyMatchFailure(
          op, "requires same-dtype broadcast tensors of rank at most four");
    Value context = *ctxOrFailure;
    Value lhs = adaptor.getSelf(), rhs = adaptor.getOther();
    FailureOr<Value> init =
        broadcastEmpty(rewriter, op.getLoc(), output, {lhs, rhs});
    if (failed(init))
      return rewriter.notifyMatchFailure(op, "incompatible broadcast shapes");
    auto makeEmpty = [&] {
      return emptyOf(rewriter, op.getLoc(), *init, output.getElementType());
    };
    if constexpr (Predicate == ScalarComparison::Greater ||
                  Predicate == ScalarComparison::GreaterEqual)
      std::swap(lhs, rhs);
    using HipOp =
        std::conditional_t<Predicate == ScalarComparison::Equal ||
                               Predicate == ScalarComparison::NotEqual,
                           hip::EqualOp, hip::LessOp>;
    Value result =
        HipOp::create(rewriter, op.getLoc(), context, lhs, rhs, *init)
            ->getResult(0);
    if constexpr (Predicate == ScalarComparison::NotEqual)
      result = hip::NotOp::create(rewriter, op.getLoc(), context, result,
                                  makeEmpty())
                   ->getResult(0);
    if constexpr (Predicate == ScalarComparison::LessEqual ||
                  Predicate == ScalarComparison::GreaterEqual) {
      Value equal = hip::EqualOp::create(rewriter, op.getLoc(), context, lhs,
                                         rhs, makeEmpty())
                        ->getResult(0);
      result = hip::OrOp::create(rewriter, op.getLoc(), context, result, equal,
                                 makeEmpty())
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
    if (!isBooleanTensor(output) || !input ||
        input.getShape() != output.getShape() || output.getRank() > 4)
      return rewriter.notifyMatchFailure(
          op, "requires a comparison result of matching rank up to four");

    // Torch promotes an integer tensor to FP32 when its scalar is floating.
    Value comparedInput = adaptor.getSelf();
    Type element = input.getElementType();
    auto floatingScalar =
        op.getOther().template getDefiningOp<Torch::ConstantFloatOp>();
    if (floatingScalar && element.isSignlessInteger(64)) {
      auto floatType =
          RankedTensorType::get(input.getShape(), rewriter.getF32Type());
      Value init = emptyOf(rewriter, op.getLoc(), comparedInput,
                           floatType.getElementType());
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
    auto lowered = HipOp::create(
        rewriter, loc, context, lhs, rhs,
        emptyOf(rewriter, loc, adaptor.getSelf(), output.getElementType()));
    Value result = lowered->getResult(0);
    if constexpr (Predicate == ScalarComparison::NotEqual) {
      auto inverted = hip::NotOp::create(
          rewriter, loc, context, result,
          emptyOf(rewriter, loc, adaptor.getSelf(), output.getElementType()));
      result = inverted->getResult(0);
    }
    if constexpr (Predicate == ScalarComparison::GreaterEqual ||
                  Predicate == ScalarComparison::LessEqual) {
      // Ordered greater or equal is false when either operand is NaN.
      Value equal =
          hip::EqualOp::create(rewriter, loc, context, lhs, rhs,
                               emptyOf(rewriter, loc, adaptor.getSelf(),
                                       output.getElementType()))
              ->getResult(0);
      result = hip::OrOp::create(rewriter, loc, context, result, equal,
                                 emptyOf(rewriter, loc, adaptor.getSelf(),
                                         output.getElementType()))
                   ->getResult(0);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Replaces `op` with one hip.where, which broadcasts all three operands.
LogicalResult replaceWithWhere(Operation *op, Value condition, Value yes,
                               Value no, const TypeConverter &converter,
                               ConversionPatternRewriter &rewriter) {
  auto conditionType = dyn_cast<RankedTensorType>(condition.getType());
  auto yesType = dyn_cast<RankedTensorType>(yes.getType());
  auto noType = dyn_cast<RankedTensorType>(no.getType());
  auto resultType = converter.convertType<RankedTensorType>(op->getResult(0));
  if (!conditionType || !yesType || !noType || !resultType ||
      resultType.getRank() > 8 ||
      !conditionType.getElementType().isSignlessInteger(1))
    return rewriter.notifyMatchFailure(
        op, "requires ranked tensors and a Boolean mask");

  Type element = resultType.getElementType();
  if (yesType.getElementType() != element ||
      noType.getElementType() != element ||
      (!element.isF16() && !element.isF32() && !element.isBF16() &&
       !element.isSignlessInteger(32) && !element.isSignlessInteger(64)))
    return rewriter.notifyMatchFailure(
        op, "requires matching FP16, FP32, BF16, I32, or I64 values");

  Location loc = op->getLoc();
  FailureOr<SmallVector<int64_t>> valueShape =
      hip::pytorch::inferBroadcast(loc, yesType.getShape(), noType.getShape());
  FailureOr<SmallVector<int64_t>> resultShape = failure();
  if (failed(valueShape) ||
      failed(resultShape = hip::pytorch::inferBroadcast(
                 loc, *valueShape, conditionType.getShape())) ||
      !hip::isResultTypeCompatibleWithInferredShape(resultType, *resultShape))
    return rewriter.notifyMatchFailure(op, "has incompatible broadcast shapes");

  FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
  if (failed(ctxOrFailure))
    return failure();
  Value init;
  if (resultType.hasStaticShape()) {
    init = tensor::EmptyOp::create(rewriter, loc, *resultShape, element);
  } else {
    FailureOr<Value> empty = hip::createBroadcastEmptyTensor(
        rewriter, loc, resultType, ValueRange{condition, yes, no});
    if (failed(empty))
      return rewriter.notifyMatchFailure(
          op, "cannot size the dynamic broadcast result");
    init = *empty;
  }
  auto selected = hip::WhereOp::create(rewriter, loc, *ctxOrFailure, condition,
                                       yes, no, init);
  rewriter.replaceOp(op, selected->getResult(0));
  return success();
}

class WhereLowering : public OpConversionPattern<Torch::AtenWhereSelfOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenWhereSelfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    return replaceWithWhere(op, adaptor.getCondition(), adaptor.getSelf(),
                            adaptor.getOther(), *getTypeConverter(), rewriter);
  }
};

/// The constant `scalar` in `element`, or null when PyTorch refuses it or
/// hip.where cannot hold it.
TypedAttr convertWhereScalar(Value scalar, Type element) {
  // The importer writes a Python bool as aten.Int.bool of the constant.
  if (auto toInt = scalar.getDefiningOp<Torch::AtenIntBoolOp>())
    scalar = toInt.getA();
  std::optional<int64_t> integer;
  int64_t intValue;
  bool boolValue;
  double real;
  if (matchPattern(scalar, Torch::m_TorchConstantInt(&intValue)))
    integer = intValue;
  else if (matchPattern(scalar, Torch::m_TorchConstantBool(&boolValue)))
    integer = boolValue;
  else if (!matchPattern(scalar, Torch::m_TorchConstantFloat(&real)))
    return {};

  if (element.isSignlessInteger(32) || element.isSignlessInteger(64)) {
    if (!integer || !llvm::isIntN(element.getIntOrFloatBitWidth(), *integer))
      return {};
    return IntegerAttr::get(element, *integer);
  }
  if (!element.isF32() && !element.isF16() && !element.isBF16())
    return {};
  if (!integer && element.isF32() && std::isfinite(real) &&
      std::abs(real) > std::numeric_limits<float>::max())
    return {};
  // ATen rounds through FP32, and lets FP16 and BF16 overflow to infinity.
  bool lost;
  APFloat value =
      integer ? APFloat(static_cast<float>(*integer)) : APFloat(real);
  value.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &lost);
  value.convert(cast<FloatType>(element).getFloatSemantics(),
                APFloat::rmNearestTiesToEven, &lost);
  return FloatAttr::get(element, value);
}

/// where(c, x, s) and where(c, s, x) with a Python scalar s.
template <typename TorchOp, bool ScalarOther>
class WhereScalarLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter &converter = *this->getTypeConverter();
    auto resultType =
        converter.template convertType<RankedTensorType>(op.getResult());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "requires a ranked result");
    TypedAttr value =
        convertWhereScalar(ScalarOther ? op.getOther() : op.getSelf(),
                           resultType.getElementType());
    if (!value)
      return rewriter.notifyMatchFailure(
          op, "requires a constant scalar that fits an FP16, FP32, BF16, I32, "
              "or I64 result");
    auto scalarType = RankedTensorType::get({}, resultType.getElementType());
    Value scalar =
        hip::ConstantOp::create(rewriter, op.getLoc(), scalarType,
                                DenseElementsAttr::get(scalarType, value))
            ->getResult(0);
    Value yes = ScalarOther ? adaptor.getSelf() : scalar;
    Value no = ScalarOther ? scalar : adaptor.getOther();
    return replaceWithWhere(op, adaptor.getCondition(), yes, no, converter,
                            rewriter);
  }
};

} // namespace

namespace mlir::hip::pytorch {

void populateElementwisePatterns(RewritePatternSet &patterns,
                                 const TypeConverter &converter) {
  patterns.add<
      IsFiniteLowering, FloatTestLowering<Torch::AtenIsnanOp, FloatTest::NaN>,
      FloatTestLowering<Torch::AtenIsposinfOp, FloatTest::PosInf>,
      FloatTestLowering<Torch::AtenIsneginfOp, FloatTest::NegInf>,
      SignLowering<Torch::AtenSignOp>, SignLowering<Torch::AtenSgnOp>,
      TriluLowering<Torch::AtenTriuOp, true>,
      TriluLowering<Torch::AtenTrilOp, false>,
      IntegerExtremumLowering<Torch::AtenMaximumOp, true>,
      IntegerExtremumLowering<Torch::AtenMinimumOp, false>,
      BinaryMinMaxLowering<Torch::AtenMaxOtherOp, Torch::AtenMaximumOp>,
      BinaryMinMaxLowering<Torch::AtenMinOtherOp, Torch::AtenMinimumOp>,
      WhereLowering, WhereScalarLowering<Torch::AtenWhereScalarOtherOp, true>,
      WhereScalarLowering<Torch::AtenWhereScalarSelfOp, false>,
      BooleanNotLowering<Torch::AtenBitwiseNotOp>,
      BooleanNotLowering<Torch::AtenLogicalNotOp>,
      BooleanBinaryLowering<Torch::AtenLogicalOrOp, hip::OrOp>,
      BooleanBinaryLowering<Torch::AtenLogicalAndOp, hip::AndOp>,
      BooleanBinaryLowering<Torch::AtenBitwiseOrTensorOp, hip::OrOp>,
      BooleanBinaryLowering<Torch::AtenBitwiseAndTensorOp, hip::AndOp>,
      BooleanBinaryLowering<Torch::Aten__And__TensorOp, hip::AndOp>,
      BooleanBinaryLowering<Torch::Aten__Or__TensorOp, hip::OrOp>,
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
