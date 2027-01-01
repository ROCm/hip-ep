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
#include "hip/elementwise_abi.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

struct BroadcastPacking {
  SmallVector<int64_t> shape;
  SmallVector<ReassociationIndices> groups;

  Value pack(ConversionPatternRewriter &rewriter, Location loc,
             Value input) const {
    auto type = cast<RankedTensorType>(input.getType());
    if (groups.empty() || type.getRank() == 0)
      return input;

    int64_t rank = groups.back().back() + 1;
    int64_t leading = rank - type.getRank();
    SmallVector<int64_t> alignedShape(leading, 1);
    llvm::append_range(alignedShape, type.getShape());
    if (leading) {
      SmallVector<ReassociationIndices> padding(type.getRank());
      for (int64_t dim : llvm::seq_inclusive<int64_t>(0, leading))
        padding.front().push_back(dim);
      for (int64_t dim : llvm::seq<int64_t>(1, type.getRank()))
        padding[dim].push_back(leading + dim);
      auto alignedType =
          RankedTensorType::get(alignedShape, type.getElementType());
      input = tensor::ExpandShapeOp::create(rewriter, loc, alignedType, input,
                                            padding);
    }

    SmallVector<int64_t> packedShape;
    for (const auto &group : groups) {
      int64_t extent = 1;
      for (int64_t axis : group)
        extent *= alignedShape[axis];
      packedShape.push_back(extent);
    }
    auto packedType = RankedTensorType::get(packedShape, type.getElementType());
    return tensor::CollapseShapeOp::create(rewriter, loc, packedType, input,
                                           groups);
  }

  Value restore(ConversionPatternRewriter &rewriter, Location loc, Value output,
                RankedTensorType resultType) const {
    if (groups.empty())
      return output;
    return tensor::ExpandShapeOp::create(rewriter, loc, resultType, output,
                                         groups);
  }
};

// The four-dimensional elementwise kernels use contiguous tensors. Adjacent
// non-unit axes can share one kernel dimension only if every operand either
// supplies data over both axes or broadcasts over both axes.
FailureOr<BroadcastPacking> packBroadcast(ArrayRef<int64_t> resultShape,
                                          ArrayRef<RankedTensorType> operands) {
  BroadcastPacking packing;
  if (resultShape.size() <= 4) {
    llvm::append_range(packing.shape, resultShape);
    return packing;
  }

  packing.groups.emplace_back();
  packing.shape.push_back(1);
  std::optional<unsigned> previousMask;
  int64_t rank = resultShape.size();
  for (int64_t axis : llvm::seq<int64_t>(0, rank)) {
    int64_t extent = resultShape[axis];
    if (extent != 1) {
      unsigned mask = 0;
      for (auto [index, operand] : llvm::enumerate(operands)) {
        int64_t inputAxis = axis - (rank - operand.getRank());
        if (inputAxis < 0 || operand.getDimSize(inputAxis) == 1)
          mask |= 1u << index;
      }
      if (previousMask && *previousMask != mask) {
        packing.groups.emplace_back();
        packing.shape.push_back(1);
      }
      previousMask = mask;
    }
    packing.groups.back().push_back(axis);
    packing.shape.back() *= extent;
  }
  if (packing.groups.size() > 4)
    return failure();
  return packing;
}

bool isUnitAlpha(Value alpha) {
  if (auto integer = alpha.getDefiningOp<Torch::ConstantIntOp>())
    return integer.getValueAttr().getValue().isOne();
  if (auto floating = alpha.getDefiningOp<Torch::ConstantFloatOp>())
    return floating.getValueAttr().getValueAsDouble() == 1.0;
  return false;
}

template <typename TorchOp, typename HipOp>
class BinaryLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if constexpr (std::is_same_v<TorchOp, Torch::AtenAddTensorOp> ||
                  std::is_same_v<TorchOp, Torch::AtenSubTensorOp>) {
      if (!isUnitAlpha(op.getAlpha()))
        return rewriter.notifyMatchFailure(op,
                                           "requires a constant alpha of 1");
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value lhs = adaptor.getSelf();
    Value rhs = adaptor.getOther();
    auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
    auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!lhsType || !rhsType || !resultType)
      return rewriter.notifyMatchFailure(op, "requires ranked tensors");
    const bool isStatic = lhsType.hasStaticShape() &&
                          rhsType.hasStaticShape() &&
                          resultType.hasStaticShape();
    if (!isStatic && resultType.getRank() > 4)
      return rewriter.notifyMatchFailure(
          op, "a dynamic elementwise result needs rank 4 or less");
    Type element = resultType.getElementType();
    auto canPromote = [element](Type source) {
      return source == element ||
             (element.isF32() &&
              (source.isF16() || source.isSignlessInteger(64) ||
               source.isSignlessInteger(1)));
    };
    // INT64 adds, subtracts and multiplies. INT32 only multiplies, which masks
    // position ids: positions * mask.
    constexpr bool isMul = std::is_same_v<TorchOp, Torch::AtenMulTensorOp>;
    constexpr bool isSub = std::is_same_v<TorchOp, Torch::AtenSubTensorOp>;
    constexpr bool isDiv = std::is_same_v<TorchOp, Torch::AtenDivTensorOp>;
    const bool isIntegerArithmetic =
        !isDiv && (element.isSignlessInteger(64) ||
                   (isMul && element.isSignlessInteger(32)));
    const bool isHalfDivInteger =
        isDiv && element.isF16() && lhsType.getElementType().isF16() &&
        rhsType.getElementType().isSignlessInteger(64);
    if ((!element.isF32() && !element.isF16() && !element.isBF16() &&
         !isIntegerArithmetic) ||
        !canPromote(lhsType.getElementType()) ||
        (!canPromote(rhsType.getElementType()) && !isHalfDivInteger))
      return rewriter.notifyMatchFailure(
          op, "unsupported result type or operand promotion");
    FailureOr<SmallVector<int64_t>> broadcast = hip::pytorch::inferBroadcast(
        op.getLoc(), lhsType.getShape(), rhsType.getShape());
    if (failed(broadcast) ||
        !hip::isResultTypeCompatibleWithInferredShape(resultType, *broadcast))
      return rewriter.notifyMatchFailure(op,
                                         "has incompatible broadcast shapes");
    ArrayRef<int64_t> shape = *broadcast;
    int64_t count = 1;
    if (isStatic)
      for (int64_t extent : shape)
        count *= extent;
    auto packing = isStatic ? packBroadcast(shape, {lhsType, rhsType})
                            : FailureOr<BroadcastPacking>(BroadcastPacking{
                                  SmallVector<int64_t>(shape), {}});

    Location loc = op.getLoc();
    Value context = *ctxOrFailure;
    auto promote = [&](Value value, RankedTensorType type) -> Value {
      if (type.getElementType() == element)
        return value;
      Value init = hip::pytorch::emptyLike(rewriter, loc, value, element);
      return hip::CastOp::create(
                 rewriter, loc, context, value, init,
                 rewriter.getI64IntegerAttr(element.isF16()
                                                ? hip::pytorch::kCastFloat16
                                                : hip::pytorch::kCastFloat32))
          ->getResult(0);
    };
    lhs = promote(lhs, lhsType);
    rhs = promote(rhs, rhsType);
    // Past four packed groups, the rank-generic broadcast kernel reads both
    // operands in place. It has no BF16 subtraction, and beyond its rank limit
    // the operands are materialized at full shape and flattened instead.
    if (failed(packing) &&
        shape.size() <=
            static_cast<size_t>(HIP_ELEMENTWISE_MAX_BROADCAST_RANK) &&
        !(isSub && element.isBF16())) {
      Value init = tensor::EmptyOp::create(rewriter, loc, shape, element);
      rewriter.replaceOp(
          op,
          HipOp::create(rewriter, loc, context, lhs, rhs, init)->getResult(0));
      return success();
    }
    if (failed(packing)) {
      auto shapeType = RankedTensorType::get(
          {static_cast<int64_t>(shape.size())}, rewriter.getI64Type());
      Value shapeTensor =
          hip::ConstantOp::create(
              rewriter, loc, shapeType,
              DenseIntElementsAttr::get(shapeType, ArrayRef<int64_t>(shape)))
              .getResult();
      auto expand = [&](Value input) -> Value {
        if (cast<RankedTensorType>(input.getType()).getShape() ==
            ArrayRef<int64_t>(shape))
          return input;
        Value init = tensor::EmptyOp::create(rewriter, loc, shape, element);
        return hip::ExpandOp::create(rewriter, loc, context, input, shapeTensor,
                                     init)
            .getResult(0);
      };
      lhs = expand(lhs);
      rhs = expand(rhs);
      BroadcastPacking materialized;
      materialized.shape.push_back(count);
      materialized.groups.emplace_back();
      for (int64_t axis : llvm::seq<int64_t>(0, shape.size()))
        materialized.groups.front().push_back(axis);
      packing = std::move(materialized);
    }
    lhs = packing->pack(rewriter, loc, lhs);
    rhs = packing->pack(rewriter, loc, rhs);
    Value init;
    if (isStatic) {
      init = tensor::EmptyOp::create(rewriter, loc, packing->shape, element);
    } else {
      // The destination takes its dynamic extents from the operands, with the
      // rule result-shape reification uses, so the two always agree.
      FailureOr<Value> empty = hip::createBroadcastEmptyTensor(
          rewriter, loc, RankedTensorType::get(resultType.getShape(), element),
          ValueRange{lhs, rhs});
      if (failed(empty))
        return rewriter.notifyMatchFailure(
            op, "cannot size the dynamic broadcast result");
      init = *empty;
    }
    Value result =
        HipOp::create(rewriter, loc, context, lhs, rhs, init)->getResult(0);
    rewriter.replaceOp(op, packing->restore(rewriter, loc, result, resultType));
    return success();
  }
};

template <typename TorchOp, typename HipOp>
class ScalarLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if constexpr (std::is_same_v<TorchOp, Torch::AtenAddScalarOp> ||
                  std::is_same_v<TorchOp, Torch::AtenSubScalarOp> ||
                  std::is_same_v<TorchOp, Torch::AtenRsubScalarOp>) {
      if (!isUnitAlpha(op.getAlpha()))
        return rewriter.notifyMatchFailure(op,
                                           "requires a constant alpha of 1");
    }

    Value input = adaptor.getSelf();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!inputType || !resultType ||
        inputType.getShape() != resultType.getShape() ||
        (!inputType.hasStaticShape() && inputType.getRank() > 4))
      return rewriter.notifyMatchFailure(
          op, "requires matching tensors, static or of rank 4 or less");
    auto packing = inputType.hasStaticShape()
                       ? packBroadcast(resultType.getShape(), {inputType})
                       : FailureOr<BroadcastPacking>(BroadcastPacking{
                             SmallVector<int64_t>(resultType.getShape()), {}});
    if (failed(packing))
      return rewriter.notifyMatchFailure(
          op, "static tensor exceeds the elementwise kernel limits");

    Type source = inputType.getElementType();
    Type element = resultType.getElementType();
    // FP16 arithmetic with a constant runs in FP32 and rounds once at the end.
    const bool widenHalf =
        element.isF16() && (std::is_same_v<TorchOp, Torch::AtenDivScalarOp> ||
                            std::is_same_v<TorchOp, Torch::AtenMulScalarOp> ||
                            std::is_same_v<TorchOp, Torch::AtenAddScalarOp> ||
                            std::is_same_v<TorchOp, Torch::AtenSubScalarOp> ||
                            std::is_same_v<TorchOp, Torch::AtenRsubScalarOp>);
    // An INT32 add, subtract or multiply by a constant runs widened to INT64
    // and narrows again: there are no INT32 kernels, and the INT64 result
    // wraps to the same low 32 bits.
    const bool narrow32 = source.isSignlessInteger(32) && element == source &&
                          (std::is_same_v<TorchOp, Torch::AtenAddScalarOp> ||
                           std::is_same_v<TorchOp, Torch::AtenSubScalarOp> ||
                           std::is_same_v<TorchOp, Torch::AtenMulScalarOp>);
    const bool promoteInt = source.isSignlessInteger(64) && element.isF32() &&
                            (std::is_same_v<TorchOp, Torch::AtenMulScalarOp> ||
                             std::is_same_v<TorchOp, Torch::AtenDivScalarOp>);
    // INT64 has a subtraction kernel but no addition one, and x + c is exactly
    // x - (-c) in two's complement, so an integer add runs as that subtraction.
    const bool integerAdd =
        std::is_same_v<TorchOp, Torch::AtenAddScalarOp> &&
        ((source.isSignlessInteger(64) && element.isSignlessInteger(64)) ||
         narrow32);
    const bool integerSub =
        std::is_same_v<TorchOp, Torch::AtenSubScalarOp> &&
        ((source.isSignlessInteger(64) && element.isSignlessInteger(64)) ||
         narrow32);
    const bool integerMul =
        std::is_same_v<TorchOp, Torch::AtenMulScalarOp> &&
        ((source.isSignlessInteger(64) && element.isSignlessInteger(64)) ||
         narrow32);
    if ((!promoteInt && source != element) ||
        (!widenHalf && !integerAdd && !integerSub && !integerMul &&
         !element.isF32()))
      return rewriter.notifyMatchFailure(op,
                                         "unsupported scalar arithmetic dtype");

    Type arithmeticType = widenHalf  ? Type(rewriter.getF32Type())
                          : narrow32 ? Type(rewriter.getI64Type())
                                     : element;
    TypedAttr scalar;
    if (integerAdd) {
      auto integer =
          op.getOther().template getDefiningOp<Torch::ConstantIntOp>();
      // The minimum has no negation; it is refused rather than wrapped.
      if (!integer || integer.getValueAttr().getValue().isMinSignedValue())
        return rewriter.notifyMatchFailure(
            op, "requires a constant integer scalar above the minimum");
      scalar = rewriter.getIntegerAttr(arithmeticType,
                                       -integer.getValueAttr().getValue());
    } else if (integerSub || integerMul) {
      auto integer =
          op.getOther().template getDefiningOp<Torch::ConstantIntOp>();
      if (!integer)
        return rewriter.notifyMatchFailure(
            op, "requires a constant integer scalar");
      scalar = rewriter.getIntegerAttr(arithmeticType,
                                       integer.getValueAttr().getValue());
    } else if (auto integer =
                   op.getOther()
                       .template getDefiningOp<Torch::ConstantIntOp>()) {
      // Convert straight to the arithmetic type: rounding through double first
      // would round twice and can differ from PyTorch's single rounding.
      APFloat value(cast<FloatType>(arithmeticType).getFloatSemantics());
      value.convertFromAPInt(integer.getValueAttr().getValue(),
                             /*IsSigned=*/true, APFloat::rmNearestTiesToEven);
      scalar = rewriter.getFloatAttr(arithmeticType, value);
    } else if (auto floating =
                   op.getOther()
                       .template getDefiningOp<Torch::ConstantFloatOp>()) {
      scalar = rewriter.getFloatAttr(
          arithmeticType, floating.getValueAttr().getValueAsDouble());
    } else {
      return rewriter.notifyMatchFailure(op, "requires a constant scalar");
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Location loc = op.getLoc();
    Value context = *ctxOrFailure;
    input = packing->pack(rewriter, loc, input);
    const auto &shape = packing->shape;
    if (narrow32)
      input = hip::CastOp::create(
                  rewriter, loc, context, input,
                  hip::pytorch::emptyLike(rewriter, loc, input, arithmeticType),
                  rewriter.getI64IntegerAttr(hip::pytorch::kCastInt64))
                  ->getResult(0);
    if (widenHalf || promoteInt) {
      // Preserve the scalar's FP32 value until the FP16 result is rounded.
      Value floatInput =
          hip::pytorch::emptyLike(rewriter, loc, input, arithmeticType);
      input = hip::CastOp::create(
                  rewriter, loc, context, input, floatInput,
                  rewriter.getI64IntegerAttr(hip::pytorch::kCastFloat32))
                  ->getResult(0);
    }
    auto scalarType = RankedTensorType::get({}, arithmeticType);
    auto constant = hip::ConstantOp::create(
        rewriter, loc, scalarType, DenseElementsAttr::get(scalarType, scalar));
    Value init = hip::pytorch::emptyLike(rewriter, loc, input, arithmeticType);
    Value rhs = constant->getResult(0);
    if constexpr (std::is_same_v<TorchOp, Torch::AtenRsubScalarOp>)
      std::swap(input, rhs);
    Value result =
        (integerAdd || integerSub)
            ? hip::SubOp::create(rewriter, loc, context, input, rhs, init)
                  ->getResult(0)
            : HipOp::create(rewriter, loc, context, input, rhs, init)
                  ->getResult(0);
    if (widenHalf) {
      Value halfResult =
          hip::pytorch::emptyLike(rewriter, loc, result, element);
      result = hip::CastOp::create(
                   rewriter, loc, context, result, halfResult,
                   rewriter.getI64IntegerAttr(hip::pytorch::kCastFloat16))
                   ->getResult(0);
    }
    if (narrow32)
      result = hip::CastOp::create(
                   rewriter, loc, context, result,
                   hip::pytorch::emptyLike(rewriter, loc, result, element),
                   rewriter.getI64IntegerAttr(hip::pytorch::kCastInt32))
                   ->getResult(0);
    rewriter.replaceOp(op, packing->restore(rewriter, loc, result, resultType));
    return success();
  }
};

template <typename TorchOp, typename HipOp>
class UnaryLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!type || type != resultType)
      return rewriter.notifyMatchFailure(op, "requires matching tensors");
    Type element = type.getElementType();
    const bool halfSupported =
        element.isF16() && (std::is_same_v<TorchOp, Torch::AtenAbsOp> ||
                            std::is_same_v<TorchOp, Torch::AtenNegOp> ||
                            std::is_same_v<TorchOp, Torch::AtenExpOp> ||
                            std::is_same_v<TorchOp, Torch::AtenSqrtOp> ||
                            std::is_same_v<TorchOp, Torch::AtenSinOp> ||
                            std::is_same_v<TorchOp, Torch::AtenCosOp> ||
                            std::is_same_v<TorchOp, Torch::AtenAtanOp> ||
                            std::is_same_v<TorchOp, Torch::AtenTanhOp> ||
                            std::is_same_v<TorchOp, Torch::AtenErfOp>);
    const bool bfloatSupported =
        element.isBF16() && (std::is_same_v<TorchOp, Torch::AtenNegOp> ||
                             std::is_same_v<TorchOp, Torch::AtenSqrtOp> ||
                             std::is_same_v<TorchOp, Torch::AtenTanhOp> ||
                             std::is_same_v<TorchOp, Torch::AtenErfOp>);
    // The absolute-value kernel also has an INT64 variant.
    const bool integerSupported = element.isSignlessInteger(64) &&
                                  std::is_same_v<TorchOp, Torch::AtenAbsOp>;
    // INT64 has no negation kernel, but it has multiplication: -x is x * -1,
    // exact in two's complement.
    if constexpr (std::is_same_v<TorchOp, Torch::AtenNegOp>) {
      if (element.isSignlessInteger(64)) {
        FailureOr<Value> context = hip::getContextArg(op, rewriter);
        if (failed(context))
          return failure();
        Location loc = op.getLoc();
        auto scalarType = RankedTensorType::get({}, element);
        Value minusOne = hip::ConstantOp::create(
                             rewriter, loc, scalarType,
                             DenseElementsAttr::get(
                                 scalarType, APInt(64, -1, /*isSigned=*/true)))
                             .getResult();
        rewriter.replaceOp(
            op, hip::MulOp::create(
                    rewriter, loc, *context, input, minusOne,
                    hip::pytorch::emptyLike(rewriter, loc, input, element))
                    ->getResult(0));
        return success();
      }
    }
    if (!element.isF32() && !halfSupported && !bfloatSupported &&
        !integerSupported)
      return rewriter.notifyMatchFailure(op, "unsupported unary dtype");

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Location loc = op.getLoc();
    Value init =
        hip::pytorch::emptyLike(rewriter, loc, input, type.getElementType());
    auto result =
        HipOp::create(rewriter, loc, type, *ctxOrFailure, input, init);
    rewriter.replaceOp(op, result->getResult(0));
    return success();
  }
};

class GeluLowering : public OpConversionPattern<Torch::AtenGeluOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenGeluOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto approx = op.getApproximate().getDefiningOp<Torch::ConstantStrOp>();
    if (!approx || adaptor.getSelf().size() != 1 ||
        !adaptor.getApproximate().empty())
      return rewriter.notifyMatchFailure(
          op, "requires a constant approximation mode");
    StringRef mode = approx.getValueAttr().getValue();
    if (mode != "none" && mode != "tanh")
      return rewriter.notifyMatchFailure(op,
                                         "unsupported GELU approximation mode");

    Value input = adaptor.getSelf().front();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!type || type != resultType ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op, "requires matching FP16 or FP32 tensors");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Location loc = op.getLoc();
    Value init =
        hip::pytorch::emptyLike(rewriter, loc, input, type.getElementType());
    auto result = hip::GeluOp::create(rewriter, loc, *ctxOrFailure, input, init,
                                      rewriter.getStringAttr(mode));
    rewriter.replaceOp(op, result->getResult(0));
    return success();
  }
};

class RsqrtLowering : public OpConversionPattern<Torch::AtenRsqrtOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenRsqrtOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!type || type != resultType || !type.getElementType().isF32())
      return rewriter.notifyMatchFailure(op, "requires matching FP32 tensors");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Location loc = op.getLoc();
    Value context = *ctxOrFailure;
    Value sqrtInit =
        hip::pytorch::emptyLike(rewriter, loc, input, type.getElementType());
    auto sqrt = hip::SqrtOp::create(rewriter, loc, context, input, sqrtInit);
    Value resultInit =
        hip::pytorch::emptyLike(rewriter, loc, input, type.getElementType());
    auto result = hip::ReciprocalOp::create(rewriter, loc, context,
                                            sqrt->getResult(0), resultInit);
    rewriter.replaceOp(op, result->getResult(0));
    return success();
  }
};

/// masked_fill(self, mask, value) = where(mask, value, self): one select kernel
/// over a rank-0 constant that the kernel broadcasts, with no fill tensor.
class MaskedFillScalarLowering
    : public OpConversionPattern<Torch::AtenMaskedFillScalarOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenMaskedFillScalarOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = adaptor.getSelf();
    Value mask = adaptor.getMask();
    auto selfType = dyn_cast<RankedTensorType>(self.getType());
    auto maskType = dyn_cast<RankedTensorType>(mask.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!selfType || !maskType || selfType != resultType ||
        selfType.getRank() > 8 ||
        !maskType.getElementType().isSignlessInteger(1))
      return rewriter.notifyMatchFailure(
          op, "requires a Boolean mask and a result of the input's type");
    Type element = selfType.getElementType();
    // A mask that broadcasts the input up would change the result shape.
    if (!hip::isResultTypeCompatibleWithInferredShape(resultType,
                                                      selfType.getShape()) ||
        maskType.getRank() > selfType.getRank())
      return rewriter.notifyMatchFailure(op,
                                         "requires a mask no larger than self");

    auto scalarType = RankedTensorType::get({}, element);
    Attribute value;
    if (auto integer = op.getValue().getDefiningOp<Torch::ConstantIntOp>()) {
      int64_t v = integer.getValueAttr().getValue().getSExtValue();
      if (element.isSignlessInteger(32) || element.isSignlessInteger(64))
        value = rewriter.getIntegerAttr(element, v);
      else if (isa<FloatType>(element))
        value = rewriter.getFloatAttr(element, static_cast<double>(v));
    } else if (auto fp =
                   op.getValue().getDefiningOp<Torch::ConstantFloatOp>()) {
      if (isa<FloatType>(element)) {
        // Round through the element type, as ATen casts the scalar to it.
        APFloat f = fp.getValueAttr().getValue();
        bool lost;
        f.convert(cast<FloatType>(element).getFloatSemantics(),
                  APFloat::rmNearestTiesToEven, &lost);
        value = rewriter.getFloatAttr(element, f);
      }
    }
    if (!value ||
        (!element.isF16() && !element.isF32() && !element.isBF16() &&
         !element.isSignlessInteger(32) && !element.isSignlessInteger(64)))
      return rewriter.notifyMatchFailure(
          op, "requires a constant scalar of the input's FP16, FP32, BF16, I32 "
              "or I64 type");

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Location loc = op.getLoc();
    Value fill =
        hip::ConstantOp::create(rewriter, loc, scalarType,
                                DenseElementsAttr::get(scalarType, value))
            ->getResult(0);
    Value init = hip::pytorch::emptyLike(rewriter, loc, self, element);
    auto selected = hip::WhereOp::create(rewriter, loc, *ctxOrFailure, mask,
                                         fill, self, init);
    rewriter.replaceOp(op, selected->getResult(0));
    return success();
  }
};

/// fmod.Tensor and remainder.Tensor as one hip.mod. `Fmod` selects the kernel
/// mode: 1 is C fmod, which is torch.fmod for floats; 0 is integer modulo with
/// the sign of the divisor, which is torch.remainder for integers. Float
/// remainder needs a sign fix on top of fmod and is not lowered here.
template <typename TorchOp, int64_t Fmod>
class ModTensorLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value lhs = adaptor.getSelf();
    Value rhs = adaptor.getOther();
    auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
    auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!lhsType || !rhsType || !resultType || resultType.getRank() > 8)
      return rewriter.notifyMatchFailure(op, "requires ranked tensors");
    Type element = resultType.getElementType();
    const bool floating = element.isF16() || element.isF32();
    const bool integer =
        element.isSignlessInteger(32) || element.isSignlessInteger(64);
    if (lhsType.getElementType() != element ||
        rhsType.getElementType() != element || (Fmod ? !floating : !integer))
      return rewriter.notifyMatchFailure(
          op, "requires matching FP16/FP32 (fmod) or I32/I64 (remainder)");
    FailureOr<SmallVector<int64_t>> shape = hip::pytorch::inferBroadcast(
        op.getLoc(), lhsType.getShape(), rhsType.getShape());
    if (failed(shape) ||
        !hip::isResultTypeCompatibleWithInferredShape(resultType, *shape))
      return rewriter.notifyMatchFailure(op,
                                         "has incompatible broadcast shapes");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Location loc = op.getLoc();
    Value init;
    if (resultType.hasStaticShape()) {
      init = tensor::EmptyOp::create(rewriter, loc, *shape, element);
    } else {
      FailureOr<Value> empty = hip::createBroadcastEmptyTensor(
          rewriter, loc, resultType, ValueRange{lhs, rhs});
      if (failed(empty))
        return rewriter.notifyMatchFailure(
            op, "cannot size the dynamic broadcast result");
      init = *empty;
    }
    rewriter.replaceOp(op, hip::ModOp::create(rewriter, loc, *ctxOrFailure, lhs,
                                              rhs, init,
                                              rewriter.getI64IntegerAttr(Fmod))
                               ->getResult(0));
    return success();
  }
};

class DivFloorLowering
    : public OpConversionPattern<Torch::AtenDivTensorModeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenDivTensorModeOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto mode = op.getRoundingMode().getDefiningOp<Torch::ConstantStrOp>();
    if (!mode || mode.getValueAttr().getValue() != "floor" ||
        !adaptor.getRoundingMode().empty() || adaptor.getSelf().size() != 1 ||
        adaptor.getOther().size() != 1)
      return rewriter.notifyMatchFailure(
          op, "requires floor division with tensor operands");

    Value lhs = adaptor.getSelf().front();
    Value rhs = adaptor.getOther().front();
    auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
    auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    FailureOr<SmallVector<int64_t>> broadcast = failure();
    if (!lhsType || !rhsType || !resultType || !lhsType.hasStaticShape() ||
        !rhsType.hasStaticShape() || resultType.getRank() > 4 ||
        !lhsType.getElementType().isF32() ||
        !resultType.getElementType().isF32() ||
        (!rhsType.getElementType().isSignlessInteger(64) &&
         !rhsType.getElementType().isF32()) ||
        failed(broadcast = hip::pytorch::inferBroadcast(
                   op.getLoc(), lhsType.getShape(), rhsType.getShape())) ||
        resultType.getShape() != ArrayRef<int64_t>(*broadcast))
      return rewriter.notifyMatchFailure(
          op, "requires static broadcast-compatible FP32 or i64 inputs");
    ArrayRef<int64_t> shape = *broadcast;

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    auto f32 = resultType.getElementType();
    if (rhsType.getElementType().isSignlessInteger(64)) {
      Value floatRhs =
          tensor::EmptyOp::create(rewriter, loc, rhsType.getShape(), f32);
      rhs = hip::CastOp::create(
                rewriter, loc, context, rhs, floatRhs,
                rewriter.getI64IntegerAttr(hip::pytorch::kCastFloat32))
                ->getResult(0);
    }
    // floor(a / b) is wrong in f32: the division rounds first, so 1.0 // 0.1
    // gives 10.0 where PyTorch (div_floor_floating in ATen's BinaryOpsKernel)
    // gives 9.0, because the exact quotient of the stored operands is just
    // below 10. Following PyTorch, derive the quotient from the exact
    // remainder (C fmod) instead, then fix up the sign, rounding and the
    // zero/inf/NaN cases.
    auto i1 = rewriter.getI1Type();
    auto scalarType = RankedTensorType::get({}, f32);
    auto constant = [&](float value) -> Value {
      return hip::ConstantOp::create(
                 rewriter, loc, scalarType,
                 DenseElementsAttr::get(scalarType,
                                        rewriter.getF32FloatAttr(value)))
          ->getResult(0);
    };
    // Result extents of a broadcast between two values; every intermediate
    // below is either full-shape or a rank-compatible operand of one.
    auto broadcastShape = [&](Value x, Value y) {
      FailureOr<SmallVector<int64_t>> out = hip::pytorch::inferBroadcast(
          loc, cast<RankedTensorType>(x.getType()).getShape(),
          cast<RankedTensorType>(y.getType()).getShape());
      assert(succeeded(out) &&
             "operands were validated as broadcast compatible");
      return *out;
    };
    auto binary = [&](auto tag, Value x, Value y, Type element) -> Value {
      using OpTy = decltype(tag);
      Value init =
          tensor::EmptyOp::create(rewriter, loc, broadcastShape(x, y), element);
      return OpTy::create(rewriter, loc, context, x, y, init)->getResult(0);
    };
    auto unary = [&](auto tag, Value x, Type element) -> Value {
      using OpTy = decltype(tag);
      Value init = tensor::EmptyOp::create(
          rewriter, loc, cast<RankedTensorType>(x.getType()).getShape(),
          element);
      return OpTy::create(rewriter, loc, context, x, init)->getResult(0);
    };
    auto select = [&](Value condition, Value yes, Value no) -> Value {
      Value init = tensor::EmptyOp::create(rewriter, loc, shape, f32);
      return hip::WhereOp::create(rewriter, loc, context, condition, yes, no,
                                  init)
          ->getResult(0);
    };

    Value zero = constant(0.0f);
    Value one = constant(1.0f);
    Value half = constant(0.5f);

    Value quotient = binary(hip::DivOp(), lhs, rhs, f32);
    Value modInit = tensor::EmptyOp::create(rewriter, loc, shape, f32);
    Value mod = hip::ModOp::create(rewriter, loc, context, lhs, rhs, modInit,
                                   rewriter.getI64IntegerAttr(1))
                    ->getResult(0);
    Value div =
        binary(hip::DivOp(), binary(hip::SubOp(), lhs, mod, f32), rhs, f32);
    // A non-zero remainder whose sign differs from the divisor's means the
    // truncated quotient is one too high for floor.
    Value signsDiffer =
        unary(hip::NotOp(),
              binary(hip::EqualOp(), binary(hip::LessOp(), rhs, zero, i1),
                     binary(hip::LessOp(), mod, zero, i1), i1),
              i1);
    Value adjust =
        binary(hip::AndOp(),
               unary(hip::NotOp(), binary(hip::EqualOp(), mod, zero, i1), i1),
               signsDiffer, i1);
    div = select(adjust, binary(hip::SubOp(), div, one, f32), div);
    Value floored = unary(hip::FloorOp(), div, f32);
    Value roundUp = binary(hip::LessOp(), half,
                           binary(hip::SubOp(), div, floored, f32), i1);
    floored = select(roundUp, binary(hip::AddOp(), floored, one, f32), floored);
    // A zero quotient keeps the sign of a / b (q * 0 is a signed zero).
    floored = select(binary(hip::EqualOp(), div, zero, i1),
                     binary(hip::MulOp(), quotient, zero, f32), floored);
    // Division by zero follows the plain quotient (+-inf or NaN).
    Value result =
        select(binary(hip::EqualOp(), rhs, zero, i1), quotient, floored);
    rewriter.replaceOp(op, result);
    return success();
  }
};

// The number a converted tensor holds in every element, if it is constant. A
// literal, full, scalar_tensor, ones, new_full and a clone of one of them all
// convert to one hip.constant, so the op that created the tensor does not
// matter.
DenseElementsAttr getConstantSplat(Value converted) {
  auto constant = converted.getDefiningOp<hip::ConstantOp>();
  auto values =
      constant ? dyn_cast_or_null<DenseElementsAttr>(constant.getValueAttr())
               : DenseElementsAttr();
  return values && values.isSplat() ? values : DenseElementsAttr();
}

APSInt getSplatInteger(DenseElementsAttr splat) {
  Type type = splat.getElementType();
  return APSInt(splat.getSplatValue<APInt>(),
                type.isUnsignedInteger() || type.isInteger(1));
}

// A base or exponent, a Torch scalar or a constant tensor, as `type`. PyTorch
// rounds it to the type of the result before it computes the power.
std::optional<APFloat> getPowNumber(Value torchValue, Value converted,
                                    FloatType type) {
  const llvm::fltSemantics &semantics = type.getFloatSemantics();
  APFloat number(semantics);
  bool wasFinite = true;
  auto round = [&](const APSInt &integer) {
    number.convertFromAPInt(integer, integer.isSigned(),
                            APFloat::rmNearestTiesToEven);
  };
  auto convert = [&](APFloat value) {
    wasFinite = value.isFinite();
    bool losesInfo;
    value.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
    number = value;
  };
  int64_t integer;
  double floating;
  if (matchPattern(torchValue, Torch::m_TorchConstantInt(&integer)))
    round(APSInt::get(integer));
  else if (matchPattern(torchValue, Torch::m_TorchConstantFloat(&floating)))
    convert(APFloat(floating));
  else if (DenseElementsAttr splat =
               converted ? getConstantSplat(converted) : DenseElementsAttr()) {
    if (isa<FloatType>(splat.getElementType()))
      convert(splat.getSplatValue<APFloat>());
    else if (splat.getElementType().isIntOrIndex())
      round(getSplatInteger(splat));
    else
      return std::nullopt;
  } else {
    return std::nullopt;
  }
  // PyTorch refuses a number that overflows FP16 or BF16.
  if (wasFinite && !number.isFinite() && type.getWidth() == 16)
    return std::nullopt;
  return number;
}

// The constant exponent of an integer power, a Torch integer or a constant
// integer tensor.
std::optional<int64_t> getIntegerExponent(Value torchValue, Value converted) {
  int64_t integer;
  if (matchPattern(torchValue, Torch::m_TorchConstantInt(&integer)))
    return integer;
  DenseElementsAttr splat =
      converted ? getConstantSplat(converted) : DenseElementsAttr();
  if (!splat || !splat.getElementType().isIntOrIndex())
    return std::nullopt;
  return getSplatInteger(splat).getExtValue();
}

// Whether a computed operand of a power can take the type of the result.
bool isPowOperand(Type from, Type to) {
  if (from == to)
    return to.isF16() || to.isBF16() || to.isF32() || to.isF64() ||
           to.isSignlessInteger(32) || to.isSignlessInteger(64);
  if (to.isSignlessInteger(64))
    return from.isSignlessInteger(1);
  // The cast kernel reaches FP64 from FP32 only.
  return to.isF64() ? from.isF32()
                    : to.isF32() && hip::pytorch::getCastCode(from).has_value();
}

// Whether a constant operand leaves the shape of the computed one alone.
bool keepsShape(Location loc, RankedTensorType type, Type constant) {
  auto constantType = dyn_cast<RankedTensorType>(constant);
  if (!constantType || !constantType.hasStaticShape() ||
      constantType.getRank() > type.getRank())
    return false;
  if (constantType.getNumElements() == 1)
    return true;
  if (!type.hasStaticShape())
    return false;
  FailureOr<SmallVector<int64_t>> broadcast = hip::pytorch::inferBroadcast(
      loc, type.getShape(), constantType.getShape());
  return succeeded(broadcast) && *broadcast == type.getShape();
}

Value castTo(OpBuilder &builder, Location loc, Value context, Value value,
             Type element) {
  if (getElementTypeOrSelf(value) == element)
    return value;
  return hip::CastOp::create(
             builder, loc, context, value,
             hip::pytorch::emptyLike(builder, loc, value, element),
             builder.getI64IntegerAttr(*hip::pytorch::getCastCode(element)))
      ->getResult(0);
}

// A constant base raised to a tensor of exponents. The base is a Python scalar
// (aten.pow.Scalar) or a constant tensor (aten.pow.Tensor_Tensor, as the
// position slopes of an ALiBi attention are built). FP16, BF16 and integer
// exponents are computed in FP32.
template <typename TorchOp>
class ScalarBasePowLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr bool tensorBase =
        std::is_same_v<TorchOp, Torch::AtenPowTensorTensorOp>;
    Value exponent = adaptor.getExponent();
    auto type = dyn_cast<RankedTensorType>(exponent.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    auto element = resultType ? dyn_cast<FloatType>(resultType.getElementType())
                              : FloatType();
    if (!type || !element || type.getShape() != resultType.getShape() ||
        !isPowOperand(type.getElementType(), element) ||
        (!type.hasStaticShape() && type.getRank() > 4))
      return rewriter.notifyMatchFailure(
          op, "requires a floating-point result of the shape of the exponents, "
              "static or of rank 4 or less");
    if constexpr (tensorBase)
      if (!keepsShape(op.getLoc(), type, adaptor.getSelf().getType()))
        return rewriter.notifyMatchFailure(
            op, "requires a base no larger than the exponents");
    std::optional<APFloat> number =
        getPowNumber(op.getSelf(), adaptor.getSelf(), element);
    if (!number || !number->isFinite() || number->isZero() ||
        number->isNegative())
      return rewriter.notifyMatchFailure(
          op, "requires a constant base that holds one positive finite number");
    const double base = number->convertToDouble();
    auto packing = type.hasStaticShape()
                       ? packBroadcast(type.getShape(), {type})
                       : FailureOr<BroadcastPacking>(BroadcastPacking{
                             SmallVector<int64_t>(type.getShape()), {}});
    if (failed(packing))
      return rewriter.notifyMatchFailure(
          op, "exceeds the elementwise kernel limits");

    // hip.pow only takes an attribute exponent, so a tensor exponent is
    // lowered as exp(x * log(b)). For a power-of-two base that is exact in the
    // exponent's range. For other bases the rounded product can push a finite
    // result past the FP32 exp overflow threshold (10 ** 38.53 becomes inf), so
    // they take b ** x == (exp(x * log(b) / 2)) ** 2 instead: the root is
    // finite whenever the result is. The rounding of x * log(b) still carries
    // into the square, so a result within about 1e-5 (relative) of the FP32
    // maximum can still become inf (10 ** 38.531837 does). Exactness there
    // needs a pow kernel with a tensor exponent. A base of one is folded to
    // ones instead because pow(1, NaN) is 1 in PyTorch while
    // exp(NaN * log(1)) is NaN; the fold is exact for every exponent.
    int baseExponent;
    const bool powerOfTwo = std::frexp(base, &baseExponent) == 0.5;
    // No FP16 result comes near the FP32 overflow threshold.
    const bool squares = !powerOfTwo && !element.isF16();
    if (base == 1.0 && resultType.hasStaticShape()) {
      rewriter.replaceOpWithNewOp<hip::ConstantOp>(
          op, resultType,
          DenseElementsAttr::get(resultType,
                                 rewriter.getFloatAttr(element, 1.0)));
      return success();
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    Type compute = element.isF64() ? Type(element) : rewriter.getF32Type();
    Value value = castTo(rewriter, loc, context,
                         packing->pack(rewriter, loc, exponent), compute);
    auto empty = [&]() {
      return hip::pytorch::emptyLike(rewriter, loc, value, compute);
    };
    if (base == 1.0) {
      // x ** 0 is one for every x, NaN included.
      value =
          hip::PowOp::create(rewriter, loc, TypeRange{value.getType()}, context,
                             value, empty(), rewriter.getF64FloatAttr(0.0))
              ->getResult(0);
    } else {
      auto scalarType = RankedTensorType::get({}, compute);
      const double logarithm = squares ? std::log(base) / 2 : std::log(base);
      Value logged =
          hip::ConstantOp::create(
              rewriter, loc, scalarType,
              DenseElementsAttr::get(scalarType,
                                     rewriter.getFloatAttr(compute, logarithm)))
              ->getResult(0);
      value = hip::MulOp::create(rewriter, loc, context, value, logged, empty())
                  ->getResult(0);
      value = hip::ExpOp::create(rewriter, loc, value.getType(), context, value,
                                 empty())
                  ->getResult(0);
      if (squares)
        value =
            hip::MulOp::create(rewriter, loc, context, value, value, empty())
                ->getResult(0);
    }
    value = castTo(rewriter, loc, context, value, element);
    rewriter.replaceOp(op, packing->restore(rewriter, loc, value, resultType));
    return success();
  }
};

// A tensor raised to one constant exponent, a Torch scalar or a constant
// tensor.
template <typename TorchOp>
class TensorBasePowLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr bool scalarExponent =
        std::is_same_v<TorchOp, Torch::AtenPowTensorScalarOp>;
    Value input = adaptor.getSelf();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!type || !resultType || type.getShape() != resultType.getShape() ||
        llvm::is_contained(type.getShape(), 0) ||
        !isPowOperand(type.getElementType(), resultType.getElementType()))
      return rewriter.notifyMatchFailure(
          op, "requires a nonempty base of the shape of the result and a "
              "supported element type");
    Value torchExponent = op.getExponent();
    Value exponent;
    if constexpr (!scalarExponent) {
      exponent = adaptor.getExponent();
      if (!keepsShape(op.getLoc(), type, exponent.getType()))
        return rewriter.notifyMatchFailure(
            op, "requires an exponent no larger than the base");
    }
    // The products below take four dynamic axes, or a static shape as one axis.
    const bool isStatic = type.hasStaticShape();
    const bool canMultiply = isStatic || type.getRank() <= 4;
    BroadcastPacking packing;
    if (isStatic)
      packing = *packBroadcast(type.getShape(), {type});

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    Type element = resultType.getElementType();
    auto empty = [&](Value like) {
      return hip::pytorch::emptyLike(rewriter, loc, like,
                                     getElementTypeOrSelf(like));
    };
    auto multiply = [&](Value lhs, Value rhs) -> Value {
      return hip::MulOp::create(rewriter, loc, context, lhs, rhs, empty(lhs))
          ->getResult(0);
    };

    if (isa<IntegerType>(element)) {
      std::optional<int64_t> power =
          getIntegerExponent(torchExponent, exponent);
      if (!power || *power < 0 || !canMultiply || (*power == 0 && !isStatic))
        return rewriter.notifyMatchFailure(
            op, "an integer power requires a constant exponent of at least 0");
      auto ones = [&](RankedTensorType onesType) -> Value {
        return hip::ConstantOp::create(
                   rewriter, loc, onesType,
                   DenseElementsAttr::get(onesType,
                                          rewriter.getIntegerAttr(element, 1)))
            ->getResult(0);
      };
      if (*power == 0) {
        rewriter.replaceOp(op, ones(resultType));
        return success();
      }
      Value factor = castTo(rewriter, loc, context,
                            packing.pack(rewriter, loc, input), element);
      Value product;
      // Square and multiply wraps around as PyTorch does.
      for (uint64_t rest = *power; rest; rest >>= 1) {
        if (rest & 1)
          product = product ? multiply(product, factor) : factor;
        if (rest > 1)
          factor = multiply(factor, factor);
      }
      if (*power == 1)
        product = multiply(product, ones(RankedTensorType::get({}, element)));
      rewriter.replaceOp(op,
                         packing.restore(rewriter, loc, product, resultType));
      return success();
    }

    std::optional<APFloat> number =
        getPowNumber(torchExponent, exponent, cast<FloatType>(element));
    if (!number)
      return rewriter.notifyMatchFailure(
          op, "requires a constant exponent that holds one number");
    const double power = number->convertToDouble();
    // PyTorch takes sqrt and rsqrt for a Python exponent of 0.5 and -0.5, which
    // differ from pow for -inf and -0. A tensor exponent takes pow.
    const bool usesSqrt = scalarExponent && std::abs(power) == 0.5;
    if (usesSqrt && element.isF64())
      return rewriter.notifyMatchFailure(op, "has no FP64 square root kernel");

    Value result;
    if (power == 2.0 && canMultiply) {
      input = castTo(rewriter, loc, context, packing.pack(rewriter, loc, input),
                     element);
      result =
          packing.restore(rewriter, loc, multiply(input, input), resultType);
    } else if (usesSqrt) {
      // The reciprocal of a square root rounds once, in FP32.
      input = castTo(rewriter, loc, context, input,
                     power < 0 ? rewriter.getF32Type() : element);
      result = hip::SqrtOp::create(rewriter, loc, context, input, empty(input))
                   ->getResult(0);
      if (power < 0)
        result = castTo(rewriter, loc, context,
                        hip::ReciprocalOp::create(rewriter, loc, context,
                                                  result, empty(result))
                            ->getResult(0),
                        element);
    } else {
      // The kernels compute FP16 and BF16 in FP32 and round once.
      input = castTo(rewriter, loc, context, input, element);
      if (power == -1.0)
        result = hip::ReciprocalOp::create(rewriter, loc, context, input,
                                           empty(input))
                     ->getResult(0);
      else
        result = hip::PowOp::create(rewriter, loc, TypeRange{resultType},
                                    context, input, empty(input),
                                    rewriter.getF64FloatAttr(power))
                     ->getResult(0);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

class OuterLowering : public OpConversionPattern<Torch::AtenOuterOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenOuterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value lhs = adaptor.getSelf();
    Value rhs = adaptor.getVec2();
    auto left = dyn_cast<RankedTensorType>(lhs.getType());
    auto right = dyn_cast<RankedTensorType>(rhs.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!left || !right || !result || left.getRank() != 1 ||
        right.getRank() != 1 || result.getRank() != 2 ||
        left.getDimSize(0) <= 0 || right.getDimSize(0) <= 0 ||
        result.getDimSize(0) != left.getDimSize(0) ||
        result.getDimSize(1) != right.getDimSize(0) ||
        left.getElementType() != result.getElementType() ||
        right.getElementType() != result.getElementType() ||
        (!result.getElementType().isF16() && !result.getElementType().isF32()))
      return rewriter.notifyMatchFailure(
          op, "requires static matching floating vectors");
    if (left.getDimSize(0) >
        std::numeric_limits<int32_t>::max() / right.getDimSize(0))
      return rewriter.notifyMatchFailure(
          op, "outer tensor exceeds the HIP kernel limit");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    Type dtype = result.getElementType();
    SmallVector<ReassociationIndices> groups{{0, 1}};
    lhs = tensor::ExpandShapeOp::create(
        rewriter, loc, RankedTensorType::get({left.getDimSize(0), 1}, dtype),
        lhs, groups);
    rhs = tensor::ExpandShapeOp::create(
        rewriter, loc, RankedTensorType::get({1, right.getDimSize(0)}, dtype),
        rhs, groups);
    Value init =
        tensor::EmptyOp::create(rewriter, loc, result.getShape(), dtype);
    auto product = hip::MulOp::create(rewriter, loc, context, lhs, rhs, init);
    rewriter.replaceOp(op, product->getResults());
    return success();
  }
};

class IntegerRemainderLowering
    : public OpConversionPattern<Torch::AtenRemainderScalarOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenRemainderScalarOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    int64_t divisor;
    if (!type || type != result || !type.hasStaticShape() ||
        !matchPattern(op.getOther(), Torch::m_TorchConstantInt(&divisor)) ||
        divisor == 0 || divisor == -1 ||
        (!type.getElementType().isSignlessInteger(32) &&
         !type.getElementType().isSignlessInteger(64)))
      return rewriter.notifyMatchFailure(
          op, "requires an integer tensor and safe constant divisor");
    auto dtype = cast<IntegerType>(type.getElementType());
    APInt bits(64, divisor, /*isSigned=*/true);
    if (!bits.isSignedIntN(dtype.getWidth()))
      return rewriter.notifyMatchFailure(
          op, "divisor cannot be represented in the result dtype");
    auto packing = packBroadcast(type.getShape(), {type});
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(packing) || failed(ctxOrFailure))
      return rewriter.notifyMatchFailure(
          op, "unsupported shape or missing HIP context");
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    auto scalarType = RankedTensorType::get({}, dtype);
    Value scalar = hip::ConstantOp::create(
                       rewriter, loc, scalarType,
                       DenseElementsAttr::get(
                           scalarType, bits.sextOrTrunc(dtype.getWidth())))
                       ->getResult(0);
    input = packing->pack(rewriter, loc, input);
    Value init = tensor::EmptyOp::create(rewriter, loc, packing->shape, dtype);
    auto modulus = hip::ModOp::create(rewriter, loc, context, input, scalar,
                                      init, rewriter.getI64IntegerAttr(0));
    rewriter.replaceOp(
        op, packing->restore(rewriter, loc, modulus->getResult(0), result));
    return success();
  }
};

} // namespace

void hip::pytorch::populateArithmeticPatterns(RewritePatternSet &patterns,
                                              const TypeConverter &converter) {
  patterns.add<BinaryLowering<Torch::AtenAddTensorOp, hip::AddOp>,
               BinaryLowering<Torch::AtenSubTensorOp, hip::SubOp>,
               BinaryLowering<Torch::AtenMulTensorOp, hip::MulOp>,
               BinaryLowering<Torch::AtenDivTensorOp, hip::DivOp>,
               ScalarLowering<Torch::AtenDivScalarOp, hip::DivOp>,
               ScalarLowering<Torch::AtenAddScalarOp, hip::AddOp>,
               ScalarLowering<Torch::AtenSubScalarOp, hip::SubOp>,
               ScalarLowering<Torch::AtenRsubScalarOp, hip::SubOp>,
               TensorBasePowLowering<Torch::AtenPowTensorScalarOp>,
               TensorBasePowLowering<Torch::AtenPowTensorTensorOp>,
               OuterLowering, IntegerRemainderLowering,
               ScalarLowering<Torch::AtenMulScalarOp, hip::MulOp>,
               UnaryLowering<Torch::AtenExpOp, hip::ExpOp>,
               UnaryLowering<Torch::AtenAtanOp, hip::AtanOp>,
               UnaryLowering<Torch::AtenSinOp, hip::SinOp>,
               UnaryLowering<Torch::AtenCosOp, hip::CosOp>,
               UnaryLowering<Torch::AtenSqrtOp, hip::SqrtOp>,
               UnaryLowering<Torch::AtenAbsOp, hip::AbsOp>,
               UnaryLowering<Torch::AtenTanhOp, hip::TanhOp>,
               UnaryLowering<Torch::AtenErfOp, hip::ErfOp>,
               UnaryLowering<Torch::AtenNegOp, hip::NegOp>, GeluLowering,
               RsqrtLowering, MaskedFillScalarLowering,
               ModTensorLowering<Torch::AtenFmodTensorOp, 1>,
               ModTensorLowering<Torch::AtenRemainderTensorOp, 0>,
               DivFloorLowering, ScalarBasePowLowering<Torch::AtenPowScalarOp>,
               ScalarBasePowLowering<Torch::AtenPowTensorTensorOp>>(
      converter, patterns.getContext());
}
