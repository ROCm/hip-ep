/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/CompileDevice.h"
#include "Conversion/TorchToHip/Patterns.h"
#include "Conversion/TorchToHip/TorchShape.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"

#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

class LiteralLowering
    : public OpConversionPattern<Torch::ValueTensorLiteralOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::ValueTensorLiteralOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    ElementsAttr value = op.getValue();
    auto valueType = dyn_cast<RankedTensorType>(value.getType());
    if (!type || !type.hasStaticShape() || !valueType ||
        valueType.getShape() != type.getShape())
      return op.emitOpError(
          "requires a dense literal with the declared static shape");

    DenseElementsAttr literal;
    if (auto resource = dyn_cast<DenseResourceElementsAttr>(value)) {
      auto *blob = resource.getRawHandle().getBlob();
      // Torch-MLIR resource blobs carry one byte per bool, while MLIR's dense
      // bool attributes are bit-packed.
      if (!blob || type.getElementType().isInteger(1) ||
          !DenseElementsAttr::isValidRawBuffer(type, blob->getData()))
        return op.emitOpError(
            "has a missing or unsupported dense resource payload");
      literal = DenseElementsAttr::getFromRawBuffer(type, blob->getData());
    } else {
      literal = dyn_cast<DenseElementsAttr>(value);
    }
    if (!literal)
      return op.emitOpError("requires an inline or embedded resource literal");
    if (literal.getType() != type) {
      auto sourceType = dyn_cast<IntegerType>(literal.getElementType());
      auto targetType = dyn_cast<IntegerType>(type.getElementType());
      if (!sourceType || !targetType ||
          sourceType.getWidth() != targetType.getWidth())
        return op.emitOpError(
            "has inconsistent tensor and literal element types");
      literal = literal.bitcast(targetType);
    }
    rewriter.replaceOpWithNewOp<hip::ConstantOp>(op, type, literal);
    return success();
  }
};

class FloatConstantLowering
    : public OpConversionPattern<Torch::ConstantFloatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::ConstantFloatOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, op.getValueAttr());
    return success();
  }
};

class ArangeLowering
    : public OpConversionPattern<Torch::AtenArangeStartStepOp> {
  using OpConversionPattern::OpConversionPattern;

  // arange(start, end, 1) with a constant start and a run-time end. The length
  // is end - start, a size the shape proofs can follow.
  LogicalResult lowerDynamic(Torch::AtenArangeStartStepOp op,
                             OneToNOpAdaptor adaptor, RankedTensorType type,
                             ConversionPatternRewriter &rewriter) const {
    int64_t start, step;
    ValueRange end = adaptor.getEnd();
    Type element = type.getElementType();
    if (!matchPattern(op.getStart(), Torch::m_TorchConstantInt(&start)) ||
        !matchPattern(op.getStep(), Torch::m_TorchConstantInt(&step)) ||
        start < 0 || step != 1 || end.size() != 1 ||
        !end.front().getType().isSignlessInteger(64) ||
        !(element.isSignlessInteger(64) || element.isSignlessInteger(32)))
      return rewriter.notifyMatchFailure(
          op, "requires a nonnegative constant start, unit step, an integer "
              "dtype and a run-time end");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Location loc = op.getLoc();
    OpFoldResult endSize =
        hip::pytorch::toIndexSize(rewriter, loc, end.front());
    OpFoldResult length = endSize;
    if (start != 0) {
      Value startIndex =
          arith::ConstantIndexOp::create(rewriter, loc, start).getResult();
      length = arith::SubIOp::create(
                   rewriter, loc,
                   getValueOrCreateConstantIndexOp(rewriter, loc, endSize),
                   startIndex)
                   .getResult();
    }
    FailureOr<Value> init =
        hip::pytorch::createEmpty(rewriter, op, type, {length});
    if (failed(init))
      return failure();

    auto scalarType = RankedTensorType::get({}, element);
    auto scalar = [&](Value value) -> Value {
      return tensor::FromElementsOp::create(rewriter, loc, scalarType, value);
    };
    auto constant = [&](int64_t value) -> Value {
      return hip::ConstantOp::create(
                 rewriter, loc, scalarType,
                 DenseElementsAttr::get(
                     scalarType,
                     APInt(cast<IntegerType>(element).getWidth(), value,
                           /*isSigned=*/true)))
          .getResult();
    };
    Value limit = end.front();
    if (element.isSignlessInteger(32))
      limit = arith::TruncIOp::create(rewriter, loc, element, limit);
    auto range =
        hip::RangeOp::create(rewriter, loc, *ctxOrFailure, constant(start),
                             scalar(limit), constant(step), *init);
    rewriter.replaceOp(op, range->getResults());
    return success();
  }

  LogicalResult
  matchAndRewrite(Torch::AtenArangeStartStepOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    // A range whose end is a run-time size, such as the positions of a
    // sequence of dynamic length.
    const bool dynamicLength =
        type && type.getRank() == 1 && type.isDynamicDim(0);
    if (!type || type.getRank() != 1 ||
        (!dynamicLength && type.getDimSize(0) == 0))
      return rewriter.notifyMatchFailure(
          op, "requires a nonempty one-dimensional range");
    Type element = type.getElementType();
    if (!element.isF32() && !element.isSignlessInteger(32) &&
        !element.isSignlessInteger(64))
      return rewriter.notifyMatchFailure(op,
                                         "requires an f32, i32, or i64 range");

    Type sourceElement =
        cast<Torch::ValueTensorType>(op.getResult().getType()).getDtype();
    if (!sourceElement.isF32() && !sourceElement.isSignedInteger(32) &&
        !sourceElement.isSignedInteger(64))
      return rewriter.notifyMatchFailure(
          op, "requires signed integer or FP32 Torch elements");
    const auto dtype = Torch::getScalarTypeForType(sourceElement);
    int64_t dtypeOperand;
    if (isa<Torch::NoneType>(op.getDtype().getType())) {
      if (!sourceElement.isSignedInteger(64))
        return rewriter.notifyMatchFailure(
            op, "requires an explicit dtype for this range");
    } else if (!matchPattern(op.getDtype(),
                             Torch::m_TorchConstantInt(&dtypeOperand)) ||
               dtypeOperand != static_cast<int64_t>(dtype)) {
      return rewriter.notifyMatchFailure(
          op, "requires a constant dtype matching the range");
    }

    int64_t layout;
    bool pin;
    if (!hip::pytorch::isCompileDevice(op.getDevice(),
                                       /*noneInheritsInput=*/false) ||
        (!isa<Torch::NoneType>(op.getLayout().getType()) &&
         (!matchPattern(op.getLayout(), Torch::m_TorchConstantInt(&layout)) ||
          layout != 0)) ||
        (!isa<Torch::NoneType>(op.getPinMemory().getType()) &&
         (!matchPattern(op.getPinMemory(), Torch::m_TorchConstantBool(&pin)) ||
          pin)))
      return rewriter.notifyMatchFailure(
          op, "requires an unpinned strided ROCm range");

    if (dynamicLength)
      return lowerDynamic(op, adaptor, type, rewriter);

    // A range over float constants, such as the pixel centers of a position
    // grid: arange(0.5, 32). hip.range takes float bounds, so it lowers like
    // the integer one, as long as the bounds and the step are exactly FP32.
    auto floating = [](Value value) {
      return isa_and_nonnull<Torch::ConstantFloatOp>(value.getDefiningOp());
    };
    if (element.isF32() && (floating(op.getStart()) || floating(op.getEnd()) ||
                            floating(op.getStep()))) {
      auto number = [](Value value, double &out) {
        int64_t integer;
        if (matchPattern(value, Torch::m_TorchConstantInt(&integer))) {
          out = static_cast<double>(integer);
          return true;
        }
        return matchPattern(value, Torch::m_TorchConstantFloat(&out));
      };
      double first, limit, delta;
      auto exact = [](double value) {
        return std::isfinite(value) &&
               static_cast<double>(static_cast<float>(value)) == value;
      };
      if (!number(op.getStart(), first) || !number(op.getEnd(), limit) ||
          !number(op.getStep(), delta) || delta == 0 || !exact(first) ||
          !exact(limit) || !exact(delta))
        return rewriter.notifyMatchFailure(
            op, "requires exactly representable FP32 range bounds");
      double count = std::ceil((limit - first) / delta);
      if (count < 1 || count != static_cast<double>(type.getDimSize(0)))
        return op.emitOpError("range length disagrees with the result shape");
      FailureOr<Value> context = hip::getContextArg(op, rewriter);
      if (failed(context))
        return failure();
      Location loc = op.getLoc();
      auto scalarType = RankedTensorType::get({}, element);
      auto constant = [&](double value) -> Value {
        return hip::ConstantOp::create(
                   rewriter, loc, scalarType,
                   DenseElementsAttr::get(
                       scalarType,
                       rewriter.getF32FloatAttr(static_cast<float>(value))))
            .getResult();
      };
      Value init =
          tensor::EmptyOp::create(rewriter, loc, type.getShape(), element);
      auto range =
          hip::RangeOp::create(rewriter, loc, *context, constant(first),
                               constant(limit), constant(delta), init);
      rewriter.replaceOp(op, range->getResults());
      return success();
    }

    int64_t start, end, step;
    if (!matchPattern(op.getStart(), Torch::m_TorchConstantInt(&start)) ||
        !matchPattern(op.getEnd(), Torch::m_TorchConstantInt(&end)) ||
        !matchPattern(op.getStep(), Torch::m_TorchConstantInt(&step)) ||
        step == 0 || (step > 0 ? start >= end : start <= end))
      return rewriter.notifyMatchFailure(
          op, "requires constant integer bounds and a valid step");

    auto widen = [](int64_t value) {
      return APInt(64, static_cast<uint64_t>(value)).sext(128);
    };
    APInt first = widen(start);
    APInt limit = widen(end);
    APInt delta = widen(step);
    APInt distance = step > 0 ? limit - first : first - limit;
    APInt stride = step > 0 ? delta : -delta;
    APInt count = (distance + stride - 1).udiv(stride);
    if (count != static_cast<uint64_t>(type.getDimSize(0)))
      return op.emitOpError("range length disagrees with the result shape");
    APInt offset = (count - 1) * delta;
    APInt last = first + offset;

    if (element.isF32()) {
      // Keep the integer bounds and the kernel arithmetic exact in FP32.
      APInt maxExact = widen(int64_t{1} << 24);
      for (const APInt &value : {first, limit, delta, offset, last})
        if (value.abs().ugt(maxExact))
          return op.emitOpError("range integers exceed exact FP32 precision");
    } else {
      unsigned width = cast<IntegerType>(element).getWidth();
      if (!first.isSignedIntN(width) || !limit.isSignedIntN(width) ||
          !delta.isSignedIntN(width) || !last.isSignedIntN(width) ||
          !offset.isSignedIntN(64))
        return op.emitOpError("range values exceed the integer kernel width");
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Location loc = op.getLoc();
    auto scalarType = RankedTensorType::get({}, element);
    auto scalarTensor = [&](const APInt &integer) -> Value {
      DenseElementsAttr literal;
      if (auto fp = dyn_cast<FloatType>(element)) {
        APFloat number(fp.getFloatSemantics());
        number.convertFromAPInt(integer, /*IsSigned=*/true,
                                APFloat::rmNearestTiesToEven);
        literal = DenseElementsAttr::get(scalarType, number);
      } else {
        literal = DenseElementsAttr::get(
            scalarType, integer.trunc(cast<IntegerType>(element).getWidth()));
      }
      return hip::ConstantOp::create(rewriter, loc, scalarType, literal)
          .getResult();
    };
    Value startTensor = scalarTensor(first);
    Value limitTensor = scalarTensor(limit);
    Value deltaTensor = scalarTensor(delta);
    Value init =
        tensor::EmptyOp::create(rewriter, loc, type.getShape(), element);
    auto range = hip::RangeOp::create(rewriter, loc, *ctxOrFailure, startTensor,
                                      limitTensor, deltaTensor, init);
    rewriter.replaceOp(op, range->getResults());
    return success();
  }
};

// arange(end) and arange(start, end) are arange(start, end, 1). Rewriting them
// onto the three-operand form keeps one set of range checks and one hip.range
// lowering.
template <typename TorchOp>
class ArangeDefaultStepLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type element =
        cast<Torch::ValueTensorType>(op.getResult().getType()).getDtype();
    // Float bounds make a float range; keep the unit step the same kind.
    auto isFloat = [](Value value) {
      return isa<Torch::FloatType>(value.getType());
    };
    bool floating = isFloat(op.getEnd());
    Value start;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenArangeStartOp>) {
      start = op.getStart();
      floating |= isFloat(start);
    }
    auto number = [&](int64_t value) -> Value {
      if (floating)
        return Torch::ConstantFloatOp::create(
            rewriter, loc,
            rewriter.getF64FloatAttr(static_cast<double>(value)));
      return Torch::ConstantIntOp::create(rewriter, loc,
                                          rewriter.getI64IntegerAttr(value));
    };
    if (!start)
      start = number(0);
    Value step = number(1);

    // A missing dtype means int64 for integer bounds and the default float
    // type for float bounds; the three-operand lowering wants it spelled out
    // unless it is int64.
    Value dtype = op.getDtype();
    if (isa<Torch::NoneType>(dtype.getType()) && !element.isSignedInteger(64))
      dtype = Torch::ConstantIntOp::create(
          rewriter, loc,
          rewriter.getI64IntegerAttr(
              static_cast<int64_t>(Torch::getScalarTypeForType(element))));
    rewriter.replaceOpWithNewOp<Torch::AtenArangeStartStepOp>(
        op, op.getType(), start, op.getEnd(), step, dtype, op.getLayout(),
        op.getDevice(), op.getPinMemory());
    return success();
  }
};

template <typename TorchOp>
class ParameterConstantLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithMultiple(op, {ValueRange()});
    return success();
  }
};

} // namespace

void hip::pytorch::populateConstantPatterns(RewritePatternSet &patterns,
                                            const TypeConverter &converter) {
  patterns.add<LiteralLowering, FloatConstantLowering, ArangeLowering,
               ArangeDefaultStepLowering<Torch::AtenArangeOp>,
               ArangeDefaultStepLowering<Torch::AtenArangeStartOp>,
               ParameterConstantLowering<Torch::ConstantDeviceOp>,
               ParameterConstantLowering<Torch::ConstantStrOp>>(
      converter, patterns.getContext());
}
