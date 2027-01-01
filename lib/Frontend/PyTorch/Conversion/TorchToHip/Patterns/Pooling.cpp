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
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"

#include <limits>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

bool readWindow(Value value, SmallVectorImpl<int64_t> &window,
                unsigned dimensions, int64_t minimum, bool allowEmpty = false) {
  if (!matchPattern(value, Torch::m_TorchListOfConstantInts(window)))
    return false;
  if (window.empty())
    return allowEmpty;
  if (window.size() == 1 && dimensions == 2)
    window.push_back(window.front());
  return window.size() == dimensions &&
         llvm::all_of(window, [&](int64_t entry) {
           return entry >= minimum &&
                  entry <= std::numeric_limits<int32_t>::max();
         });
}

/// Positive int32 extents; with `allowDynamicBatch` the batch may be dynamic
/// while the window geometry stays compile-time.
bool isStaticPoolingTensor(RankedTensorType type, unsigned dimensions,
                           bool allowDynamicBatch = false) {
  return type && type.getRank() == dimensions + 2 &&
         llvm::all_of(llvm::enumerate(type.getShape()), [&](auto entry) {
           if (allowDynamicBatch && entry.index() == 0 &&
               ShapedType::isDynamic(entry.value()))
             return true;
           return entry.value() > 0 &&
                  entry.value() <= std::numeric_limits<int32_t>::max();
         });
}

/// A dynamic batch is read from `batchFrom`, which shares the batch of every
/// tensor of a pooling.
Value makeEmpty(OpBuilder &builder, Location loc, RankedTensorType type,
                Value batchFrom = {}) {
  if (type.hasStaticShape())
    return tensor::EmptyOp::create(builder, loc, type.getShape(),
                                   type.getElementType());
  return tensor::EmptyOp::create(
      builder, loc, type.getShape(), type.getElementType(),
      ValueRange{tensor::DimOp::create(builder, loc, batchFrom, 0)});
}

Value halfScalar(OpBuilder &builder, Location loc, double value) {
  auto type = RankedTensorType::get({}, builder.getF16Type());
  auto scalar = builder.getFloatAttr(type.getElementType(), value);
  return hip::ConstantOp::create(builder, loc, type,
                                 DenseElementsAttr::get(type, scalar))
      .getResult();
}

class AdaptiveMaxPoolLowering
    : public OpConversionPattern<Torch::AtenAdaptiveMaxPool2dOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenAdaptiveMaxPool2dOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op->getResult(1).use_empty() || adaptor.getSelf().size() != 1)
      return rewriter.notifyMatchFailure(op, "requires unused indices");
    Value input = adaptor.getSelf().front();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    SmallVector<int64_t> sizes;
    if (!isStaticPoolingTensor(type, 2) || !isStaticPoolingTensor(result, 2) ||
        !type.getElementType().isF16() ||
        result.getElementType() != type.getElementType() ||
        !readWindow(op.getOutputSize(), sizes, 2, 1) ||
        type.getShape().take_front(2) != result.getShape().take_front(2) ||
        result.getDimSize(2) != sizes[0] || result.getDimSize(3) != sizes[1] ||
        type.getDimSize(2) % sizes[0] || type.getDimSize(3) % sizes[1])
      return rewriter.notifyMatchFailure(
          op, "requires static FP16 equal-sized pooling bins");
    SmallVector<int64_t> kernel{type.getDimSize(2) / sizes[0],
                                type.getDimSize(3) / sizes[1]};
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Location loc = op.getLoc();
    Value context = *ctxOrFailure;
    SmallVector<NamedAttribute> attrs{
        rewriter.getNamedAttr("pool_mode", rewriter.getI64IntegerAttr(1)),
        rewriter.getNamedAttr("kernel_shape", rewriter.getI64ArrayAttr(kernel)),
        rewriter.getNamedAttr("strides", rewriter.getI64ArrayAttr(kernel)),
        rewriter.getNamedAttr("pads", rewriter.getI64ArrayAttr({0, 0, 0, 0})),
        rewriter.getNamedAttr("dilations", rewriter.getI64ArrayAttr({1, 1})),
        rewriter.getNamedAttr("ceil_mode", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("storage_order", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("count_include_pad",
                              rewriter.getI64IntegerAttr(0))};
    auto pool = [&](Value v) -> Value {
      return hip::PoolOp::create(
                 rewriter, loc, TypeRange{result},
                 ValueRange{context, v, makeEmpty(rewriter, loc, result)},
                 attrs)
          .getResult(0);
    };
    auto boolType = [&](RankedTensorType t) {
      return RankedTensorType::get(t.getShape(), rewriter.getI1Type());
    };
    Value pooled = pool(input);
    Value nan = hip::IsNaNOp::create(rewriter, loc, context, input,
                                     makeEmpty(rewriter, loc, boolType(type)))
                    .getResult(0);
    Value zero = halfScalar(rewriter, loc, 0),
          one = halfScalar(rewriter, loc, 1);
    Value mask = hip::WhereOp::create(rewriter, loc, context, nan, one, zero,
                                      makeEmpty(rewriter, loc, type))
                     ->getResult(0);
    Value marker = pool(mask);
    Value any = hip::LessOp::create(rewriter, loc, context, zero, marker,
                                    makeEmpty(rewriter, loc, boolType(result)))
                    .getResult(0);
    Value output =
        hip::WhereOp::create(
            rewriter, loc, context, any,
            halfScalar(rewriter, loc, std::numeric_limits<double>::quiet_NaN()),
            pooled, makeEmpty(rewriter, loc, result))
            ->getResult(0);
    rewriter.replaceOpWithMultiple(op, {ValueRange{output}, {}});
    return success();
  }
};
Value elementScalar(OpBuilder &builder, Location loc, Type element,
                    double value) {
  auto type = RankedTensorType::get({}, element);
  return hip::ConstantOp::create(
             builder, loc, type,
             DenseElementsAttr::get(type, builder.getFloatAttr(element, value)))
      .getResult();
}

/// Adaptive average pooling over bins of equal size is an ordinary average
/// pool whose kernel and stride are the bin; a 1x1 output is the global
/// average, which has its own single kernel. Uneven bins overlap and are left
/// unlowered.
class AdaptiveAvgPoolLowering
    : public OpConversionPattern<Torch::AtenAdaptiveAvgPool2dOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenAdaptiveAvgPool2dOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1)
      return failure();
    Value input = adaptor.getSelf().front();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    SmallVector<int64_t> sizes;
    if (!isStaticPoolingTensor(type, 2, true) ||
        !isStaticPoolingTensor(result, 2, true) ||
        type.isDynamicDim(0) != result.isDynamicDim(0) ||
        (!type.getElementType().isF16() && !type.getElementType().isF32()) ||
        result.getElementType() != type.getElementType() ||
        !readWindow(op.getOutputSize(), sizes, 2, 1) ||
        type.getShape().take_front(2) != result.getShape().take_front(2) ||
        result.getDimSize(2) != sizes[0] || result.getDimSize(3) != sizes[1] ||
        type.getDimSize(2) % sizes[0] || type.getDimSize(3) % sizes[1])
      return rewriter.notifyMatchFailure(
          op, "requires static FP16 or FP32 equal-sized pooling bins");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Location loc = op.getLoc();
    Value init = makeEmpty(rewriter, loc, result, input);
    if (sizes[0] == 1 && sizes[1] == 1) {
      rewriter.replaceOp(
          op, hip::GlobalPoolOp::create(
                  rewriter, loc, TypeRange{result}, *ctxOrFailure, input, init,
                  rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(2))
                  .getResult(0));
      return success();
    }
    SmallVector<int64_t> kernel{type.getDimSize(2) / sizes[0],
                                type.getDimSize(3) / sizes[1]};
    SmallVector<NamedAttribute> attrs{
        rewriter.getNamedAttr("pool_mode", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("kernel_shape", rewriter.getI64ArrayAttr(kernel)),
        rewriter.getNamedAttr("strides", rewriter.getI64ArrayAttr(kernel)),
        rewriter.getNamedAttr("pads", rewriter.getI64ArrayAttr({0, 0, 0, 0})),
        rewriter.getNamedAttr("dilations", rewriter.getI64ArrayAttr({1, 1})),
        rewriter.getNamedAttr("ceil_mode", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("storage_order", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("count_include_pad",
                              rewriter.getI64IntegerAttr(0))};
    rewriter.replaceOp(
        op, hip::PoolOp::create(rewriter, loc, TypeRange{result},
                                ValueRange{*ctxOrFailure, input, init}, attrs)
                .getResult(0));
    return success();
  }
};

template <typename TorchOp, unsigned Dimensions, bool Max>
class PoolLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1)
      return failure();
    constexpr bool hasIndices =
        std::is_same_v<TorchOp, Torch::AtenMaxPool2dWithIndicesOp>;
    if constexpr (hasIndices)
      if (!op->getResult(1).use_empty())
        return rewriter.notifyMatchFailure(op, "pool indices are unsupported");
    Value input = adaptor.getSelf().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op->getResult(0));
    if (!isStaticPoolingTensor(inputType, Dimensions, true) ||
        !isStaticPoolingTensor(resultType, Dimensions, true) ||
        inputType.isDynamicDim(0) != resultType.isDynamicDim(0) ||
        resultType.getElementType() != inputType.getElementType() ||
        inputType.getShape().take_front(2) !=
            resultType.getShape().take_front(2))
      return rewriter.notifyMatchFailure(
          op, "requires static pooling with matching N/C and dtype");
    Type element = inputType.getElementType();
    if (!element.isF16() && !element.isF32())
      return rewriter.notifyMatchFailure(op,
                                         "unsupported pooling element type");

    SmallVector<int64_t> kernel, strides, padding, dilation;
    bool ceilMode;
    bool countIncludePad = false;
    if (!readWindow(op.getKernelSize(), kernel, Dimensions, 1) ||
        !readWindow(op.getStride(), strides, Dimensions, 1,
                    /*allowEmpty=*/true) ||
        !readWindow(op.getPadding(), padding, Dimensions, 0) ||
        !matchPattern(op.getCeilMode(), Torch::m_TorchConstantBool(&ceilMode)))
      return rewriter.notifyMatchFailure(op,
                                         "requires constant pooling geometry");
    if constexpr (Max) {
      if (!readWindow(op.getDilation(), dilation, Dimensions, 1))
        return rewriter.notifyMatchFailure(
            op, "requires constant pooling dilation");
    } else {
      if constexpr (std::is_same_v<TorchOp, Torch::AtenAvgPool2dOp> ||
                    std::is_same_v<TorchOp, Torch::AtenAvgPool3dOp>)
        if (!isa<Torch::NoneType>(op.getDivisorOverride().getType()))
          return rewriter.notifyMatchFailure(op,
                                             "divisor_override is unsupported");
      if (!matchPattern(op.getCountIncludePad(),
                        Torch::m_TorchConstantBool(&countIncludePad)))
        return rewriter.notifyMatchFailure(
            op, "requires constant count_include_pad");
      dilation.assign(Dimensions, 1);
    }
    if (strides.empty())
      strides = kernel;

    // Without padding nothing but the ceil-mode overhang could count as padded,
    // and PyTorch's divisor stops at the declared padding, so it is the number
    // of elements inside the input: the same as not counting padding at all.
    // This is how a pool wider than its input, such as EfficientNet's
    // AvgPool2d(1280, ceil_mode=True) over a 7x7 map, averages the map.
    if (countIncludePad &&
        llvm::all_of(padding, [](int64_t pad) { return pad == 0; }))
      countIncludePad = false;

    // PyTorch omits a final ceil-mode window that starts in right padding.
    for (unsigned axis = 0; axis < Dimensions; ++axis) {
      int64_t extent = inputType.getDimSize(axis + 2);
      int64_t effective = (kernel[axis] - 1) * dilation[axis] + 1;
      int64_t numerator = extent + 2 * padding[axis] - effective;
      if (ceilMode)
        numerator += strides[axis] - 1;
      if (numerator < 0)
        return op.emitOpError("pooling window does not produce an output");
      int64_t expected = numerator / strides[axis] + 1;
      if (ceilMode && (expected - 1) * strides[axis] >= extent + padding[axis])
        --expected;
      // The HIP divisor counts the entire window when padding is included.
      // In ceil mode PyTorch excludes samples past the declared right padding.
      if (countIncludePad && ceilMode &&
          (expected - 1) * strides[axis] + effective >
              extent + 2 * padding[axis])
        return rewriter.notifyMatchFailure(
            op, "ceil-mode average pooling crosses the explicit padding");
      if (resultType.getDimSize(axis + 2) != expected)
        return op.emitOpError("output shape disagrees with pooling geometry");
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    SmallVector<int64_t> symmetricPads(padding);
    symmetricPads.append(padding.begin(), padding.end());
    SmallVector<NamedAttribute> attrs{
        rewriter.getNamedAttr("pool_mode",
                              rewriter.getI64IntegerAttr(Max ? 1 : 0)),
        rewriter.getNamedAttr("kernel_shape", rewriter.getI64ArrayAttr(kernel)),
        rewriter.getNamedAttr("strides", rewriter.getI64ArrayAttr(strides)),
        rewriter.getNamedAttr("pads", rewriter.getI64ArrayAttr(symmetricPads)),
        rewriter.getNamedAttr("dilations", rewriter.getI64ArrayAttr(dilation)),
        rewriter.getNamedAttr("ceil_mode",
                              rewriter.getI64IntegerAttr(ceilMode)),
        rewriter.getNamedAttr("storage_order", rewriter.getI64IntegerAttr(0)),
        rewriter.getNamedAttr("count_include_pad",
                              rewriter.getI64IntegerAttr(countIncludePad))};
    auto pool = [&](Value data, RankedTensorType type) {
      Value init = makeEmpty(rewriter, loc, type, input);
      return hip::PoolOp::create(rewriter, loc, TypeRange{type},
                                 ValueRange{context, data, init}, attrs)
          .getResult(0);
    };
    Value pooled = pool(input, resultType);
    if constexpr (!Max) {
      rewriter.replaceOp(op, pooled);
      return success();
    }
    auto boolTensor = [&](RankedTensorType type) {
      return RankedTensorType::get(type.getShape(), rewriter.getI1Type());
    };

    // The shared pool skips NaNs. Pool a validity marker through the same
    // windows so aten.max_pool2d propagates NaN without a runtime change.
    // The marker is FP16 whatever the input type, as the comparison below has
    // a kernel for FP16 only.
    auto markerType =
        RankedTensorType::get(inputType.getShape(), rewriter.getF16Type());
    auto pooledMarkerType =
        RankedTensorType::get(resultType.getShape(), rewriter.getF16Type());
    Value isNaN = hip::IsNaNOp::create(
                      rewriter, loc, context, input,
                      makeEmpty(rewriter, loc, boolTensor(inputType), input))
                      .getResult(0);
    Value zero = halfScalar(rewriter, loc, 0);
    Value one = halfScalar(rewriter, loc, 1);
    // The pool's maximum starts at -FLT_MAX, which an FP16 store rounds to
    // -inf but an FP32 store keeps, so an FP32 window of -inf alone would not
    // give PyTorch's -inf. The FP32 marker is 2 for NaN, 0 for -inf and 1
    // otherwise; a pooled marker below 1 then means a window of -inf alone.
    Value nanMarker = one, otherMarker = zero, nanThreshold = zero;
    Value negativeInfinity;
    if (element.isF32()) {
      nanMarker = halfScalar(rewriter, loc, 2);
      nanThreshold = one;
      negativeInfinity = elementScalar(
          rewriter, loc, element, -std::numeric_limits<double>::infinity());
      Value isNegativeInf =
          hip::EqualOp::create(
              rewriter, loc, context, input, negativeInfinity,
              makeEmpty(rewriter, loc, boolTensor(inputType), input))
              .getResult(0);
      otherMarker =
          hip::WhereOp::create(rewriter, loc, context, isNegativeInf, zero, one,
                               makeEmpty(rewriter, loc, markerType, input))
              .getResult(0);
    }
    Value marked = hip::WhereOp::create(
                       rewriter, loc, context, isNaN, nanMarker, otherMarker,
                       makeEmpty(rewriter, loc, markerType, input))
                       .getResult(0);
    Value pooledMarker = pool(marked, pooledMarkerType);
    Value anyNaN = hip::LessOp::create(
                       rewriter, loc, context, nanThreshold, pooledMarker,
                       makeEmpty(rewriter, loc, boolTensor(resultType), input))
                       .getResult(0);
    if (negativeInfinity) {
      Value allNegativeInf =
          hip::LessOp::create(
              rewriter, loc, context, pooledMarker, one,
              makeEmpty(rewriter, loc, boolTensor(resultType), input))
              .getResult(0);
      pooled = hip::WhereOp::create(rewriter, loc, context, allNegativeInf,
                                    negativeInfinity, pooled,
                                    makeEmpty(rewriter, loc, resultType, input))
                   ->getResult(0);
    }
    Value output = hip::WhereOp::create(
                       rewriter, loc, context, anyNaN,
                       elementScalar(rewriter, loc, element,
                                     std::numeric_limits<double>::quiet_NaN()),
                       pooled, makeEmpty(rewriter, loc, resultType, input))
                       ->getResult(0);
    if constexpr (hasIndices)
      rewriter.replaceOpWithMultiple(op, {ValueRange{output}, {}});
    else
      rewriter.replaceOp(op, output);
    return success();
  }
};

} // namespace

void hip::pytorch::populatePoolingPatterns(RewritePatternSet &patterns,
                                           const TypeConverter &converter) {
  patterns.add<AdaptiveMaxPoolLowering, AdaptiveAvgPoolLowering,
               PoolLowering<Torch::AtenMaxPool2dWithIndicesOp, 2, true>,
               PoolLowering<Torch::AtenMaxPool1dOp, 1, true>,
               PoolLowering<Torch::AtenMaxPool2dOp, 2, true>,
               PoolLowering<Torch::AtenAvgPool1dOp, 1, false>,
               PoolLowering<Torch::AtenAvgPool2dOp, 2, false>,
               PoolLowering<Torch::AtenAvgPool3dOp, 3, false>>(
      converter, patterns.getContext());
}
