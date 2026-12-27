/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/Patterns.h"

#include "Conversion/TorchToHip/CastCodes.h"
#include "Conversion/TorchToHip/TorchShape.h"
#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Traits.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/STLExtras.h"

#include <cmath>
#include <limits>
#include <optional>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

bool isPositiveTensor(RankedTensorType type) {
  return type && llvm::all_of(type.getShape(), [](int64_t dim) {
           return dim > 0 || ShapedType::isDynamic(dim);
         });
}

class ScaledDotProductAttentionLowering
    : public OpConversionPattern<Torch::AtenScaledDotProductAttentionOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenScaledDotProductAttentionOp op,
                  OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto dropout = op.getDropoutP().getDefiningOp<Torch::ConstantFloatOp>();
    bool causal;
    bool enableGqa;
    if (!dropout || !dropout.getValueAttr().getValue().isZero() ||
        !matchPattern(op.getIsCausal(), Torch::m_TorchConstantBool(&causal)) ||
        !matchPattern(op.getEnableGqa(),
                      Torch::m_TorchConstantBool(&enableGqa)) ||
        enableGqa)
      return rewriter.notifyMatchFailure(
          op, "requires zero dropout and matching heads");

    // A missing scale means 1/sqrt(head_dim); anything but a literal is
    // rejected because the factor is folded into a constant.
    std::optional<double> explicitScale;
    if (!isa<Torch::NoneType>(op.getScale().getType())) {
      auto scaleConstant =
          op.getScale().getDefiningOp<Torch::ConstantFloatOp>();
      if (!scaleConstant ||
          !std::isfinite(scaleConstant.getValueAttr().getValueAsDouble()))
        return rewriter.notifyMatchFailure(op,
                                           "requires a constant finite scale");
      explicitScale = scaleConstant.getValueAttr().getValueAsDouble();
    }

    if (adaptor.getQuery().size() != 1 || adaptor.getKey().size() != 1 ||
        adaptor.getValue().size() != 1 || adaptor.getAttnMask().size() > 1)
      return rewriter.notifyMatchFailure(
          op, "requires Q, K, V and at most one mask");

    Value query = adaptor.getQuery().front();
    Value key = adaptor.getKey().front();
    Value value = adaptor.getValue().front();
    auto queryType = dyn_cast<RankedTensorType>(query.getType());
    auto keyType = dyn_cast<RankedTensorType>(key.getType());
    auto valueType = dyn_cast<RankedTensorType>(value.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!isPositiveTensor(queryType) || !isPositiveTensor(keyType) ||
        !isPositiveTensor(valueType) || !isPositiveTensor(resultType) ||
        queryType.getRank() != 4 || keyType.getRank() != 4 ||
        valueType.getRank() != 4 || queryType.isDynamicDim(3) ||
        valueType.isDynamicDim(3))
      return rewriter.notifyMatchFailure(
          op, "requires rank-four tensors with a static head size");

    // A dynamic extent must be proven equal to the extent it has to match, so
    // the matrix products never read past an operand.
    auto same = [&](Value lhs, int64_t lhsDim, Value rhs, int64_t rhsDim) {
      auto lhsType = cast<RankedTensorType>(lhs.getType());
      auto rhsType = cast<RankedTensorType>(rhs.getType());
      if (!lhsType.isDynamicDim(lhsDim) && !rhsType.isDynamicDim(rhsDim))
        return lhsType.getDimSize(lhsDim) == rhsType.getDimSize(rhsDim);
      FailureOr<bool> equal =
          hip::pytorch::proveDimsEqual(lhs, lhsDim, rhs, rhsDim);
      return succeeded(equal) && *equal;
    };

    auto element = queryType.getElementType();
    SmallVector<int64_t> inferredResult{
        queryType.getDimSize(0), queryType.getDimSize(1),
        queryType.getDimSize(2), valueType.getDimSize(3)};
    if ((!element.isF16() && !element.isF32() && !element.isBF16()) ||
        keyType.getElementType() != element ||
        valueType.getElementType() != element ||
        resultType.getElementType() != element || !same(query, 0, key, 0) ||
        !same(query, 1, key, 1) || !same(key, 0, value, 0) ||
        !same(key, 1, value, 1) || !same(key, 2, value, 2) ||
        queryType.getDimSize(3) != keyType.getDimSize(3) ||
        !hip::isResultTypeCompatibleWithInferredShape(resultType,
                                                      inferredResult))
      return rewriter.notifyMatchFailure(
          op, "requires matching FP16, BF16 or FP32 Q/K/V topology and "
              "output shape, with dynamic extents proven equal");

    Location loc = op.getLoc();
    // Extents as sizes: constants for a static dimension, tensor.dim reads
    // otherwise. Every destination below is built from them, so a static graph
    // keeps the static tensor.empty it always had.
    SmallVector<OpFoldResult> queryShape =
        tensor::getMixedSizes(rewriter, loc, query);
    SmallVector<OpFoldResult> keyShape =
        tensor::getMixedSizes(rewriter, loc, key);
    SmallVector<OpFoldResult> valueShape =
        tensor::getMixedSizes(rewriter, loc, value);
    SmallVector<OpFoldResult> scoreShape{queryShape[0], queryShape[1],
                                         queryShape[2], keyShape[2]};
    SmallVector<OpFoldResult> resultShape{queryShape[0], queryShape[1],
                                          queryShape[2], valueShape[3]};
    Value mask;
    RankedTensorType maskType;
    SmallVector<OpFoldResult> maskShape;
    if (causal && !adaptor.getAttnMask().empty())
      return rewriter.notifyMatchFailure(
          op, "is_causal and an explicit mask are mutually exclusive");
    if (causal) {
      // PyTorch aligns the causal mask to the top-left corner, so query row i
      // sees keys 0..i even when the query and key lengths differ.
      // Boolean when the lengths are run-time values (see below), otherwise the
      // additive FP32 mask.
      const bool staticLengths =
          !queryType.isDynamicDim(2) && !keyType.isDynamicDim(2);
      maskType = RankedTensorType::get(
          {queryType.getDimSize(2), keyType.getDimSize(2)},
          staticLengths ? Type(rewriter.getF32Type())
                        : Type(rewriter.getI1Type()));
      maskShape = {scoreShape[2], scoreShape[3]};
    } else if (!adaptor.getAttnMask().empty()) {
      mask = adaptor.getAttnMask().front();
      maskType = dyn_cast<RankedTensorType>(mask.getType());
      SmallVector<int64_t> broadcastShape;
      SmallVector<int64_t> staticScores{
          queryType.getDimSize(0), queryType.getDimSize(1),
          queryType.getDimSize(2), keyType.getDimSize(2)};
      if (!isPositiveTensor(maskType) || maskType.getRank() < 2 ||
          maskType.getRank() > 4 ||
          (!maskType.getElementType().isSignlessInteger(1) &&
           !maskType.getElementType().isF32() &&
           maskType.getElementType() != element) ||
          !OpTrait::util::getBroadcastedShape(maskType.getShape(), staticScores,
                                              broadcastShape) ||
          !hip::isResultTypeCompatibleWithInferredShape(
              RankedTensorType::get(staticScores, element), broadcastShape))
        return rewriter.notifyMatchFailure(
            op, "requires a Boolean or floating-point mask broadcastable to "
                "scores");
      // A mask dimension that is not 1 must be the extent of the scores it
      // lines up with.
      int64_t leading = 4 - maskType.getRank();
      for (int64_t axis : llvm::seq<int64_t>(0, maskType.getRank())) {
        int64_t scoreAxis = axis + leading;
        if (maskType.getDimSize(axis) == 1)
          continue;
        Value scoreSource = scoreAxis == 3 ? key : query;
        int64_t sourceAxis = scoreAxis == 3 ? 2 : scoreAxis;
        if (!same(mask, axis, scoreSource, sourceAxis))
          return rewriter.notifyMatchFailure(
              op, "cannot prove the mask matches the score extents");
      }
      maskShape = tensor::getMixedSizes(rewriter, loc, mask);
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Value context = *ctxOrFailure;
    auto f32 = rewriter.getF32Type();
    auto i1 = rewriter.getI1Type();
    auto empty = [&](ArrayRef<OpFoldResult> shape, Type type) -> Value {
      return tensor::EmptyOp::create(rewriter, loc, shape, type);
    };
    auto scalar = [&](float data) -> Value {
      auto type = RankedTensorType::get({}, f32);
      auto attr = DenseElementsAttr::get(type, rewriter.getF32FloatAttr(data));
      return hip::ConstantOp::create(rewriter, loc, type, attr)->getResult(0);
    };
    if (causal && !maskType.hasStaticShape()) {
      // The lengths are known only at run time: keep the lower triangle of an
      // all-ones matrix and read it back as a Boolean mask.
      auto onesType = RankedTensorType::get(maskType.getShape(), f32);
      Value shape = hip::pytorch::shapeTensor(rewriter, loc, maskShape);
      Value ones = hip::ExpandOp::create(rewriter, loc, context, scalar(1.0f),
                                         shape, empty(maskShape, f32))
                       ->getResult(0);
      auto si64 = rewriter.getIntegerType(64, /*isSigned=*/true);
      Value lower = hip::TriluOp::create(rewriter, loc, onesType, context, ones,
                                         empty(maskShape, f32),
                                         rewriter.getIntegerAttr(si64, 0),
                                         rewriter.getIntegerAttr(si64, 0))
                        ->getResult(0);
      mask = hip::EqualOp::create(rewriter, loc, context, lower, scalar(1.0f),
                                  empty(maskShape, i1))
                 ->getResult(0);
    }
    auto asFloat = [&](Value input) -> Value {
      auto type = cast<RankedTensorType>(input.getType());
      if (type.getElementType().isF32())
        return input;
      constexpr int64_t float32Code = 1;
      return hip::CastOp::create(
                 rewriter, loc, context, input,
                 hip::pytorch::emptyLike(rewriter, loc, input, f32),
                 rewriter.getI64IntegerAttr(float32Code))
          ->getResult(0);
    };
    auto matmul = [&](Value lhs, Value rhs, ArrayRef<OpFoldResult> shape,
                      bool transposeRhs) -> Value {
      SmallVector<Value> operands{context, lhs, rhs, empty(shape, f32)};
      SmallVector<NamedAttribute> attrs{
          rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(0)),
          rewriter.getNamedAttr("transB",
                                rewriter.getI64IntegerAttr(transposeRhs))};
      return hip::MatmulOp::create(rewriter, loc, operands, attrs)
          ->getResult(0);
    };
    auto select = [&](Value condition, Value yes, Value no,
                      ArrayRef<OpFoldResult> shape) -> Value {
      return hip::WhereOp::create(rewriter, loc, context, condition, yes, no,
                                  empty(shape, f32))
          ->getResult(0);
    };

    Value negativeInfinity = scalar(-std::numeric_limits<float>::infinity());
    // The causal mask is generated on the device rather than expanded into a
    // host constant, whose size is quadratic in the sequence length. The trilu
    // broadcasts a single -inf over the keys after each query and zeroes the
    // rest, giving the additive mask without comparing broadcast index
    // ranges, which the runtime would first expand to the full mask shape.
    // Run-time lengths take the trilu form above, which is true where the key
    // is visible.
    if (causal && maskType.hasStaticShape()) {
      auto si64 = rewriter.getIntegerType(64, /*isSigned=*/true);
      mask = hip::TriluOp::create(rewriter, loc, maskType, context,
                                  negativeInfinity, empty(maskShape, f32),
                                  rewriter.getIntegerAttr(si64, 1),
                                  rewriter.getIntegerAttr(si64, 1))
                 ->getResult(0);
    }
    // Compute logits, softmax and the value product in FP32 for both input
    // types.
    // Separate statements fix the cast emission order.
    Value queryFloat = asFloat(query);
    Value keyFloat = asFloat(key);
    double scaleValue = explicitScale.value_or(
        1.0 / std::sqrt(static_cast<double>(queryType.getDimSize(3))));
    if (scaleValue != 1.0) {
      // Split the scale magnitude across Q and K to reduce intermediate
      // overflow.
      double scaleMagnitude = std::sqrt(std::abs(scaleValue));
      Value queryScale = scalar(std::copysign(scaleMagnitude, scaleValue));
      Value keyScale = scalar(scaleMagnitude);
      queryFloat = hip::MulOp::create(rewriter, loc, context, queryFloat,
                                      queryScale, empty(queryShape, f32))
                       ->getResult(0);
      keyFloat = hip::MulOp::create(rewriter, loc, context, keyFloat, keyScale,
                                    empty(keyShape, f32))
                     ->getResult(0);
    }
    Value scores = matmul(queryFloat, keyFloat, scoreShape, true);
    Value zero = scalar(0.0f);
    if (mask) {
      Value bias = maskType.getElementType().isSignlessInteger(1)
                       ? select(mask, zero, negativeInfinity, maskShape)
                       : asFloat(mask);
      scores = hip::AddOp::create(rewriter, loc, context, scores, bias,
                                  empty(scoreShape, f32))
                   ->getResult(0);
    }

    // PyTorch's safe softmax replaces an entire row of -inf with zeros. Such
    // a row is the one whose maximum is -inf: the maximum propagates NaN, so a
    // row holding an unrelated NaN is not treated as masked.
    SmallVector<OpFoldResult> rowShape{queryShape[0], queryShape[1],
                                       queryShape[2], rewriter.getIndexAttr(1)};
    constexpr int64_t keyAxis = 3;
    auto axesType = RankedTensorType::get({1}, rewriter.getI64Type());
    auto axesAttr =
        DenseIntElementsAttr::get(axesType, ArrayRef<int64_t>{keyAxis});
    Value axes = arith::ConstantOp::create(rewriter, loc, axesType, axesAttr);
    Value rowMax =
        hip::ReduceMaxOp::create(
            rewriter, loc, context, scores, axes, empty(rowShape, f32),
            rewriter.getI64IntegerAttr(1), rewriter.getI64IntegerAttr(0),
            rewriter.getDenseI64ArrayAttr({keyAxis}))
            ->getResult(0);
    Value allMasked =
        hip::EqualOp::create(rewriter, loc, context, rowMax, negativeInfinity,
                             empty(rowShape, i1))
            ->getResult(0);
    Value probabilities =
        hip::MiopenSoftmaxOp::create(rewriter, loc, context, scores,
                                     empty(scoreShape, f32))
            ->getResult(0);
    probabilities = select(allMasked, zero, probabilities, scoreShape);

    Value result = matmul(probabilities, asFloat(value), resultShape, false);
    if (!element.isF32()) {
      result =
          hip::CastOp::create(
              rewriter, loc, context, result, empty(resultShape, element),
              rewriter.getI64IntegerAttr(*hip::pytorch::getCastCode(element)))
              ->getResult(0);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

} // namespace

namespace mlir::hip::pytorch {

void populateAttentionPatterns(RewritePatternSet &patterns,
                               const TypeConverter &converter) {
  patterns.add<ScaledDotProductAttentionLowering>(converter,
                                                  patterns.getContext());
}

} // namespace mlir::hip::pytorch
