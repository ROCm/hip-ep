/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/Patterns.h"

#include "Conversion/TorchToHip/CastCodes.h"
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

bool isPositiveStaticTensor(RankedTensorType type) {
  return type && type.hasStaticShape() &&
         llvm::all_of(type.getShape(), [](int64_t dim) { return dim > 0; });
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
    if (!isPositiveStaticTensor(queryType) ||
        !isPositiveStaticTensor(keyType) ||
        !isPositiveStaticTensor(valueType) ||
        !isPositiveStaticTensor(resultType) || queryType.getRank() != 4 ||
        keyType.getRank() != 4 || valueType.getRank() != 4)
      return rewriter.notifyMatchFailure(
          op, "requires positive static rank-four tensors");

    auto element = queryType.getElementType();
    auto queryShape = queryType.getShape();
    auto keyShape = keyType.getShape();
    auto valueShape = valueType.getShape();
    SmallVector<int64_t> resultShape{queryShape[0], queryShape[1],
                                     queryShape[2], valueShape[3]};
    if ((!element.isF16() && !element.isF32() && !element.isBF16()) ||
        keyType.getElementType() != element ||
        valueType.getElementType() != element ||
        resultType.getElementType() != element ||
        queryShape.take_front(2) != keyShape.take_front(2) ||
        keyShape.take_front(3) != valueShape.take_front(3) ||
        queryShape[3] != keyShape[3] ||
        resultType.getShape() != ArrayRef<int64_t>(resultShape))
      return rewriter.notifyMatchFailure(op,
                                         "requires matching FP16, BF16 or FP32 "
                                         "Q/K/V topology and output shape");

    SmallVector<int64_t> scoreShape{queryShape[0], queryShape[1], queryShape[2],
                                    keyShape[2]};
    Value mask;
    RankedTensorType maskType;
    if (causal && !adaptor.getAttnMask().empty())
      return rewriter.notifyMatchFailure(
          op, "is_causal and an explicit mask are mutually exclusive");
    if (causal) {
      // PyTorch aligns the causal mask to the top-left corner, so query row i
      // sees keys 0..i even when the query and key lengths differ.
      maskType = RankedTensorType::get({scoreShape[2], scoreShape[3]},
                                       rewriter.getF32Type());
    } else if (!adaptor.getAttnMask().empty()) {
      mask = adaptor.getAttnMask().front();
      maskType = dyn_cast<RankedTensorType>(mask.getType());
      SmallVector<int64_t> broadcastShape;
      if (!isPositiveStaticTensor(maskType) || maskType.getRank() < 2 ||
          maskType.getRank() > 4 ||
          (!maskType.getElementType().isSignlessInteger(1) &&
           !maskType.getElementType().isF32() &&
           maskType.getElementType() != element) ||
          !OpTrait::util::getBroadcastedShape(maskType.getShape(), scoreShape,
                                              broadcastShape) ||
          broadcastShape != scoreShape)
        return rewriter.notifyMatchFailure(
            op, "requires a Boolean or floating-point mask broadcastable to "
                "scores");
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Location loc = op.getLoc();
    Value context = *ctxOrFailure;
    auto f32 = rewriter.getF32Type();
    auto i1 = rewriter.getI1Type();
    auto empty = [&](ArrayRef<int64_t> shape, Type type) -> Value {
      return tensor::EmptyOp::create(rewriter, loc, shape, type);
    };
    auto scalar = [&](float data) -> Value {
      auto type = RankedTensorType::get({}, f32);
      auto attr = DenseElementsAttr::get(type, rewriter.getF32FloatAttr(data));
      return hip::ConstantOp::create(rewriter, loc, type, attr)->getResult(0);
    };
    auto asFloat = [&](Value input) -> Value {
      auto type = cast<RankedTensorType>(input.getType());
      if (type.getElementType().isF32())
        return input;
      constexpr int64_t float32Code = 1;
      return hip::CastOp::create(rewriter, loc, context, input,
                                 empty(type.getShape(), f32),
                                 rewriter.getI64IntegerAttr(float32Code))
          ->getResult(0);
    };
    auto matmul = [&](Value lhs, Value rhs, ArrayRef<int64_t> shape,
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
                      ArrayRef<int64_t> shape) -> Value {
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
    if (causal) {
      auto si64 = rewriter.getIntegerType(64, /*isSigned=*/true);
      mask = hip::TriluOp::create(rewriter, loc, maskType, context,
                                  negativeInfinity,
                                  empty(maskType.getShape(), f32),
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
        1.0 / std::sqrt(static_cast<double>(queryShape[3])));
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
      Value bias =
          maskType.getElementType().isSignlessInteger(1)
              ? select(mask, zero, negativeInfinity, maskType.getShape())
              : asFloat(mask);
      scores = hip::AddOp::create(rewriter, loc, context, scores, bias,
                                  empty(scoreShape, f32))
                   ->getResult(0);
    }

    // PyTorch's safe softmax replaces an entire row of -inf with zeros. Such
    // a row is the one whose maximum is -inf: the maximum propagates NaN, so a
    // row holding an unrelated NaN is not treated as masked.
    SmallVector<int64_t> rowShape{queryShape[0], queryShape[1], queryShape[2],
                                  1};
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
