/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Patterns.h"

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
        causal ||
        !matchPattern(op.getEnableGqa(),
                      Torch::m_TorchConstantBool(&enableGqa)) ||
        enableGqa || !adaptor.getScale().empty())
      return rewriter.notifyMatchFailure(
          op, "requires zero dropout, default scaling and matching noncausal "
              "heads");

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
    if ((!element.isF16() && !element.isF32()) ||
        keyType.getElementType() != element ||
        valueType.getElementType() != element ||
        resultType.getElementType() != element ||
        queryShape.take_front(2) != keyShape.take_front(2) ||
        keyShape.take_front(3) != valueShape.take_front(3) ||
        queryShape[3] != keyShape[3] ||
        resultType.getShape() != ArrayRef<int64_t>(resultShape))
      return rewriter.notifyMatchFailure(
          op, "requires matching FP16 or FP32 Q/K/V topology and output shape");

    SmallVector<int64_t> scoreShape{queryShape[0], queryShape[1], queryShape[2],
                                    keyShape[2]};
    Value mask;
    RankedTensorType maskType;
    if (!adaptor.getAttnMask().empty()) {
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

    auto function = op->getParentOfType<func::FuncOp>();
    if (!function || function.getNumArguments() == 0 ||
        !isa<hip::ContextType>(function.getArgument(0).getType()))
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");

    Location loc = op.getLoc();
    Value context = function.getArgument(0);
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

    // Compute logits, softmax and the value product in FP32 for both input
    // types.
    Value scores = matmul(asFloat(query), asFloat(key), scoreShape, true);
    Value scale = scalar(1.0 / std::sqrt(static_cast<double>(queryShape[3])));
    scores = hip::MulOp::create(rewriter, loc, context, scores, scale,
                                empty(scoreShape, f32))
                 ->getResult(0);
    Value zero = scalar(0.0f);
    Value negativeInfinity = scalar(-std::numeric_limits<float>::infinity());
    if (mask) {
      Value bias =
          maskType.getElementType().isSignlessInteger(1)
              ? select(mask, zero, negativeInfinity, maskType.getShape())
              : asFloat(mask);
      scores = hip::AddOp::create(rewriter, loc, context, scores, bias,
                                  empty(scoreShape, f32))
                   ->getResult(0);
    }

    // PyTorch's safe softmax replaces an entire row of -inf with zeros. Test
    // each score before reducing so an unrelated NaN stays observable.
    Value isNegativeInf =
        hip::EqualOp::create(rewriter, loc, context, scores, negativeInfinity,
                             empty(scoreShape, i1))
            ->getResult(0);
    Value isUnmasked = select(isNegativeInf, zero, scalar(1.0f), scoreShape);
    SmallVector<int64_t> rowShape{queryShape[0], queryShape[1], queryShape[2],
                                  1};
    constexpr int64_t keyAxis = 3;
    auto axesType = RankedTensorType::get({1}, rewriter.getI64Type());
    auto axesAttr =
        DenseIntElementsAttr::get(axesType, ArrayRef<int64_t>{keyAxis});
    Value axes = arith::ConstantOp::create(rewriter, loc, axesType, axesAttr);
    Value hasUnmasked =
        hip::ReduceMaxOp::create(
            rewriter, loc, context, isUnmasked, axes, empty(rowShape, f32),
            rewriter.getI64IntegerAttr(1), rewriter.getI64IntegerAttr(0),
            rewriter.getDenseI64ArrayAttr({keyAxis}))
            ->getResult(0);
    Value allMasked = hip::EqualOp::create(rewriter, loc, context, hasUnmasked,
                                           zero, empty(rowShape, i1))
                          ->getResult(0);
    Value probabilities =
        hip::MiopenSoftmaxOp::create(rewriter, loc, context, scores,
                                     empty(scoreShape, f32))
            ->getResult(0);
    probabilities = select(allMasked, zero, probabilities, scoreShape);

    Value result = matmul(probabilities, asFloat(value), resultShape, false);
    if (element.isF16()) {
      constexpr int64_t float16Code = 10;
      result = hip::CastOp::create(rewriter, loc, context, result,
                                   empty(resultShape, element),
                                   rewriter.getI64IntegerAttr(float16Code))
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
