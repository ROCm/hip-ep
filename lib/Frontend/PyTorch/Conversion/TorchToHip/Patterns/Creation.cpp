/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/CompileDevice.h"
#include "Conversion/TorchToHip/Patterns.h"
#include "Conversion/TorchToHip/TorchShape.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <algorithm>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

bool isNone(Value value) { return isa<Torch::NoneType>(value.getType()); }

bool isInteger(Value value, int64_t expected) {
  int64_t actual;
  return matchPattern(value, Torch::m_TorchConstantInt(&actual)) &&
         actual == expected;
}

bool denseFormat(Value value) {
  return isNone(value) || isInteger(value, 0) || isInteger(value, 1);
}

bool supportedElement(Type element) {
  return element.isF16() || element.isF32() || element.isSignlessInteger(1) ||
         element.isSignlessInteger(32) || element.isSignlessInteger(64);
}

template <typename TorchOp>
bool allocationOptions(TorchOp op, RankedTensorType type, bool inheritsDevice) {
  bool pin;
  if (!hip::pytorch::isCompileDevice(op.getDevice(), inheritsDevice) ||
      (!isNone(op.getLayout()) && !isInteger(op.getLayout(), 0)) ||
      (!isNone(op.getPinMemory()) &&
       (!matchPattern(op.getPinMemory(), Torch::m_TorchConstantBool(&pin)) ||
        pin)))
    return false;

  Type torchElement =
      cast<Torch::ValueTensorType>(op.getResult().getType()).getDtype();
  if (!supportedElement(type.getElementType()) ||
      (torchElement.isInteger(32) && !torchElement.isSignedInteger(32)) ||
      (torchElement.isInteger(64) && !torchElement.isSignedInteger(64)))
    return false;
  return isNone(op.getDtype()) ||
         isInteger(
             op.getDtype(),
             static_cast<int64_t>(Torch::getScalarTypeForType(torchElement)));
}

Attribute scalarLiteral(Value value, Type target, Builder &builder) {
  int64_t integer;
  bool boolean;
  bool isIntegerLiteral =
      matchPattern(value, Torch::m_TorchConstantInt(&integer));
  if (!isIntegerLiteral &&
      matchPattern(value, Torch::m_TorchConstantBool(&boolean))) {
    integer = boolean ? 1 : 0;
    isIntegerLiteral = true;
  }
  if (isIntegerLiteral) {
    if (auto integral = dyn_cast<IntegerType>(target)) {
      if (integral.getWidth() == 1)
        return builder.getBoolAttr(integer != 0);
      APInt bits(64, integer, /*isSigned=*/true);
      if (bits.isSignedIntN(integral.getWidth()))
        return builder.getIntegerAttr(integral,
                                      bits.sextOrTrunc(integral.getWidth()));
      return {};
    }
    auto floating = cast<FloatType>(target);
    APFloat result(floating.getFloatSemantics());
    result.convertFromAPInt(APInt(64, integer, true), true,
                            APFloat::rmNearestTiesToEven);
    return FloatAttr::get(floating, result);
  }

  auto literal = value.getDefiningOp<Torch::ConstantFloatOp>();
  if (!literal)
    return {};
  APFloat result = literal.getValueAttr().getValue();
  if (target.isSignlessInteger(1))
    return builder.getBoolAttr(!result.isZero());
  auto floating = dyn_cast<FloatType>(target);
  if (!floating)
    return {};
  bool losesPrecision;
  result.convert(floating.getFloatSemantics(), APFloat::rmNearestTiesToEven,
                 &losesPrecision);
  return FloatAttr::get(floating, result);
}

/// `scalar` broadcast to the dynamic shape of `like`. A dense constant cannot
/// hold a dynamic shape, so the value is expanded at run time.
LogicalResult fillDynamic(Operation *op, ConversionPatternRewriter &rewriter,
                          RankedTensorType type, Value like, Attribute scalar) {
  if (type.getRank() > 8)
    return rewriter.notifyMatchFailure(
        op, "HIP expand supports up to eight dimensions");
  FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
  if (failed(ctxOrFailure))
    return failure();
  Location loc = op->getLoc();
  FailureOr<Value> init =
      hip::pytorch::createEmptyLike(rewriter, op, type, like);
  if (failed(init))
    return failure();
  auto scalarType = RankedTensorType::get({}, type.getElementType());
  Value value =
      hip::ConstantOp::create(rewriter, loc, scalarType,
                              DenseElementsAttr::get(scalarType, scalar))
          .getResult();
  Value shape = hip::pytorch::shapeTensor(
      rewriter, loc, tensor::getMixedSizes(rewriter, loc, like));
  auto expanded =
      hip::ExpandOp::create(rewriter, loc, *ctxOrFailure, value, shape, *init);
  rewriter.replaceOp(op, expanded.getResultTensors());
  return success();
}

template <typename TorchOp>
class ValueIdentity : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ValueRange input = adaptor.getOperands().front();
    if (input.size() != 1 ||
        input.front().getType() !=
            this->getTypeConverter()->convertType(op.getResult().getType()))
      return rewriter.notifyMatchFailure(op, "requires matching value tensors");

    if constexpr (std::is_same_v<TorchOp, Torch::AtenDropoutOp>) {
      bool train;
      if (!matchPattern(op.getTrain(), Torch::m_TorchConstantBool(&train)) ||
          train)
        return rewriter.notifyMatchFailure(op, "requires inference dropout");
    } else if constexpr (!std::is_same_v<TorchOp, Torch::AtenAliasOp>) {
      // Value tensors are always dense, so every accepted memory format is the
      // identity. Clone is normally folded away by the conversion driver
      // (folding runs before patterns and torch-mlir folds aten.clone to its
      // operand), so only contiguous reaches this pattern in practice. No copy
      // is needed either way: values are immutable and the output allocator
      // gives each graph output its own buffer, so returning an input or one
      // value twice is safe.
      if (!denseFormat(op.getMemoryFormat()))
        return rewriter.notifyMatchFailure(op,
                                           "requires a dense memory format");
    }
    rewriter.replaceOp(op, input.front());
    return success();
  }
};

template <typename TorchOp>
constexpr bool isZerosOrOnes =
    std::is_same_v<TorchOp, Torch::AtenZerosOp> ||
    std::is_same_v<TorchOp, Torch::AtenOnesOp> ||
    std::is_same_v<TorchOp, Torch::AtenZerosLikeOp> ||
    std::is_same_v<TorchOp, Torch::AtenOnesLikeOp> ||
    std::is_same_v<TorchOp, Torch::AtenNewZerosOp> ||
    std::is_same_v<TorchOp, Torch::AtenNewOnesOp>;

// new_empty, new_zeros, new_ones and new_full: a result of a constant size that
// takes its dtype and device from `self` unless overridden.
template <typename TorchOp>
constexpr bool isNewTensor = std::is_same_v<TorchOp, Torch::AtenNewEmptyOp> ||
                             std::is_same_v<TorchOp, Torch::AtenNewZerosOp> ||
                             std::is_same_v<TorchOp, Torch::AtenNewOnesOp> ||
                             std::is_same_v<TorchOp, Torch::AtenNewFullOp>;

template <typename TorchOp>
class AllocateTensor : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr bool like = std::is_same_v<TorchOp, Torch::AtenEmptyLikeOp> ||
                          std::is_same_v<TorchOp, Torch::AtenFullLikeOp> ||
                          std::is_same_v<TorchOp, Torch::AtenZerosLikeOp> ||
                          std::is_same_v<TorchOp, Torch::AtenOnesLikeOp>;
    constexpr bool fill = std::is_same_v<TorchOp, Torch::AtenFillScalarOp>;
    auto type =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    // A like or fill result may carry its input's dynamic dims.
    if (!type || (!type.hasStaticShape() && !(like || fill)) ||
        !supportedElement(type.getElementType()))
      return rewriter.notifyMatchFailure(
          op, "requires a supported result with static sizes");
    if constexpr (!fill) {
      if (!allocationOptions(op, type, like || isNewTensor<TorchOp>))
        return rewriter.notifyMatchFailure(op,
                                           "unsupported allocation options");
    }
    if constexpr (std::is_same_v<TorchOp, Torch::AtenZerosOp> ||
                  std::is_same_v<TorchOp, Torch::AtenOnesOp> ||
                  std::is_same_v<TorchOp, Torch::AtenFullOp> ||
                  isNewTensor<TorchOp>) {
      SmallVector<int64_t> shape;
      if (!matchPattern(op.getSize(),
                        Torch::m_TorchListOfConstantInts(shape)) ||
          shape != type.getShape())
        return rewriter.notifyMatchFailure(op, "requires a constant size");
    }
    if constexpr (like || fill) {
      auto inputs = adaptor.getSelf();
      auto input = inputs.size() == 1
                       ? dyn_cast<RankedTensorType>(inputs.front().getType())
                       : RankedTensorType();
      if (!input || input.getShape() != type.getShape() ||
          (fill && input != type))
        return rewriter.notifyMatchFailure(
            op, "allocation result shape disagrees with input");
      if constexpr (like) {
        if (!denseFormat(op.getMemoryFormat()))
          return rewriter.notifyMatchFailure(
              op, "requires dense or preserve memory format");
      }
    }

    if constexpr (std::is_same_v<TorchOp, Torch::AtenEmptyStridedOp>) {
      SmallVector<int64_t> shape, strides;
      if (!matchPattern(op.getSize(),
                        Torch::m_TorchListOfConstantInts(shape)) ||
          !matchPattern(op.getStride(),
                        Torch::m_TorchListOfConstantInts(strides)) ||
          shape != type.getShape() || strides.size() != shape.size())
        return rewriter.notifyMatchFailure(op,
                                           "requires constant size and stride");
      int64_t stride = 1;
      for (size_t axis = shape.size(); axis > 0; --axis) {
        if (strides[axis - 1] != stride)
          return rewriter.notifyMatchFailure(
              op, "requires canonical contiguous strides");
        auto next =
            llvm::checkedMul(stride, std::max<int64_t>(shape[axis - 1], 1));
        if (!next)
          return rewriter.notifyMatchFailure(op, "stride overflow");
        stride = *next;
      }
    }

    if constexpr (fill || isZerosOrOnes<TorchOp> ||
                  std::is_same_v<TorchOp, Torch::AtenFullOp> ||
                  std::is_same_v<TorchOp, Torch::AtenNewFullOp> ||
                  std::is_same_v<TorchOp, Torch::AtenFullLikeOp> ||
                  std::is_same_v<TorchOp, Torch::AtenScalarTensorOp>) {
      Value value;
      Attribute scalar;
      if constexpr (isZerosOrOnes<TorchOp>) {
        // The element type is supported, so a literal of it always exists.
        constexpr bool one = std::is_same_v<TorchOp, Torch::AtenOnesOp> ||
                             std::is_same_v<TorchOp, Torch::AtenNewOnesOp> ||
                             std::is_same_v<TorchOp, Torch::AtenOnesLikeOp>;
        Type element = type.getElementType();
        if (isa<FloatType>(element))
          scalar = rewriter.getFloatAttr(element, one ? 1.0 : 0.0);
        else if (element.isSignlessInteger(1))
          scalar = rewriter.getBoolAttr(one);
        else
          scalar = rewriter.getIntegerAttr(element, one ? 1 : 0);
      } else if constexpr (fill) {
        value = op.getValue();
      } else if constexpr (std::is_same_v<TorchOp, Torch::AtenFullLikeOp> ||
                           std::is_same_v<TorchOp, Torch::AtenNewFullOp> ||
                           std::is_same_v<TorchOp, Torch::AtenFullOp>) {
        value = op.getFillValue();
      } else {
        if (type.getRank() != 0)
          return rewriter.notifyMatchFailure(
              op, "scalar_tensor must produce rank zero");
        value = op.getS();
      }
      if (value)
        scalar = scalarLiteral(value, type.getElementType(), rewriter);
      if (!scalar)
        return rewriter.notifyMatchFailure(
            op, "requires a representable constant fill");
      if constexpr (like || fill) {
        if (!type.hasStaticShape())
          return fillDynamic(op, rewriter, type, adaptor.getSelf().front(),
                             scalar);
      }
      rewriter.template replaceOpWithNewOp<hip::ConstantOp>(
          op, type, DenseElementsAttr::get(type, scalar));
    } else if (!type.hasStaticShape()) {
      // Only an empty_like reaches here with a dynamic type.
      FailureOr<Value> init = hip::pytorch::createEmptyLike(
          rewriter, op, type, adaptor.getOperands().front().front());
      if (failed(init))
        return failure();
      rewriter.replaceOp(op, *init);
    } else {
      rewriter.template replaceOpWithNewOp<tensor::EmptyOp>(
          op, type.getShape(), type.getElementType());
    }
    return success();
  }
};

template <typename TorchOp>
class EyeLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
        !allocationOptions(op, type, false) ||
        !isInteger(op.getN(), type.getDimSize(0)))
      return rewriter.notifyMatchFailure(
          op, "requires a supported static eye tensor");
    if constexpr (std::is_same_v<TorchOp, Torch::AtenEyeMOp>) {
      if (!isInteger(op.getM(), type.getDimSize(1)))
        return rewriter.notifyMatchFailure(
            op, "column count disagrees with result");
    } else if (type.getDimSize(0) != type.getDimSize(1)) {
      return rewriter.notifyMatchFailure(op, "requires a square eye tensor");
    }
    auto count = llvm::checkedMul(type.getDimSize(0), type.getDimSize(1));
    if (!count || *count > (1 << 20))
      return rewriter.notifyMatchFailure(
          op, "eye tensor exceeds the constant materialization limit");

    Type elem = type.getElementType();
    auto bit = [&](bool one) -> Attribute {
      if (auto fp = dyn_cast<FloatType>(elem))
        return rewriter.getFloatAttr(fp, one ? 1.0 : 0.0);
      return rewriter.getIntegerAttr(elem, one ? 1 : 0);
    };
    SmallVector<Attribute> data(*count, bit(false));
    for (int64_t i : llvm::seq<int64_t>(
             0, std::min(type.getDimSize(0), type.getDimSize(1))))
      data[i * type.getDimSize(1) + i] = bit(true);
    rewriter.template replaceOpWithNewOp<hip::ConstantOp>(
        op, type, DenseElementsAttr::get(type, data));
    return success();
  }
};

// linspace with constant bounds and count is a constant vector. The values use
// PyTorch's two-sided formula (the second half counts back from the end) in
// FP32, so the endpoints are exact and the result matches eager.
class LinspaceLowering : public OpConversionPattern<Torch::AtenLinspaceOp> {
  using OpConversionPattern::OpConversionPattern;

  static bool number(Value value, double &out) {
    int64_t integer;
    if (matchPattern(value, Torch::m_TorchConstantInt(&integer))) {
      out = static_cast<double>(integer);
      return true;
    }
    return matchPattern(value, Torch::m_TorchConstantFloat(&out));
  }

  LogicalResult
  matchAndRewrite(Torch::AtenLinspaceOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    int64_t steps;
    double first, last;
    if (!type || type.getRank() != 1 || !type.hasStaticShape() ||
        !type.getElementType().isF32() || !allocationOptions(op, type, false) ||
        !matchPattern(op.getSteps(), Torch::m_TorchConstantInt(&steps)) ||
        steps != type.getDimSize(0) || steps < 1 || steps > (1 << 20) ||
        !number(op.getStart(), first) || !number(op.getEnd(), last))
      return rewriter.notifyMatchFailure(
          op, "requires an FP32 linspace with constant bounds and count");
    float begin = static_cast<float>(first), end = static_cast<float>(last);
    float step = steps > 1 ? (end - begin) / static_cast<float>(steps - 1) : 0;
    SmallVector<float> values;
    for (int64_t i : llvm::seq<int64_t>(0, steps))
      values.push_back(i < steps / 2
                           ? begin + step * static_cast<float>(i)
                           : end - step * static_cast<float>(steps - i - 1));
    rewriter.replaceOpWithNewOp<hip::ConstantOp>(
        op, type, DenseElementsAttr::get(type, ArrayRef<float>(values)));
    return success();
  }
};

} // namespace

void hip::pytorch::populateCreationPatterns(RewritePatternSet &patterns,
                                            const TypeConverter &converter) {
  patterns.add<
      ValueIdentity<Torch::AtenAliasOp>, ValueIdentity<Torch::AtenCloneOp>,
      ValueIdentity<Torch::AtenContiguousOp>,
      ValueIdentity<Torch::AtenDropoutOp>,
      AllocateTensor<Torch::AtenEmptyLikeOp>,
      AllocateTensor<Torch::AtenEmptyStridedOp>,
      AllocateTensor<Torch::AtenFillScalarOp>,
      AllocateTensor<Torch::AtenFullLikeOp>, AllocateTensor<Torch::AtenFullOp>,
      AllocateTensor<Torch::AtenZerosOp>, AllocateTensor<Torch::AtenOnesOp>,
      AllocateTensor<Torch::AtenZerosLikeOp>,
      AllocateTensor<Torch::AtenOnesLikeOp>,
      AllocateTensor<Torch::AtenNewEmptyOp>,
      AllocateTensor<Torch::AtenNewZerosOp>,
      AllocateTensor<Torch::AtenNewOnesOp>,
      AllocateTensor<Torch::AtenNewFullOp>,
      AllocateTensor<Torch::AtenScalarTensorOp>, EyeLowering<Torch::AtenEyeOp>,
      EyeLowering<Torch::AtenEyeMOp>, LinspaceLowering>(converter,
                                                        patterns.getContext());
}
