/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/Patterns.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <numeric>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

Value getHipContext(Operation *op) {
  auto function = op->getParentOfType<func::FuncOp>();
  if (!function || function.getNumArguments() == 0)
    return {};
  Value context = function.getArgument(0);
  return isa<hip::ContextType>(context.getType()) ? context : Value();
}

std::optional<int64_t> getStaticElementCount(RankedTensorType type) {
  if (!type)
    return std::nullopt;

  int64_t count = 1;
  for (int64_t extent : type.getShape()) {
    if (extent <= 0)
      return std::nullopt;
    auto product = llvm::checkedMul(count, extent);
    if (!product)
      return std::nullopt;
    count = *product;
  }
  return count;
}

template <typename TorchOp> bool matchesDefaultCast(TorchOp op, Type target) {
  int64_t dtype;
  bool nonBlocking;
  bool copy;
  return matchPattern(op.getDtype(), Torch::m_TorchConstantInt(&dtype)) &&
         dtype == static_cast<int64_t>(Torch::getScalarTypeForType(target)) &&
         matchPattern(op.getNonBlocking(),
                      Torch::m_TorchConstantBool(&nonBlocking)) &&
         !nonBlocking &&
         matchPattern(op.getCopy(), Torch::m_TorchConstantBool(&copy)) && !copy;
}

Value emitCast(ConversionPatternRewriter &rewriter, Location loc, Value context,
               Value input, Value init, Type target) {
  // hip.cast uses ONNX TensorProto element codes.
  constexpr int64_t float32Code = 1;
  constexpr int64_t float16Code = 10;
  constexpr int64_t int32Code = 6;
  constexpr int64_t int64Code = 7;
  constexpr int64_t boolCode = 9;
  constexpr int64_t bfloat16Code = 16;
  int64_t code = float32Code;
  if (target.isF16())
    code = float16Code;
  else if (target.isSignlessInteger(1))
    code = boolCode;
  else if (target.isBF16())
    code = bfloat16Code;
  else if (target.isSignlessInteger(32))
    code = int32Code;
  else if (target.isSignlessInteger(64))
    code = int64Code;
  return hip::CastOp::create(rewriter, loc, context, input, init,
                             rewriter.getI64IntegerAttr(code))
      ->getResult(0);
}

// These pairs have explicit support in the shared hip_cast dispatch. Keep
// Boolean conversions on their existing semantic-preserving paths.
bool isSupportedNumericCast(Type from, Type to, Type torchDtype) {
  auto isFloat = [](Type type) {
    return type.isF16() || type.isBF16() || type.isF32();
  };
  auto isInteger = [](Type type) {
    return type.isSignlessInteger(32) || type.isSignlessInteger(64);
  };
  return (isFloat(from) && isFloat(to)) ||
         (isInteger(from) && isInteger(to) &&
          (torchDtype.isSignedInteger(32) || torchDtype.isSignedInteger(64))) ||
         (isInteger(from) && to.isF32()) ||
         ((from.isF16() || from.isF32()) && isInteger(to) &&
          (torchDtype.isSignedInteger(32) || torchDtype.isSignedInteger(64))) ||
         ((from.isF16() || from.isBF16()) && to.isSignlessInteger(1));
}

class ToDtypeLowering : public OpConversionPattern<Torch::AtenToDtypeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenToDtypeOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1 || !adaptor.getMemoryFormat().empty())
      return rewriter.notifyMatchFailure(op,
                                         "requires an implicit memory format");

    Value input = adaptor.getSelf().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!getStaticElementCount(inputType) || !resultType ||
        inputType.getShape() != resultType.getShape())
      return rewriter.notifyMatchFailure(
          op, "requires the same static tensor shape");

    Type sourceElement = inputType.getElementType();
    Type targetElement = resultType.getElementType();
    const bool isNumericToBool =
        (sourceElement.isSignlessInteger(64) || sourceElement.isF32()) &&
        targetElement.isSignlessInteger(1) && inputType.getRank() <= 4;
    const bool isBoolToFloat = sourceElement.isSignlessInteger(1) &&
                               targetElement.isF32() &&
                               inputType.getRank() <= 4;
    if (sourceElement.isF64() || targetElement.isF64())
      return op.emitOpError(
          "FP64 tensor casts are unsupported by the PyTorch frontend");
    Type torchDtype =
        cast<Torch::ValueTensorType>(op.getResult().getType()).getDtype();
    if (!isSupportedNumericCast(sourceElement, targetElement, torchDtype) &&
        !isNumericToBool && !isBoolToFloat)
      return rewriter.notifyMatchFailure(op, "unsupported cast types or rank");

    if (!matchesDefaultCast(
            op,
            cast<Torch::ValueTensorType>(op.getResult().getType()).getDtype()))
      return rewriter.notifyMatchFailure(
          op, "requires a constant dtype and default copy flags");

    if (inputType == resultType) {
      rewriter.replaceOp(op, input);
      return success();
    }

    Value context = getHipContext(op);
    if (!context)
      return rewriter.notifyMatchFailure(op, "requires a leading HIP context");

    Location loc = op.getLoc();
    Value init = tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                         targetElement);
    if (isNumericToBool) {
      // Zero compares equal for either sign, and NaN converts to true.
      auto scalarType = RankedTensorType::get({}, sourceElement);
      Attribute zeroAttr = sourceElement.isF32()
                               ? Attribute(rewriter.getF32FloatAttr(0.0))
                               : Attribute(rewriter.getI64IntegerAttr(0));
      auto zero =
          hip::ConstantOp::create(rewriter, loc, scalarType,
                                  DenseElementsAttr::get(scalarType, zeroAttr));
      auto equal = hip::EqualOp::create(rewriter, loc, context, input,
                                        zero->getResult(0), init);
      Value invertedInit = tensor::EmptyOp::create(
          rewriter, loc, resultType.getShape(), targetElement);
      auto notEqual = hip::NotOp::create(rewriter, loc, context,
                                         equal->getResult(0), invertedInit);
      rewriter.replaceOp(op, notEqual->getResults());
      return success();
    }

    if (isBoolToFloat) {
      auto scalarType = RankedTensorType::get({}, targetElement);
      auto zero = hip::ConstantOp::create(
          rewriter, loc, scalarType,
          DenseElementsAttr::get(scalarType, rewriter.getF32FloatAttr(0.0)));
      auto one = hip::ConstantOp::create(
          rewriter, loc, scalarType,
          DenseElementsAttr::get(scalarType, rewriter.getF32FloatAttr(1.0)));
      auto cast =
          hip::WhereOp::create(rewriter, loc, context, input, one->getResult(0),
                               zero->getResult(0), init);
      rewriter.replaceOp(op, cast->getResults());
      return success();
    }

    rewriter.replaceOp(
        op, emitCast(rewriter, loc, context, input, init, targetElement));
    return success();
  }
};

class PrimsCastLowering
    : public OpConversionPattern<Torch::PrimsConvertElementTypeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::PrimsConvertElementTypeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getA();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!getStaticElementCount(source) || !result ||
        source.getShape() != result.getShape())
      return rewriter.notifyMatchFailure(op, "requires matching static shapes");
    Type from = source.getElementType();
    Type to = result.getElementType();
    Type torchDtype =
        cast<Torch::ValueTensorType>(op.getResult().getType()).getDtype();
    if (!isSupportedNumericCast(from, to, torchDtype))
      return rewriter.notifyMatchFailure(op, "unsupported cast pair");

    int64_t dtype;
    if (!matchPattern(op.getDtype(), Torch::m_TorchConstantInt(&dtype)) ||
        dtype != static_cast<int64_t>(Torch::getScalarTypeForType(torchDtype)))
      return rewriter.notifyMatchFailure(op,
                                         "requires a matching constant dtype");
    if (source == result) {
      rewriter.replaceOp(op, input);
      return success();
    }
    Value context = getHipContext(op);
    if (!context)
      return failure();
    Location loc = op.getLoc();
    Value init = tensor::EmptyOp::create(rewriter, loc, result.getShape(), to);
    rewriter.replaceOp(op, emitCast(rewriter, loc, context, input, init, to));
    return success();
  }
};

class ToDeviceLowering : public OpConversionPattern<Torch::AtenToDeviceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenToDeviceOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto device = op.getDevice().getDefiningOp<Torch::ConstantDeviceOp>();
    auto literal = op.getSelf().getDefiningOp<Torch::ValueTensorLiteralOp>();
    if (!device || device.getValueAttr().getValue() != "cuda:0" ||
        !adaptor.getDevice().empty() || !adaptor.getMemoryFormat().empty() ||
        adaptor.getSelf().size() != 1 || !literal)
      return rewriter.notifyMatchFailure(
          op, "requires a literal transfer to ROCm device 0");

    Value input = adaptor.getSelf().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    Type torchDtype =
        cast<Torch::ValueTensorType>(op.getResult().getType()).getDtype();
    if (!inputType || !resultType || inputType.getRank() != 0 ||
        resultType.getRank() != 0 ||
        (!torchDtype.isF32() && !torchDtype.isF16() &&
         !torchDtype.isSignedInteger(32)) ||
        !matchesDefaultCast(op, torchDtype))
      return rewriter.notifyMatchFailure(
          op, "requires a scalar literal and default copy flags");

    if (inputType.getElementType().isSignlessInteger(64) &&
        (torchDtype.isSignedInteger(32) || torchDtype.isF32())) {
      auto payload = dyn_cast<DenseIntElementsAttr>(literal.getValue());
      if (!payload || payload.getNumElements() != 1 ||
          !payload.getElementType().isSignedInteger(64))
        return rewriter.notifyMatchFailure(
            op, "requires an inline signed I64 literal");
      APInt value = *payload.getValues<APInt>().begin();
      if (torchDtype.isF32()) {
        APFloat converted(APFloat::IEEEsingle());
        converted.convertFromAPInt(value, /*IsSigned=*/true,
                                   APFloat::rmNearestTiesToEven);
        auto folded = DenseElementsAttr::get(
            resultType, FloatAttr::get(torchDtype, converted));
        rewriter.replaceOpWithNewOp<hip::ConstantOp>(op, resultType, folded);
        return success();
      }
      auto folded = DenseElementsAttr::get(resultType, value.trunc(32));
      rewriter.replaceOpWithNewOp<hip::ConstantOp>(op, resultType, folded);
      return success();
    }

    if (!inputType.getElementType().isF64() ||
        (!torchDtype.isF32() && !torchDtype.isF16()))
      return rewriter.notifyMatchFailure(
          op, "requires an FP64 scalar cast to FP32 or FP16");

    auto element = cast<FloatType>(resultType.getElementType());
    auto payload = dyn_cast<DenseFPElementsAttr>(literal.getValue());
    if (!payload || payload.getNumElements() != 1 ||
        !payload.getElementType().isF64())
      return rewriter.notifyMatchFailure(
          op, "requires an inline FP64 scalar payload");

    APFloat value = *payload.getValues<APFloat>().begin();
    bool losesPrecision;
    value.convert(element.getFloatSemantics(), APFloat::rmNearestTiesToEven,
                  &losesPrecision);
    // The FP32 result requires a single rounding. For FP16, keep only
    // literals that also agree with a transfer through FP32.
    if ((element.isF16() && losesPrecision) || value.isNaN())
      return rewriter.notifyMatchFailure(op,
                                         "unsupported FP64 scalar rounding");
    auto folded =
        DenseElementsAttr::get(resultType, FloatAttr::get(element, value));
    rewriter.replaceOpWithNewOp<hip::ConstantOp>(op, resultType, folded);
    return success();
  }
};

using Reassociation = SmallVector<ReassociationIndices, 1>;

Reassociation flattenReassociation(int64_t rank) {
  Reassociation reassociation(1);
  auto &dimensions = reassociation.front();
  dimensions.resize(rank);
  std::iota(dimensions.begin(), dimensions.end(), 0);
  return reassociation;
}

template <typename TorchOp>
class ViewLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    auto elementCount = getStaticElementCount(inputType);
    if (!elementCount || getStaticElementCount(resultType) != elementCount ||
        inputType.getElementType() != resultType.getElementType())
      return rewriter.notifyMatchFailure(
          op, "requires static shapes with identical element counts and types");

    Value shape;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenViewOp>)
      shape = op.getSize();
    else
      shape = op.getShape();
    SmallVector<int64_t> sizes;
    if (!matchPattern(shape, Torch::m_TorchListOfConstantInts(sizes)) ||
        sizes.size() != static_cast<size_t>(resultType.getRank()))
      return rewriter.notifyMatchFailure(op, "requires a constant size list");

    bool inferred = false;
    for (auto [size, extent] : llvm::zip_equal(sizes, resultType.getShape())) {
      if (size == -1 && !inferred)
        inferred = true;
      else if (size != extent)
        return rewriter.notifyMatchFailure(
            op, "size list disagrees with the result shape");
    }

    if (inputType == resultType) {
      rewriter.replaceOp(op, input);
      return success();
    }

    Location loc = op.getLoc();
    if (resultType.getRank() == 0) {
      rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(
          op, resultType, input, ArrayRef<ReassociationIndices>{});
      return success();
    }
    if (inputType.getRank() == 0) {
      rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
          op, resultType, input, ArrayRef<ReassociationIndices>{});
      return success();
    }

    // Dense tensors can be flattened and expanded without allocating a
    // shape tensor. The shared HIP pipeline lowers these to memref views.
    if (inputType.getRank() > 1) {
      auto flatType =
          RankedTensorType::get({*elementCount}, inputType.getElementType());
      input = tensor::CollapseShapeOp::create(
          rewriter, loc, flatType, input,
          flattenReassociation(inputType.getRank()));
    }
    if (resultType.getRank() > 1)
      input = tensor::ExpandShapeOp::create(
          rewriter, loc, resultType, input,
          flattenReassociation(resultType.getRank()));

    rewriter.replaceOp(op, input);
    return success();
  }
};

LogicalResult lowerPermutation(Operation *op, Value input,
                               RankedTensorType resultType,
                               MutableArrayRef<int64_t> permutation,
                               ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  if (!getStaticElementCount(inputType) || !getStaticElementCount(resultType) ||
      inputType.getElementType() != resultType.getElementType() ||
      permutation.size() != static_cast<size_t>(inputType.getRank()) ||
      inputType.getRank() != resultType.getRank())
    return rewriter.notifyMatchFailure(op,
                                       "requires a static tensor permutation");

  int64_t rank = inputType.getRank();
  SmallVector<bool> seen(rank, false);
  bool isIdentity = true;
  for (auto [axis, dim] : llvm::enumerate(permutation)) {
    dim = Torch::toPositiveDim(dim, rank);
    if (!Torch::isValidDim(dim, rank) || seen[dim] ||
        resultType.getDimSize(axis) != inputType.getDimSize(dim))
      return rewriter.notifyMatchFailure(op,
                                         "invalid permutation or result shape");
    seen[dim] = true;
    isIdentity &= dim == static_cast<int64_t>(axis);
  }
  if (isIdentity) {
    rewriter.replaceOp(op, input);
    return success();
  }

  Value context = getHipContext(op);
  if (!context)
    return rewriter.notifyMatchFailure(op, "requires a leading HIP context");

  Value init =
      tensor::EmptyOp::create(rewriter, op->getLoc(), resultType.getShape(),
                              resultType.getElementType());
  auto transpose =
      hip::TransposeOp::create(rewriter, op->getLoc(), context, input, init,
                               rewriter.getI64ArrayAttr(permutation));
  rewriter.replaceOp(op, transpose.getResultTensors());
  return success();
}

class PermuteLowering : public OpConversionPattern<Torch::AtenPermuteOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenPermuteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<int64_t> permutation;
    if (!matchPattern(op.getDims(),
                      Torch::m_TorchListOfConstantInts(permutation)))
      return rewriter.notifyMatchFailure(
          op, "requires constant permutation dimensions");
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    return lowerPermutation(op, adaptor.getSelf(), resultType, permutation,
                            rewriter);
  }
};

class TransposeLowering
    : public OpConversionPattern<Torch::AtenTransposeIntOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenTransposeIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    int64_t dim0;
    int64_t dim1;
    if (!inputType ||
        !matchPattern(op.getDim0(), Torch::m_TorchConstantInt(&dim0)) ||
        !matchPattern(op.getDim1(), Torch::m_TorchConstantInt(&dim1)))
      return rewriter.notifyMatchFailure(
          op, "requires a ranked tensor and constant axes");

    int64_t rank = inputType.getRank();
    dim0 = Torch::toPositiveDim(dim0, rank);
    dim1 = Torch::toPositiveDim(dim1, rank);
    if (!Torch::isValidDim(dim0, rank) || !Torch::isValidDim(dim1, rank))
      return rewriter.notifyMatchFailure(op, "transpose axis is out of range");

    SmallVector<int64_t> permutation(rank);
    std::iota(permutation.begin(), permutation.end(), 0);
    std::swap(permutation[dim0], permutation[dim1]);
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    return lowerPermutation(op, input, resultType, permutation, rewriter);
  }
};

} // namespace

namespace mlir::hip::pytorch {

void populateTensorPatterns(RewritePatternSet &patterns,
                            const TypeConverter &converter) {
  patterns
      .add<ToDtypeLowering, PrimsCastLowering, ToDeviceLowering,
           ViewLowering<Torch::AtenViewOp>, ViewLowering<Torch::AtenReshapeOp>,
           PermuteLowering, TransposeLowering>(converter,
                                               patterns.getContext());
}

} // namespace mlir::hip::pytorch
