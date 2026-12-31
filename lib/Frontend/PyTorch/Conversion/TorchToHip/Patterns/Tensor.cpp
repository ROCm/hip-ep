/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/CastCodes.h"
#include "Conversion/TorchToHip/CompileDevice.h"
#include "Conversion/TorchToHip/Patterns.h"
#include "Conversion/TorchToHip/TorchShape.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <numeric>
#include <optional>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

std::optional<int64_t> getStaticElementCount(RankedTensorType type) {
  if (!type)
    return std::nullopt;

  int64_t count = 1;
  for (int64_t extent : type.getShape()) {
    if (extent < 0)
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

// aten._to_copy has no copy flag: it always copies, which a functional graph
// cannot tell from the cast itself. The tensor stays on the compile device,
// strided and unpinned.
bool matchesDefaultCast(Torch::Aten_ToCopyOp op, Type target) {
  int64_t dtype;
  bool nonBlocking;
  bool pin;
  int64_t layout;
  return matchPattern(op.getDtype(), Torch::m_TorchConstantInt(&dtype)) &&
         dtype == static_cast<int64_t>(Torch::getScalarTypeForType(target)) &&
         matchPattern(op.getNonBlocking(),
                      Torch::m_TorchConstantBool(&nonBlocking)) &&
         !nonBlocking &&
         (isa<Torch::NoneType>(op.getLayout().getType()) ||
          (matchPattern(op.getLayout(), Torch::m_TorchConstantInt(&layout)) &&
           layout == 0)) &&
         (isa<Torch::NoneType>(op.getPinMemory().getType()) ||
          (matchPattern(op.getPinMemory(), Torch::m_TorchConstantBool(&pin)) &&
           !pin)) &&
         (isa<Torch::NoneType>(op.getDevice().getType()) ||
          hip::pytorch::isCompileDevice(op.getDevice(),
                                        /*noneInheritsInput=*/true));
}

Value emitCast(ConversionPatternRewriter &rewriter, Location loc, Value context,
               Value input, Value init, int64_t code) {
  return hip::CastOp::create(rewriter, loc, context, input, init,
                             rewriter.getI64IntegerAttr(code))
      ->getResult(0);
}

// The IR carries signless element types, so an unsigned Torch integer would be
// read as signed. Which dtype pairs the runtime can execute is the runtime's
// concern; this only guards what the IR cannot express. A cast to or from bool
// is independent of signedness (it tests for zero or produces 0/1), so it
// stays expressible.
bool hasExpressibleSignedness(Type fromTorchDtype, Type toTorchDtype) {
  if (fromTorchDtype.isSignlessInteger(1) || toTorchDtype.isSignlessInteger(1))
    return true;
  return !fromTorchDtype.isUnsignedInteger() &&
         !toTorchDtype.isUnsignedInteger();
}

template <typename TorchOp>
class ToDtypeLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OneToNOpAdaptor;

  LogicalResult
  matchAndRewrite(TorchOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Contiguous (0) and preserve (1) are the dense layout every tensor here
    // already has; channels-last formats would need a permutation.
    int64_t format;
    const bool denseFormat =
        adaptor.getMemoryFormat().empty() ||
        (matchPattern(op.getMemoryFormat(),
                      Torch::m_TorchConstantInt(&format)) &&
         (format == 0 || format == 1));
    if (adaptor.getSelf().size() != 1 || !denseFormat)
      return rewriter.notifyMatchFailure(op, "requires a dense memory format");

    Value input = adaptor.getSelf().front();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!inputType || !resultType ||
        (inputType.hasStaticShape() && !getStaticElementCount(inputType)) ||
        inputType.getShape() != resultType.getShape())
      return rewriter.notifyMatchFailure(op, "requires the same tensor shape");

    Type targetElement = resultType.getElementType();
    Type torchDtype =
        cast<Torch::ValueTensorType>(op.getResult().getType()).getDtype();
    Type sourceTorchDtype =
        cast<Torch::ValueTensorType>(op.getSelf().getType()).getDtype();
    if (!hasExpressibleSignedness(sourceTorchDtype, torchDtype))
      return rewriter.notifyMatchFailure(
          op, "unsigned integer casts need signedness the IR cannot carry");

    if (!matchesDefaultCast(
            op,
            cast<Torch::ValueTensorType>(op.getResult().getType()).getDtype()))
      return rewriter.notifyMatchFailure(
          op, "requires a constant dtype and default copy flags");

    if (inputType == resultType) {
      rewriter.replaceOp(op, input);
      return success();
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;

    std::optional<int64_t> code = hip::pytorch::getCastCode(targetElement);
    if (!code)
      return rewriter.notifyMatchFailure(op, "unsupported cast target type");

    Location loc = op.getLoc();
    Value init = hip::pytorch::emptyLike(rewriter, loc, input, targetElement);
    rewriter.replaceOp(op,
                       emitCast(rewriter, loc, context, input, init, *code));
    return success();
  }
};

// Replaces `op` with one hip.cast of `input` to the op's result type, or with
// `input` itself when it already has that type.
LogicalResult replaceWithCast(Operation *op, Value torchInput, Value input,
                              const TypeConverter &converter,
                              ConversionPatternRewriter &rewriter) {
  Value torchResult = op->getResult(0);
  auto source = dyn_cast<RankedTensorType>(input.getType());
  auto result = converter.convertType<RankedTensorType>(torchResult);
  if (!source || !result ||
      (source.hasStaticShape() && !getStaticElementCount(source)) ||
      source.getShape() != result.getShape())
    return rewriter.notifyMatchFailure(op, "requires matching shapes");
  Type from = cast<Torch::ValueTensorType>(torchInput.getType()).getDtype();
  Type target = cast<Torch::ValueTensorType>(torchResult.getType()).getDtype();
  if (from != target && !hasExpressibleSignedness(from, target))
    return rewriter.notifyMatchFailure(
        op, "unsigned integer casts need signedness the IR cannot carry");

  if (source == result) {
    rewriter.replaceOp(op, input);
    return success();
  }
  FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
  if (failed(ctxOrFailure))
    return failure();
  Type to = result.getElementType();
  std::optional<int64_t> code = hip::pytorch::getCastCode(to);
  if (!code)
    return rewriter.notifyMatchFailure(op, "unsupported cast target type");
  Location loc = op->getLoc();
  Value init = hip::pytorch::emptyLike(rewriter, loc, input, to);
  rewriter.replaceOp(
      op, emitCast(rewriter, loc, *ctxOrFailure, input, init, *code));
  return success();
}

class PrimsCastLowering
    : public OpConversionPattern<Torch::PrimsConvertElementTypeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::PrimsConvertElementTypeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type torchDtype =
        cast<Torch::ValueTensorType>(op.getResult().getType()).getDtype();
    int64_t dtype;
    if (!matchPattern(op.getDtype(), Torch::m_TorchConstantInt(&dtype)) ||
        dtype != static_cast<int64_t>(Torch::getScalarTypeForType(torchDtype)))
      return rewriter.notifyMatchFailure(op,
                                         "requires a matching constant dtype");
    return replaceWithCast(op, op.getA(), adaptor.getA(), *getTypeConverter(),
                           rewriter);
  }
};

// aten.type_as reads only the dtype of `other`, never its values or shape.
class TypeAsLowering : public OpConversionPattern<Torch::AtenTypeAsOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenTypeAsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type target =
        cast<Torch::BaseTensorType>(op.getOther().getType()).getOptionalDtype();
    if (!target ||
        target !=
            cast<Torch::ValueTensorType>(op.getResult().getType()).getDtype())
      return rewriter.notifyMatchFailure(
          op, "requires the result to have the dtype of other");
    return replaceWithCast(op, op.getSelf(), adaptor.getSelf(),
                           *getTypeConverter(), rewriter);
  }
};

class ToDeviceLowering : public OpConversionPattern<Torch::AtenToDeviceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenToDeviceOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto literal = op.getSelf().getDefiningOp<Torch::ValueTensorLiteralOp>();
    if (!hip::pytorch::isCompileDevice(op.getDevice(),
                                       /*noneInheritsInput=*/false) ||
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

/// The result sizes of a view whose size list may hold run-time ints and one
/// -1. A -1 takes the static extent of the result type when it has one, and
/// otherwise the element count of the input divided by the other sizes.
FailureOr<SmallVector<OpFoldResult>>
viewSizes(ConversionPatternRewriter &rewriter, Location loc, Value input,
          RankedTensorType resultType, const hip::pytorch::MixedIntList &list) {
  SmallVector<OpFoldResult> sizes(list.elements.begin(), list.elements.end());
  if (static_cast<int64_t>(sizes.size()) != resultType.getRank())
    return failure();
  std::optional<unsigned> inferred;
  for (auto [axis, size] : llvm::enumerate(sizes)) {
    std::optional<int64_t> constant = getConstantIntValue(size);
    if (!constant || *constant != -1)
      continue;
    if (inferred)
      return failure();
    inferred = axis;
  }
  if (!inferred)
    return sizes;
  if (!resultType.isDynamicDim(*inferred)) {
    sizes[*inferred] = rewriter.getIndexAttr(resultType.getDimSize(*inferred));
    return sizes;
  }
  Value count;
  for (OpFoldResult extent : tensor::getMixedSizes(rewriter, loc, input)) {
    Value value = getValueOrCreateConstantIndexOp(rewriter, loc, extent);
    count = count ? Value(arith::MulIOp::create(rewriter, loc, count, value))
                  : value;
  }
  Value known;
  for (auto [axis, size] : llvm::enumerate(sizes)) {
    if (axis == *inferred)
      continue;
    Value value = getValueOrCreateConstantIndexOp(rewriter, loc, size);
    known = known ? Value(arith::MulIOp::create(rewriter, loc, known, value))
                  : value;
  }
  if (!count)
    return failure();
  // A lone -1 (view(-1)) has an empty product of other sizes: flatten.
  if (!known) {
    sizes[*inferred] = count;
    return sizes;
  }
  sizes[*inferred] =
      arith::DivUIOp::create(rewriter, loc, count, known).getResult();
  return sizes;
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
    if (!inputType || !resultType ||
        inputType.getElementType() != resultType.getElementType())
      return rewriter.notifyMatchFailure(
          op, "requires ranked tensors with identical element types");
    if (!inputType.hasStaticShape() || !resultType.hasStaticShape())
      return lowerDynamic(op, adaptor, input, inputType, resultType, rewriter);
    auto elementCount = getStaticElementCount(inputType);
    if (!elementCount || getStaticElementCount(resultType) != elementCount)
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
    int64_t specifiedCount = 1;
    for (auto [size, extent] : llvm::zip_equal(sizes, resultType.getShape())) {
      if (size == -1 && !inferred) {
        inferred = true;
        continue;
      }
      if (size != extent)
        return rewriter.notifyMatchFailure(
            op, "size list disagrees with the result shape");
      specifiedCount *= size;
    }

    // A -1 entry is the element count divided by the other extents. When they
    // multiply to zero, any extent satisfies it, so PyTorch rejects it too.
    if (inferred && specifiedCount == 0)
      return rewriter.notifyMatchFailure(
          op, "cannot infer a -1 extent next to a zero extent");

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

  // A view of a dynamic tensor. The result sizes come from the size list,
  // which may hold run-time ints such as aten.size.int results; the view is a
  // collapse or expand of the input when the shapes are related by a
  // reassociation, so later proofs see through it.
  LogicalResult lowerDynamic(TorchOp op, typename Base::OpAdaptor adaptor,
                             Value input, RankedTensorType inputType,
                             RankedTensorType resultType,
                             ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    Value shapeOperand;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenViewOp>)
      shapeOperand = adaptor.getSize();
    else
      shapeOperand = adaptor.getShape();
    FailureOr<hip::pytorch::MixedIntList> list =
        hip::pytorch::matchMixedIntList(rewriter, loc, shapeOperand);
    if (failed(list))
      return rewriter.notifyMatchFailure(op, "requires a size list of ints");
    if (resultType.getRank() == 0 || inputType.getRank() == 0)
      return rewriter.notifyMatchFailure(
          op, "a dynamic view cannot change between rank zero and a ranked "
              "tensor");
    FailureOr<SmallVector<OpFoldResult>> sizes =
        viewSizes(rewriter, loc, input, resultType, *list);
    if (failed(sizes))
      return rewriter.notifyMatchFailure(op, "cannot resolve the view sizes");
    // Equal dynamic types do not mean equal extents ([s0, s1] vs [s1, s0]).
    if (inputType == resultType &&
        hip::pytorch::proveAllEqual(
            *sizes, tensor::getMixedSizes(rewriter, loc, input))) {
      rewriter.replaceOp(op, input);
      return success();
    }
    std::optional<unsigned> inferredAxis;
    for (auto [axis, size] : llvm::enumerate(list->elements))
      if (std::optional<int64_t> constant = getConstantIntValue(size);
          constant && *constant == -1)
        inferredAxis = axis;
    rewriter.replaceOp(op,
                       hip::pytorch::reshapeTo(rewriter, loc, input, resultType,
                                               *sizes, inferredAxis));
    return success();
  }
};

LogicalResult lowerPermutation(Operation *op, Value input,
                               RankedTensorType resultType,
                               MutableArrayRef<int64_t> permutation,
                               ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  const bool isStatic = inputType && resultType && inputType.hasStaticShape() &&
                        resultType.hasStaticShape();
  if (!inputType || !resultType ||
      (isStatic && (!getStaticElementCount(inputType) ||
                    !getStaticElementCount(resultType))) ||
      inputType.getElementType() != resultType.getElementType() ||
      permutation.size() != static_cast<size_t>(inputType.getRank()) ||
      inputType.getRank() != resultType.getRank())
    return rewriter.notifyMatchFailure(op, "requires a tensor permutation");

  int64_t rank = inputType.getRank();
  SmallVector<bool> seen(rank, false);
  bool isIdentity = true;
  for (auto [axis, dim] : llvm::enumerate(permutation)) {
    dim = Torch::toPositiveDim(dim, rank);
    if (!Torch::isValidDim(dim, rank) || seen[dim] ||
        (!resultType.isDynamicDim(axis) && !inputType.isDynamicDim(dim) &&
         resultType.getDimSize(axis) != inputType.getDimSize(dim)))
      return rewriter.notifyMatchFailure(op,
                                         "invalid permutation or result shape");
    seen[dim] = true;
    isIdentity &= dim == static_cast<int64_t>(axis);
  }
  if (isIdentity) {
    rewriter.replaceOp(op, input);
    return success();
  }

  FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
  if (failed(ctxOrFailure))
    return failure();
  Value context = *ctxOrFailure;

  Value init;
  if (isStatic) {
    init =
        tensor::EmptyOp::create(rewriter, op->getLoc(), resultType.getShape(),
                                resultType.getElementType());
  } else {
    // Each result extent is the extent of the input axis it came from.
    SmallVector<OpFoldResult> inputSizes =
        tensor::getMixedSizes(rewriter, op->getLoc(), input);
    SmallVector<OpFoldResult> sizes;
    for (int64_t dim : permutation)
      sizes.push_back(inputSizes[dim]);
    FailureOr<Value> empty =
        hip::pytorch::createEmpty(rewriter, op, resultType, sizes);
    if (failed(empty))
      return failure();
    init = *empty;
  }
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

class TLowering : public OpConversionPattern<Torch::AtenTOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenTOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType || inputType.getRank() > 2)
      return rewriter.notifyMatchFailure(
          op, "requires a tensor with at most two dimensions");

    // Reversed axes swap a matrix and leave a vector or a scalar as it is.
    SmallVector<int64_t> permutation(inputType.getRank());
    std::iota(permutation.rbegin(), permutation.rend(), 0);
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
      .add<ToDtypeLowering<Torch::AtenToDtypeOp>,
           ToDtypeLowering<Torch::Aten_ToCopyOp>, PrimsCastLowering,
           TypeAsLowering, ToDeviceLowering, ViewLowering<Torch::AtenViewOp>,
           ViewLowering<Torch::AtenReshapeOp>, PermuteLowering,
           TransposeLowering, TLowering>(converter, patterns.getContext());
}

} // namespace mlir::hip::pytorch
