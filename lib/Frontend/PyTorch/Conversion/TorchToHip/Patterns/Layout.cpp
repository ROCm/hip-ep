/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/CompileDevice.h"
#include "Conversion/TorchToHip/Patterns.h"
#include "Conversion/TorchToHip/TorchDtype.h"
#include "Conversion/TorchToHip/TorchShape.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <type_traits>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

RankedTensorType staticTensor(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.hasStaticShape() ? type : RankedTensorType();
}

FailureOr<int64_t> getAxis(Value value, int64_t rank) {
  int64_t axis;
  if (!matchPattern(value, Torch::m_TorchConstantInt(&axis)))
    return failure();
  axis = Torch::toPositiveDim(axis, rank);
  if (!Torch::isValidDim(axis, rank))
    return failure();
  return axis;
}

Value makeEmpty(ConversionPatternRewriter &rewriter, Location loc,
                RankedTensorType type) {
  return tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                 type.getElementType());
}

Value makeIntVector(ConversionPatternRewriter &rewriter, Location loc,
                    ArrayRef<int64_t> values) {
  auto type = RankedTensorType::get({static_cast<int64_t>(values.size())},
                                    rewriter.getI64Type());
  return hip::ConstantOp::create(rewriter, loc, type,
                                 DenseIntElementsAttr::get(type, values))
      ->getResult(0);
}

struct StaticSlice {
  SmallVector<int64_t> offsets;
  SmallVector<int64_t> sizes;
  SmallVector<int64_t> strides;
};

FailureOr<int64_t> getSliceBound(Value value, int64_t extent,
                                 int64_t defaultValue) {
  if (isa<Torch::NoneType>(value.getType()))
    return defaultValue;
  int64_t bound;
  if (!matchPattern(value, Torch::m_TorchConstantInt(&bound)))
    return failure();
  if (bound < 0)
    bound += extent;
  return std::clamp(bound, int64_t{0}, extent);
}

template <typename TorchOp>
FailureOr<StaticSlice> getStaticSlice(TorchOp op, ArrayRef<int64_t> shape) {
  auto axis = getAxis(op.getDim(), shape.size());
  int64_t step;
  if (failed(axis) ||
      !matchPattern(op.getStep(), Torch::m_TorchConstantInt(&step)) ||
      step <= 0)
    return failure();

  int64_t extent = shape[*axis];
  if (extent < 0)
    return failure();
  auto start = getSliceBound(op.getStart(), extent, 0);
  auto end = getSliceBound(op.getEnd(), extent, extent);
  if (failed(start) || failed(end))
    return failure();

  StaticSlice slice{SmallVector<int64_t>(shape.size(), 0),
                    SmallVector<int64_t>(shape),
                    SmallVector<int64_t>(shape.size(), 1)};
  slice.strides[*axis] = step;
  slice.sizes[*axis] = *end > *start ? 1 + (*end - *start - 1) / step : 0;
  // MLIR requires an in-bounds offset even for an empty slice.
  slice.offsets[*axis] = slice.sizes[*axis] ? *start : 0;
  return slice;
}

SmallVector<OpFoldResult> asIndexAttrs(ConversionPatternRewriter &rewriter,
                                       ArrayRef<int64_t> values) {
  return llvm::to_vector(
      llvm::map_range(values, [&](int64_t value) -> OpFoldResult {
        return rewriter.getIndexAttr(value);
      }));
}

/// The sizes of `input` with `axis` replaced by the constant `extent`: a slice
/// along a static axis keeps the other dims' (possibly dynamic) sizes. Static
/// dims give index attributes, so a static source yields the same IR as
/// asIndexAttrs.
SmallVector<OpFoldResult> slicedSizes(OpBuilder &builder, Location loc,
                                      Value input, int64_t axis,
                                      int64_t extent) {
  SmallVector<OpFoldResult> sizes = tensor::getMixedSizes(builder, loc, input);
  sizes[axis] = builder.getIndexAttr(extent);
  return sizes;
}

SmallVector<ReassociationIndices> singletonReassociation(int64_t baseRank,
                                                         int64_t singleton) {
  SmallVector<ReassociationIndices> groups(baseRank);
  if (baseRank == 0)
    return groups;
  for (int64_t dim = 0; dim <= baseRank; ++dim) {
    int64_t group = std::min(dim - (dim > singleton ? 1 : 0), baseRank - 1);
    groups[group].push_back(dim);
  }
  return groups;
}

template <typename TorchOp, bool Expand>
class SingletonDimLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OpAdaptor;

  LogicalResult
  matchAndRewrite(TorchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto sourceType = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (sourceType && result &&
        !(sourceType.hasStaticShape() && result.hasStaticShape()))
      return lowerDynamic(op, input, sourceType, result, rewriter);
    auto source = staticTensor(input);
    if (!source || !result || !result.hasStaticShape() ||
        source.getElementType() != result.getElementType())
      return rewriter.notifyMatchFailure(op, "requires static tensor types");
    auto axis = getAxis(op.getDim(), source.getRank() + (Expand ? 1 : 0));
    if (failed(axis))
      return rewriter.notifyMatchFailure(op, "invalid dimension");

    SmallVector<int64_t> shape(source.getShape());
    if constexpr (Expand) {
      shape.insert(shape.begin() + *axis, 1);
    } else {
      if (shape[*axis] != 1) {
        if (source != result)
          return rewriter.notifyMatchFailure(op, "invalid squeezed shape");
        rewriter.replaceOp(op, input);
        return success();
      }
      shape.erase(shape.begin() + *axis);
    }
    if (shape != result.getShape())
      return rewriter.notifyMatchFailure(op,
                                         "result shape disagrees with axis");

    int64_t baseRank = Expand ? source.getRank() : result.getRank();
    auto groups = singletonReassociation(baseRank, *axis);
    if constexpr (Expand)
      rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(op, result, input,
                                                         groups);
    else
      rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(op, result, input,
                                                           groups);
    return success();
  }

  // Adding a unit dimension is an expand_shape whose output shape is the
  // input's extents with a 1 inserted. Removing one needs the dimension to be
  // known to be 1: a `?` dimension cannot be squeezed away.
  LogicalResult lowerDynamic(TorchOp op, Value input, RankedTensorType source,
                             RankedTensorType result,
                             ConversionPatternRewriter &rewriter) const {
    if (source.getElementType() != result.getElementType())
      return rewriter.notifyMatchFailure(op, "requires matching element types");
    auto axis = getAxis(op.getDim(), source.getRank() + (Expand ? 1 : 0));
    if (failed(axis))
      return rewriter.notifyMatchFailure(op, "invalid dimension");
    SmallVector<int64_t> shape(source.getShape());
    if constexpr (Expand) {
      shape.insert(shape.begin() + *axis, 1);
    } else {
      if (source.isDynamicDim(*axis))
        return rewriter.notifyMatchFailure(
            op, "a dynamic dimension cannot be squeezed away");
      if (shape[*axis] != 1) {
        if (source != result)
          return rewriter.notifyMatchFailure(op, "invalid squeezed shape");
        rewriter.replaceOp(op, input);
        return success();
      }
      shape.erase(shape.begin() + *axis);
    }
    if (!hip::isResultTypeCompatibleWithInferredShape(result, shape))
      return rewriter.notifyMatchFailure(op,
                                         "result shape disagrees with axis");
    int64_t baseRank = Expand ? source.getRank() : result.getRank();
    auto groups = singletonReassociation(baseRank, *axis);
    if constexpr (Expand) {
      SmallVector<OpFoldResult> sizes =
          tensor::getMixedSizes(rewriter, op.getLoc(), input);
      sizes.insert(sizes.begin() + *axis, rewriter.getIndexAttr(1));
      rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(op, result, input,
                                                         groups, sizes);
    } else {
      rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(op, result, input,
                                                           groups);
    }
    return success();
  }
};

class StaticSliceLowering
    : public OpConversionPattern<Torch::AtenSliceTensorOp> {
  using OpConversionPattern::OpConversionPattern;

  /// A slice along a run-time extent: constant bounds are normalised and
  /// clamped against the extent with index arithmetic, as PyTorch does.
  static LogicalResult lowerDynamicAxis(Torch::AtenSliceTensorOp op,
                                        Value input, RankedTensorType source,
                                        RankedTensorType result, int64_t axis,
                                        ConversionPatternRewriter &rewriter) {
    int64_t step;
    if (!matchPattern(op.getStep(), Torch::m_TorchConstantInt(&step)) ||
        step <= 0)
      return rewriter.notifyMatchFailure(op, "requires a constant step");
    auto constantBound = [&](Value bound) -> FailureOr<std::optional<int64_t>> {
      if (isa<Torch::NoneType>(bound.getType()))
        return std::optional<int64_t>();
      int64_t value;
      if (!matchPattern(bound, Torch::m_TorchConstantInt(&value)))
        return failure();
      return std::optional<int64_t>(value);
    };
    auto startBound = constantBound(op.getStart());
    auto endBound = constantBound(op.getEnd());
    if (failed(startBound) || failed(endBound) ||
        source.getElementType() != result.getElementType() ||
        source.getRank() != result.getRank())
      return rewriter.notifyMatchFailure(op, "requires constant bounds");

    Location loc = op.getLoc();
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value extent = tensor::DimOp::create(rewriter, loc, input, axis);
    auto clamped = [&](const std::optional<int64_t> &bound, Value fallback) {
      if (!bound)
        return fallback;
      Value value = arith::ConstantIndexOp::create(rewriter, loc, *bound);
      if (*bound < 0)
        value = arith::AddIOp::create(rewriter, loc, extent, value);
      value = arith::MaxSIOp::create(rewriter, loc, value, zero);
      return Value(arith::MinSIOp::create(rewriter, loc, value, extent));
    };
    Value start = clamped(*startBound, zero);
    Value end = clamped(*endBound, extent);
    Value span = arith::SubIOp::create(rewriter, loc, end, start);
    span = arith::MaxSIOp::create(rewriter, loc, span, zero);
    Value stepValue = arith::ConstantIndexOp::create(rewriter, loc, step);
    Value rounding = arith::ConstantIndexOp::create(rewriter, loc, step - 1);
    Value count = arith::DivUIOp::create(
        rewriter, loc, arith::AddIOp::create(rewriter, loc, span, rounding),
        stepValue);

    SmallVector<OpFoldResult> offsets(source.getRank(),
                                      rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes =
        tensor::getMixedSizes(rewriter, loc, input);
    SmallVector<OpFoldResult> strides(source.getRank(),
                                      rewriter.getIndexAttr(1));
    offsets[axis] = start;
    sizes[axis] = count;
    strides[axis] = rewriter.getIndexAttr(step);

    SmallVector<int64_t> shape(source.getShape());
    shape[axis] = ShapedType::kDynamic;
    auto exact = RankedTensorType::get(shape, source.getElementType());
    Value extracted = tensor::ExtractSliceOp::create(
        rewriter, loc, exact, input, offsets, sizes, strides);
    if (exact != result)
      extracted = tensor::CastOp::create(rewriter, loc, result, extracted);
    rewriter.replaceOp(op, extracted);
    return success();
  }

  LogicalResult
  matchAndRewrite(Torch::AtenSliceTensorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1)
      return failure();
    Value input = adaptor.getSelf().front();
    // A dynamic dim other than the sliced axis is carried through.
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!source || !result)
      return rewriter.notifyMatchFailure(op, "requires ranked tensors");
    auto axisOr = getAxis(op.getDim(), source.getRank());
    if (succeeded(axisOr) && source.isDynamicDim(*axisOr))
      return lowerDynamicAxis(op, input, source, result, *axisOr, rewriter);
    auto slice = getStaticSlice(op, source.getShape());
    // The result may be less precise than the slice: Torch types an extent as
    // unknown when a bound is None.
    bool compatible =
        succeeded(slice) && slice->sizes.size() == result.getRank();
    if (compatible)
      for (auto [computed, declared] :
           llvm::zip_equal(slice->sizes, result.getShape()))
        compatible &= declared == computed || ShapedType::isDynamic(declared);
    if (!compatible || source.getElementType() != result.getElementType())
      return rewriter.notifyMatchFailure(op, "invalid static slice");
    if (source == result) {
      rewriter.replaceOp(op, input);
      return success();
    }
    int64_t axis = *getAxis(op.getDim(), source.getRank());
    auto exact = RankedTensorType::get(slice->sizes, result.getElementType());
    Value extracted = tensor::ExtractSliceOp::create(
        rewriter, op.getLoc(), exact, input,
        asIndexAttrs(rewriter, slice->offsets),
        slicedSizes(rewriter, op.getLoc(), input, axis, slice->sizes[axis]),
        asIndexAttrs(rewriter, slice->strides));
    if (exact != result)
      extracted =
          tensor::CastOp::create(rewriter, op.getLoc(), result, extracted);
    rewriter.replaceOp(op, extracted);
    return success();
  }
};

class SliceScatterLowering
    : public OpConversionPattern<Torch::AtenSliceScatterOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenSliceScatterOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1 || adaptor.getSrc().size() != 1)
      return failure();
    Value input = adaptor.getSelf().front();
    Value update = adaptor.getSrc().front();
    auto source = staticTensor(input);
    auto patch = staticTensor(update);
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!source || !patch || source != result ||
        source.getElementType() != patch.getElementType())
      return rewriter.notifyMatchFailure(op, "requires static tensor types");
    auto slice = getStaticSlice(op, source.getShape());
    if (failed(slice) || slice->sizes != patch.getShape())
      return rewriter.notifyMatchFailure(op, "invalid static scatter slice");
    rewriter.replaceOpWithNewOp<tensor::InsertSliceOp>(
        op, update, input, asIndexAttrs(rewriter, slice->offsets),
        asIndexAttrs(rewriter, slice->sizes),
        asIndexAttrs(rewriter, slice->strides));
    return success();
  }
};

// select_scatter(x, src, dim, index) writes src into the slab of x at a
// constant index of dim, which is a rank-reducing insert_slice.
class SelectScatterLowering
    : public OpConversionPattern<Torch::AtenSelectScatterOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenSelectScatterOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getSelf().size() != 1 || adaptor.getSrc().size() != 1)
      return failure();
    Value input = adaptor.getSelf().front();
    Value update = adaptor.getSrc().front();
    auto source = staticTensor(input);
    auto patch = staticTensor(update);
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!source || !patch || source != result ||
        source.getElementType() != patch.getElementType())
      return rewriter.notifyMatchFailure(op, "requires static tensor types");
    auto axis = getAxis(op.getDim(), source.getRank());
    int64_t index;
    if (failed(axis) ||
        !matchPattern(op.getIndex(), Torch::m_TorchConstantInt(&index)))
      return rewriter.notifyMatchFailure(op,
                                         "requires an axis and constant index");
    index = Torch::toPositiveDim(index, source.getDimSize(*axis));
    SmallVector<int64_t> slabShape(source.getShape());
    slabShape.erase(slabShape.begin() + *axis);
    if (!Torch::isValidDim(index, source.getDimSize(*axis)) ||
        slabShape != patch.getShape())
      return rewriter.notifyMatchFailure(op, "invalid static scatter slab");
    SmallVector<int64_t> sizes(source.getShape());
    SmallVector<int64_t> offsets(source.getRank(), 0);
    SmallVector<int64_t> strides(source.getRank(), 1);
    sizes[*axis] = 1;
    offsets[*axis] = index;
    rewriter.replaceOpWithNewOp<tensor::InsertSliceOp>(
        op, update, input, asIndexAttrs(rewriter, offsets),
        asIndexAttrs(rewriter, sizes), asIndexAttrs(rewriter, strides));
    return success();
  }
};

class SelectLowering : public OpConversionPattern<Torch::AtenSelectIntOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenSelectIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!source || !result ||
        source.getElementType() != result.getElementType())
      return rewriter.notifyMatchFailure(op, "requires static tensor types");
    auto axis = getAxis(op.getDim(), source.getRank());
    int64_t index;
    if (failed(axis) ||
        !matchPattern(op.getIndex(), Torch::m_TorchConstantInt(&index)))
      return rewriter.notifyMatchFailure(op,
                                         "requires an axis and constant index");
    // On a dynamic axis the index cannot be range-checked here: torch.export
    // guards it, and a negative index counts from the run-time extent.
    const bool dynamicAxis = source.isDynamicDim(*axis);
    if (!dynamicAxis) {
      index = Torch::toPositiveDim(index, source.getDimSize(*axis));
      if (!Torch::isValidDim(index, source.getDimSize(*axis)))
        return rewriter.notifyMatchFailure(op, "selection index out of range");
    }

    SmallVector<int64_t> shape(source.getShape());
    shape.erase(shape.begin() + *axis);
    if (shape != result.getShape())
      return rewriter.notifyMatchFailure(op, "invalid selection result shape");

    SmallVector<int64_t> sizes(source.getShape());
    SmallVector<int64_t> offsets(source.getRank(), 0);
    SmallVector<int64_t> strides(source.getRank(), 1);
    sizes[*axis] = 1;
    offsets[*axis] = dynamicAxis ? 0 : index;
    SmallVector<OpFoldResult> mixedSizes =
        slicedSizes(rewriter, op.getLoc(), input, *axis, 1);
    SmallVector<OpFoldResult> mixedOffsets = asIndexAttrs(rewriter, offsets);
    if (dynamicAxis) {
      if (index >= 0) {
        mixedOffsets[*axis] = rewriter.getIndexAttr(index);
      } else {
        Value extent =
            tensor::DimOp::create(rewriter, op.getLoc(), input, *axis);
        Value back =
            arith::ConstantIndexOp::create(rewriter, op.getLoc(), index);
        mixedOffsets[*axis] =
            arith::AddIOp::create(rewriter, op.getLoc(), extent, back)
                .getResult();
      }
    }
    // Keep the selected axis until collapse so other singleton dimensions
    // are retained even when the result shape cannot distinguish them.
    auto sliceType = RankedTensorType::get(sizes, source.getElementType());
    Value slice = tensor::ExtractSliceOp::create(
        rewriter, op.getLoc(), sliceType, input, mixedOffsets, mixedSizes,
        asIndexAttrs(rewriter, strides));
    auto groups = singletonReassociation(result.getRank(), *axis);
    rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(op, result, slice,
                                                         groups);
    return success();
  }
};

template <typename TorchOp>
class BroadcastLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if constexpr (std::is_same_v<TorchOp, Torch::AtenExpandOp> ||
                  std::is_same_v<TorchOp, Torch::AtenExpandCopyOp>) {
      bool implicit;
      if (!matchPattern(op.getImplicit(),
                        Torch::m_TorchConstantBool(&implicit)) ||
          implicit)
        return rewriter.notifyMatchFailure(op, "requires an explicit expand");
    }
    Value input = adaptor.getSelf();
    auto source = staticTensor(input);
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (result && !(source && result.hasStaticShape()))
      return lowerDynamic(op, adaptor, input, result, rewriter);
    SmallVector<int64_t> shape;
    if (!source || !result || !result.hasStaticShape() ||
        source.getElementType() != result.getElementType() ||
        !matchPattern(op.getSize(), Torch::m_TorchListOfConstantInts(shape)) ||
        static_cast<int64_t>(shape.size()) != result.getRank() ||
        source.getRank() > result.getRank() || result.getRank() > 8)
      return rewriter.notifyMatchFailure(op,
                                         "requires a constant broadcast shape");

    int64_t leading = result.getRank() - source.getRank();
    for (auto [axis, dim] : llvm::enumerate(shape)) {
      int64_t inputDim = static_cast<int64_t>(axis) - leading;
      int64_t extent = inputDim >= 0 ? source.getDimSize(inputDim) : 1;
      if (dim == -1 && inputDim >= 0)
        dim = extent;
      if (dim != result.getDimSize(axis) || (extent != 1 && extent != dim))
        return rewriter.notifyMatchFailure(op,
                                           "incompatible broadcast dimensions");
    }
    if (source == result) {
      rewriter.replaceOp(op, input);
      return success();
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    auto expand = hip::ExpandOp::create(rewriter, loc, context, input,
                                        makeIntVector(rewriter, loc, shape),
                                        makeEmpty(rewriter, loc, result));
    rewriter.replaceOp(op, expand.getResultTensors());
    return success();
  }

  // The target shape holds run-time ints (aten.size.int results and their
  // arithmetic). A -1 keeps the extent of the input axis it lines up with.
  LogicalResult lowerDynamic(TorchOp op, typename Base::OpAdaptor adaptor,
                             Value input, RankedTensorType result,
                             ConversionPatternRewriter &rewriter) const {
    auto source = dyn_cast<RankedTensorType>(input.getType());
    Location loc = op.getLoc();
    Value sizeOperand = adaptor.getSize();
    FailureOr<hip::pytorch::MixedIntList> list =
        hip::pytorch::matchMixedIntList(rewriter, loc, sizeOperand);
    if (!source || failed(list) ||
        source.getElementType() != result.getElementType() ||
        static_cast<int64_t>(list->elements.size()) != result.getRank() ||
        source.getRank() > result.getRank() || result.getRank() > 8)
      return rewriter.notifyMatchFailure(
          op, "requires a size list of ints and a result of rank 8 or less");
    SmallVector<OpFoldResult> inputSizes =
        tensor::getMixedSizes(rewriter, loc, input);
    int64_t leading = result.getRank() - source.getRank();
    SmallVector<OpFoldResult> sizes;
    for (auto [axis, size] : llvm::enumerate(list->elements)) {
      int64_t inputAxis = static_cast<int64_t>(axis) - leading;
      std::optional<int64_t> constant = getConstantIntValue(size);
      if (constant && *constant == -1) {
        if (inputAxis < 0)
          return rewriter.notifyMatchFailure(op,
                                             "-1 for a new leading dimension");
        sizes.push_back(inputSizes[inputAxis]);
        continue;
      }
      // A static extent other than 1 must match: it cannot be broadcast.
      if (constant && inputAxis >= 0 && !source.isDynamicDim(inputAxis) &&
          source.getDimSize(inputAxis) != 1 &&
          source.getDimSize(inputAxis) != *constant)
        return rewriter.notifyMatchFailure(op,
                                           "incompatible broadcast dimensions");
      sizes.push_back(size);
    }
    if (source == result && hip::pytorch::proveAllEqual(sizes, inputSizes)) {
      rewriter.replaceOp(op, input);
      return success();
    }
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    FailureOr<Value> init =
        hip::pytorch::createEmpty(rewriter, op, result, sizes);
    if (failed(init))
      return failure();
    auto expand = hip::ExpandOp::create(
        rewriter, loc, *ctxOrFailure, input,
        hip::pytorch::shapeTensor(rewriter, loc, sizes), *init);
    rewriter.replaceOp(op, expand.getResultTensors());
    return success();
  }
};

template <typename TorchOp>
class RepeatLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto source = staticTensor(input);
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    SmallVector<int64_t> repeats;
    Value counts;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenTileOp>)
      counts = op.getDims();
    else
      counts = op.getRepeats();
    if (!source || !result || !result.hasStaticShape() ||
        result.getRank() < source.getRank() ||
        source.getElementType() != result.getElementType() ||
        !matchPattern(counts, Torch::m_TorchListOfConstantInts(repeats)))
      return rewriter.notifyMatchFailure(op, "requires constant repeat counts");
    if constexpr (std::is_same_v<TorchOp, Torch::AtenTileOp>) {
      if (repeats.size() < static_cast<size_t>(source.getRank()))
        repeats.insert(repeats.begin(), source.getRank() - repeats.size(), 1);
    }
    if (static_cast<int64_t>(repeats.size()) != result.getRank())
      return rewriter.notifyMatchFailure(op,
                                         "repeat counts disagree with rank");

    int64_t leading = result.getRank() - source.getRank();
    SmallVector<int64_t> split, expanded;
    SmallVector<ReassociationIndices> resultGroups;
    for (auto [axis, count] : llvm::enumerate(repeats)) {
      int64_t inputAxis = static_cast<int64_t>(axis) - leading;
      int64_t extent = inputAxis < 0 ? 1 : source.getDimSize(inputAxis);
      auto size = llvm::checkedMul(extent, count);
      if (!size || extent <= 0 || count <= 0 ||
          *size != result.getDimSize(axis))
        return rewriter.notifyMatchFailure(op, "invalid repeat result shape");

      ReassociationIndices group;
      if (count != 1) {
        group.push_back(split.size());
        split.push_back(1);
        expanded.push_back(count);
      }
      group.push_back(split.size());
      split.push_back(extent);
      expanded.push_back(extent);
      resultGroups.push_back(std::move(group));
    }
    if (source == result) {
      rewriter.replaceOp(op, input);
      return success();
    }
    // Put a broadcast dimension before each repeated axis. Collapsing each
    // pair copies whole slices, including Boolean values and signed zero.
    if (split.size() > 8)
      return rewriter.notifyMatchFailure(op, "repeat exceeds HIP expand rank");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;

    Location loc = op.getLoc();
    Type element = source.getElementType();
    if (static_cast<int64_t>(split.size()) != source.getRank()) {
      SmallVector<ReassociationIndices> inputGroups;
      if (source.getRank()) {
        ReassociationIndices first;
        for (int64_t dim = 0; dim < leading; ++dim)
          llvm::append_range(first, resultGroups[dim]);
        llvm::append_range(first, resultGroups[leading]);
        inputGroups.push_back(std::move(first));
        for (int64_t dim = leading + 1; dim < result.getRank(); ++dim)
          inputGroups.push_back(resultGroups[dim]);
      }
      input = tensor::ExpandShapeOp::create(
          rewriter, loc, RankedTensorType::get(split, element), input,
          inputGroups);
    }
    auto expandedType = RankedTensorType::get(expanded, element);
    auto output = hip::ExpandOp::create(rewriter, loc, context, input,
                                        makeIntVector(rewriter, loc, expanded),
                                        makeEmpty(rewriter, loc, expandedType));
    if (expandedType == result)
      rewriter.replaceOp(op, output.getResultTensors());
    else
      rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(
          op, result, output.getResultTensors().front(), resultGroups);
    return success();
  }
};
class CatLowering : public OpConversionPattern<Torch::AtenCatOp> {
  using OpConversionPattern::OpConversionPattern;

  // The inputs agree on every dim but the concatenation axis, which each
  // contributes its own extent to. Equal dims are proved, never assumed.
  LogicalResult lowerDynamic(Torch::AtenCatOp op, ValueRange inputs,
                             RankedTensorType result,
                             ConversionPatternRewriter &rewriter) const {
    auto axis = getAxis(op.getDim(), result.getRank());
    if (failed(axis))
      return rewriter.notifyMatchFailure(op, "invalid concatenation dimension");
    SmallVector<RankedTensorType> types;
    for (Value input : inputs) {
      auto type = dyn_cast<RankedTensorType>(input.getType());
      if (!type || type.getElementType() != result.getElementType() ||
          type.getRank() != result.getRank())
        return rewriter.notifyMatchFailure(op,
                                           "incompatible concatenation input");
      types.push_back(type);
    }
    for (auto [input, type] :
         llvm::zip_equal(inputs.drop_front(), llvm::drop_begin(types)))
      for (int64_t dim = 0; dim < result.getRank(); ++dim) {
        if (dim == *axis)
          continue;
        if (!types.front().isDynamicDim(dim) && !type.isDynamicDim(dim)) {
          if (types.front().getDimSize(dim) != type.getDimSize(dim))
            return rewriter.notifyMatchFailure(
                op, "incompatible concatenation shape");
          continue;
        }
        auto equal =
            hip::pytorch::proveDimsEqual(inputs.front(), dim, input, dim);
        if (failed(equal) || !*equal)
          return rewriter.notifyMatchFailure(
              op, "cannot prove equal concatenation dims");
      }
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Location loc = op.getLoc();
    SmallVector<OpFoldResult> sizes =
        tensor::getMixedSizes(rewriter, loc, inputs.front());
    for (Value input : inputs.drop_front()) {
      OpFoldResult extent = tensor::getMixedSizes(rewriter, loc, input)[*axis];
      auto lhs = getConstantIntValue(sizes[*axis]);
      auto rhs = getConstantIntValue(extent);
      if (lhs && rhs)
        sizes[*axis] = rewriter.getIndexAttr(*lhs + *rhs);
      else
        sizes[*axis] =
            arith::AddIOp::create(
                rewriter, loc,
                getValueOrCreateConstantIndexOp(rewriter, loc, sizes[*axis]),
                getValueOrCreateConstantIndexOp(rewriter, loc, extent))
                .getResult();
    }
    FailureOr<Value> empty =
        hip::pytorch::createEmpty(rewriter, op, result, sizes);
    if (failed(empty))
      return failure();
    auto concat =
        hip::ConcatOp::create(rewriter, loc, *ctxOrFailure, inputs, *empty,
                              rewriter.getI64IntegerAttr(*axis));
    rewriter.replaceOp(op, concat->getResults());
    return success();
  }

  LogicalResult
  matchAndRewrite(Torch::AtenCatOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ValueRange inputs = adaptor.getTensors();
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (result && !inputs.empty() &&
        (!result.hasStaticShape() || llvm::any_of(inputs, [](Value input) {
          auto type = dyn_cast<RankedTensorType>(input.getType());
          return type && !type.hasStaticShape();
        })))
      return lowerDynamic(op, inputs, result, rewriter);
    if (!result || !result.hasStaticShape() || inputs.empty())
      return rewriter.notifyMatchFailure(
          op, "requires static result and tensor list");

    auto axis = getAxis(op.getDim(), result.getRank());
    if (failed(axis))
      return rewriter.notifyMatchFailure(op, "invalid concatenation dimension");
    int64_t extent = 0;
    for (Value input : inputs) {
      auto type = staticTensor(input);
      if (!type || type.getElementType() != result.getElementType() ||
          type.getRank() != result.getRank())
        return rewriter.notifyMatchFailure(op,
                                           "incompatible concatenation input");
      for (int64_t dim = 0; dim < type.getRank(); ++dim)
        if (dim != *axis && type.getDimSize(dim) != result.getDimSize(dim))
          return rewriter.notifyMatchFailure(
              op, "incompatible concatenation shape");
      auto total = llvm::checkedAdd(extent, type.getDimSize(*axis));
      if (!total)
        return rewriter.notifyMatchFailure(op, "concatenation extent overflow");
      extent = *total;
    }
    if (extent != result.getDimSize(*axis))
      return rewriter.notifyMatchFailure(op, "incorrect concatenation extent");

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    auto concat = hip::ConcatOp::create(rewriter, loc, context, inputs,
                                        makeEmpty(rewriter, loc, result),
                                        rewriter.getI64IntegerAttr(*axis));
    rewriter.replaceOp(op, concat->getResults());
    return success();
  }
};

class StackLowering : public OpConversionPattern<Torch::AtenStackOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenStackOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ValueRange inputs = adaptor.getTensors();
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (inputs.empty() || !result || !result.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "requires static stack inputs");
    auto axis = getAxis(op.getDim(), result.getRank());
    if (failed(axis) ||
        static_cast<int64_t>(inputs.size()) != result.getDimSize(*axis))
      return rewriter.notifyMatchFailure(op,
                                         "invalid stack axis or result extent");

    SmallVector<int64_t> shape(result.getShape());
    shape.erase(shape.begin() + *axis);
    Type element = result.getElementType();
    auto source = RankedTensorType::get(shape, element);
    if (!llvm::all_of(inputs,
                      [&](Value input) { return input.getType() == source; }))
      return rewriter.notifyMatchFailure(
          op, "requires equally shaped stack inputs");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;

    Location loc = op.getLoc();
    shape.insert(shape.begin() + *axis, 1);
    auto single = RankedTensorType::get(shape, element);
    auto groups = singletonReassociation(source.getRank(), *axis);
    SmallVector<Value> slices;
    for (Value input : inputs)
      slices.push_back(
          tensor::ExpandShapeOp::create(rewriter, loc, single, input, groups));
    auto concat = hip::ConcatOp::create(rewriter, loc, context, slices,
                                        makeEmpty(rewriter, loc, result),
                                        rewriter.getI64IntegerAttr(*axis));
    rewriter.replaceOp(op, concat->getResults());
    return success();
  }
};
/// The destination of a pad: a dynamic result dim is the run-time source
/// extent plus the (constant) padding on both sides.
Value padDestination(ConversionPatternRewriter &rewriter, Location loc,
                     Value input, RankedTensorType result,
                     ArrayRef<int64_t> pads) {
  if (result.hasStaticShape())
    return makeEmpty(rewriter, loc, result);
  const int64_t rank = result.getRank();
  SmallVector<OpFoldResult> sizes;
  for (int64_t dim : llvm::seq<int64_t>(0, rank)) {
    if (!result.isDynamicDim(dim)) {
      sizes.push_back(rewriter.getIndexAttr(result.getDimSize(dim)));
      continue;
    }
    Value extent = tensor::DimOp::create(rewriter, loc, input, dim);
    Value total = arith::ConstantIndexOp::create(rewriter, loc,
                                                 pads[dim] + pads[rank + dim]);
    sizes.push_back(
        arith::AddIOp::create(rewriter, loc, extent, total).getResult());
  }
  return tensor::EmptyOp::create(rewriter, loc, sizes, result.getElementType());
}

// aten.constant_pad_nd and aten.pad. aten.pad adds a mode: reflect, replicate
// and circular are the edge cases hip.pad has as "reflect", "edge" and "wrap",
// which pad without a fill value and never crop.
template <typename TorchOp>
class ConstantPadLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  using typename Base::OneToNOpAdaptor;

  LogicalResult
  matchAndRewrite(TorchOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The mode string and an absent fill convert to no value at all.
    if (adaptor.getSelf().size() != 1)
      return rewriter.notifyMatchFailure(op, "requires one tensor operand");
    Value input = adaptor.getSelf().front();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    SmallVector<int64_t> torchPads;
    if (!source || !result || source.getRank() != result.getRank() ||
        source.getElementType() != result.getElementType() ||
        !matchPattern(op.getPad(),
                      Torch::m_TorchListOfConstantInts(torchPads)) ||
        torchPads.size() % 2 || torchPads.size() / 2 > source.getRank())
      return rewriter.notifyMatchFailure(op,
                                         "requires consistent static padding");

    StringRef mode = "constant";
    if constexpr (std::is_same_v<TorchOp, Torch::AtenPadOp>) {
      std::string name;
      if (!matchPattern(op.getMode(), Torch::m_TorchConstantStr(name)))
        return rewriter.notifyMatchFailure(op, "requires a constant mode");
      if (name == "reflect")
        mode = "reflect";
      else if (name == "replicate")
        mode = "edge";
      else if (name == "circular")
        mode = "wrap";
      else if (name != "constant")
        return rewriter.notifyMatchFailure(op, "unknown padding mode");
      if (mode != "constant" &&
          llvm::any_of(torchPads, [](int64_t pad) { return pad < 0; }))
        return rewriter.notifyMatchFailure(
            op, "only a constant pad can crop with a negative width");
    }

    // The fill value of the constant mode: aten.pad takes an optional float,
    // none meaning zero.
    auto fillValue = [&](double &value, bool &isInteger,
                         int64_t &integer) -> bool {
      isInteger = false;
      if constexpr (std::is_same_v<TorchOp, Torch::AtenPadOp>) {
        if (isa<Torch::NoneType>(op.getValue().getType())) {
          value = 0.0;
          return true;
        }
      }
      if (matchPattern(op.getValue(), Torch::m_TorchConstantFloat(&value)))
        return true;
      if (!matchPattern(op.getValue(), Torch::m_TorchConstantInt(&integer)))
        return false;
      isInteger = true;
      value = static_cast<double>(integer);
      return true;
    };
    Type element = source.getElementType();
    Attribute fill;
    if (mode != "constant") {
      if (!(element.isF16() || element.isF32() ||
            element.isSignlessInteger(64) || element.isSignlessInteger(32)))
        return rewriter.notifyMatchFailure(op, "unsupported pad type");
    } else if (auto floating = dyn_cast<FloatType>(element);
               floating && (floating.isF16() || floating.isF32())) {
      const llvm::fltSemantics &semantics = floating.getFloatSemantics();
      APFloat value(semantics);
      double real;
      bool isInteger;
      int64_t integer = 0;
      if (!fillValue(real, isInteger, integer))
        return rewriter.notifyMatchFailure(op,
                                           "requires a constant fill value");
      if (isInteger) {
        // Rounds once, as PyTorch converts an integer scalar.
        value.convertFromAPInt(APInt(64, integer, /*isSigned=*/true),
                               /*IsSigned=*/true, APFloat::rmNearestTiesToEven);
      } else {
        value = APFloat(real);
        bool lossy;
        value.convert(semantics, APFloat::rmNearestTiesToEven, &lossy);
      }
      // PyTorch rejects a finite fill beyond the element type's range instead
      // of padding with infinity.
      if (std::isfinite(real) &&
          std::abs(real) > APFloat::getLargest(semantics).convertToDouble())
        return rewriter.notifyMatchFailure(
            op, "fill value overflows the element type");
      fill = rewriter.getFloatAttr(floating, value);
    } else if (element.isSignlessInteger(64) || element.isSignlessInteger(32)) {
      double value;
      bool isInteger;
      int64_t integer = 0;
      if (!fillValue(value, isInteger, integer) ||
          (!isInteger && value != 0.0) ||
          !APInt(64, integer).isSignedIntN(element.getIntOrFloatBitWidth()))
        return rewriter.notifyMatchFailure(
            op, "requires a representable integer fill");
      fill = rewriter.getIntegerAttr(element, integer);
    } else {
      return rewriter.notifyMatchFailure(op, "unsupported pad type");
    }

    int64_t rank = source.getRank();
    SmallVector<int64_t> pads(2 * rank, 0);
    for (size_t i = 0; i < torchPads.size() / 2; ++i) {
      pads[rank - 1 - i] = torchPads[2 * i];
      pads[2 * rank - 1 - i] = torchPads[2 * i + 1];
    }
    for (int64_t dim = 0; dim < rank; ++dim) {
      const int64_t lower = pads[dim];
      const int64_t upper = pads[rank + dim];
      if (source.isDynamicDim(dim)) {
        // The padded extent is computed from the run-time one below.
        if (!result.isDynamicDim(dim))
          return rewriter.notifyMatchFailure(op, "incorrect padded shape");
        continue;
      }
      auto cropped =
          llvm::checkedAdd(source.getDimSize(dim), std::min<int64_t>(lower, 0));
      if (cropped)
        cropped = llvm::checkedAdd(*cropped, std::min<int64_t>(upper, 0));
      if (!cropped || *cropped < 0)
        return rewriter.notifyMatchFailure(op,
                                           "crop exceeds the source extent");

      auto padded = llvm::checkedAdd(*cropped, std::max<int64_t>(lower, 0));
      if (padded)
        padded = llvm::checkedAdd(*padded, std::max<int64_t>(upper, 0));
      if (!padded || *padded != result.getDimSize(dim))
        return rewriter.notifyMatchFailure(op, "incorrect padded shape");
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    auto pad = hip::PadOp::create(
        rewriter, loc, context, input, makeIntVector(rewriter, loc, pads),
        Value{}, Value{}, padDestination(rewriter, loc, input, result, pads),
        rewriter.getStringAttr(mode),
        rewriter.getDenseI64ArrayAttr(ArrayRef(pads).take_front(rank)), fill);
    rewriter.replaceOp(op, pad->getResults());
    return success();
  }
};

class EmptyLowering
    : public OpConversionPattern<Torch::AtenEmptyMemoryFormatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenEmptyMemoryFormatOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getResult().use_empty()) {
      rewriter.eraseOp(op);
      return success();
    }
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    SmallVector<int64_t> shape;
    // A run-time size list (aten.size.int results) fills the dynamic dims.
    SmallVector<Value> dynamicSizes;
    const bool constantSizes =
        matchPattern(op.getSize(), Torch::m_TorchListOfConstantInts(shape));
    if (!result || !adaptor.getMemoryFormat().empty() ||
        (constantSizes &&
         (!result.hasStaticShape() || shape != result.getShape())))
      return rewriter.notifyMatchFailure(
          op, "requires a static contiguous empty tensor");
    if (!constantSizes) {
      if (adaptor.getSize().size() != 1)
        return rewriter.notifyMatchFailure(op, "requires a size list");
      FailureOr<hip::pytorch::MixedIntList> list =
          hip::pytorch::matchMixedIntList(rewriter, op.getLoc(),
                                          adaptor.getSize().front());
      if (failed(list) ||
          static_cast<int64_t>(list->elements.size()) != result.getRank())
        return rewriter.notifyMatchFailure(
            op, "requires a size list of ints matching the result rank");
      for (auto [axis, size] : llvm::enumerate(list->elements)) {
        std::optional<int64_t> constant = getConstantIntValue(size);
        if (result.isDynamicDim(axis))
          dynamicSizes.push_back(
              getValueOrCreateConstantIndexOp(rewriter, op.getLoc(), size));
        else if (!constant || *constant != result.getDimSize(axis))
          return rewriter.notifyMatchFailure(
              op, "size disagrees with the static result extent");
      }
    }

    int64_t layout = 0;
    bool pinned = false;
    if ((!isa<Torch::NoneType>(op.getLayout().getType()) &&
         (!matchPattern(op.getLayout(), Torch::m_TorchConstantInt(&layout)) ||
          layout != 0)) ||
        (!isa<Torch::NoneType>(op.getPinMemory().getType()) &&
         (!matchPattern(op.getPinMemory(),
                        Torch::m_TorchConstantBool(&pinned)) ||
          pinned)))
      return rewriter.notifyMatchFailure(op,
                                         "requires an unpinned strided tensor");
    if (!hip::pytorch::isCompileDevice(op.getDevice(),
                                       /*noneInheritsInput=*/false))
      return rewriter.notifyMatchFailure(op, "requires the compile device");
    // Compare against the Torch result dtype: the converted element type is
    // signless and torch-mlir's dtype helper aborts on it.
    if (!hip::pytorch::dtypeOperandMatchesResult(op.getDtype(), op.getResult()))
      return rewriter.notifyMatchFailure(op,
                                         "dtype disagrees with result type");

    if (!constantSizes) {
      rewriter.replaceOp(
          op, tensor::EmptyOp::create(rewriter, op.getLoc(), result.getShape(),
                                      result.getElementType(), dynamicSizes)
                  .getResult());
      return success();
    }
    rewriter.replaceOp(op, makeEmpty(rewriter, op.getLoc(), result));
    return success();
  }
};

bool normalizeAxis(int64_t &axis, int64_t rank) {
  if (axis < 0)
    axis += rank;
  return axis >= 0 && axis < rank;
}

/// aten.flip, and fliplr / flipud, which flip a fixed axis (1 and 0).
template <typename TorchOp>
class FlipLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto type = dyn_cast<RankedTensorType>(input.getType());
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    SmallVector<int64_t> axes;
    bool constantAxes = true;
    if constexpr (std::is_same_v<TorchOp, Torch::AtenFliplrOp>)
      axes = {1};
    else if constexpr (std::is_same_v<TorchOp, Torch::AtenFlipudOp>)
      axes = {0};
    else
      constantAxes =
          matchPattern(op.getDims(), Torch::m_TorchListOfConstantInts(axes));
    if (!type || type != result || type.getRank() > 8 || !constantAxes)
      return rewriter.notifyMatchFailure(
          op, "requires a ranked tensor and constant axes");
    for (int64_t &axis : axes)
      if (!normalizeAxis(axis, type.getRank()))
        return rewriter.notifyMatchFailure(op, "flip axis out of range");
    llvm::sort(axes);
    if (std::adjacent_find(axes.begin(), axes.end()) != axes.end())
      return rewriter.notifyMatchFailure(op, "flip axes must be unique");
    if (axes.empty()) {
      rewriter.replaceOp(op, input);
      return success();
    }
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    // A dynamic dim is read from the input, which has the result's shape.
    Value init = type.hasStaticShape()
                     ? makeEmpty(rewriter, loc, result)
                     : hip::pytorch::emptyLike(rewriter, loc, input,
                                               type.getElementType());
    auto flip = hip::ReverseOp::create(rewriter, loc, context, input, init,
                                       rewriter.getI64ArrayAttr(axes));
    rewriter.replaceOp(op, flip->getResults());
    return success();
  }
};

class RollLowering : public OpConversionPattern<Torch::AtenRollOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenRollOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto type = staticTensor(input);
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    SmallVector<int64_t> shifts, axes;
    if (!type || type != result || type.getRank() > 8 ||
        !matchPattern(op.getShifts(),
                      Torch::m_TorchListOfConstantInts(shifts)) ||
        !matchPattern(op.getDims(), Torch::m_TorchListOfConstantInts(axes)) ||
        axes.empty() || shifts.size() != axes.size() ||
        llvm::any_of(type.getShape(), [](int64_t size) { return size <= 0; }))
      return rewriter.notifyMatchFailure(
          op, "requires positive static extents and explicit axes and shifts");
    for (int64_t &axis : axes)
      if (!normalizeAxis(axis, type.getRank()))
        return rewriter.notifyMatchFailure(op, "roll axis out of range");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    for (auto [axis, shift] : llvm::zip_equal(axes, shifts)) {
      int64_t extent = type.getDimSize(axis);
      shift %= extent;
      if (shift < 0)
        shift += extent;
      if (shift == 0)
        continue;
      auto slice = [&](int64_t start, int64_t count) -> Value {
        SmallVector<int64_t> offsets(type.getRank(), 0);
        SmallVector<int64_t> sizes(type.getShape());
        SmallVector<int64_t> strides(type.getRank(), 1);
        offsets[axis] = start;
        sizes[axis] = count;
        auto sliceType = RankedTensorType::get(sizes, type.getElementType());
        return tensor::ExtractSliceOp::create(
            rewriter, loc, sliceType, input, asIndexAttrs(rewriter, offsets),
            asIndexAttrs(rewriter, sizes), asIndexAttrs(rewriter, strides));
      };
      Value tail = slice(extent - shift, shift);
      Value head = slice(0, extent - shift);
      input =
          hip::ConcatOp::create(rewriter, loc, context, ValueRange{tail, head},
                                makeEmpty(rewriter, loc, type),
                                rewriter.getI64IntegerAttr(axis))
              ->getResult(0);
    }
    rewriter.replaceOp(op, input);
    return success();
  }
};

template <typename TorchOp>
class PrimsShapeLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getA();
    auto source = staticTensor(input);
    auto result =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!source || !result || !result.hasStaticShape() ||
        source.getElementType() != result.getElementType())
      return rewriter.notifyMatchFailure(
          op, "requires matching static element types");

    SmallVector<ReassociationIndices> groups;
    SmallVector<int64_t> shape;
    int64_t rank = source.getRank();
    constexpr bool expands = std::is_same_v<TorchOp, Torch::PrimsSplitDimOp>;
    if constexpr (std::is_same_v<TorchOp, Torch::PrimsCollapseOp>) {
      auto start = getAxis(op.getStart(), rank);
      auto end = getAxis(op.getEnd(), rank);
      if (failed(start) || failed(end) || *end < *start)
        return rewriter.notifyMatchFailure(
            op, "requires an ordered collapse axis range");
      for (int64_t i = 0; i < rank; ++i) {
        if (i <= *start || i > *end) {
          groups.push_back({i});
          shape.push_back(source.getDimSize(i));
        } else {
          auto extent = llvm::checkedMul(shape.back(), source.getDimSize(i));
          if (!extent)
            return rewriter.notifyMatchFailure(op, "collapsed extent overflow");
          shape.back() = *extent;
          groups.back().push_back(i);
        }
      }
    } else if constexpr (std::is_same_v<TorchOp, Torch::PrimsSqueezeOp>) {
      SmallVector<int64_t> axes;
      if (!matchPattern(op.getDimensions(),
                        Torch::m_TorchListOfConstantInts(axes)))
        return rewriter.notifyMatchFailure(op,
                                           "requires constant squeeze axes");
      SmallVector<bool> removed(rank, false);
      for (int64_t axis : axes) {
        if (!normalizeAxis(axis, rank) || removed[axis] ||
            source.getDimSize(axis) != 1)
          return rewriter.notifyMatchFailure(
              op, "squeeze expects unique singleton axes");
        removed[axis] = true;
      }
      ReassociationIndices leading;
      for (int64_t i = 0; i < rank; ++i) {
        if (!removed[i]) {
          groups.push_back(std::move(leading));
          groups.back().push_back(i);
          shape.push_back(source.getDimSize(i));
        } else if (!groups.empty()) {
          groups.back().push_back(i);
        } else {
          leading.push_back(i);
        }
      }
    } else {
      auto dim = getAxis(op.getDim(), rank);
      int64_t outer;
      if (failed(dim) ||
          !matchPattern(op.getOuterLength(),
                        Torch::m_TorchConstantInt(&outer)) ||
          outer <= 0 || source.getDimSize(*dim) % outer != 0)
        return rewriter.notifyMatchFailure(
            op, "requires a constant split that divides the extent");
      for (int64_t i = 0; i < rank; ++i) {
        if (i < *dim) {
          groups.push_back({i});
          shape.push_back(source.getDimSize(i));
        } else if (i == *dim) {
          groups.push_back({i, i + 1});
          shape.push_back(outer);
          shape.push_back(source.getDimSize(i) / outer);
        } else {
          groups.push_back({i + 1});
          shape.push_back(source.getDimSize(i));
        }
      }
    }
    if (shape != result.getShape())
      return rewriter.notifyMatchFailure(
          op, "result shape disagrees with the requested transform");
    if constexpr (expands)
      rewriter.template replaceOpWithNewOp<tensor::ExpandShapeOp>(
          op, result, input, groups);
    else if (source == result)
      rewriter.replaceOp(op, input);
    else
      rewriter.template replaceOpWithNewOp<tensor::CollapseShapeOp>(
          op, result, input, groups);
    return success();
  }
};

// Lowers aten.pixel_shuffle (CRD order) as the ONNX DepthToSpace lowering does:
//   expand   [..., C, H, W]         -> [..., C/r^2, r, r, H, W]
//   transpose perm lead ++ (n, n+3, n+1, n+4, n+2)
//                                    -> [..., C/r^2, H, r, W, r]
//   collapse                         -> [..., C/r^2, H*r, W*r]
// Leading axes pass through unchanged. The rank limit of hip.transpose belongs
// to the runtime, not to this legalization.
class PixelShuffleLowering
    : public OpConversionPattern<Torch::AtenPixelShuffleOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenPixelShuffleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto source = staticTensor(input);
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    int64_t r;
    if (!source || !result || !result.hasStaticShape() ||
        source.getElementType() != result.getElementType() ||
        source.getRank() < 3 ||
        !matchPattern(op.getUpscaleFactor(), Torch::m_TorchConstantInt(&r)) ||
        r < 1)
      return rewriter.notifyMatchFailure(
          op, "requires a static rank 3 or higher tensor and a constant "
              "positive upscale factor");

    int64_t n = source.getRank() - 3;
    int64_t channels = source.getDimSize(n);
    int64_t height = source.getDimSize(n + 1);
    int64_t width = source.getDimSize(n + 2);
    auto blocks = llvm::checkedMul(r, r);
    auto outHeight = llvm::checkedMul(height, r);
    auto outWidth = llvm::checkedMul(width, r);
    if (!blocks || !outHeight || !outWidth || channels % *blocks != 0)
      return rewriter.notifyMatchFailure(
          op, "channels must divide by the squared upscale factor");
    int64_t outChannels = channels / *blocks;

    SmallVector<int64_t> lead(source.getShape().take_front(n));
    SmallVector<int64_t> expected = lead;
    expected.append({outChannels, *outHeight, *outWidth});
    if (expected != result.getShape())
      return rewriter.notifyMatchFailure(
          op, "result shape disagrees with the upscale factor");

    if (r == 1) {
      rewriter.replaceOp(op, input);
      return success();
    }
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;

    Location loc = op.getLoc();
    auto leadGroups = [&] {
      SmallVector<ReassociationIndices> groups;
      for (int64_t i = 0; i < n; ++i)
        groups.push_back({i});
      return groups;
    };
    auto expandGroups = leadGroups();
    expandGroups.append({{n, n + 1, n + 2}, {n + 3}, {n + 4}});
    SmallVector<int64_t> expandedShape = lead;
    expandedShape.append({outChannels, r, r, height, width});
    auto expandedType =
        RankedTensorType::get(expandedShape, source.getElementType());
    Value expanded = tensor::ExpandShapeOp::create(rewriter, loc, expandedType,
                                                   input, expandGroups);

    SmallVector<int64_t> perm;
    for (int64_t i = 0; i < n; ++i)
      perm.push_back(i);
    perm.append({n, n + 3, n + 1, n + 4, n + 2});
    SmallVector<int64_t> transposedShape = lead;
    transposedShape.append({outChannels, height, r, width, r});
    auto transposedType =
        RankedTensorType::get(transposedShape, source.getElementType());
    auto transposed =
        hip::TransposeOp::create(rewriter, loc, context, expanded,
                                 makeEmpty(rewriter, loc, transposedType),
                                 rewriter.getI64ArrayAttr(perm));

    auto collapseGroups = leadGroups();
    collapseGroups.append({{n}, {n + 1, n + 2}, {n + 3, n + 4}});
    rewriter.replaceOpWithNewOp<tensor::CollapseShapeOp>(
        op, result, transposed->getResult(0), collapseGroups);
    return success();
  }
};

class UnfoldLowering : public OpConversionPattern<Torch::AtenUnfoldOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenUnfoldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto type = staticTensor(input);
    auto result =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    if (!type || !result || result.getElementType() != type.getElementType())
      return rewriter.notifyMatchFailure(
          op, "requires a static input and a matching element type");
    auto axis = getAxis(op.getDimension(), type.getRank());
    int64_t size, step;
    if (failed(axis) ||
        !matchPattern(op.getSize(), Torch::m_TorchConstantInt(&size)) ||
        !matchPattern(op.getStep(), Torch::m_TorchConstantInt(&step)) ||
        size <= 0 || step <= 0 || size > type.getDimSize(*axis))
      return rewriter.notifyMatchFailure(
          op, "requires constant in-bounds window geometry");
    int64_t windows = (type.getDimSize(*axis) - size) / step + 1;
    // Abutting windows that tile the axis are a reshape of it; otherwise the
    // window elements are gathered through a literal index table.
    const bool tiled = step == size && type.getDimSize(*axis) % size == 0;
    auto count = llvm::checkedMul(windows, size);
    if (!tiled && (!count || *count > (1 << 20)))
      return rewriter.notifyMatchFailure(
          op, "unfold index tensor exceeds the materialization limit");
    SmallVector<int64_t> shape(type.getShape());
    shape[*axis] = windows;
    shape.push_back(size);
    if (shape != result.getShape())
      return rewriter.notifyMatchFailure(
          op, "result shape disagrees with the window sizes");

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    shape.pop_back();
    shape.insert(shape.begin() + *axis + 1, size);
    auto gatheredType = RankedTensorType::get(shape, type.getElementType());
    Value gathered;
    if (tiled) {
      SmallVector<ReassociationIndices> groups;
      for (int64_t i = 0; i < type.getRank(); ++i) {
        int64_t first = i > *axis ? i + 1 : i;
        if (i == *axis)
          groups.push_back({first, first + 1});
        else
          groups.push_back({first});
      }
      gathered = tensor::ExpandShapeOp::create(rewriter, loc, gatheredType,
                                               input, groups);
    } else {
      SmallVector<int64_t> indices;
      indices.reserve(*count);
      for (int64_t window = 0; window < windows; ++window)
        for (int64_t offset = 0; offset < size; ++offset)
          indices.push_back(window * step + offset);
      auto idxType =
          RankedTensorType::get({windows, size}, rewriter.getI64Type());
      Value index =
          hip::ConstantOp::create(rewriter, loc, idxType,
                                  DenseIntElementsAttr::get(idxType, indices))
              ->getResult(0);
      gathered = hip::GatherOp::create(rewriter, loc, context, input, index,
                                       makeEmpty(rewriter, loc, gatheredType),
                                       rewriter.getI64IntegerAttr(*axis))
                     ->getResult(0);
    }
    if (*axis == type.getRank() - 1) {
      rewriter.replaceOp(op, gathered);
      return success();
    }
    SmallVector<int64_t> permutation;
    for (int64_t i = 0; i < result.getRank(); ++i)
      if (i != *axis + 1)
        permutation.push_back(i);
    permutation.push_back(*axis + 1);
    auto transposed = hip::TransposeOp::create(
        rewriter, loc, context, gathered, makeEmpty(rewriter, loc, result),
        rewriter.getI64ArrayAttr(permutation));
    rewriter.replaceOp(op, transposed->getResults());
    return success();
  }
};

/// The piece sizes of a split along `axis`. split.Tensor cuts pieces of one
/// size and leaves the remainder in a smaller last piece.
bool readSplitSizes(Torch::AtenSplitWithSizesOp op, int64_t,
                    SmallVectorImpl<int64_t> &sizes) {
  return matchPattern(op.getSplitSizes(),
                      Torch::m_TorchListOfConstantInts(sizes));
}

bool readSplitSizes(Torch::AtenSplitTensorOp op, int64_t extent,
                    SmallVectorImpl<int64_t> &sizes) {
  int64_t piece;
  if (!matchPattern(op.getSplitSize(), Torch::m_TorchConstantInt(&piece)) ||
      piece <= 0)
    return false;
  for (int64_t start = 0; start < extent; start += piece)
    sizes.push_back(std::min(piece, extent - start));
  return true;
}

template <typename SplitOp>
FailureOr<SmallVector<RankedTensorType>>
getSplitTypes(SplitOp op, RankedTensorType source) {
  if (!source)
    return failure();
  auto axis = getAxis(op.getDim(), source.getRank());
  SmallVector<int64_t> sizes;
  if (failed(axis) || source.isDynamicDim(*axis) ||
      !readSplitSizes(op, source.getDimSize(*axis), sizes) || sizes.empty())
    return failure();
  SmallVector<RankedTensorType> types;
  int64_t remaining = source.getDimSize(*axis);
  for (int64_t size : sizes) {
    if (size <= 0 || size > remaining)
      return failure();
    remaining -= size;
    SmallVector<int64_t> shape(source.getShape());
    shape[*axis] = size;
    types.push_back(RankedTensorType::get(shape, source.getElementType()));
  }
  if (remaining != 0)
    return failure();
  return types;
}

template <typename SplitOp>
class SplitLowering : public OpConversionPattern<SplitOp> {
  using Base = OpConversionPattern<SplitOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(SplitOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto types = getSplitTypes(op, source);
    if (failed(types))
      return rewriter.notifyMatchFailure(
          op, "requires positive static split sizes");
    int64_t axis = *getAxis(op.getDim(), source.getRank());
    SmallVector<int64_t> offsets(source.getRank(), 0);
    SmallVector<int64_t> strides(source.getRank(), 1);
    SmallVector<Value> slices;
    for (RankedTensorType type : *types) {
      slices.push_back(tensor::ExtractSliceOp::create(
          rewriter, op.getLoc(), type, input, asIndexAttrs(rewriter, offsets),
          slicedSizes(rewriter, op.getLoc(), input, axis,
                      type.getDimSize(axis)),
          asIndexAttrs(rewriter, strides)));
      offsets[axis] += type.getDimSize(axis);
    }
    rewriter.replaceOpWithMultiple(op, {ValueRange(slices)});
    return success();
  }
};

/// unbind(x, dim) is one select per index of dim.
FailureOr<SmallVector<RankedTensorType>>
getUnbindTypes(Torch::AtenUnbindIntOp op, RankedTensorType source) {
  constexpr int64_t kMaxPieces = 4096;
  if (!source)
    return failure();
  auto axis = getAxis(op.getDim(), source.getRank());
  if (failed(axis) || source.isDynamicDim(*axis) ||
      source.getDimSize(*axis) <= 0 || source.getDimSize(*axis) > kMaxPieces)
    return failure();
  SmallVector<int64_t> shape(source.getShape());
  shape.erase(shape.begin() + *axis);
  return SmallVector<RankedTensorType>(
      source.getDimSize(*axis),
      RankedTensorType::get(shape, source.getElementType()));
}

class UnbindLowering : public OpConversionPattern<Torch::AtenUnbindIntOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenUnbindIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto source = dyn_cast<RankedTensorType>(input.getType());
    auto types = getUnbindTypes(op, source);
    if (failed(types))
      return rewriter.notifyMatchFailure(op, "requires a static unbound axis");
    int64_t axis = *getAxis(op.getDim(), source.getRank());
    SmallVector<int64_t> sliceShape(source.getShape());
    sliceShape[axis] = 1;
    auto sliceType = RankedTensorType::get(sliceShape, source.getElementType());
    SmallVector<int64_t> offsets(source.getRank(), 0);
    SmallVector<int64_t> strides(source.getRank(), 1);
    auto groups = singletonReassociation((*types)[0].getRank(), axis);
    SmallVector<Value> pieces;
    for (auto [index, type] : llvm::enumerate(*types)) {
      offsets[axis] = index;
      Value slice = tensor::ExtractSliceOp::create(
          rewriter, op.getLoc(), sliceType, input,
          asIndexAttrs(rewriter, offsets),
          slicedSizes(rewriter, op.getLoc(), input, axis, 1),
          asIndexAttrs(rewriter, strides));
      pieces.push_back(tensor::CollapseShapeOp::create(rewriter, op.getLoc(),
                                                       type, slice, groups));
    }
    rewriter.replaceOpWithMultiple(op, {ValueRange(pieces)});
    return success();
  }
};

struct Meshgrid {
  /// The axis of the grid along which each input varies.
  SmallVector<int64_t> axes;
  RankedTensorType type;
};

/// Input i of meshgrid varies along axis i of every grid; "xy" swaps the first
/// two axes. A scalar counts as a vector of one element.
template <typename MeshgridOp>
FailureOr<Meshgrid> getMeshgrid(MeshgridOp op, TypeRange inputs) {
  constexpr int64_t kMaxExpandRank = 8;
  std::string indexing = "ij";
  if constexpr (std::is_same_v<MeshgridOp, Torch::AtenMeshgridIndexingOp>)
    if (!matchPattern(op.getIndexing(), Torch::m_TorchConstantStr(indexing)))
      return failure();
  int64_t rank = inputs.size();
  if (rank == 0 || rank > kMaxExpandRank ||
      (indexing != "ij" && indexing != "xy"))
    return failure();

  Meshgrid grid;
  grid.axes = llvm::to_vector(llvm::seq<int64_t>(0, rank));
  if (indexing == "xy" && rank > 1)
    std::swap(grid.axes[0], grid.axes[1]);
  SmallVector<int64_t> shape(rank);
  Type element;
  for (auto [input, axis] : llvm::zip_equal(inputs, grid.axes)) {
    auto type = dyn_cast<RankedTensorType>(input);
    if (!type || type.getRank() > 1 ||
        (element && type.getElementType() != element))
      return failure();
    element = type.getElementType();
    shape[axis] = type.getRank() == 0 ? 1 : type.getDimSize(0);
  }
  grid.type = RankedTensorType::get(shape, element);
  return grid;
}

template <typename MeshgridOp>
class MeshgridLowering : public OpConversionPattern<MeshgridOp> {
  using Base = OpConversionPattern<MeshgridOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(MeshgridOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ValueRange inputs = adaptor.getTensors();
    FailureOr<Meshgrid> grid = getMeshgrid(op, inputs.getTypes());
    if (failed(grid))
      return rewriter.notifyMatchFailure(
          op, "requires 1 to 8 scalars or vectors of one dtype and \"ij\" or "
              "\"xy\" indexing");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();

    Location loc = op.getLoc();
    int64_t rank = inputs.size();
    OpFoldResult one = rewriter.getIndexAttr(1);
    SmallVector<OpFoldResult> sizes(rank, one);
    for (auto [input, axis] : llvm::zip_equal(inputs, grid->axes))
      if (cast<RankedTensorType>(input.getType()).getRank() == 1)
        sizes[axis] = tensor::getMixedSize(rewriter, loc, input, 0);

    SmallVector<Value> grids;
    for (auto [input, axis] : llvm::zip_equal(inputs, grid->axes)) {
      SmallVector<int64_t> shape(rank, 1);
      shape[axis] = grid->type.getDimSize(axis);
      auto liftedType =
          RankedTensorType::get(shape, grid->type.getElementType());
      Value lifted = input;
      if (liftedType != input.getType()) {
        SmallVector<OpFoldResult> liftedSizes(rank, one);
        liftedSizes[axis] = sizes[axis];
        SmallVector<ReassociationIndices> groups;
        if (cast<RankedTensorType>(input.getType()).getRank() == 1)
          groups.push_back(llvm::to_vector<2>(llvm::seq<int64_t>(0, rank)));
        lifted = tensor::ExpandShapeOp::create(rewriter, loc, liftedType, input,
                                               groups, liftedSizes);
      }
      if (liftedType == grid->type) {
        grids.push_back(lifted);
        continue;
      }
      FailureOr<Value> init =
          hip::pytorch::createEmpty(rewriter, op, grid->type, sizes);
      if (failed(init))
        return failure();
      grids.push_back(
          hip::ExpandOp::create(rewriter, loc, *ctxOrFailure, lifted,
                                hip::pytorch::shapeTensor(rewriter, loc, sizes),
                                *init)
              ->getResult(0));
    }
    rewriter.replaceOpWithMultiple(op, {ValueRange(grids)});
    return success();
  }
};

class StaticListUnpack : public OpConversionPattern<Torch::PrimListUnpackOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::PrimListUnpackOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ValueRange values = adaptor.getOperands().front();
    if (values.size() != op->getNumResults())
      return rewriter.notifyMatchFailure(op,
                                         "list arity must match the unpack");
    for (auto [value, result] : llvm::zip_equal(values, op->getResults()))
      if (value.getType() != getTypeConverter()->convertType(result.getType()))
        return rewriter.notifyMatchFailure(
            op, "unpack result type disagrees with list");
    rewriter.replaceOp(op, values);
    return success();
  }
};

class UniqueConsecutiveLowering
    : public OpConversionPattern<Torch::AtenUniqueConsecutiveOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenUniqueConsecutiveOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The one-to-one adaptor cannot represent the erased `dim=None` operand,
    // so this pattern would otherwise never match the case it supports.
    if (adaptor.getSelf().size() != 1)
      return rewriter.notifyMatchFailure(op, "requires one tensor input");
    Value input = adaptor.getSelf().front();
    auto type = staticTensor(input);
    bool inverse, counts;
    if (!type || type.getRank() != 1 || type.getDimSize(0) != 1 ||
        !matchPattern(op.getReturnInverse(),
                      Torch::m_TorchConstantBool(&inverse)) ||
        !matchPattern(op.getReturnCounts(),
                      Torch::m_TorchConstantBool(&counts)) ||
        inverse || counts || !isa<Torch::NoneType>(op.getDim().getType()) ||
        !op->getResult(1).use_empty() || !op->getResult(2).use_empty() ||
        type != getTypeConverter()->convertType(op->getResult(0).getType()))
      return rewriter.notifyMatchFailure(
          op, "requires one element and unused inverse and counts");
    rewriter.replaceOpWithMultiple(
        op, {ValueRange(input), ValueRange(), ValueRange()});
    return success();
  }
};

} // namespace

void hip::pytorch::addStaticLayoutTypeConversions(TypeConverter &converter) {
  converter.addConversion([&converter](Value value,
                                       SmallVectorImpl<Type> &types)
                              -> std::optional<LogicalResult> {
    auto convert = [&](auto split) -> std::optional<LogicalResult> {
      auto source = converter.convertType<RankedTensorType>(split.getSelf());
      auto splitTypes = getSplitTypes(split, source);
      if (failed(splitTypes))
        return failure();
      llvm::append_range(types, *splitTypes);
      return success();
    };
    if (auto split = value.getDefiningOp<Torch::AtenSplitWithSizesOp>())
      return convert(split);
    if (auto split = value.getDefiningOp<Torch::AtenSplitTensorOp>())
      return convert(split);
    if (auto unbind = value.getDefiningOp<Torch::AtenUnbindIntOp>()) {
      auto source = converter.convertType<RankedTensorType>(unbind.getSelf());
      auto pieces = getUnbindTypes(unbind, source);
      if (failed(pieces))
        return failure();
      llvm::append_range(types, *pieces);
      return success();
    }
    auto convertGrid = [&](auto meshgrid) -> std::optional<LogicalResult> {
      SmallVector<Type> inputs;
      if (failed(converter.convertType(meshgrid.getTensors(), inputs)))
        return failure();
      auto grid = getMeshgrid(meshgrid, inputs);
      if (failed(grid))
        return failure();
      types.append(inputs.size(), grid->type);
      return success();
    };
    if (auto meshgrid = value.getDefiningOp<Torch::AtenMeshgridIndexingOp>())
      return convertGrid(meshgrid);
    if (auto meshgrid = value.getDefiningOp<Torch::AtenMeshgridOp>())
      return convertGrid(meshgrid);
    return std::nullopt;
  });
}

void hip::pytorch::refineStaticSliceShapes(ModuleOp module) {
  // Torch-MLIR may leave an extent dynamic when a slice bound is None.
  // Recover it before dialect conversion so a tensor list can carry the
  // exact slice types to its Cat user.
  IRRewriter rewriter(module.getContext());
  module.walk<WalkOrder::PreOrder>([&](Torch::AtenSliceTensorOp op) {
    auto source = dyn_cast<Torch::ValueTensorType>(op.getSelf().getType());
    auto result = dyn_cast<Torch::ValueTensorType>(op.getResult().getType());
    if (!source || !source.hasSizes() || !result || !result.hasSizes() ||
        !result.hasDtype() ||
        !llvm::is_contained(result.getSizes(), Torch::kUnknownSize))
      return;
    auto slice = getStaticSlice(op, source.getSizes());
    auto axis = getAxis(op.getDim(), source.getSizes().size());
    // Only the sliced axis has to be known; other dims may stay dynamic.
    if (failed(slice) || failed(axis) ||
        slice->sizes[*axis] == Torch::kUnknownSize ||
        slice->sizes.size() != result.getSizes().size())
      return;
    for (auto [computed, declared] :
         llvm::zip_equal(slice->sizes, result.getSizes()))
      if (declared != Torch::kUnknownSize && computed != declared)
        return;

    Type refined = result.getWithSizesAndDtype(slice->sizes, result.getDtype());
    // Refine only consumers whose operand types allow a more precise shape.
    if (llvm::any_of(op.getResult().getUsers(), [](Operation *user) {
          return !isa<Torch::PrimListConstructOp, Torch::AtenSliceTensorOp>(
              user);
        }))
      return;
    rewriter.modifyOpInPlace(op, [&] { op.getResult().setType(refined); });
  });
}

void hip::pytorch::populateLayoutPatterns(RewritePatternSet &patterns,
                                          const TypeConverter &converter) {
  patterns.add<
      SingletonDimLowering<Torch::AtenUnsqueezeOp, true>,
      SingletonDimLowering<Torch::AtenSqueezeDimOp, false>, StaticSliceLowering,
      SliceScatterLowering, SelectScatterLowering, SelectLowering,
      BroadcastLowering<Torch::AtenBroadcastToOp>,
      BroadcastLowering<Torch::AtenExpandOp>,
      BroadcastLowering<Torch::AtenExpandCopyOp>,
      RepeatLowering<Torch::AtenRepeatOp>, RepeatLowering<Torch::AtenTileOp>,
      CatLowering, StackLowering,
      ConstantPadLowering<Torch::AtenConstantPadNdOp>,
      ConstantPadLowering<Torch::AtenPadOp>, FlipLowering<Torch::AtenFlipOp>,
      FlipLowering<Torch::AtenFliplrOp>, FlipLowering<Torch::AtenFlipudOp>,
      RollLowering, UnfoldLowering, PrimsShapeLowering<Torch::PrimsCollapseOp>,
      PrimsShapeLowering<Torch::PrimsSqueezeOp>,
      PrimsShapeLowering<Torch::PrimsSplitDimOp>, PixelShuffleLowering,
      SplitLowering<Torch::AtenSplitWithSizesOp>,
      SplitLowering<Torch::AtenSplitTensorOp>, UnbindLowering, StaticListUnpack,
      MeshgridLowering<Torch::AtenMeshgridOp>,
      MeshgridLowering<Torch::AtenMeshgridIndexingOp>,
      UniqueConsecutiveLowering, EmptyLowering>(converter,
                                                patterns.getContext());
}
