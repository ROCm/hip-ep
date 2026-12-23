/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/CastCodes.h"
#include "Conversion/TorchToHip/Patterns.h"
#include "Conversion/TorchToHip/TorchShape.h"

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cmath>
#include <set>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

bool isTorchTensorList(Type type) {
  auto list = dyn_cast<Torch::ListType>(type);
  if (!list)
    return false;
  Type element = list.getContainedType();
  if (auto optional = dyn_cast<Torch::OptionalType>(element))
    element = optional.getContainedType();
  return isa<Torch::ValueTensorType>(element);
}

bool isPositiveStatic(RankedTensorType type) {
  return type && type.hasStaticShape() &&
         llvm::all_of(type.getShape(), [](int64_t dim) { return dim > 0; });
}

/// Like isPositiveStatic, but a dynamic extent is allowed.
bool isPositiveOrDynamic(RankedTensorType type) {
  return type && llvm::all_of(type.getShape(), [](int64_t dim) {
           return ShapedType::isDynamic(dim) || dim > 0;
         });
}

/// A destination of `shape` whose dynamic extents are the same-position
/// extents of `dimsFrom`.
Value emptyWithDimsOf(OpBuilder &builder, Location loc, ArrayRef<int64_t> shape,
                      Type element, Value dimsFrom) {
  SmallVector<Value> dynamic;
  for (auto [dim, extent] : llvm::enumerate(shape))
    if (ShapedType::isDynamic(extent))
      dynamic.push_back(tensor::DimOp::create(builder, loc, dimsFrom, dim));
  return tensor::EmptyOp::create(builder, loc, shape, element, dynamic);
}

// Returns the integer values of `value` when it is a Torch tensor literal.
// The integers of a literal tensor. A model's constants, such as a channel
// permutation, are embedded as resources rather than inline, so those are read
// through their blob.
DenseIntElementsAttr getLiteralIntegers(Value value) {
  auto literal = value.getDefiningOp<Torch::ValueTensorLiteralOp>();
  if (!literal)
    return {};
  if (auto inlineValues = dyn_cast<DenseIntElementsAttr>(literal.getValue()))
    return inlineValues;
  auto resource = dyn_cast<DenseResourceElementsAttr>(literal.getValue());
  auto type = resource ? dyn_cast<RankedTensorType>(resource.getType())
                       : RankedTensorType();
  auto *blob = resource ? resource.getRawHandle().getBlob() : nullptr;
  if (!blob || !type || !type.getElementType().isIntOrIndex())
    return {};
  // The Torch type is signed; the attribute's integers are signless.
  auto signless = RankedTensorType::get(
      type.getShape(),
      IntegerType::get(type.getContext(), type.getElementTypeBitWidth()));
  if (!DenseElementsAttr::isValidRawBuffer(signless, blob->getData()))
    return {};
  return dyn_cast<DenseIntElementsAttr>(
      DenseElementsAttr::getFromRawBuffer(signless, blob->getData()));
}

class TensorListLowering
    : public OpConversionPattern<Torch::PrimListConstructOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::PrimListConstructOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isTorchTensorList(op.getType()))
      return failure();
    SmallVector<Value> tensors;
    for (ValueRange element : adaptor.getElements())
      llvm::append_range(tensors, element);
    rewriter.replaceOpWithMultiple(op, {ValueRange(tensors)});
    return success();
  }
};

// A full Cartesian index with one independent constant vector per input
// axis is equivalent to a sequence of one-axis gathers. Check every element
// before emitting any gather, since arbitrary GatherND tuples require runtime
// bounds checks and are outside this path.
LogicalResult lowerSeparableIndices(Operation *op, Value data,
                                    Torch::PrimListConstructOp list,
                                    RankedTensorType resultType, Value context,
                                    ConversionPatternRewriter &rewriter) {
  auto inputType = cast<RankedTensorType>(data.getType());
  int64_t rank = inputType.getRank();
  if (list.getElements().size() != static_cast<size_t>(rank) ||
      resultType.getRank() != rank)
    return failure();

  SmallVector<SmallVector<int64_t>> indices;
  for (auto [axis, index] : llvm::enumerate(list.getElements())) {
    auto literal = index.getDefiningOp<Torch::ValueTensorLiteralOp>();
    auto values = literal ? dyn_cast<DenseIntElementsAttr>(literal.getValue())
                          : DenseIntElementsAttr{};
    if (!values)
      return failure();
    auto type = cast<RankedTensorType>(values.getType());
    int64_t rightAlign = rank - type.getRank();
    if (rightAlign < 0 || type.getElementTypeBitWidth() != 64)
      return failure();
    int64_t axisPosition = static_cast<int64_t>(axis) - rightAlign;
    for (auto [dim, extent] : llvm::enumerate(type.getShape()))
      if (static_cast<int64_t>(dim) != axisPosition && extent != 1)
        return failure();

    constexpr int64_t maxConstantElements = 1048576;
    int64_t size = inputType.getDimSize(axis);
    int64_t count = axisPosition < 0 ? 1 : type.getDimSize(axisPosition);
    if (count > maxConstantElements || count != resultType.getDimSize(axis))
      return failure();
    auto &normalized = indices.emplace_back();
    for (const APInt &value : values.getValues<APInt>()) {
      int64_t index = value.getSExtValue();
      if (index < -size || index >= size)
        return failure();
      normalized.push_back(index < 0 ? index + size : index);
    }
  }

  SmallVector<int64_t> shape(inputType.getShape());
  Type element = inputType.getElementType();
  Location loc = op->getLoc();
  for (auto [axis, vector] : llvm::enumerate(indices)) {
    int64_t count = static_cast<int64_t>(vector.size());
    bool identity = count == shape[axis];
    for (auto [position, value] : llvm::enumerate(vector))
      identity &= value == static_cast<int64_t>(position);
    if (identity)
      continue;
    shape[axis] = count;
    auto indexType = RankedTensorType::get({count}, rewriter.getI64Type());
    Value index =
        hip::ConstantOp::create(
            rewriter, loc, indexType,
            DenseIntElementsAttr::get(indexType, ArrayRef<int64_t>(vector)))
            .getResult();
    Value init = tensor::EmptyOp::create(rewriter, loc, shape, element);
    data = hip::GatherOp::create(rewriter, loc, context, data, index, init,
                                 rewriter.getI64IntegerAttr(axis))
               ->getResult(0);
  }
  rewriter.replaceOp(op, data);
  return success();
}

// One literal index tensor per input axis, each broadcastable to the result
// shape, selects single elements: result[c] = data[index_0[c], ...,
// index_n[c]]. With every index known the flat source positions are known too,
// so the lookup is one gather from the flattened data. Every position is
// checked here, since the gather writes zero for an out-of-range index where
// PyTorch raises. Without an index on every axis, PyTorch places the broadcast
// dims by rules this path does not model, so it declines.
LogicalResult
lowerBroadcastLiteralIndices(Operation *op, Value data,
                             Torch::PrimListConstructOp list,
                             RankedTensorType resultType, Value context,
                             ConversionPatternRewriter &rewriter) {
  auto inputType = cast<RankedTensorType>(data.getType());
  int64_t rank = inputType.getRank();
  if (!inputType.hasStaticShape() || !resultType.hasStaticShape() ||
      resultType.getRank() == 0 ||
      list.getElements().size() != static_cast<size_t>(rank))
    return failure();

  SmallVector<DenseIntElementsAttr> literals;
  for (Value index : list.getElements()) {
    DenseIntElementsAttr literal = getLiteralIntegers(index);
    if (!literal)
      return failure();
    literals.push_back(literal);
  }

  // The index tensors broadcast, right-aligned, to the result shape.
  ArrayRef<int64_t> shape = resultType.getShape();
  int64_t count = 1;
  constexpr int64_t maxConstantElements = 1048576;
  for (int64_t extent : shape) {
    if (extent > maxConstantElements / count)
      return failure();
    count *= extent;
  }
  for (DenseIntElementsAttr literal : literals) {
    ArrayRef<int64_t> indexShape = literal.getType().getShape();
    if (indexShape.size() > shape.size())
      return failure();
    for (auto [extent, resultExtent] :
         llvm::zip(llvm::reverse(indexShape), llvm::reverse(shape)))
      if (extent != resultExtent && extent != 1)
        return failure();
  }

  SmallVector<int64_t> strides(rank, 1);
  for (int64_t axis = rank - 1; axis-- > 0;)
    strides[axis] = strides[axis + 1] * inputType.getDimSize(axis + 1);

  SmallVector<int64_t> positions;
  positions.reserve(count);
  SmallVector<int64_t> coordinate(shape.size(), 0);
  for (int64_t element = 0; element < count; ++element) {
    int64_t position = 0;
    for (auto [axis, literal] : llvm::enumerate(literals)) {
      ArrayRef<int64_t> indexShape = literal.getType().getShape();
      int64_t offset = 0, stride = 1;
      for (int64_t dim = static_cast<int64_t>(indexShape.size()); dim-- > 0;) {
        int64_t at = coordinate[shape.size() - indexShape.size() + dim];
        offset += (indexShape[dim] == 1 ? 0 : at) * stride;
        stride *= indexShape[dim];
      }
      int64_t extent = inputType.getDimSize(axis);
      int64_t value = literal.getValues<APInt>()[offset].getSExtValue();
      if (value < -extent || value >= extent)
        return failure();
      position += (value < 0 ? value + extent : value) * strides[axis];
    }
    positions.push_back(position);
    for (int64_t dim = static_cast<int64_t>(shape.size()); dim-- > 0;) {
      if (++coordinate[dim] < shape[dim])
        break;
      coordinate[dim] = 0;
    }
  }

  Location loc = op->getLoc();
  Type element = inputType.getElementType();
  Value flat = data;
  if (rank > 1) {
    SmallVector<ReassociationIndices> groups(1);
    for (int64_t axis = 0; axis < rank; ++axis)
      groups.front().push_back(axis);
    auto flatType =
        RankedTensorType::get({inputType.getNumElements()}, element);
    flat =
        tensor::CollapseShapeOp::create(rewriter, loc, flatType, data, groups);
  }
  auto positionType = RankedTensorType::get(shape, rewriter.getI64Type());
  Value index =
      hip::ConstantOp::create(
          rewriter, loc, positionType,
          DenseIntElementsAttr::get(positionType, ArrayRef<int64_t>(positions)))
          .getResult();
  Value init = tensor::EmptyOp::create(rewriter, loc, shape, element);
  rewriter.replaceOp(op,
                     hip::GatherOp::create(rewriter, loc, context, flat, index,
                                           init, rewriter.getI64IntegerAttr(0))
                         ->getResults());
  return success();
}

std::optional<int64_t> argmaxExtent(Value index);

// data[rows, columns, ...] with literal `rows` and `columns` from an argmax:
// the lookup of a pooled position, such as the end-of-text token of a text
// encoder. The gather writes zero for an out-of-range index where PyTorch
// raises, so both indices must be in range. `rows` is checked here; `columns`
// is below the extent of the axis its argmax reduced, which must not exceed the
// axis it indexes. The pair then selects one flat position of the data with its
// two leading axes merged: columns + rows * extent. INT64 has a subtraction
// kernel and no addition one, so that sum is computed as columns - (-offset).
LogicalResult lowerLiteralRowsArgmaxColumns(
    Operation *op, Value data, Torch::PrimListConstructOp list,
    ValueRange indices, RankedTensorType resultType, Value context,
    ConversionPatternRewriter &rewriter) {
  auto dataType = cast<RankedTensorType>(data.getType());
  int64_t rank = dataType.getRank();
  if (!dataType.hasStaticShape() || rank < 2 ||
      list.getElements().size() != 2 || indices.size() != 2)
    return failure();
  DenseIntElementsAttr rows = getLiteralIntegers(list.getElements()[0]);
  auto columnType = dyn_cast<RankedTensorType>(indices[1].getType());
  std::optional<int64_t> bound = argmaxExtent(list.getElements()[1]);
  if (!rows || !columnType || !columnType.hasStaticShape() ||
      !columnType.getElementType().isSignlessInteger(64) || !bound ||
      *bound > dataType.getDimSize(1) ||
      rows.getType().getShape() != columnType.getShape())
    return failure();

  SmallVector<int64_t> expected(columnType.getShape());
  llvm::append_range(expected, dataType.getShape().drop_front(2));
  if (resultType.getShape() != ArrayRef<int64_t>(expected))
    return failure();

  int64_t extent = dataType.getDimSize(0), width = dataType.getDimSize(1);
  SmallVector<int64_t> negatedOffsets;
  for (const APInt &value : rows.getValues<APInt>()) {
    int64_t row = value.getSExtValue();
    if (row < -extent || row >= extent)
      return failure();
    negatedOffsets.push_back(-(row < 0 ? row + extent : row) * width);
  }

  Location loc = op->getLoc();
  auto i64 = rewriter.getI64Type();
  Value offsets = hip::ConstantOp::create(
                      rewriter, loc, columnType,
                      DenseIntElementsAttr::get(
                          columnType, ArrayRef<int64_t>(negatedOffsets)))
                      .getResult();
  Value positions =
      hip::SubOp::create(
          rewriter, loc, context, indices[1], offsets,
          tensor::EmptyOp::create(rewriter, loc, columnType.getShape(), i64))
          ->getResult(0);

  SmallVector<int64_t> flatShape{extent * width};
  llvm::append_range(flatShape, dataType.getShape().drop_front(2));
  SmallVector<ReassociationIndices> groups{{0, 1}};
  for (int64_t axis = 2; axis < rank; ++axis)
    groups.push_back({axis});
  Value flat = tensor::CollapseShapeOp::create(
      rewriter, loc,
      RankedTensorType::get(flatShape, dataType.getElementType()), data,
      groups);
  Value init = tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                       resultType.getElementType());
  rewriter.replaceOp(op, hip::GatherOp::create(rewriter, loc, context, flat,
                                               positions, init,
                                               rewriter.getI64IntegerAttr(0))
                             ->getResults());
  return success();
}

template <typename TorchOp>
class IndexLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto list =
        op.getIndices().template getDefiningOp<Torch::PrimListConstructOp>();
    ValueRange indices = adaptor.getIndices();
    if (!list || adaptor.getSelf().size() != 1 || indices.empty())
      return rewriter.notifyMatchFailure(op,
                                         "requires a static tensor index list");

    Value data = adaptor.getSelf().front();
    auto dataType = dyn_cast<RankedTensorType>(data.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!isPositiveOrDynamic(dataType) || dataType.getRank() == 0 ||
        static_cast<int64_t>(list.getElements().size()) > dataType.getRank() ||
        !resultType ||
        dataType.getElementType() != resultType.getElementType() ||
        (!dataType.getElementType().isF16() &&
         !dataType.getElementType().isF32() &&
         !dataType.getElementType().isSignlessInteger(1) &&
         !dataType.getElementType().isSignlessInteger(32) &&
         !dataType.getElementType().isSignlessInteger(64)))
      return rewriter.notifyMatchFailure(
          op, "requires static FP16, FP32, Boolean, INT32 or INT64 data");

    SmallVector<int64_t> axes;
    for (auto [position, element] : llvm::enumerate(list.getElements())) {
      if (isa<Torch::NoneType>(element.getType()))
        continue;
      if (!isa<Torch::ValueTensorType>(element.getType()))
        return rewriter.notifyMatchFailure(op,
                                           "expected concrete tensor indices");
      axes.push_back(static_cast<int64_t>(position));
    }
    if (axes.size() != indices.size())
      return rewriter.notifyMatchFailure(
          op, "index list did not preserve tensor entries");
    for (Value index : indices) {
      auto type = dyn_cast<RankedTensorType>(index.getType());
      if (!isPositiveStatic(type) ||
          (!type.getElementType().isSignlessInteger(32) &&
           !type.getElementType().isSignlessInteger(64)))
        return rewriter.notifyMatchFailure(
            op, "requires static i32 or i64 indices");
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    if (indices.size() > 1) {
      if (dataType.hasStaticShape() &&
          (succeeded(lowerSeparableIndices(op, data, list, resultType, context,
                                           rewriter)) ||
           succeeded(lowerBroadcastLiteralIndices(op, data, list, resultType,
                                                  context, rewriter)) ||
           succeeded(lowerLiteralRowsArgmaxColumns(
               op, data, list, indices, resultType, context, rewriter))))
        return success();
      return rewriter.notifyMatchFailure(
          op, "multiple advanced indices require constant in-bounds "
              "coordinates for the existing HIP gather");
    }

    int64_t axis = axes.front();
    Value index = indices.front();
    // HIP gather writes zero for an out-of-range index where PyTorch raises.
    // A literal index can be checked here, so reject it when it is out of
    // range; a runtime index tensor has no compile-time bound and keeps the
    // runtime's wrap-negative, zero-fill behavior.
    if (DenseIntElementsAttr literal =
            getLiteralIntegers(list.getElements()[axis])) {
      // A dynamic extent has no compile-time bound to check against.
      int64_t extent = dataType.getDimSize(axis);
      if (!ShapedType::isDynamic(extent))
        for (const APInt &value : literal.getValues<APInt>())
          if (value.getSExtValue() < -extent || value.getSExtValue() >= extent)
            return rewriter.notifyMatchFailure(op, "index out of bounds");
    }
    auto indexType = cast<RankedTensorType>(index.getType());
    auto inputShape = dataType.getShape();
    SmallVector<int64_t> shape(inputShape.take_front(axis));
    llvm::append_range(shape, indexType.getShape());
    llvm::append_range(shape, inputShape.drop_front(axis + 1));
    if (resultType.getShape() != ArrayRef<int64_t>(shape))
      return rewriter.notifyMatchFailure(op, "unexpected indexed result shape");

    Location loc = op.getLoc();
    // The result dims before and after the index tensor are the data's own.
    SmallVector<Value> dynamic;
    for (auto [position, extent] : llvm::enumerate(shape)) {
      if (!ShapedType::isDynamic(extent))
        continue;
      int64_t rank = indexType.getRank();
      int64_t dataDim =
          position < static_cast<size_t>(axis) ? position : position - rank + 1;
      dynamic.push_back(tensor::DimOp::create(rewriter, loc, data, dataDim));
    }
    Value init = tensor::EmptyOp::create(rewriter, loc, shape,
                                         resultType.getElementType(), dynamic);
    auto gather = hip::GatherOp::create(rewriter, loc, context, data, index,
                                        init, rewriter.getI64IntegerAttr(axis));
    rewriter.replaceOp(op, gather->getResults());
    return success();
  }
};

// Gather's out-of-range behavior differs from index_select, so only accept
// literal, nonnegative indices whose bounds can be checked here.
class IndexSelectLowering
    : public OpConversionPattern<Torch::AtenIndexSelectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenIndexSelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value data = adaptor.getSelf();
    auto dataType = dyn_cast<RankedTensorType>(data.getType());
    auto indexType = dyn_cast<RankedTensorType>(adaptor.getIndex().getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    auto literal = op.getIndex().getDefiningOp<Torch::ValueTensorLiteralOp>();
    auto values = literal ? dyn_cast<DenseIntElementsAttr>(literal.getValue())
                          : DenseIntElementsAttr{};
    int64_t axis;
    if (!isPositiveStatic(dataType) || dataType.getRank() == 0 ||
        !isPositiveStatic(indexType) || indexType.getRank() != 1 ||
        !resultType ||
        (!indexType.getElementType().isSignlessInteger(32) &&
         !indexType.getElementType().isSignlessInteger(64)) ||
        (!dataType.getElementType().isF16() &&
         !dataType.getElementType().isF32()) ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)))
      return rewriter.notifyMatchFailure(
          op, "requires static data and rank-one indices");
    axis = Torch::toPositiveDim(axis, dataType.getRank());
    if (!Torch::isValidDim(axis, dataType.getRank()))
      return rewriter.notifyMatchFailure(op, "axis out of range");
    // Literal indices are checked here. Runtime ones, such as position ids
    // computed from a token mask, keep the gather kernel's behavior, the same
    // as an embedding lookup.
    if (values)
      for (const APInt &value : values.getValues<APInt>())
        if (value.isNegative() ||
            value.getLimitedValue() >=
                static_cast<uint64_t>(dataType.getDimSize(axis)))
          return rewriter.notifyMatchFailure(op, "index out of bounds");
    SmallVector<int64_t> shape(dataType.getShape());
    shape[axis] = indexType.getDimSize(0);
    if (resultType.getShape() != ArrayRef<int64_t>(shape) ||
        resultType.getElementType() != dataType.getElementType())
      return rewriter.notifyMatchFailure(op, "unexpected result type");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Value init = tensor::EmptyOp::create(rewriter, op.getLoc(), shape,
                                         dataType.getElementType());
    rewriter.replaceOp(op,
                       hip::GatherOp::create(rewriter, op.getLoc(), context,
                                             data, adaptor.getIndex(), init,
                                             rewriter.getI64IntegerAttr(axis))
                           ->getResults());
    return success();
  }
};
// Literal indices make both Torch's bounds checks and inferred depth provable.
class OneHotLowering : public OpConversionPattern<Torch::AtenOneHotOp> {
  using OpConversionPattern::OpConversionPattern;
  // Indices known only at run time: one kernel writes the hot value at each
  // index, and an index outside [0, depth) leaves a row of zeros where PyTorch
  // raises, which a compiled graph cannot do. The depth must be given, as
  // PyTorch infers it from the data otherwise.
  LogicalResult lowerRuntime(Torch::AtenOneHotOp op, OpAdaptor adaptor,
                             RankedTensorType indexType,
                             RankedTensorType resultType,
                             ConversionPatternRewriter &rewriter) const {
    int64_t depth;
    if (!isPositiveStatic(indexType) ||
        !indexType.getElementType().isSignlessInteger(64) || !resultType ||
        !resultType.hasStaticShape() ||
        !resultType.getElementType().isSignlessInteger(64) ||
        !matchPattern(op.getNumClasses(), Torch::m_TorchConstantInt(&depth)) ||
        depth <= 0 || resultType.getRank() != indexType.getRank() + 1 ||
        resultType.getShape().drop_back() != indexType.getShape() ||
        resultType.getShape().back() != depth)
      return rewriter.notifyMatchFailure(
          op, "requires static i64 indices and a constant depth");
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Location loc = op.getLoc();
    Type i64 = rewriter.getIntegerType(64);
    auto depthType = RankedTensorType::get({}, i64);
    auto valuesType = RankedTensorType::get({2}, i64);
    Value depthValue = hip::ConstantOp::create(
        rewriter, loc, depthType,
        DenseIntElementsAttr::get(depthType, ArrayRef<int64_t>{depth}));
    Value values = hip::ConstantOp::create(
        rewriter, loc, valuesType,
        DenseIntElementsAttr::get(valuesType, ArrayRef<int64_t>{0, 1}));
    Value init =
        tensor::EmptyOp::create(rewriter, loc, resultType.getShape(), i64);
    rewriter.replaceOp(op, hip::OneHotOp::create(rewriter, loc, *ctxOrFailure,
                                                 adaptor.getSelf(), depthValue,
                                                 values, init,
                                                 rewriter.getI64IntegerAttr(-1))
                               ->getResults());
    return success();
  }

  LogicalResult
  matchAndRewrite(Torch::AtenOneHotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto indexType = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    auto literal = op.getSelf().getDefiningOp<Torch::ValueTensorLiteralOp>();
    auto indices = literal ? dyn_cast<DenseIntElementsAttr>(literal.getValue())
                           : DenseIntElementsAttr{};
    if (!indices)
      return lowerRuntime(op, adaptor, indexType, resultType, rewriter);
    int64_t depth;
    if (!isPositiveStatic(indexType) ||
        !indexType.getElementType().isSignlessInteger(64) || !resultType ||
        !resultType.hasStaticShape() ||
        !resultType.getElementType().isSignlessInteger(64) ||
        !matchPattern(op.getNumClasses(), Torch::m_TorchConstantInt(&depth)))
      return rewriter.notifyMatchFailure(
          op, "requires literal i64 indices and constant depth");
    constexpr int64_t maxConstantElements = 1048576;
    if (resultType.getRank() != indexType.getRank() + 1 ||
        resultType.getShape().drop_back() != indexType.getShape())
      return rewriter.notifyMatchFailure(op, "invalid one_hot result shape");
    int64_t elementCount = 1;
    for (int64_t extent : resultType.getShape()) {
      if (extent <= 0 || extent > maxConstantElements / elementCount)
        return rewriter.notifyMatchFailure(
            op, "invalid shape or oversized constant");
      elementCount *= extent;
    }
    int64_t maxIndex = -1;
    for (const APInt &value : indices.getValues<APInt>()) {
      if (value.isNegative() || value.getActiveBits() > 62)
        return rewriter.notifyMatchFailure(op, "invalid one_hot index");
      maxIndex = std::max(maxIndex, value.getSExtValue());
    }
    if (depth == -1)
      depth = maxIndex + 1;
    if (depth <= maxIndex || depth <= 0 ||
        resultType.getShape().back() != depth)
      return rewriter.notifyMatchFailure(op, "invalid depth or shape");
    SmallVector<int64_t> output(elementCount, 0);
    int64_t row = 0;
    for (const APInt &value : indices.getValues<APInt>())
      output[row++ * depth + value.getSExtValue()] = 1;
    rewriter.replaceOpWithNewOp<hip::ConstantOp>(
        op, resultType,
        DenseIntElementsAttr::get(resultType, ArrayRef<int64_t>(output)));
    return success();
  }
};
// Full-rank constant coordinate vectors write scalar updates. Check every
// tuple and reject duplicates before using ScatterND's unchecked kernel.
template <typename TorchOp>
class IndexPutLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto list =
        op.getIndices().template getDefiningOp<Torch::PrimListConstructOp>();
    bool accumulate;
    if (!list || adaptor.getSelf().size() != 1 ||
        adaptor.getValues().size() != 1 ||
        !matchPattern(op.getAccumulate(),
                      Torch::m_TorchConstantBool(&accumulate)) ||
        accumulate)
      return rewriter.notifyMatchFailure(
          op, "requires nonaccumulating literal coordinates");
    Value data = adaptor.getSelf().front(),
          updates = adaptor.getValues().front();
    auto dataType = dyn_cast<RankedTensorType>(data.getType());
    auto updateType = dyn_cast<RankedTensorType>(updates.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    if (!isPositiveStatic(dataType) || dataType.getRank() == 0 ||
        dataType.getRank() > 8 || !isPositiveStatic(updateType) ||
        updateType.getRank() != 1 || resultType != dataType ||
        updateType.getElementType() != dataType.getElementType() ||
        (!dataType.getElementType().isF16() &&
         !dataType.getElementType().isF32()) ||
        list.getElements().size() != static_cast<size_t>(dataType.getRank()))
      return rewriter.notifyMatchFailure(
          op, "requires static full-rank coordinate vectors");
    int64_t count = updateType.getDimSize(0), rank = dataType.getRank();
    // The coordinate table is allocated before any index is validated, so
    // bound it first, as one_hot does for its constant.
    constexpr int64_t maxCoordinates = 1048576;
    if (count > maxCoordinates / rank)
      return rewriter.notifyMatchFailure(
          op, "coordinate table exceeds the supported size");
    SmallVector<int64_t> tuples(count * rank);
    for (auto [axis, element] : llvm::enumerate(list.getElements())) {
      auto literal =
          element.template getDefiningOp<Torch::ValueTensorLiteralOp>();
      auto values = literal ? dyn_cast<DenseIntElementsAttr>(literal.getValue())
                            : DenseIntElementsAttr{};
      if (!values || values.getType().getRank() != 1 ||
          values.getNumElements() != count ||
          values.getElementType().getIntOrFloatBitWidth() != 64)
        return rewriter.notifyMatchFailure(
            op, "requires equal-length literal i64 vectors");
      int64_t row = 0, extent = dataType.getDimSize(axis);
      for (const APInt &value : values.template getValues<APInt>()) {
        int64_t index = value.getSExtValue();
        if (index < -extent || index >= extent)
          return rewriter.notifyMatchFailure(op, "index out of bounds");
        tuples[row++ * rank + axis] = index < 0 ? index + extent : index;
      }
    }
    std::set<SmallVector<int64_t>> unique;
    for (int64_t row = 0; row < count; ++row) {
      SmallVector<int64_t> tuple(tuples.begin() + row * rank,
                                 tuples.begin() + (row + 1) * rank);
      if (!unique.insert(tuple).second)
        return rewriter.notifyMatchFailure(op,
                                           "duplicate index_put destination");
    }
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    auto tupleType =
        RankedTensorType::get({count, rank}, rewriter.getI64Type());
    Value coordinates =
        hip::ConstantOp::create(
            rewriter, op.getLoc(), tupleType,
            DenseIntElementsAttr::get(tupleType, ArrayRef<int64_t>(tuples)))
            .getResult();
    Value init = tensor::EmptyOp::create(
        rewriter, op.getLoc(), dataType.getShape(), dataType.getElementType());
    rewriter.replaceOp(
        op, hip::ScatterNDOp::create(rewriter, op.getLoc(), context, data,
                                     coordinates, updates, init,
                                     rewriter.getStringAttr("none"))
                ->getResults());
    return success();
  }
};
// The extent of the axis an index tensor was reduced over, when it holds the
// indices of a max.dim or an argmax (possibly reshaped): every such value lies
// in [0, extent). It is how a one-hot encoding built from an argmax proves its
// scatter index in bounds without a literal index.
std::optional<int64_t> argmaxExtent(Value index) {
  while (Operation *op = index.getDefiningOp()) {
    if (isa<Torch::AtenViewOp, Torch::AtenReshapeOp, Torch::AtenUnsqueezeOp>(
            op)) {
      index = op->getOperand(0);
      continue;
    }
    Value input, dim;
    if (auto max = dyn_cast<Torch::AtenMaxDimOp>(op);
        max && index == max.getIndices()) {
      input = max.getSelf();
      dim = max.getDim();
    } else if (auto argmax = dyn_cast<Torch::AtenArgmaxOp>(op)) {
      input = argmax.getSelf();
      dim = argmax.getDim();
    } else {
      return std::nullopt;
    }
    auto type = dyn_cast<Torch::ValueTensorType>(input.getType());
    int64_t axis;
    if (!type || !type.hasSizes() ||
        !matchPattern(dim, Torch::m_TorchConstantInt(&axis)))
      return std::nullopt;
    ArrayRef<int64_t> sizes = type.getSizes();
    axis = Torch::toPositiveDim(axis, sizes.size());
    if (!Torch::isValidDim(axis, sizes.size()) ||
        sizes[axis] == Torch::kUnknownSize)
      return std::nullopt;
    return sizes[axis];
  }
  return std::nullopt;
}

// scatter.src overwrites and scatter.add accumulates. The kernel wraps a
// negative index and skips one outside the axis, so an index that is only known
// at run time cannot write out of bounds. PyTorch raises for such an index,
// which a compiled graph cannot do. Literal indices are still checked here, and
// two writes to one element are only refused for the overwriting form: the
// accumulating one adds atomically.
template <typename TorchOp, bool Accumulate>
class ScatterLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value data = adaptor.getSelf(), index = adaptor.getIndex(),
          src = adaptor.getSrc();
    auto dataType = dyn_cast<RankedTensorType>(data.getType());
    auto indexType = dyn_cast<RankedTensorType>(index.getType());
    auto srcType = dyn_cast<RankedTensorType>(src.getType());
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    auto literal =
        op.getIndex().template getDefiningOp<Torch::ValueTensorLiteralOp>();
    auto values = literal ? dyn_cast<DenseIntElementsAttr>(literal.getValue())
                          : DenseIntElementsAttr{};
    int64_t axis;
    if (!isPositiveStatic(dataType) || dataType.getRank() == 0 ||
        dataType.getRank() > 8 || !isPositiveStatic(indexType) ||
        !isPositiveStatic(srcType) ||
        indexType.getRank() != dataType.getRank() ||
        indexType.getShape() != srcType.getShape() || resultType != dataType ||
        srcType.getElementType() != dataType.getElementType() ||
        (!dataType.getElementType().isF16() &&
         !dataType.getElementType().isF32()) ||
        !indexType.getElementType().isSignlessInteger(64) ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)))
      return rewriter.notifyMatchFailure(
          op, "requires static matching source and i64 indices");
    axis = Torch::toPositiveDim(axis, dataType.getRank());
    if (!Torch::isValidDim(axis, dataType.getRank()))
      return rewriter.notifyMatchFailure(op, "axis out of range");
    for (int64_t d = 0; d < dataType.getRank(); ++d)
      if (d != axis && indexType.getDimSize(d) > dataType.getDimSize(d))
        return rewriter.notifyMatchFailure(op, "index shape exceeds data");
    // Literal indices are checked element by element.
    if (values) {
      constexpr int64_t maxCoordinates = 1048576;
      int64_t budget = maxCoordinates / dataType.getRank();
      for (int64_t extent : indexType.getShape()) {
        if (extent > budget)
          return rewriter.notifyMatchFailure(
              op, "scatter coordinate table exceeds the supported size");
        budget /= extent;
      }
      std::set<SmallVector<int64_t>> destinations;
      int64_t linear = 0;
      for (const APInt &value : values.getValues<APInt>()) {
        if (value.isNegative() ||
            value.getLimitedValue() >=
                static_cast<uint64_t>(dataType.getDimSize(axis)))
          return rewriter.notifyMatchFailure(op, "index out of bounds");
        int64_t position = linear++;
        SmallVector<int64_t> coordinate(dataType.getRank());
        for (int64_t d = dataType.getRank(); d-- > 0;) {
          coordinate[d] = position % indexType.getDimSize(d);
          position /= indexType.getDimSize(d);
        }
        coordinate[axis] = value.getSExtValue();
        if (!Accumulate && !destinations.insert(coordinate).second)
          return rewriter.notifyMatchFailure(op,
                                             "duplicate scatter destination");
      }
    }
    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Value init = tensor::EmptyOp::create(
        rewriter, op.getLoc(), dataType.getShape(), dataType.getElementType());
    rewriter.replaceOp(op,
                       hip::ScatterElementsOp::create(
                           rewriter, op.getLoc(), context, data, index, src,
                           init, rewriter.getI64IntegerAttr(axis),
                           rewriter.getStringAttr(Accumulate ? "add" : "none"))
                           ->getResults());
    return success();
  }
};
class GatherElementsLowering : public OpConversionPattern<Torch::AtenGatherOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value data = adaptor.getSelf();
    Value index = adaptor.getIndex();
    auto dataType = dyn_cast<RankedTensorType>(data.getType());
    auto indexType = dyn_cast<RankedTensorType>(index.getType());
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    constexpr int64_t maxGatherElementsRank = 8;
    // The kernel gathers FP16 and FP32 data. A literal integer table, such as
    // a position-id buffer, gathers as FP32 when every entry is exact there.
    DenseIntElementsAttr table;
    if (dataType && dataType.hasStaticShape() &&
        dataType.getElementType().isSignlessInteger() &&
        dataType.getElementType() ==
            (resultType ? resultType.getElementType() : Type())) {
      table = getLiteralIntegers(op.getSelf());
      constexpr int64_t exactLimit = int64_t(1) << 24;
      if (table &&
          !llvm::all_of(table.getValues<APInt>(), [&](const APInt &value) {
            return value.getSignificantBits() <= 64 &&
                   value.getSExtValue() >= -exactLimit &&
                   value.getSExtValue() <= exactLimit;
          }))
        table = {};
    }
    if (!isPositiveOrDynamic(dataType) || !isPositiveOrDynamic(indexType) ||
        dataType.getRank() != indexType.getRank() || dataType.getRank() == 0 ||
        dataType.getRank() > maxGatherElementsRank || !resultType ||
        indexType.getShape() != resultType.getShape() ||
        (!indexType.getElementType().isSignlessInteger(32) &&
         !indexType.getElementType().isSignlessInteger(64)) ||
        dataType.getElementType() != resultType.getElementType() ||
        (!dataType.getElementType().isF16() &&
         !dataType.getElementType().isF32() && !table))
      return rewriter.notifyMatchFailure(
          op,
          "requires matching static FP16 or FP32 data and i32 or i64 indices");

    int64_t axis;
    bool sparse;
    if (!matchPattern(op.getDim(), Torch::m_TorchConstantInt(&axis)) ||
        !matchPattern(op.getSparseGrad(),
                      Torch::m_TorchConstantBool(&sparse)) ||
        sparse)
      return rewriter.notifyMatchFailure(
          op, "requires a constant dim and sparse_grad false");
    axis = Torch::toPositiveDim(axis, dataType.getRank());
    if (!Torch::isValidDim(axis, dataType.getRank()))
      return rewriter.notifyMatchFailure(op, "axis out of range");
    for (int64_t dim = 0; dim < dataType.getRank(); ++dim) {
      if (dim == axis)
        continue;
      if (dataType.isDynamicDim(dim) || indexType.isDynamicDim(dim)) {
        // Extents unknown at compile time must be provably the same.
        if (failed(hip::pytorch::requireEqualDims(
                rewriter, op,
                tensor::getMixedSize(rewriter, op.getLoc(), data, dim),
                tensor::getMixedSize(rewriter, op.getLoc(), index, dim),
                "gather data and index")))
          return failure();
      } else if (indexType.getDimSize(dim) > dataType.getDimSize(dim)) {
        return rewriter.notifyMatchFailure(op, "index exceeds the data extent");
      }
    }
    // torch.gather requires indices in [0, extent), but the HIP kernel wraps a
    // negative index and writes zero for an out-of-range one. A literal index
    // is checked here; a runtime index tensor cannot be, and keeps the
    // runtime behavior.
    if (DenseIntElementsAttr literal = getLiteralIntegers(op.getIndex());
        literal && !dataType.isDynamicDim(axis)) {
      uint64_t extent = dataType.getDimSize(axis);
      for (const APInt &value : literal.getValues<APInt>())
        if (value.isNegative() || value.getLimitedValue() >= extent)
          return rewriter.notifyMatchFailure(op, "index out of bounds");
    }

    FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
    if (failed(ctxOrFailure))
      return failure();
    Value context = *ctxOrFailure;
    Location loc = op.getLoc();
    Type gathered =
        table ? Type(rewriter.getF32Type()) : Type(resultType.getElementType());
    if (table) {
      SmallVector<float> values;
      for (const APInt &value : table.getValues<APInt>())
        values.push_back(static_cast<float>(value.getSExtValue()));
      auto floatType = RankedTensorType::get(dataType.getShape(), gathered);
      data = hip::ConstantOp::create(
                 rewriter, loc, floatType,
                 DenseFPElementsAttr::get(floatType, ArrayRef<float>(values)))
                 .getResult();
    }
    Value init =
        emptyWithDimsOf(rewriter, loc, resultType.getShape(), gathered, index);
    Value result =
        hip::GatherElementsOp::create(rewriter, loc, context, data, index, init,
                                      rewriter.getI64IntegerAttr(axis))
            ->getResult(0);
    if (table)
      result = hip::CastOp::create(
                   rewriter, loc, context, result,
                   hip::pytorch::emptyLike(rewriter, loc, result,
                                           resultType.getElementType()),
                   rewriter.getI64IntegerAttr(
                       *hip::pytorch::getCastCode(resultType.getElementType())))
                   ->getResult(0);
    rewriter.replaceOp(op, result);
    return success();
  }
};

// Applies PyTorch's legacy nearest rule to the two spatial axes of `input`
// and returns the rewritten value. Both interpolation entry points share it so
// a fix to the index rule lands in one place. `scales` are the optional
// per-axis scale factors; torch samples with their reciprocal when given.
// `exact` selects nearest-exact, which samples at the pixel centre.
LogicalResult lowerNearest(Operation *op, Value input, Value size,
                           ArrayRef<double> scales, bool exact,
                           RankedTensorType resultType,
                           ConversionPatternRewriter &rewriter) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  SmallVector<int64_t> sizes;
  const int64_t rank = inputType ? inputType.getRank() : 0;
  const int64_t spatial = rank - 2;
  const bool sizeGiven = !isa<Torch::NoneType>(size.getType());
  // Only the batch may be dynamic; the sampled extents are compile-time.
  if (!isPositiveOrDynamic(inputType) || (rank != 3 && rank != 4) ||
      !isPositiveOrDynamic(resultType) || resultType.getRank() != rank ||
      (!scales.empty() && static_cast<int64_t>(scales.size()) != spatial) ||
      (!sizeGiven && scales.empty()) ||
      llvm::any_of(llvm::seq<int64_t>(1, rank),
                   [&](int64_t dim) {
                     return inputType.isDynamicDim(dim) ||
                            resultType.isDynamicDim(dim);
                   }) ||
      inputType.isDynamicDim(0) != resultType.isDynamicDim(0) ||
      inputType.getElementType() != resultType.getElementType() ||
      (!inputType.getElementType().isF16() &&
       !inputType.getElementType().isF32()) ||
      (sizeGiven &&
       !matchPattern(size, Torch::m_TorchListOfConstantInts(sizes))) ||
      inputType.getShape().take_front(2) != resultType.getShape().take_front(2))
    return rewriter.notifyMatchFailure(
        op, "requires matching static FP16 or FP32 tensors and constant "
            "spatial sizes");
  if (!sizeGiven)
    for (auto [axis, scale] : llvm::enumerate(scales))
      sizes.push_back(static_cast<int64_t>(std::floor(
          static_cast<double>(inputType.getDimSize(axis + 2)) * scale)));
  if (ArrayRef<int64_t>(sizes) != resultType.getShape().drop_front(2))
    return rewriter.notifyMatchFailure(op,
                                       "spatial sizes do not match the result");

  // Like HIP Resize, limit sampled dimensions to the range in which FP32
  // can address every integer coordinate.
  constexpr int64_t maxSampledExtent = 1 << 24;
  for (int64_t axis : llvm::seq<int64_t>(2, rank)) {
    if (inputType.getDimSize(axis) > maxSampledExtent ||
        resultType.getDimSize(axis) > maxSampledExtent)
      return rewriter.notifyMatchFailure(
          op, "sampled extent exceeds FP32 index precision");
  }

  FailureOr<Value> ctxOrFailure = hip::getContextArg(op, rewriter);
  if (failed(ctxOrFailure))
    return failure();
  Value context = *ctxOrFailure;

  Location loc = op->getLoc();
  SmallVector<int64_t> shape(inputType.getShape());
  for (int64_t axis : llvm::seq<int64_t>(2, rank)) {
    int64_t inputExtent = shape[axis];
    int64_t outputExtent = resultType.getDimSize(axis);
    if (inputExtent == outputExtent && scales.empty() && !exact)
      continue;
    // PyTorch's legacy nearest mode multiplies in FP32 before rounding
    // down. Dividing by the reciprocal scale can select a different pixel.
    float scale = scales.empty() ? static_cast<float>(inputExtent) /
                                       static_cast<float>(outputExtent)
                                 : static_cast<float>(1.0 / scales[axis - 2]);
    SmallVector<int64_t> indices;
    indices.reserve(outputExtent);
    for (int64_t i = 0; i < outputExtent; ++i) {
      float coord = (static_cast<float>(i) + (exact ? 0.5f : 0.0f)) * scale;
      indices.push_back(std::min(static_cast<int64_t>(coord), inputExtent - 1));
    }
    auto indexType =
        RankedTensorType::get({outputExtent}, rewriter.getI64Type());
    auto index =
        hip::ConstantOp::create(rewriter, loc, indexType,
                                DenseIntElementsAttr::get(indexType, indices));
    shape[axis] = outputExtent;
    Value init = emptyWithDimsOf(rewriter, loc, shape,
                                 resultType.getElementType(), input);
    input = hip::GatherOp::create(rewriter, loc, context, input,
                                  index->getResult(0), init,
                                  rewriter.getI64IntegerAttr(axis))
                ->getResult(0);
  }
  rewriter.replaceOp(op, input);
  return success();
}

class NearestResizeLowering
    : public OpConversionPattern<Torch::Aten__InterpolateSizeListScaleListOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::Aten__InterpolateSizeListScaleListOp op,
                  OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto mode = op.getMode().getDefiningOp<Torch::ConstantStrOp>();
    bool antialias;
    if (!mode || mode.getValue() != "nearest" ||
        !isa<Torch::NoneType>(op.getScaleFactor().getType()) ||
        !isa<Torch::NoneType>(op.getAlignCorners().getType()) ||
        !isa<Torch::NoneType>(op.getRecomputeScaleFactor().getType()) ||
        !matchPattern(op.getAntialias(),
                      Torch::m_TorchConstantBool(&antialias)) ||
        antialias || adaptor.getInput().size() != 1)
      return rewriter.notifyMatchFailure(
          op, "requires nearest interpolation with an explicit size and "
              "default options");
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op.getResult());
    return lowerNearest(op, adaptor.getInput().front(), op.getSize(), {},
                        /*exact=*/false, resultType, rewriter);
  }
};

// The `.vec` entry points carry an output size or scale factors, not both.
LogicalResult lowerNearestVec(Operation *op, Value input, Value size,
                              Value scaleFactors, bool exact,
                              RankedTensorType resultType,
                              ConversionPatternRewriter &rewriter) {
  SmallVector<double> scales;
  if (!isa<Torch::NoneType>(scaleFactors.getType())) {
    auto list = scaleFactors.getDefiningOp<Torch::PrimListConstructOp>();
    if (!list)
      return rewriter.notifyMatchFailure(op, "requires constant scale factors");
    for (Value element : list.getElements()) {
      double scale;
      if (!matchPattern(element, Torch::m_TorchConstantFloat(&scale)) ||
          !(scale > 0))
        return rewriter.notifyMatchFailure(
            op, "requires positive constant scale factors");
      scales.push_back(scale);
    }
  }
  return lowerNearest(op, input, size, scales, exact, resultType, rewriter);
}

template <typename TorchOp>
class NearestResizeVecLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (adaptor.getInput().size() != 1)
      return rewriter.notifyMatchFailure(op, "requires one input");
    auto resultType =
        this->getTypeConverter()->template convertType<RankedTensorType>(
            op.getResult());
    return lowerNearestVec(op, adaptor.getInput().front(), op.getOutputSize(),
                           op.getScaleFactors(), /*exact=*/false, resultType,
                           rewriter);
  }
};

// `_upsample_nearest_exact{1,2}d.vec` are unregistered, so they arrive as
// `torch.operator`.
class NearestExactOperatorLowering
    : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hip::pytorch::matchAtenOperator(
            op, "aten._upsample_nearest_exact2d.vec", 3, 1) &&
        !hip::pytorch::matchAtenOperator(
            op, "aten._upsample_nearest_exact1d.vec", 3, 1))
      return failure();
    if (adaptor.getOperands().empty() || adaptor.getOperands()[0].size() != 1)
      return rewriter.notifyMatchFailure(op, "requires one input");
    auto resultType =
        getTypeConverter()->convertType<RankedTensorType>(op->getResult(0));
    return lowerNearestVec(op, adaptor.getOperands()[0].front(),
                           op->getOperand(1), op->getOperand(2),
                           /*exact=*/true, resultType, rewriter);
  }
};

} // namespace

namespace mlir::hip::pytorch {

void addIndexingTypeConversions(TypeConverter &converter) {
  converter.addConversion(
      [&converter](Value value, SmallVectorImpl<Type> &types)
          -> std::optional<LogicalResult> {
        if (!isTorchTensorList(value.getType()))
          return std::nullopt;
        auto list = value.getDefiningOp<Torch::PrimListConstructOp>();
        if (!list)
          return failure();
        for (Value element : list.getElements()) {
          if (isa<Torch::NoneType>(element.getType()))
            continue;
          Type type = converter.convertType(element.getType());
          if (!isa_and_nonnull<RankedTensorType>(type))
            return failure();
          types.push_back(type);
        }
        return success();
      });
}

void populateIndexingPatterns(RewritePatternSet &patterns,
                              const TypeConverter &converter) {
  patterns.add<TensorListLowering, IndexLowering<Torch::AtenIndexTensorOp>,
               IndexLowering<Torch::AtenIndexTensorHackedTwinOp>,
               GatherElementsLowering, IndexSelectLowering, OneHotLowering,
               IndexPutLowering<Torch::AtenIndexPutOp>,
               IndexPutLowering<Torch::AtenIndexPutHackedTwinOp>,
               ScatterLowering<Torch::AtenScatterSrcOp, false>,
               ScatterLowering<Torch::AtenScatterAddOp, true>,
               NearestResizeLowering,
               NearestResizeVecLowering<Torch::AtenUpsampleNearest2dVecOp>,
               NearestResizeVecLowering<Torch::AtenUpsampleNearest1dVecOp>,
               NearestExactOperatorLowering>(converter, patterns.getContext());
}

} // namespace mlir::hip::pytorch
