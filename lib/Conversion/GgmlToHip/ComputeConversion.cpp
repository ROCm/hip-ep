/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ComputeConversion.cpp - Lower GGML compute operations ------------===//

#include "GgmlToHipUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Dominance.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace mlir {
namespace hip {

Value castTensor(PatternRewriter &rewriter, Location loc, Value context,
                 Value input, Type targetElementType) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  if (!inputType) {
    emitError(loc) << "cannot cast non-ranked tensor " << input.getType();
    return {};
  }
  if (inputType.getElementType() == targetElementType) {
    return input;
  }
  const std::optional<int64_t> code =
      getHipCastElementTypeCode(targetElementType);
  if (!code) {
    emitError(loc) << "cannot cast tensor to unsupported element type "
                   << targetElementType;
    return {};
  }
  auto resultType =
      RankedTensorType::get(inputType.getShape(), targetElementType);
  Value init = createGgmlEmptyTensor(rewriter, loc, resultType, input);
  if (!init) {
    return {};
  }
  auto cast =
      hip::CastOp::create(rewriter, loc, TypeRange{resultType}, context, input,
                          init, rewriter.getI64IntegerAttr(*code));
  if (cast.getResultTensors().size() != 1) {
    emitError(loc) << "hip.cast builder produced "
                   << cast.getResultTensors().size()
                   << " results for a tensor destination; expected one";
    return {};
  }
  return cast.getResultTensors().front();
}

namespace {

static Value denseF32Splat(PatternRewriter &rewriter, Location loc,
                           ArrayRef<int64_t> shape, float value) {
  auto type = RankedTensorType::get(shape, rewriter.getF32Type());
  auto data = DenseElementsAttr::get(type, rewriter.getF32FloatAttr(value));
  return hip::ConstantOp::create(rewriter, loc, type, data).getResult();
}

/// Verify the dimension identities that a shape-preserving lowering relies on.
/// Static dimensions need no metadata; dynamic dimensions must carry the same
/// GGML expression on the source and result values.
static LogicalResult verifyShapePreservingExtents(Operation *op, Value input,
                                                  Value result) {
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto resultType = dyn_cast<RankedTensorType>(result.getType());
  if (!inputType || !resultType ||
      inputType.getRank() != resultType.getRank()) {
    return op->emitOpError(
        "shape-preserving lowering requires equal ranked tensor operands");
  }
  for (int64_t dimension = 0; dimension < inputType.getRank(); ++dimension) {
    if (!haveEquivalentGgmlDimensionExtent(input, dimension, result,
                                           dimension)) {
      return op->emitOpError()
             << "shape-preserving dimension " << dimension
             << " lacks matching static or symbolic GGML shape provenance";
    }
  }
  return success();
}

/// hip.top_k with a constant k, sorted.
static hip::TopKOp createStaticTopK(OpBuilder &builder, Location loc,
                                    TypeRange results, Value context,
                                    Value input, Value valuesInit,
                                    Value indicesInit, int64_t k, int64_t axis,
                                    bool largest) {
  auto kType = RankedTensorType::get({}, builder.getI64Type());
  Value kTensor =
      hip::ConstantOp::create(
          builder, loc, kType,
          DenseElementsAttr::get(kType, builder.getI64IntegerAttr(k)))
          .getResult();
  return hip::TopKOp::create(
      builder, loc, results, context, input, kTensor, valuesInit, indicesInit,
      builder.getI64IntegerAttr(axis), builder.getBoolAttr(largest),
      builder.getBoolAttr(true),
      k >= 0 ? builder.getI64IntegerAttr(k) : mlir::IntegerAttr());
}

struct SumRowsToHip final : OpRewritePattern<ggml::SumRowsOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::SumRowsOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!inputType || !resultType || inputType.getRank() == 0 ||
        inputType.getRank() != resultType.getRank() ||
        !inputType.getElementType().isF32() ||
        resultType.getElementType() != inputType.getElementType()) {
      return op.emitOpError(
          "HIP lowering requires matching nonzero-rank f32 tensors");
    }
    for (int64_t dimension = 0; dimension + 1 < inputType.getRank();
         ++dimension) {
      if (!haveEquivalentGgmlDimensionExtent(op.getInput(), dimension,
                                             op.getResult(), dimension)) {
        return op.emitOpError()
               << "cannot prove shape-preserving non-reduced GGML dimension "
               << dimension;
      }
    }
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }

    const int64_t axis = inputType.getRank() - 1;
    auto axesType = RankedTensorType::get({1}, rewriter.getI64Type());
    auto axesData =
        DenseIntElementsAttr::get(axesType, ArrayRef<int64_t>{axis});
    Value axes =
        arith::ConstantOp::create(rewriter, op.getLoc(), axesType, axesData);
    Value init =
        createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, op.getInput());
    if (!init) {
      return failure();
    }
    auto reduced = hip::ReduceSumOp::create(
        rewriter, op.getLoc(), *context, op.getInput(), axes, init,
        rewriter.getI64IntegerAttr(1), rewriter.getI64IntegerAttr(0),
        /*reduced_axes=*/DenseI64ArrayAttr());
    rewriter.replaceOp(op, reduced.getResultTensors());
    return success();
  }
};

struct ClampToHip final : OpRewritePattern<ggml::ClampOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::ClampOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType || !resultType.getElementType().isF32()) {
      return op.emitOpError("HIP lowering currently requires an f32 tensor");
    }
    if (failed(
            verifyShapePreservingExtents(op, op.getInput(), op.getResult()))) {
      return failure();
    }
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }

    Value current = op.getInput();
    const APFloat minimum = op.getMinimum();
    const APFloat maximum = op.getMaximum();
    const bool skipMinimum = minimum.isInfinity() && minimum.isNegative();
    const bool skipMaximum = maximum.isInfinity() && !maximum.isNegative();
    const SmallVector<int64_t> scalarShape(resultType.getRank(), 1);
    // Match GGML's MAX(MIN(x, maximum), minimum) evaluation order. The order
    // is observable for unusual bounds where minimum is greater than maximum.
    if (!skipMaximum) {
      Value upper = denseF32Splat(rewriter, op.getLoc(), scalarShape,
                                  maximum.convertToFloat());
      Value init =
          createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, current);
      if (!init) {
        return failure();
      }
      current = hip::MinOp::create(rewriter, op.getLoc(), resultType, *context,
                                   current, upper, init)
                    .getResultTensors()
                    .front();
    }
    if (!skipMinimum) {
      Value lower = denseF32Splat(rewriter, op.getLoc(), scalarShape,
                                  minimum.convertToFloat());
      Value init =
          createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, current);
      if (!init) {
        return failure();
      }
      current = hip::MaxOp::create(rewriter, op.getLoc(), resultType, *context,
                                   current, lower, init)
                    .getResultTensors()
                    .front();
    }
    rewriter.replaceOp(op, current);
    return success();
  }
};

struct ScaleToHip final : OpRewritePattern<ggml::ScaleOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::ScaleOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType || !resultType.getElementType().isF32()) {
      return op.emitOpError("HIP lowering currently requires an f32 tensor");
    }
    if (failed(
            verifyShapePreservingExtents(op, op.getInput(), op.getResult()))) {
      return failure();
    }
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }

    const SmallVector<int64_t> scalarShape(resultType.getRank(), 1);
    Value current = op.getInput();
    if (op.getScale().convertToDouble() != 1.0) {
      Value scale = denseF32Splat(rewriter, op.getLoc(), scalarShape,
                                  op.getScale().convertToFloat());
      Value init =
          createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, current);
      if (!init) {
        return failure();
      }
      current = hip::MulOp::create(rewriter, op.getLoc(), *context, current,
                                   scale, init)
                    .getResultTensors()
                    .front();
    }
    if (op.getBias().convertToDouble() != 0.0) {
      Value bias = denseF32Splat(rewriter, op.getLoc(), scalarShape,
                                 op.getBias().convertToFloat());
      Value init =
          createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, current);
      if (!init) {
        return failure();
      }
      current = hip::AddOp::create(rewriter, op.getLoc(), *context, current,
                                   bias, init)
                    .getResultTensors()
                    .front();
    }
    rewriter.replaceOp(op, current);
    return success();
  }
};

struct SoftMaxToHip final : OpRewritePattern<ggml::SoftMaxOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::SoftMaxOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getMask() || op.getSinks() ||
        op.getMaxBias().convertToDouble() != 0.0) {
      return rewriter.notifyMatchFailure(
          op, "HIP lowering currently supports only unmasked GGML softmax "
              "without attention sinks");
    }
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType || !resultType.getElementType().isF32()) {
      return op.emitOpError("HIP lowering currently requires an f32 tensor");
    }
    if (failed(
            verifyShapePreservingExtents(op, op.getInput(), op.getResult()))) {
      return failure();
    }
    // Its scale applies to the input, as GGML's soft_max_ext scales it
    // (attention scores by one over the root of the head's width).
    Value input = op.getInput();
    if (op.getScale().convertToDouble() != 1.0) {
      Value scale = denseF32Splat(rewriter, op.getLoc(),
                                  SmallVector<int64_t>(resultType.getRank(), 1),
                                  op.getScale().convertToFloat());
      Value scaled =
          createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, input);
      if (!scaled)
        return failure();
      input = hip::MulOp::create(rewriter, op.getLoc(), *context, input, scale,
                                 scaled)
                  .getResultTensors()
                  .front();
    }
    Value init =
        createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, input);
    if (!init) {
      return failure();
    }
    auto softmax = hip::MiopenSoftmaxOp::create(rewriter, op.getLoc(), *context,
                                                input, init);
    rewriter.replaceOp(op, softmax.getResultTensors());
    return success();
  }
};

/// GGML's sort of each row as hip-ep's top-k of the whole row, which hands
/// back the indices in the order asked; a router reads the first k of them.
struct ArgsortToHip final : OpRewritePattern<ggml::ArgsortOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::ArgsortOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!inputType || !resultType || inputType.getRank() == 0 ||
        inputType.getShape() != resultType.getShape() ||
        !inputType.getElementType().isF32() ||
        !resultType.getElementType().isInteger(32)) {
      return op.emitOpError(
          "HIP lowering requires same-shape f32 input and i32 result");
    }
    if (failed(
            verifyShapePreservingExtents(op, op.getInput(), op.getResult()))) {
      return failure();
    }
    const int64_t axis = inputType.getRank() - 1;
    const int64_t count = inputType.getDimSize(axis);
    if (ShapedType::isDynamic(count) || count <= 0 || count > 256) {
      return op.emitOpError(
          "HIP top-k fallback requires a static row length in [1, 256]");
    }
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }

    Value valuesInit =
        createGgmlEmptyTensor(rewriter, op.getLoc(), inputType, op.getInput());
    if (!valuesInit) {
      return failure();
    }
    auto i64ResultType =
        RankedTensorType::get(resultType.getShape(), rewriter.getI64Type());
    Value indicesInit = createGgmlEmptyTensor(rewriter, op.getLoc(),
                                              i64ResultType, op.getInput());
    if (!indicesInit) {
      return failure();
    }
    auto topK = createStaticTopK(
        rewriter, op.getLoc(), TypeRange{inputType, i64ResultType}, *context,
        op.getInput(), valuesInit, indicesInit, count, axis,
        op.getOrder() == ggml::SortOrder::Descending);

    Value topKIndices = topK.getResultTensors()[1];
    Value castInit =
        createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, topKIndices);
    if (!castInit) {
      return failure();
    }
    auto cast =
        hip::CastOp::create(rewriter, op.getLoc(), *context, topKIndices,
                            castInit, rewriter.getI64IntegerAttr(6));
    rewriter.replaceOp(op, cast.getResultTensors());
    return success();
  }
};

/// GGML's top-k as hip-ep's, which orders what it selects (GGML does not:
/// the indices are a set either way).
struct TopKToHip final : OpRewritePattern<ggml::TopKOp> {
  using OpRewritePattern::OpRewritePattern;

  /// More than hip.top_k's one-pass selection from a row of more than 256 too
  /// short for its two passes (a sparse attention's picks among its blocks):
  /// each row sorted whole, which hip.top_k does on the device for such a
  /// row, its first k kept.
  static LogicalResult lowerBySort(ggml::TopKOp op, PatternRewriter &rewriter,
                                   int64_t axis, int64_t k) {
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    Value length = tensor::DimOp::create(rewriter, loc, op.getInput(), axis);
    Value kTensor = tensor::FromElementsOp::create(
        rewriter, loc, RankedTensorType::get({}, rewriter.getI64Type()),
        ValueRange{arith::IndexCastOp::create(rewriter, loc,
                                              rewriter.getI64Type(), length)});
    auto indicesType =
        RankedTensorType::get(inputType.getShape(), rewriter.getI64Type());
    Value valuesInit =
        createGgmlEmptyTensor(rewriter, loc, inputType, op.getInput());
    Value indicesInit =
        createGgmlEmptyTensor(rewriter, loc, indicesType, op.getInput());
    if (!valuesInit || !indicesInit)
      return failure();
    auto sorted = hip::TopKOp::create(
        rewriter, loc, TypeRange{inputType, indicesType}, *context,
        op.getInput(), kTensor, valuesInit, indicesInit,
        rewriter.getI64IntegerAttr(axis), rewriter.getBoolAttr(true),
        rewriter.getBoolAttr(true), mlir::IntegerAttr());
    // The first k of each sorted row, gathered (a slice of the rows would be
    // strided, which copies only from rows of a known length).
    const auto scalar = [&](int64_t value) -> Value {
      return tensor::FromElementsOp::create(
          rewriter, loc, RankedTensorType::get({}, rewriter.getI64Type()),
          ValueRange{arith::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64Type(), value)});
    };
    auto rangeType = RankedTensorType::get({k}, rewriter.getI64Type());
    Value columns =
        hip::RangeOp::create(
            rewriter, loc, TypeRange{rangeType}, *context, scalar(0), scalar(k),
            scalar(1),
            tensor::EmptyOp::create(rewriter, loc, {k}, rewriter.getI64Type()))
            ->getResult(0);
    SmallVector<OpFoldResult> sizes;
    for (int64_t dimension : llvm::seq<int64_t>(inputType.getRank()))
      sizes.push_back(
          dimension == axis
              ? OpFoldResult(rewriter.getIndexAttr(k))
              : tensor::getMixedSize(rewriter, loc, op.getInput(), dimension));
    Value first =
        hip::GatherOp::create(rewriter, loc, *context,
                              sorted.getResultTensors()[1], columns,
                              tensor::EmptyOp::create(rewriter, loc, sizes,
                                                      rewriter.getI64Type()),
                              rewriter.getI64IntegerAttr(axis))
            .getResultTensors()
            .front();
    Value castInit = createGgmlEmptyTensor(rewriter, loc, resultType, first);
    if (!castInit)
      return failure();
    rewriter.replaceOp(op, hip::CastOp::create(rewriter, loc, *context, first,
                                               castInit,
                                               rewriter.getI64IntegerAttr(6))
                               .getResultTensors());
    return success();
  }

  LogicalResult matchAndRewrite(ggml::TopKOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    const int64_t axis = inputType.getRank() - 1;
    const int64_t k = resultType.getDimSize(axis);
    // hip.top_k selects up to 32 per row in one pass over a row of any
    // length, up to 256 in two from a row of more than two 4096-element
    // chunks whose candidates fit one block, and sorts a whole row of more
    // than 256; any other selection takes one thread per row, far slower than
    // what it would replace.
    const int64_t count = inputType.getDimSize(axis);
    // Every element of a row is its top k when k is the row's length, in any
    // order (GGML's top-k is unordered): each row's indices in order.
    if (haveEquivalentGgmlDimensionExtent(op.getInput(), axis, op.getResult(),
                                          axis)) {
      FailureOr<Value> context = getHipContext(op, rewriter);
      if (failed(context))
        return failure();
      const Location loc = op.getLoc();
      const auto scalar = [&](Value index) -> Value {
        Value value = arith::IndexCastOp::create(rewriter, loc,
                                                 rewriter.getI64Type(), index);
        return tensor::FromElementsOp::create(
            rewriter, loc, RankedTensorType::get({}, rewriter.getI64Type()),
            ValueRange{value});
      };
      Value length = getValueOrCreateConstantIndexOp(
          rewriter, loc,
          tensor::getMixedSize(rewriter, loc, op.getInput(), axis));
      auto rangeType = RankedTensorType::get({count}, rewriter.getI64Type());
      Value rangeInit = tensor::EmptyOp::create(
          rewriter, loc, rangeType.getShape(), rewriter.getI64Type(),
          rangeType.isDynamicDim(0) ? ValueRange{length} : ValueRange{});
      Value range =
          hip::RangeOp::create(
              rewriter, loc, TypeRange{rangeType}, *context,
              scalar(arith::ConstantIndexOp::create(rewriter, loc, 0)),
              scalar(length),
              scalar(arith::ConstantIndexOp::create(rewriter, loc, 1)),
              rangeInit)
              ->getResult(0);
      Value indices = castTensor(rewriter, loc, *context, range,
                                 resultType.getElementType());
      SmallVector<OpFoldResult> sizes;
      for (int64_t dimension : llvm::seq<int64_t>(resultType.getRank()))
        sizes.push_back(
            tensor::getMixedSize(rewriter, loc, op.getInput(), dimension));
      Value init =
          createGgmlEmptyTensor(rewriter, loc, resultType, op.getInput());
      if (!init)
        return failure();
      rewriter.replaceOp(
          op, hip::ExpandOp::create(rewriter, loc, *context, indices,
                                    shapeTensor(rewriter, loc, sizes), init)
                  ->getResult(0));
      return success();
    }
    // The verifier takes a varying k as the row's length; one the extents do
    // not show to be is no constant to select.
    if (ShapedType::isDynamic(k))
      return op.emitOpError(
          "HIP top-k takes a varying k only as the row's length");
    const bool twoPass = !ShapedType::isDynamic(count) && count > 2 * 4096 &&
                         k <= 256 && (count + 4095) / 4096 * k <= 256 * 32;
    if (k > 32 && !twoPass) {
      // A row holds at least k, so a k of more than 256 is a row long enough
      // to be sorted whole on the device.
      if (k <= 256 && (ShapedType::isDynamic(count) || count <= 256))
        return op.emitOpError("HIP top-k selects more than 32 per row only "
                              "from rows of more than 256");
      return lowerBySort(op, rewriter, axis, k);
    }
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    auto valuesType = RankedTensorType::get(resultType.getShape(),
                                            inputType.getElementType());
    auto indicesType =
        RankedTensorType::get(resultType.getShape(), rewriter.getI64Type());
    Value valuesInit =
        createGgmlEmptyTensor(rewriter, op.getLoc(), valuesType, op.getInput());
    Value indicesInit = createGgmlEmptyTensor(rewriter, op.getLoc(),
                                              indicesType, op.getInput());
    if (!valuesInit || !indicesInit)
      return failure();
    auto topK = createStaticTopK(
        rewriter, op.getLoc(), TypeRange{valuesType, indicesType}, *context,
        op.getInput(), valuesInit, indicesInit, k, axis, /*largest=*/true);
    Value castInit = createGgmlEmptyTensor(rewriter, op.getLoc(), resultType,
                                           topK.getResultTensors()[1]);
    if (!castInit)
      return failure();
    auto cast = hip::CastOp::create(rewriter, op.getLoc(), *context,
                                    topK.getResultTensors()[1], castInit,
                                    rewriter.getI64IntegerAttr(6));
    rewriter.replaceOp(op, cast.getResultTensors());
    return success();
  }
};

/// Replace the only observed use of a complete GGML argsort when that use is
/// an offset-zero prefix view. MoE routing asks GGML for a complete ordering,
/// then keeps only the selected-expert prefix. Materializing the complete
/// ordering makes the generic TopK runtime do work quadratic in that full K;
/// selecting the prefix directly preserves every observable result.
struct FuseArgsortPrefix final : OpRewritePattern<ggml::ArgsortOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::ArgsortOp op,
                                PatternRewriter &rewriter) const override {
    if (!op->hasOneUse())
      return rewriter.notifyMatchFailure(op, "requires one prefix-view use");
    auto view = dyn_cast<ggml::ViewOp>(*op->getUsers().begin());
    if (!view || view.getInput() != op.getResult())
      return rewriter.notifyMatchFailure(op, "requires a direct view use");

    auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
    auto sortedType = dyn_cast<RankedTensorType>(op.getResult().getType());
    auto prefixType = dyn_cast<RankedTensorType>(view.getResult().getType());
    if (!inputType || !sortedType || !prefixType || inputType.getRank() == 0 ||
        inputType.getRank() != sortedType.getRank() ||
        sortedType.getRank() != prefixType.getRank() ||
        inputType.getShape() != sortedType.getShape() ||
        !inputType.getElementType().isF32() ||
        !sortedType.getElementType().isInteger(32) ||
        prefixType.getElementType() != sortedType.getElementType()) {
      return rewriter.notifyMatchFailure(
          op,
          "requires compatible ranked f32 input and i32 sort/prefix results");
    }

    const int64_t axis = inputType.getRank() - 1;
    const int64_t count = inputType.getDimSize(axis);
    const int64_t prefix = prefixType.getDimSize(axis);
    Attribute offset = getConvertedGgmlOffset(view.getResult());
    if (!offset)
      offset = view.getByteOffsetAttr();
    auto byteOffset = dyn_cast_or_null<IntegerAttr>(offset);
    ArrayRef<Attribute> viewByteStrides =
        getConvertedGgmlStrides(view.getResult());
    if (viewByteStrides.empty() && view.getByteStrides())
      viewByteStrides = view.getByteStrides()->getValue();
    const ArrayRef<Attribute> inputByteStrides =
        getConvertedGgmlStrides(op.getResult());
    if (!byteOffset || byteOffset.getInt() != 0 || inputByteStrides.empty() ||
        inputByteStrides != viewByteStrides || !hasDenseOutputEvidence(op) ||
        ShapedType::isDynamic(count) || ShapedType::isDynamic(prefix) ||
        prefix <= 0 || prefix >= count || prefix > 256) {
      // The selection kernel bounds how many it selects, not how many it
      // selects from, so a row of 288 experts is as good as one of 128.
      return rewriter.notifyMatchFailure(
          op, "requires a proper offset-zero last-axis prefix of at most 256 "
              "with unchanged source strides");
    }
    for (int64_t dimension = 0; dimension < axis; ++dimension) {
      if (!haveEquivalentGgmlDimensionExtent(op.getResult(), dimension,
                                             view.getResult(), dimension)) {
        return rewriter.notifyMatchFailure(
            op,
            "requires every non-axis prefix extent to match the sort result");
      }
    }

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();

    auto valuesType = RankedTensorType::get(prefixType.getShape(),
                                            inputType.getElementType());
    auto indicesType =
        RankedTensorType::get(prefixType.getShape(), rewriter.getI64Type());
    Value valuesInit =
        createGgmlEmptyTensor(rewriter, op.getLoc(), valuesType, op.getInput());
    Value indicesInit = createGgmlEmptyTensor(rewriter, op.getLoc(),
                                              indicesType, op.getInput());
    if (!valuesInit || !indicesInit)
      return failure();

    auto topK = createStaticTopK(
        rewriter, op.getLoc(), TypeRange{valuesType, indicesType}, *context,
        op.getInput(), valuesInit, indicesInit, prefix, axis,
        op.getOrder() == ggml::SortOrder::Descending);
    Value castInit = createGgmlEmptyTensor(rewriter, op.getLoc(), prefixType,
                                           topK.getResultTensors()[1]);
    if (!castInit)
      return failure();
    auto cast = hip::CastOp::create(rewriter, op.getLoc(), *context,
                                    topK.getResultTensors()[1], castInit,
                                    rewriter.getI64IntegerAttr(6));

    // The new result is compact rather than an alias of the full sort buffer.
    // Retain only the logical shape provenance needed by later GGML users.
    if (Attribute ne = view->getAttr("ggml.ne"))
      cast->setAttr("ggml.ne", ne);
    cast->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));

    rewriter.replaceOp(view, cast.getResultTensors().front());
    rewriter.eraseOp(op);
    return success();
  }
};

/// GGML's PAD with zeros: the input written into zeros of the result's
/// extents, past what is added before it on each dimension.
struct PadToHip final : OpRewritePattern<ggml::PadOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::PadOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType || resultType.getRank() != 4)
      return op.emitOpError("HIP lowering requires a rank-4 tensor");
    // hip.expand copies elements whatever their type, so the zeros are of
    // the input's element type.
    Type elementType = getElementTypeOrSelf(op.getInput().getType());
    TypedAttr zeroElement = rewriter.getZeroAttr(elementType);
    if (!zeroElement)
      return op.emitOpError("HIP lowering requires a zero of the element type");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    ArrayAttr padding = op.getPaddingAttr();
    const Location loc = op.getLoc();
    SmallVector<OpFoldResult> sizes, offsets, inputSizes;
    SmallVector<Value> dynamicSizes, shape;
    for (int64_t dimension : llvm::seq<int64_t>(4)) {
      // The tensor type spells GGML's dimensions outermost first.
      const int64_t axis = 3 - dimension;
      const int64_t before = cast<IntegerAttr>(padding[2 * axis]).getInt();
      const int64_t after = cast<IntegerAttr>(padding[2 * axis + 1]).getInt();
      inputSizes.push_back(
          tensor::getMixedSize(rewriter, loc, op.getInput(), dimension));
      offsets.push_back(rewriter.getIndexAttr(before));
      Value size;
      if (resultType.isDynamicDim(dimension)) {
        size = arith::AddIOp::create(
            rewriter, loc,
            getValueOrCreateConstantIndexOp(rewriter, loc, inputSizes.back()),
            arith::ConstantIndexOp::create(rewriter, loc, before + after));
        dynamicSizes.push_back(size);
        sizes.push_back(size);
      } else {
        size = arith::ConstantIndexOp::create(rewriter, loc,
                                              resultType.getDimSize(dimension));
        sizes.push_back(
            rewriter.getIndexAttr(resultType.getDimSize(dimension)));
      }
      shape.push_back(arith::IndexCastOp::create(rewriter, loc,
                                                 rewriter.getI64Type(), size));
    }
    Value shapeTensor = tensor::FromElementsOp::create(
        rewriter, loc, RankedTensorType::get({4}, rewriter.getI64Type()),
        shape);
    auto zeroType = RankedTensorType::get({1, 1, 1, 1}, elementType);
    Value zero = hip::ConstantOp::create(
        rewriter, loc, zeroType, DenseElementsAttr::get(zeroType, zeroElement));
    Value init = tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                         elementType, dynamicSizes);
    Value zeros =
        hip::ExpandOp::create(rewriter, loc, *context, zero, shapeTensor, init)
            ->getResult(0);
    rewriter.replaceOpWithNewOp<tensor::InsertSliceOp>(
        op, op.getInput(), zeros, offsets, inputSizes,
        SmallVector<OpFoldResult>(4, rewriter.getIndexAttr(1)));
    return success();
  }
};

/// The two halves of a one-operand GLU's innermost dimension, first and
/// second (swapped: second and first).
static FailureOr<std::pair<Value, Value>>
splitHalves(ggml::GluOp op, PatternRewriter &rewriter, bool swapped) {
  Value input = op.getGate();
  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!inputType || !resultType || inputType.getRank() != ggml::kGgmlRank ||
      resultType.getRank() != ggml::kGgmlRank || inputType.isDynamicDim(3) ||
      resultType.isDynamicDim(3) ||
      inputType.getDimSize(3) != 2 * resultType.getDimSize(3)) {
    return rewriter.notifyMatchFailure(
        op, "requires a one-operand GLU of a static width twice the result's");
  }
  for (int64_t dimension = 0; dimension < 3; ++dimension) {
    if (!haveEquivalentGgmlDimensionExtent(input, dimension, op.getResult(),
                                           dimension)) {
      return op.emitOpError()
             << "one-operand GLU dimension " << dimension
             << " lacks matching static or symbolic GGML shape provenance";
    }
  }
  const int64_t width = resultType.getDimSize(3);
  SmallVector<OpFoldResult> sizes;
  for (int64_t dimension = 0; dimension < 3; ++dimension) {
    sizes.push_back(
        inputType.isDynamicDim(dimension)
            ? OpFoldResult(
                  tensor::DimOp::create(rewriter, op.getLoc(), input, dimension)
                      .getResult())
            : OpFoldResult(
                  rewriter.getIndexAttr(inputType.getDimSize(dimension))));
  }
  sizes.push_back(rewriter.getIndexAttr(width));
  SmallVector<OpFoldResult> unitStrides(ggml::kGgmlRank,
                                        rewriter.getIndexAttr(1));
  auto halfType =
      RankedTensorType::get(resultType.getShape(), resultType.getElementType());
  const auto half = [&](int64_t start) -> Value {
    SmallVector<OpFoldResult> offsets(ggml::kGgmlRank,
                                      rewriter.getIndexAttr(0));
    offsets[3] = rewriter.getIndexAttr(start);
    return tensor::ExtractSliceOp::create(rewriter, op.getLoc(), halfType,
                                          input, offsets, sizes, unitStrides);
  };
  Value first = half(0);
  Value second = half(width);
  return swapped ? std::make_pair(second, first)
                 : std::make_pair(first, second);
}

struct GluToHip final : OpRewritePattern<ggml::GluOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::GluOp op,
                                PatternRewriter &rewriter) const override {
    // SWIGLU_OAI (gpt-oss's) is hip.swiglu's clamped form with beta 1; its
    // limit 0 would mean no clamp there, where GGML clamps to 0. GEGLU and
    // GEGLU_ERF are hip.gelu's tanh and exact forms of the gate times up.
    const ggml::GluKind kind = op.getGluKind();
    const bool oai = kind == ggml::GluKind::SwigluOai;
    const bool geglu =
        kind == ggml::GluKind::Geglu || kind == ggml::GluKind::GegluErf;
    const float alpha = op.getAlpha().convertToFloat();
    const float limit = op.getLimit().convertToFloat();
    const bool plain = (kind == ggml::GluKind::Swiglu || geglu) &&
                       alpha == 0.0f && limit == 0.0f;
    if (!plain && !(oai && std::isfinite(alpha) && limit > 0.0f &&
                    std::isfinite(limit))) {
      return rewriter.notifyMatchFailure(
          op, "only GGML SwiGLU, GEGLU, GEGLU_ERF and SwiGLU OAI with a "
              "positive limit are implemented");
    }
    Value gate = op.getGate();
    Value up = op.getUp();
    if (op.getSplit()) {
      if (failed(verifyShapePreservingExtents(op, gate, op.getResult())) ||
          failed(verifyShapePreservingExtents(op, up, op.getResult())))
        return failure();
    } else {
      // One operand holds the gate's half then up's (swapped: up's first).
      FailureOr<std::pair<Value, Value>> halves =
          splitHalves(op, rewriter, op.getSwapped());
      if (failed(halves))
        return failure();
      std::tie(gate, up) = *halves;
    }
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }
    Value outputInit = createGgmlEmptyTensor(rewriter, op.getLoc(),
                                             op.getResult().getType(), gate);
    if (!outputInit) {
      return failure();
    }
    if (geglu) {
      Value activatedInit = createGgmlEmptyTensor(
          rewriter, op.getLoc(), op.getResult().getType(), gate);
      if (!activatedInit)
        return failure();
      auto activated = GeluOp::create(
          rewriter, op.getLoc(), TypeRange{activatedInit.getType()}, *context,
          gate, activatedInit,
          rewriter.getStringAttr(kind == ggml::GluKind::Geglu ? "tanh"
                                                              : "none"));
      auto output = hip::MulOp::create(rewriter, op.getLoc(), *context,
                                       activated.getResultTensors().front(), up,
                                       outputInit);
      rewriter.replaceOp(op, output.getResultTensors());
      return success();
    }
    auto output =
        SwigluOp::create(rewriter, op.getLoc(), TypeRange{outputInit.getType()},
                         *context, gate, up, outputInit);
    if (oai) {
      output.setActivationAlphaAttr(rewriter.getF32FloatAttr(alpha));
      output.setActivationBetaAttr(rewriter.getF32FloatAttr(1.0f));
      output.setSwigluLimitAttr(rewriter.getF32FloatAttr(limit));
    }
    rewriter.replaceOp(op, output.getResultTensors());
    return success();
  }
};

struct SetRowsToHip final : OpRewritePattern<ggml::SetRowsOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::SetRowsOp op,
                                PatternRewriter &rewriter) const override {
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }
    auto updatesType = dyn_cast<RankedTensorType>(op.getUpdates().getType());
    auto indicesType = dyn_cast<RankedTensorType>(op.getIndices().getType());
    auto destinationType =
        dyn_cast<RankedTensorType>(op.getDestination().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!updatesType || !indicesType || !destinationType || !resultType ||
        updatesType.getRank() != 4 || indicesType.getRank() != 4 ||
        destinationType.getRank() != 4 || resultType != destinationType) {
      return rewriter.notifyMatchFailure(
          op, "requires the supported rank-4 row-update form");
    }
    if (!indicesType.getElementType().isInteger(64)) {
      return op.emitOpError(
          "HIP lowering requires i64 SET_ROWS indices for hip.scatter_nd");
    }
    if (!updatesType.getElementType().isF32() ||
        !(destinationType.getElementType().isF16() ||
          destinationType.getElementType().isF32())) {
      return rewriter.notifyMatchFailure(
          op, "requires f32 rows written into an f16 or f32 state");
    }
    // The current decomposition collapses all dimensions outside [rows,
    // width]. Accepting a batch or another non-unit outer dimension here
    // would silently merge independent cache updates.
    if (updatesType.getDimSize(0) != 1 || updatesType.getDimSize(1) != 1 ||
        indicesType.getDimSize(0) != 1 || indicesType.getDimSize(1) != 1 ||
        indicesType.getDimSize(2) != 1 || destinationType.getDimSize(0) != 1 ||
        destinationType.getDimSize(1) != 1) {
      return op.emitOpError(
          "HIP lowering requires updates dimensions 0 and 1, indices "
          "dimensions 0 through 2, and destination dimensions 0 and 1 to "
          "be statically equal to one");
    }
    // The capacity may be the session's: the cache's slots then come from
    // the cache itself.
    if (destinationType.isDynamicDim(3) || updatesType.isDynamicDim(3)) {
      return rewriter.notifyMatchFailure(op, "requires a static row width");
    }
    if (!haveEquivalentGgmlDimensionExtent(op.getUpdates(), 2, op.getIndices(),
                                           3) ||
        !haveEquivalentGgmlDimensionExtent(op.getUpdates(), 3,
                                           op.getDestination(), 3)) {
      return op.emitOpError(
          "HIP lowering cannot prove compatible SET_ROWS row count and width");
    }

    const int64_t width = destinationType.getDimSize(3);
    const int64_t capacity = destinationType.getDimSize(2);
    const OpFoldResult slots =
        ShapedType::isDynamic(capacity)
            ? OpFoldResult(tensor::DimOp::create(rewriter, op.getLoc(),
                                                 op.getDestination(), 2)
                               .getResult())
            : OpFoldResult(rewriter.getIndexAttr(capacity));
    const int64_t tokenDim = updatesType.getDimSize(2);
    Value tokens =
        tensor::DimOp::create(rewriter, op.getLoc(), op.getUpdates(), 2);
    auto updates2Type =
        RankedTensorType::get({tokenDim, width}, updatesType.getElementType());
    Value updates2 =
        reshapeTensor(rewriter, op.getLoc(), op.getUpdates(), updates2Type,
                      {OpFoldResult(tokens), rewriter.getIndexAttr(width)});
    auto destination2Type = RankedTensorType::get(
        {capacity, width}, destinationType.getElementType());
    Value destination2 =
        reshapeTensor(rewriter, op.getLoc(), op.getDestination(),
                      destination2Type, {slots, rewriter.getIndexAttr(width)});

    auto indices1Type = RankedTensorType::get({indicesType.getDimSize(3)},
                                              indicesType.getElementType());
    Value indices1 = reshapeTensor(rewriter, op.getLoc(), op.getIndices(),
                                   indices1Type, {OpFoldResult(tokens)});
    auto indices2Type = RankedTensorType::get({indicesType.getDimSize(3), 1},
                                              indicesType.getElementType());
    Value indices2 =
        reshapeTensor(rewriter, op.getLoc(), indices1, indices2Type,
                      {OpFoldResult(tokens), rewriter.getIndexAttr(1)});

    // Keep the allocation root at the public rank-4 state type. The output
    // allocator recognizes that root directly; allocating rank 2 here and
    // reshaping only after ScatterND would expose the wrong ABI rank.
    SmallVector<Value> dynamicSizes;
    if (ShapedType::isDynamic(capacity))
      dynamicSizes.push_back(cast<Value>(slots));
    Value resultInit = bufferization::AllocTensorOp::create(
        rewriter, op.getLoc(), resultType, dynamicSizes);
    Value init =
        reshapeTensor(rewriter, op.getLoc(), resultInit, destination2Type,
                      {slots, rewriter.getIndexAttr(width)});

    // The rows rounded to the cache's type, then written: a state updated in
    // place (its output donated the input's buffer) is not copied, as
    // hip.scatter_nd does not copy data onto itself.
    Value rows = castTensor(rewriter, op.getLoc(), *context, updates2,
                            destinationType.getElementType());
    if (!rows)
      return failure();
    Value written =
        hip::ScatterNDOp::create(
            rewriter, op.getLoc(), TypeRange{destination2Type}, *context,
            destination2, indices2, rows, init, rewriter.getStringAttr("none"))
            .getResultTensors()
            .front();
    rewriter.replaceOp(
        op,
        reshapeTensor(rewriter, op.getLoc(), written, resultType,
                      {rewriter.getIndexAttr(resultType.getDimSize(0)),
                       rewriter.getIndexAttr(resultType.getDimSize(1)), slots,
                       rewriter.getIndexAttr(resultType.getDimSize(3))}));
    return success();
  }
};

/// What a rotation's angles follow from, as llama.cpp's GPU RoPE
/// (ggml-cuda/rope.cu) derives it, in float: `theta_scale` is
/// `powf(base, -2.0f / dimensions)` and a pair's power
/// `powf(theta_scale, pair)`; and the frequency factors a model may supply,
/// one f32 a pair, which a split is handed as a tensor.
struct RotationConstants {
  SmallVector<float> powers;
  /// Null when the model supplies none.
  Value frequencyFactors;
  float amplitude = 1.0f;
  /// YaRN's per-pair share of the extrapolated angle, ramp * ext_factor;
  /// empty without YaRN.
  SmallVector<float> extrapolation;
};

static FailureOr<RotationConstants> rotationConstants(ggml::RopeOp rotation) {
  const int64_t dimensions = rotation.getDimensions();
  const int64_t pairs = dimensions / 2;
  const float base = rotation.getFrequencyBase().convertToFloat();
  RotationConstants constants;
  constants.amplitude = rotation.getAttentionFactor().convertToFloat();

  const float thetaScale =
      std::pow(base, -2.0f / static_cast<float>(dimensions));
  for (int64_t pair = 0; pair < pairs; ++pair)
    constants.powers.push_back(std::pow(thetaScale, static_cast<float>(pair)));

  // YaRN (ggml_rope_yarn_corr_dims, truncated, and rope_yarn): pair i takes
  // ramp(i) * ext_factor of its extrapolated angle and the rest of its
  // interpolated one, and the amplitude grows with the interpolation.
  const float extension = rotation.getExtensionFactor().convertToFloat();
  if (extension != 0.0f) {
    constexpr double kPi = 3.14159265358979323846;
    const float frequencyScale = rotation.getFrequencyScale().convertToFloat();
    const auto correctionDimension = [&](float rotations) {
      return static_cast<float>(dimensions) *
             std::log(static_cast<float>(rotation.getOriginalContext()) /
                      (rotations * 2.0f * static_cast<float>(kPi))) /
             (2.0f * std::log(base));
    };
    const float low =
        std::max(0.0f, std::floor(correctionDimension(
                           rotation.getBetaFast().convertToFloat())));
    const float high = std::min(static_cast<float>(dimensions - 1),
                                std::ceil(correctionDimension(
                                    rotation.getBetaSlow().convertToFloat())));
    for (int64_t pair : llvm::seq<int64_t>(pairs)) {
      const float y =
          (static_cast<float>(pair) - low) / std::max(0.001f, high - low);
      const float ramp = 1.0f - std::min(1.0f, std::max(0.0f, y));
      constants.extrapolation.push_back(ramp * extension);
    }
    constants.amplitude *= 1.0f + 0.1f * std::log(1.0f / frequencyScale);
  }

  Value given = rotation.getFrequencyFactors();
  if (!given)
    return constants;
  auto type = dyn_cast<RankedTensorType>(given.getType());
  if (!type || !type.hasStaticShape() || !type.getElementType().isF32() ||
      type.getNumElements() != pairs)
    return rotation.emitOpError(
        "frequency factors are not one f32 a rotary pair");
  constants.frequencyFactors = given;
  return constants;
}

/// The cosines and sines a rotation turns this step's rows by, [1, rows,
/// pairs] f32, computed in the step as llama.cpp's GPU RoPE computes them, in
/// the same float operations (rotationConstants): each pair's angle is its
/// position times its power of the base, divided by its frequency factor,
/// times the frequency scale, and the cosine and sine are scaled by the
/// amplitude. `positions` is [1, rows, 1], one position a row. Nothing bounds
/// the positions.
static FailureOr<std::pair<Value, Value>>
rotationAngles(PatternRewriter &rewriter, ggml::RopeOp op, Value context,
               Value positions) {
  const Location loc = op.getLoc();
  FailureOr<RotationConstants> constants = rotationConstants(op);
  if (failed(constants))
    return failure();
  const int64_t pairs = static_cast<int64_t>(constants->powers.size());
  auto positionsType = cast<RankedTensorType>(positions.getType());
  if (positionsType.getRank() != 3 || positionsType.getDimSize(2) != 1)
    return op.emitOpError("its positions do not fit its rotary dimension");

  // The constants, named so every rotation that has the same ones shares
  // them (shareConstants), and with them, once CSE runs, the computation.
  const auto perPair = [&](ArrayRef<float> values, StringRef name) -> Value {
    auto type = RankedTensorType::get({1, 1, pairs}, rewriter.getF32Type());
    auto constant = hip::ConstantOp::create(
        rewriter, loc, type, DenseElementsAttr::get(type, values));
    constant.setSourceNameAttr(
        rewriter.getStringAttr(("ggml.rope." + name).str()));
    return constant.getResult();
  };
  const auto scalar = [&](float value, StringRef name) -> Value {
    Value splat = denseF32Splat(rewriter, loc, {1, 1, 1}, value);
    splat.getDefiningOp<hip::ConstantOp>().setSourceNameAttr(
        rewriter.getStringAttr(("ggml.rope." + name).str()));
    return splat;
  };
  auto anglesType = RankedTensorType::get(
      {1, positionsType.getDimSize(1), pairs}, rewriter.getF32Type());
  SmallVector<Value> rows;
  if (anglesType.isDynamicDim(1))
    rows.push_back(tensor::DimOp::create(rewriter, loc, positions, 1));
  const auto empty = [&]() -> Value {
    return tensor::EmptyOp::create(rewriter, loc, anglesType.getShape(),
                                   rewriter.getF32Type(), rows);
  };
  const auto mul = [&](Value lhs, Value rhs) -> Value {
    return hip::MulOp::create(rewriter, loc, context, lhs, rhs, empty())
        .getResultTensors()
        .front();
  };

  Value rowPositions =
      castTensor(rewriter, loc, context, positions, rewriter.getF32Type());
  if (!rowPositions)
    return failure();
  // theta_base = pos * powf(theta_scale, i); theta_extrap = theta_base / ff.
  Value unscaled = mul(rowPositions, perPair(constants->powers, "powers"));
  if (constants->frequencyFactors) {
    auto type = RankedTensorType::get({1, 1, pairs}, rewriter.getF32Type());
    Value factors =
        reshapeTensor(rewriter, loc, constants->frequencyFactors, type,
                      {rewriter.getIndexAttr(1), rewriter.getIndexAttr(1),
                       rewriter.getIndexAttr(pairs)});
    if (!factors)
      return op.emitOpError("cannot read its frequency factors as one a pair");
    unscaled =
        hip::DivOp::create(rewriter, loc, context, unscaled, factors, empty())
            .getResultTensors()
            .front();
  }
  // theta_interp = freq_scale * theta_extrap.
  const float frequencyScale = op.getFrequencyScale().convertToFloat();
  Value angles = frequencyScale == 1.0f
                     ? unscaled
                     : mul(unscaled, scalar(frequencyScale, "frequency_scale"));
  // YaRN: theta = theta_interp * (1 - mix) + theta_extrap * mix, per pair.
  if (!constants->extrapolation.empty()) {
    SmallVector<float> interpolation;
    for (float mix : constants->extrapolation)
      interpolation.push_back(1.0f - mix);
    Value interpolated =
        mul(angles, perPair(interpolation, "yarn_interpolation"));
    Value extrapolated =
        mul(unscaled, perPair(constants->extrapolation, "yarn_extrapolation"));
    angles = hip::AddOp::create(rewriter, loc, context, interpolated,
                                extrapolated, empty())
                 .getResultTensors()
                 .front();
  }
  Value cosine = hip::CosOp::create(rewriter, loc, context, angles, empty())
                     .getResultTensors()
                     .front();
  Value sine = hip::SinOp::create(rewriter, loc, context, angles, empty())
                   .getResultTensors()
                   .front();
  if (constants->amplitude != 1.0f) {
    Value scale = scalar(constants->amplitude, "amplitude");
    cosine = mul(cosine, scale);
    sine = mul(sine, scale);
  }
  return std::make_pair(cosine, sine);
}

/// A rotation of [B, S, H, D] rows, B = 1, by per-row cosines and sines
/// ([1, S, pairs], rotationAngles): hip.rope on the same storage as [B, S,
/// H*D], its tables indexed by the row.
static FailureOr<Value> rotateRows(PatternRewriter &rewriter, ggml::RopeOp op,
                                   Value context, Value cosine, Value sine,
                                   bool interleaved) {
  const Location loc = op.getLoc();
  auto inputType = cast<RankedTensorType>(op.getInput().getType());
  auto resultType = cast<RankedTensorType>(op.getResult().getType());
  int64_t hiddenSize = 0;
  if (llvm::MulOverflow(inputType.getDimSize(2), inputType.getDimSize(3),
                        hiddenSize))
    return rewriter.notifyMatchFailure(op, "RoPE hidden size overflow");
  // GGML presents RoPE input in contiguous [B, S, H, D] order. hip.rope's
  // rank-3 form interprets the identical storage as [B, S, H*D], so flatten
  // the two static inner dimensions instead of materializing BNSH before
  // RoPE and transposing it back afterwards.
  Value tokens = tensor::DimOp::create(rewriter, loc, op.getInput(), 1);
  auto bshType = RankedTensorType::get(
      {inputType.getDimSize(0), inputType.getDimSize(1), hiddenSize},
      inputType.getElementType());
  Value bsh =
      reshapeTensor(rewriter, loc, op.getInput(), bshType,
                    {rewriter.getIndexAttr(inputType.getDimSize(0)),
                     OpFoldResult(tokens), rewriter.getIndexAttr(hiddenSize)});
  if (!bsh)
    return rewriter.notifyMatchFailure(op, "cannot flatten RoPE input");
  Value init = createGgmlEmptyTensor(rewriter, loc, bshType, bsh);
  if (!init)
    return failure();
  auto rope = hip::RopeOp::create(
      rewriter, loc, context, bsh, /*position_ids=*/Value(), cosine, sine, init,
      rewriter.getI64IntegerAttr(interleaved ? 1 : 0),
      rewriter.getI64IntegerAttr(inputType.getDimSize(2)),
      rewriter.getI64IntegerAttr(op.getDimensions()));
  Value restored = reshapeTensor(
      rewriter, loc, rope.getResultTensors().front(), resultType,
      {rewriter.getIndexAttr(resultType.getDimSize(0)), OpFoldResult(tokens),
       rewriter.getIndexAttr(resultType.getDimSize(2)),
       rewriter.getIndexAttr(resultType.getDimSize(3))});
  if (!restored || restored.getType() != resultType)
    return rewriter.notifyMatchFailure(op, "cannot restore GGML RoPE layout");
  return restored;
}

struct RopeToHip final : OpRewritePattern<ggml::RopeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::RopeOp op,
                                PatternRewriter &rewriter) const override {
    const bool hasSections =
        op.getSectionsAttr() &&
        llvm::any_of(op.getSectionsAttr(), [](Attribute value) {
          return cast<IntegerAttr>(value).getInt() != 0;
        });
    // Parameter 3 is 0 where the YaRN correction dimensions are truncated,
    // GGML's default (ggml_rope_get_truncate).
    const float extension = op.getExtensionFactor().convertToFloat();
    const float frequencyScale = op.getFrequencyScale().convertToFloat();
    if ((op.getMode() != ggml::RopeMode::Normal &&
         op.getMode() != ggml::RopeMode::Neox) ||
        op.getNPast() != 0 || op.getLegacyContext() != 0 ||
        op.getNOffs() != 0 || hasSections || !std::isfinite(extension) ||
        (extension != 0.0f &&
         (!(frequencyScale > 0.0f) || op.getOriginalContext() <= 0))) {
      return rewriter.notifyMatchFailure(
          op, "supports only normal/NEOX GGML RoPE, with truncated YaRN");
    }
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }

    auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
    auto positionsType =
        dyn_cast<RankedTensorType>(op.getPositions().getType());
    Value frequencyFactors = op.getFrequencyFactors();
    auto frequencyFactorsType =
        frequencyFactors
            ? dyn_cast<RankedTensorType>(frequencyFactors.getType())
            : RankedTensorType();
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!inputType || !positionsType || !resultType ||
        inputType.getRank() != 4 || positionsType.getRank() != 4 ||
        (frequencyFactorsType && frequencyFactorsType.getRank() != 4) ||
        resultType != inputType) {
      return rewriter.notifyMatchFailure(
          op, "requires rank-4 [B,S,H,D] input and matching result");
    }
    if (!inputType.getElementType().isF32()) {
      return rewriter.notifyMatchFailure(op, "the cosines and sines are f32");
    }
    // hip.rope receives positions reshaped to [1, tokens], and the generated
    // cache is shared across that single batch/outer coordinate. Do not
    // flatten batched positions or frequency factors into that representation.
    if (inputType.getDimSize(0) != 1 || positionsType.getDimSize(0) != 1 ||
        positionsType.getDimSize(1) != 1 || positionsType.getDimSize(2) != 1 ||
        (frequencyFactorsType && (frequencyFactorsType.getDimSize(0) != 1 ||
                                  frequencyFactorsType.getDimSize(1) != 1 ||
                                  frequencyFactorsType.getDimSize(2) != 1))) {
      return op.emitOpError(
          "HIP lowering requires the input batch dimension and all outer "
          "position and frequency-factor dimensions to be statically equal "
          "to one");
    }
    if (inputType.isDynamicDim(2) || inputType.isDynamicDim(3)) {
      return rewriter.notifyMatchFailure(
          op, "requires static head count and head dimension");
    }
    if (!positionsType.getElementType().isInteger(32)) {
      return op.emitOpError(
          "HIP lowering requires i32 GGML RoPE position indices");
    }
    if (!op->hasAttr("ggml.positions_cover_rows") &&
        !haveEquivalentGgmlDimensionExtent(op.getInput(), 1, op.getPositions(),
                                           3)) {
      return op.emitOpError(
          "HIP lowering cannot prove that RoPE positions cover every token");
    }
    if (!op->hasAttr("ggml.positions_cover_rows") &&
        failed(
            verifyShapePreservingExtents(op, op.getInput(), op.getResult()))) {
      return failure();
    }

    // One position a row. Every extent below comes from the positions alone,
    // so every rotation by the same positions makes the same cosines and
    // sines, which CSE then computes once a step.
    Value tokens =
        tensor::DimOp::create(rewriter, op.getLoc(), op.getPositions(), 3);
    Value positions =
        reshapeTensor(rewriter, op.getLoc(), op.getPositions(),
                      RankedTensorType::get({1, positionsType.getDimSize(3), 1},
                                            positionsType.getElementType()),
                      {rewriter.getIndexAttr(1), OpFoldResult(tokens),
                       rewriter.getIndexAttr(1)});
    FailureOr<std::pair<Value, Value>> angles =
        rotationAngles(rewriter, op, *context, positions);
    if (failed(angles))
      return failure();
    FailureOr<Value> rotated =
        rotateRows(rewriter, op, *context, angles->first, angles->second,
                   /*interleaved=*/op.getMode() == ggml::RopeMode::Normal);
    if (failed(rotated))
      return failure();
    rewriter.replaceOp(op, *rotated);
    return success();
  }
};

} // namespace

void populateGgmlArgsortPrefixFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseArgsortPrefix>(patterns.getContext());
}

void populateGgmlComputeConversionPatterns(RewritePatternSet &patterns) {
  patterns.add<SumRowsToHip, ClampToHip, ScaleToHip, SoftMaxToHip, ArgsortToHip,
               TopKToHip, GluToHip, PadToHip, SetRowsToHip, RopeToHip>(
      patterns.getContext());
}

} // namespace hip
} // namespace mlir
