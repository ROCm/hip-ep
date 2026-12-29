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
#include <numeric>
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
    // More picks of F32 rows (a sparse attention's among its blocks):
    // hip.select_top_k, a selection with no order, as GGML's.
    if (!ShapedType::isDynamic(k) && k > 32 && !twoPass &&
        inputType.getElementType().isF32() &&
        resultType.getElementType().isInteger(32)) {
      FailureOr<Value> context = getHipContext(op, rewriter);
      if (failed(context))
        return failure();
      const Location loc = op.getLoc();
      SmallVector<OpFoldResult> sizes;
      for (int64_t dimension : llvm::seq<int64_t>(axis))
        sizes.push_back(
            tensor::getMixedSize(rewriter, loc, op.getInput(), dimension));
      sizes.push_back(rewriter.getIndexAttr(k));
      Value init =
          tensor::EmptyOp::create(rewriter, loc, sizes, rewriter.getI32Type());
      Value input = op.getInput();
      auto plainInput = RankedTensorType::get(inputType.getShape(),
                                              inputType.getElementType());
      if (input.getType() != plainInput) {
        SmallVector<OpFoldResult> inputSizes;
        for (int64_t dimension : llvm::seq<int64_t>(inputType.getRank()))
          inputSizes.push_back(
              tensor::getMixedSize(rewriter, loc, input, dimension));
        input = reshapeTensor(rewriter, loc, input, plainInput, inputSizes);
      }
      Value picks =
          hip::SelectTopKOp::create(rewriter, loc, TypeRange{init.getType()},
                                    *context, input, init)
              .getResultTensors()
              .front();
      if (picks.getType() != resultType) {
        picks = reshapeTensor(rewriter, loc, picks, resultType, sizes);
      }
      rewriter.replaceOp(op, picks);
      return success();
    }
    if (k > 32 && !twoPass) {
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
  for (int64_t dimension : llvm::seq<int64_t>(3)) {
    if (!haveEquivalentGgmlDimensionExtent(input, dimension, op.getResult(),
                                           dimension)) {
      return op.emitOpError()
             << "one-operand GLU dimension " << dimension
             << " lacks matching static or symbolic GGML shape provenance";
    }
  }
  const int64_t width = resultType.getDimSize(3);
  SmallVector<OpFoldResult> sizes;
  for (int64_t dimension : llvm::seq<int64_t>(3)) {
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

/// GGML's REPEAT: a broadcast (hip.expand) where each repeated dimension of
/// the input is one, a tiling (hip.tile) otherwise. A dimension that varies
/// with the request is repeated once.
struct RepeatToHip final : OpRewritePattern<ggml::RepeatOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::RepeatOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    bool broadcast = true;
    SmallVector<int64_t> repeats;
    SmallVector<Value> dynamicSizes, shape;
    std::optional<SymbolValues> symbols;
    for (int64_t dimension : llvm::seq<int64_t>(4)) {
      const int64_t from = inputType.getDimSize(dimension);
      const int64_t to = resultType.getDimSize(dimension);
      if (ShapedType::isDynamic(to) && from == 1) {
        // One broadcast as many times as the request has: the result's
        // extent, read off the symbols its layout names.
        std::optional<mlir::ggml::ShapeExprView> extent =
            mlir::ggml::getShapeExprView(
                getGgmlDimensionExpression(op.getResult(), dimension, 4));
        if (!symbols)
          symbols.emplace(op, rewriter);
        Value size = extent ? symbols->materialize(*extent) : Value();
        if (!size)
          return op.emitOpError(
              "HIP lowering cannot read the extent a value is repeated to");
        dynamicSizes.push_back(size);
        shape.push_back(arith::IndexCastOp::create(
            rewriter, loc, rewriter.getI64Type(), size));
        repeats.push_back(1);
        continue;
      }
      if (ShapedType::isDynamic(to)) {
        if (!haveEquivalentGgmlDimensionExtent(op.getInput(), dimension,
                                               op.getResult(), dimension))
          return op.emitOpError("HIP lowering repeats a varying extent once");
        Value size =
            tensor::DimOp::create(rewriter, loc, op.getInput(), dimension);
        dynamicSizes.push_back(size);
        shape.push_back(arith::IndexCastOp::create(
            rewriter, loc, rewriter.getI64Type(), size));
        repeats.push_back(1);
        continue;
      }
      broadcast = broadcast && (from == 1 || from == to);
      repeats.push_back(to / from);
      shape.push_back(arith::ConstantIntOp::create(rewriter, loc, to, 64));
    }
    Value init =
        tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                resultType.getElementType(), dynamicSizes);
    auto vectorType = RankedTensorType::get({4}, rewriter.getI64Type());
    Value result;
    if (broadcast) {
      Value shapeTensor =
          tensor::FromElementsOp::create(rewriter, loc, vectorType, shape);
      result = hip::ExpandOp::create(rewriter, loc, *context, op.getInput(),
                                     shapeTensor, init)
                   ->getResult(0);
    } else {
      Value counts = arith::ConstantOp::create(
          rewriter, loc, vectorType,
          DenseIntElementsAttr::get(vectorType, ArrayRef<int64_t>(repeats)));
      result = hip::TileOp::create(rewriter, loc, *context, op.getInput(),
                                   counts, init)
                   .getResultTensors()
                   .front();
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// GGML's ARANGE: its values, a constant.
struct ArangeToHip final : OpRewritePattern<ggml::ArangeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::ArangeOp op,
                                PatternRewriter &rewriter) const override {
    auto type = cast<RankedTensorType>(op.getResult().getType());
    if (!type.hasStaticShape())
      return op.emitOpError("HIP lowering requires a static count");
    SmallVector<float> values;
    const float start = op.getStart().convertToFloat();
    const float step = op.getStep().convertToFloat();
    for (int64_t i : llvm::seq<int64_t>(type.getNumElements()))
      values.push_back(start + static_cast<float>(i) * step);
    auto plain = RankedTensorType::get(type.getShape(), type.getElementType());
    rewriter.replaceOpWithNewOp<hip::ConstantOp>(
        op, plain, DenseElementsAttr::get(plain, ArrayRef<float>(values)));
    return success();
  }
};

/// GGML's UNARY: the HIP operation of the function, where hip-ep has one.
struct UnaryToHip final : OpRewritePattern<ggml::UnaryOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::UnaryOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType || !resultType.getElementType().isF32())
      return op.emitOpError("HIP lowering requires an f32 tensor");
    if (failed(verifyShapePreservingExtents(op, op.getInput(), op.getResult())))
      return failure();
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    Value init =
        createGgmlEmptyTensor(rewriter, loc, resultType, op.getInput());
    if (!init)
      return failure();
    Value input = op.getInput();
    Operation *lowered = nullptr;
    switch (op.getUnaryKind()) {
    case ggml::UnaryKind::Sigmoid:
      lowered = hip::SigmoidOp::create(rewriter, loc, *context, input, init);
      break;
    case ggml::UnaryKind::Silu:
      // x * sigmoid(x): hip.swish of alpha one.
      lowered = hip::SwishOp::create(
          rewriter, loc, TypeRange{resultType}, *context, input, init,
          rewriter.getF64FloatAttr(1.0), rewriter.getF64FloatAttr(1.0));
      break;
    case ggml::UnaryKind::Softplus:
      lowered = hip::SoftplusOp::create(rewriter, loc, *context, input, init);
      break;
    case ggml::UnaryKind::Exp:
      lowered = hip::ExpOp::create(rewriter, loc, TypeRange{resultType},
                                   *context, input, init);
      break;
    case ggml::UnaryKind::Negate:
      lowered = hip::NegOp::create(rewriter, loc, *context, input, init);
      break;
    case ggml::UnaryKind::Tanh:
      lowered = hip::TanhOp::create(rewriter, loc, *context, input, init);
      break;
    case ggml::UnaryKind::Abs:
      lowered = hip::AbsOp::create(rewriter, loc, *context, input, init);
      break;
    case ggml::UnaryKind::Sign:
      // GGML's sign is one, zero or minus one, as hip.sign's.
      lowered = hip::SignOp::create(rewriter, loc, TypeRange{resultType},
                                    *context, input, init);
      break;
    case ggml::UnaryKind::Relu:
      lowered = hip::LeakyReluOp::create(rewriter, loc, TypeRange{resultType},
                                         *context, input, init,
                                         rewriter.getF64FloatAttr(0.0));
      break;
    case ggml::UnaryKind::Gelu:
      // GGML's GELU is the tanh approximation (coefficient 0.044715).
      lowered =
          hip::GeluOp::create(rewriter, loc, TypeRange{resultType}, *context,
                              input, init, rewriter.getStringAttr("tanh"));
      break;
    case ggml::UnaryKind::GeluErf:
      lowered =
          hip::GeluOp::create(rewriter, loc, TypeRange{resultType}, *context,
                              input, init, rewriter.getStringAttr("none"));
      break;
    case ggml::UnaryKind::Floor:
      lowered = hip::FloorOp::create(rewriter, loc, TypeRange{resultType},
                                     *context, input, init);
      break;
    case ggml::UnaryKind::Ceil:
      lowered = hip::CeilOp::create(rewriter, loc, TypeRange{resultType},
                                    *context, input, init);
      break;
    default:
      return op.emitOpError("HIP lowering has no ")
             << ggml::stringifyUnaryKind(op.getUnaryKind());
    }
    rewriter.replaceOp(op, lowered->getResult(0));
    return success();
  }
};

/// GGML's SQR, SQRT and LOG: x * x, and hip-ep's square root and natural
/// logarithm.
template <typename GgmlOp>
static LogicalResult lowerElementwiseFunction(
    GgmlOp op, PatternRewriter &rewriter,
    function_ref<Operation *(Location, Value, Value, Value)> build) {
  auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!resultType || !resultType.getElementType().isF32() ||
      op.getInput().getType() != resultType)
    return op.emitOpError("HIP lowering requires one f32 tensor type");
  if (failed(verifyShapePreservingExtents(op, op.getInput(), op.getResult())))
    return failure();
  FailureOr<Value> context = getHipContext(op, rewriter);
  if (failed(context))
    return failure();
  Value init =
      createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, op.getInput());
  if (!init)
    return failure();
  rewriter.replaceOp(
      op, build(op.getLoc(), *context, op.getInput(), init)->getResult(0));
  return success();
}

struct SqrToHip final : OpRewritePattern<ggml::SqrOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::SqrOp op,
                                PatternRewriter &rewriter) const override {
    return lowerElementwiseFunction(
        op, rewriter, [&](Location loc, Value context, Value x, Value init) {
          return hip::MulOp::create(rewriter, loc, context, x, x, init)
              .getOperation();
        });
  }
};

struct SqrtToHip final : OpRewritePattern<ggml::SqrtOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::SqrtOp op,
                                PatternRewriter &rewriter) const override {
    return lowerElementwiseFunction(
        op, rewriter, [&](Location loc, Value context, Value x, Value init) {
          return hip::SqrtOp::create(rewriter, loc, TypeRange{init.getType()},
                                     context, x, init)
              .getOperation();
        });
  }
};

struct LogToHip final : OpRewritePattern<ggml::LogOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::LogOp op,
                                PatternRewriter &rewriter) const override {
    return lowerElementwiseFunction(
        op, rewriter, [&](Location loc, Value context, Value x, Value init) {
          return hip::LogOp::create(rewriter, loc, TypeRange{init.getType()},
                                    context, x, init)
              .getOperation();
        });
  }
};

/// GGML's POOL_1D of unpadded windows that tile dimension zero (llama.cpp
/// pools whole rows): the windows as a trailing axis, reduced to their maximum
/// or their mean - GGML's average divides by the whole window, which unpadded
/// windows are.
struct Pool1dToHip final : OpRewritePattern<ggml::Pool1dOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::Pool1dOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!inputType || !resultType || inputType.getRank() != ggml::kGgmlRank ||
        resultType.getRank() != ggml::kGgmlRank ||
        !inputType.getElementType().isF32() ||
        resultType.getElementType() != inputType.getElementType())
      return op.emitOpError("HIP lowering requires rank-4 f32 tensors");
    const auto kernel = static_cast<int64_t>(op.getKernel());
    const int64_t extent = inputType.getDimSize(ggml::kGgmlRank - 1);
    if (op.getPadding() != 0 || op.getStride() != op.getKernel() ||
        ShapedType::isDynamic(extent) || extent % kernel != 0 ||
        resultType.getDimSize(ggml::kGgmlRank - 1) != extent / kernel)
      return op.emitOpError("HIP lowering requires unpadded windows that tile "
                            "a static GGML dimension zero");
    for (int64_t dimension = 0; dimension + 1 < ggml::kGgmlRank; ++dimension)
      if (!haveEquivalentGgmlDimensionExtent(op.getInput(), dimension,
                                             op.getResult(), dimension))
        return op.emitOpError()
               << "cannot prove GGML dimension "
               << ggml::kGgmlRank - 1 - dimension << " carried through";
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();

    const Location loc = op.getLoc();
    SmallVector<int64_t> windowedShape(inputType.getShape());
    windowedShape.back() = extent / kernel;
    windowedShape.push_back(kernel);
    SmallVector<OpFoldResult> windowedSizes;
    for (int64_t dimension = 0; dimension + 1 < ggml::kGgmlRank; ++dimension)
      windowedSizes.push_back(
          tensor::getMixedSize(rewriter, loc, op.getInput(), dimension));
    windowedSizes.push_back(rewriter.getIndexAttr(extent / kernel));
    windowedSizes.push_back(rewriter.getIndexAttr(kernel));
    Value windows = tensor::ExpandShapeOp::create(
        rewriter, loc,
        RankedTensorType::get(windowedShape, inputType.getElementType()),
        op.getInput(), SmallVector<ReassociationIndices>{{0}, {1}, {2}, {3, 4}},
        windowedSizes);
    auto axesType = RankedTensorType::get({1}, rewriter.getI64Type());
    Value axes = arith::ConstantOp::create(
        rewriter, loc, axesType,
        DenseIntElementsAttr::get(
            axesType,
            ArrayRef<int64_t>{static_cast<int64_t>(ggml::kGgmlRank)}));
    Value init =
        createGgmlEmptyTensor(rewriter, loc, resultType, op.getInput());
    if (!init)
      return failure();
    Operation *reduced = nullptr;
    if (op.getPoolKind() == ggml::PoolKind::Maximum)
      reduced = hip::ReduceMaxOp::create(
          rewriter, loc, *context, windows, axes, init,
          /*keepdims=*/rewriter.getI64IntegerAttr(0),
          rewriter.getI64IntegerAttr(0), DenseI64ArrayAttr());
    else
      reduced = hip::ReduceMeanOp::create(
          rewriter, loc, *context, windows, axes, init,
          /*keepdims=*/rewriter.getI64IntegerAttr(0),
          rewriter.getI64IntegerAttr(0), DenseI64ArrayAttr());
    rewriter.replaceOp(op, reduced->getResults());
    return success();
  }
};

/// GGML's CONV_2D_DW of one kernel row, unit strides and no padding (a dilated
/// causal convolution over a sequence): the sum over the kernel's KW taps of
/// the input's columns from tap * dilation on, times each channel's tap. An
/// f16 kernel is widened to f32 once, as the products are f32.
struct Conv2dDwToHip final : OpRewritePattern<ggml::Conv2dDwOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::Conv2dDwOp op,
                                PatternRewriter &rewriter) const override {
    auto kernelType = dyn_cast<RankedTensorType>(op.getKernel().getType());
    auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!kernelType || !inputType || !resultType ||
        !kernelType.hasStaticShape() ||
        !(kernelType.getElementType().isF32() ||
          kernelType.getElementType().isF16()) ||
        !inputType.getElementType().isF32() ||
        !resultType.getElementType().isF32())
      return op.emitOpError("HIP lowering requires an f32 input and result, "
                            "and a static f32 or f16 kernel");
    // Kernel [C, 1, KH, KW], input [N, C, H, W], result [N, C, H, OW].
    const int64_t channels = kernelType.getDimSize(0);
    const int64_t taps = kernelType.getDimSize(3);
    const int64_t dilation = static_cast<int64_t>(op.getDilationW());
    if (kernelType.getDimSize(2) != 1 || op.getStrideW() != 1 ||
        op.getStrideH() != 1 || op.getPadW() != 0 || op.getPadH() != 0 ||
        inputType.getDimSize(1) != channels)
      return op.emitOpError("HIP lowering requires one kernel row, unit "
                            "strides and no padding");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();

    const Location loc = op.getLoc();
    Value input = op.getInput();
    Value kernel = castTensor(rewriter, loc, *context, op.getKernel(),
                              rewriter.getF32Type());
    if (!kernel)
      return failure();
    SmallVector<OpFoldResult> sizes;
    for (int64_t dimension : llvm::seq<int64_t>(0, 3))
      sizes.push_back(tensor::getMixedSize(rewriter, loc, input, dimension));
    const int64_t reach = dilation * (taps - 1);
    if (inputType.isDynamicDim(3))
      sizes.push_back(arith::SubIOp::create(
                          rewriter, loc,
                          tensor::DimOp::create(rewriter, loc, input, 3),
                          arith::ConstantIndexOp::create(rewriter, loc, reach))
                          .getResult());
    else
      sizes.push_back(rewriter.getIndexAttr(inputType.getDimSize(3) - reach));
    SmallVector<int64_t> sliceShape;
    for (OpFoldResult size : sizes)
      sliceShape.push_back(
          getConstantIntValue(size).value_or(ShapedType::kDynamic));
    auto sliceType = RankedTensorType::get(sliceShape, rewriter.getF32Type());
    auto tapType = RankedTensorType::get({channels}, rewriter.getF32Type());
    auto tapRowType =
        RankedTensorType::get({1, channels, 1, 1}, rewriter.getF32Type());

    const SmallVector<OpFoldResult> ones(4, rewriter.getIndexAttr(1));
    Value sum;
    for (int64_t tap : llvm::seq<int64_t>(0, taps)) {
      Value columns = tensor::ExtractSliceOp::create(
          rewriter, loc, sliceType, input,
          SmallVector<OpFoldResult>{
              rewriter.getIndexAttr(0), rewriter.getIndexAttr(0),
              rewriter.getIndexAttr(0), rewriter.getIndexAttr(tap * dilation)},
          sizes, ones);
      Value weights = tensor::ExtractSliceOp::create(
          rewriter, loc, tapType, kernel,
          SmallVector<OpFoldResult>{
              rewriter.getIndexAttr(0), rewriter.getIndexAttr(0),
              rewriter.getIndexAttr(0), rewriter.getIndexAttr(tap)},
          SmallVector<OpFoldResult>{
              rewriter.getIndexAttr(channels), rewriter.getIndexAttr(1),
              rewriter.getIndexAttr(1), rewriter.getIndexAttr(1)},
          ones);
      weights = tensor::ExpandShapeOp::create(
          rewriter, loc, tapRowType, weights,
          SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
      Value productInit =
          createGgmlEmptyTensor(rewriter, loc, sliceType, columns);
      if (!productInit)
        return failure();
      Value product = hip::MulOp::create(rewriter, loc, *context, columns,
                                         weights, productInit)
                          .getResultTensors()
                          .front();
      if (!sum) {
        sum = product;
        continue;
      }
      Value sumInit = createGgmlEmptyTensor(rewriter, loc, sliceType, product);
      if (!sumInit)
        return failure();
      sum = hip::AddOp::create(rewriter, loc, *context, sum, product, sumInit)
                .getResultTensors()
                .front();
    }
    if (sum.getType() != resultType)
      sum = tensor::CastOp::create(rewriter, loc, resultType, sum);
    rewriter.replaceOp(op, sum);
    return success();
  }
};

static std::optional<int64_t> staticDimensionProduct(RankedTensorType type) {
  int64_t product = 1;
  for (int64_t extent : type.getShape()) {
    if (ShapedType::isDynamic(extent))
      continue;
    if (llvm::MulOverflow(product, extent, product))
      return std::nullopt;
  }
  return product;
}

static SmallVector<int64_t> dynamicDimensions(RankedTensorType type) {
  SmallVector<int64_t> dimensions;
  for (int64_t dimension : llvm::seq<int64_t>(type.getRank()))
    if (type.isDynamicDim(dimension))
      dimensions.push_back(dimension);
  return dimensions;
}

/// The result's extents of a dense reshape, where the two sides hold the same
/// elements: both static, one varying extent of the same symbol on each side
/// with equal static factors, or a static input and one varying result
/// extent.
static FailureOr<Value> contResultShape(ggml::ContOp op, Value input,
                                        RankedTensorType inputType,
                                        RankedTensorType resultType,
                                        PatternRewriter &rewriter) {
  std::optional<int64_t> inputProduct = staticDimensionProduct(inputType);
  std::optional<int64_t> resultProduct = staticDimensionProduct(resultType);
  if (!inputProduct || !resultProduct)
    return failure();
  SmallVector<int64_t> inputDynamic = dynamicDimensions(inputType);
  SmallVector<int64_t> resultDynamic = dynamicDimensions(resultType);
  const Location loc = op.getLoc();
  Value dynamicExtent;
  if (inputDynamic.empty() && resultDynamic.empty()) {
    if (*inputProduct != *resultProduct)
      return failure();
  } else if (inputDynamic.size() == 1 && resultDynamic.size() == 1) {
    if (*inputProduct != *resultProduct ||
        !haveEquivalentGgmlDynamicExtent(op, op.getInput(), inputType,
                                         resultType))
      return failure();
    dynamicExtent =
        tensor::DimOp::create(rewriter, loc, input, inputDynamic.front());
  } else if (inputDynamic.empty() && resultDynamic.size() == 1) {
    if (*resultProduct == 0 || *inputProduct % *resultProduct != 0)
      return failure();
    dynamicExtent = arith::ConstantIndexOp::create(
        rewriter, loc, *inputProduct / *resultProduct);
  }
  // Otherwise each varying extent of the result as its layout states it, in
  // the request's symbols (an image's columns and rows of its tokens): what
  // the symbolizer derived, which keeps the elements.
  SmallVector<Value, 4> stated(resultType.getRank());
  if (!dynamicExtent && !resultDynamic.empty()) {
    SymbolValues symbols(op, rewriter);
    for (int64_t dimension : resultDynamic) {
      std::optional<ggml::ShapeExprView> extent =
          ggml::getShapeExprView(getGgmlDimensionExpression(
              op.getResult(), dimension, resultType.getRank()));
      OpFoldResult size = extent && !extent->isConstant()
                              ? symbols.materializeSize(*extent)
                              : OpFoldResult();
      if (!size)
        return failure();
      stated[dimension] = getValueOrCreateConstantIndexOp(rewriter, loc, size);
    }
  } else if (!dynamicExtent &&
             !(inputDynamic.empty() && resultDynamic.empty())) {
    return failure();
  }
  SmallVector<Value> extents;
  for (int64_t dimension : llvm::seq<int64_t>(resultType.getRank())) {
    Value extent = stated[dimension] ? stated[dimension]
                   : resultType.isDynamicDim(dimension)
                       ? dynamicExtent
                       : arith::ConstantIndexOp::create(
                             rewriter, loc, resultType.getDimSize(dimension));
    extents.push_back(arith::IndexCastOp::create(
        rewriter, loc, rewriter.getI64Type(), extent));
  }
  return tensor::FromElementsOp::create(
             rewriter, loc,
             RankedTensorType::get({resultType.getRank()},
                                   rewriter.getI64Type()),
             extents)
      .getResult();
}

/// GGML's CONT: the elements copied into fresh dense storage (an identity
/// hip.transpose, which no folding takes back to a strided source), then
/// given the result's extents.
struct ContToHip final : OpRewritePattern<ggml::ContOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::ContOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    if (inputType.getRank() != 4 || resultType.getRank() != 4 ||
        inputType.getElementType() != resultType.getElementType() ||
        !getHipCastElementTypeCode(inputType.getElementType()))
      return op.emitOpError("HIP lowering requires rank-4 tensors of one "
                            "element type");
    if (inputType == resultType)
      for (int64_t dimension : llvm::seq<int64_t>(inputType.getRank()))
        if (!haveEquivalentGgmlDimensionExtent(op.getInput(), dimension,
                                               op.getResult(), dimension))
          return op.emitOpError("cannot prove dimension ")
                 << dimension << " of the input and result equal";
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    Value init = createGgmlEmptyTensor(rewriter, loc, inputType, op.getInput());
    if (!init)
      return failure();
    auto copy = hip::TransposeOp::create(
        rewriter, loc, TypeRange{inputType}, *context, op.getInput(), init,
        rewriter.getI64ArrayAttr({0, 1, 2, 3}));
    copy->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    Value copied = copy.getResultTensors().front();
    if (inputType == resultType) {
      rewriter.replaceOp(op, copied);
      return success();
    }
    FailureOr<Value> shape =
        contResultShape(op, copied, inputType, resultType, rewriter);
    if (failed(shape))
      return op.emitOpError(
          "cannot prove equal element counts for the dense reshape");
    auto reshaped =
        tensor::ReshapeOp::create(rewriter, loc, resultType, copied, *shape);
    reshaped->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
    rewriter.replaceOp(op, reshaped.getResult());
    return success();
  }
};

/// GGML's FILL: the value in every element. One of no elements (llama.cpp
/// zeroing no recurrent state) is its operand.
struct FillToHip final : OpRewritePattern<ggml::FillOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::FillOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    if (llvm::is_contained(resultType.getShape(), 0)) {
      rewriter.replaceOp(op, op.getInput());
      return success();
    }
    Type element = resultType.getElementType();
    if (!element.isF32() && !element.isF16())
      return op.emitOpError("HIP lowering requires an f32 or f16 tensor");
    if (failed(verifyShapePreservingExtents(op, op.getInput(), op.getResult())))
      return failure();
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    SmallVector<Value> extents, dynamicSizes;
    for (int64_t dimension : llvm::seq<int64_t>(resultType.getRank())) {
      Value extent =
          resultType.isDynamicDim(dimension)
              ? tensor::DimOp::create(rewriter, loc, op.getInput(), dimension)
                    .getResult()
              : arith::ConstantIndexOp::create(rewriter, loc,
                                               resultType.getDimSize(dimension))
                    .getResult();
      if (resultType.isDynamicDim(dimension))
        dynamicSizes.push_back(extent);
      extents.push_back(arith::IndexCastOp::create(
          rewriter, loc, rewriter.getI64Type(), extent));
    }
    Value shape = tensor::FromElementsOp::create(
        rewriter, loc,
        RankedTensorType::get({resultType.getRank()}, rewriter.getI64Type()),
        extents);
    auto valueType = RankedTensorType::get({1, 1, 1, 1}, element);
    Value value =
        hip::ConstantOp::create(
            rewriter, loc, valueType,
            DenseElementsAttr::get(
                valueType, rewriter.getFloatAttr(
                               element, op.getValue().convertToDouble())))
            .getResult();
    Value init =
        tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                resultType.getElementType(), dynamicSizes);
    rewriter.replaceOp(
        op, hip::ExpandOp::create(rewriter, loc, *context, value, shape, init)
                ->getResult(0));
    return success();
  }
};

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

/// A store whose span is all of the state at every size - its extents fixed,
/// dense from the state's first byte, as many elements: the state is the
/// value, reinterpreted. Where the value's extents vary with the request the
/// span may cover all of the state at one size and part of it at another, and
/// the store stays.
struct FoldWholeStateStore final : OpRewritePattern<ggml::StoreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::StoreOp op,
                                PatternRewriter &rewriter) const override {
    auto storageType = cast<RankedTensorType>(op.getStorage().getType());
    auto valueType = cast<RankedTensorType>(op.getValue().getType());
    std::optional<int64_t> offset =
        ggml::getShapeExprConstant(getConvertedGgmlOffset(op.getValue()));
    if (!storageType.hasStaticShape() || !valueType.hasStaticShape() ||
        storageType.getElementType() != valueType.getElementType() ||
        storageType.getNumElements() != valueType.getNumElements() ||
        offset != 0 ||
        deriveConvertedContiguity(op.getValue()) != ggml::Contiguity::Dense)
      return failure();
    auto reshape = rewriter.replaceOpWithNewOp<ggml::ReshapeOp>(
        op, op.getResult().getType(), op.getValue());
    // The state's layout, as the store's result has it.
    for (NamedAttribute attribute : op->getAttrs())
      if (attribute.getName().getValue().starts_with("ggml."))
        reshape->setAttr(attribute.getName(), attribute.getValue());
    return success();
  }
};

/// Whether `view` is all of its input, element for element.
static bool isWholeView(ggml::ViewOp view) {
  auto inputType = cast<RankedTensorType>(view.getInput().getType());
  auto viewType = cast<RankedTensorType>(view.getResult().getType());
  if (inputType.getShape() != viewType.getShape() ||
      getConvertedGgmlOffset(view.getResult()) !=
          getConvertedGgmlOffset(view.getInput()) ||
      deriveConvertedContiguity(view.getResult()) != ggml::Contiguity::Dense ||
      deriveConvertedContiguity(view.getInput()) != ggml::Contiguity::Dense)
    return false;
  for (int64_t dimension : llvm::seq<int64_t>(viewType.getRank()))
    if (viewType.isDynamicDim(dimension) &&
        !haveEquivalentGgmlDimensionExtent(view.getResult(), dimension,
                                           view.getInput(), dimension))
      return false;
  return true;
}

/// The parts a stored value concatenates, in order, each a run of its
/// elements (a concatenation along a dimension whose outer ones are single):
/// seen through copies of one element type, reshapes and whole views; or the
/// value alone.
static SmallVector<Value> storedParts(Value value) {
  Value source = value;
  for (;;) {
    Operation *producer = source.getDefiningOp();
    if (!producer)
      break;
    const auto sameElements = [&](Value input) {
      return cast<ShapedType>(input.getType()).getElementType() ==
             cast<ShapedType>(source.getType()).getElementType();
    };
    if (auto copy = dyn_cast<ggml::CpyOp>(producer);
        copy && sameElements(copy.getSource())) {
      source = copy.getSource();
      continue;
    }
    if (auto view = dyn_cast<ggml::ViewOp>(producer);
        view && isWholeView(view)) {
      source = view.getInput();
      continue;
    }
    if (auto reshape = dyn_cast<ggml::ReshapeOp>(producer)) {
      source = reshape.getInput();
      continue;
    }
    if (auto cast = dyn_cast<hip::CastOp>(producer);
        cast && sameElements(cast.getInput())) {
      source = cast.getInput();
      continue;
    }
    if (isa<tensor::ReshapeOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp>(
            producer)) {
      source = producer->getOperand(0);
      continue;
    }
    break;
  }
  const auto outerSingle = [&](int64_t dimension) {
    auto type = cast<RankedTensorType>(source.getType());
    return llvm::all_of(llvm::seq<int64_t>(dimension), [&](int64_t outer) {
      return type.getDimSize(outer) == 1;
    });
  };
  if (auto concat = source.getDefiningOp<tensor::ConcatOp>();
      concat && outerSingle(concat.getDim()))
    return llvm::to_vector(concat.getInputs());
  if (auto concat = source.getDefiningOp<ggml::ConcatOp>();
      concat && concat.getDimension() >= 0 && concat.getDimension() < 4 &&
      outerSingle(3 - concat.getDimension()) &&
      deriveConvertedContiguity(concat.getResult()) == ggml::Contiguity::Dense)
    return {concat.getLhs(), concat.getRhs()};
  return {value};
}

/// What the emitter writes for a dense span of a state written through a
/// view of it (ggml.store): the span's rows written into the state from the
/// row the value's offset names, one block of rows (hip.tensor_scatter) -
/// when the span concatenates parts, the first so and the others copied into
/// the result where they go, rather than concatenated first. The rows are the
/// state's, or narrower ones that tile it when the span is part of a row (a
/// speculative step's pending inputs, written into some of a cell's).
struct StoreToHip final : OpRewritePattern<ggml::StoreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::StoreOp op,
                                PatternRewriter &rewriter) const override {
    auto storageType = cast<RankedTensorType>(op.getStorage().getType());
    if (!storageType.hasStaticShape() || storageType.getDimSize(0) != 1 ||
        storageType.getDimSize(1) != 1)
      return op.emitOpError("HIP lowering requires a static [rows, width] "
                            "state");
    Type element = storageType.getElementType();
    const unsigned bitWidth =
        element.isIntOrFloat() ? element.getIntOrFloatBitWidth() : 0;
    std::optional<int64_t> offset =
        ggml::getShapeExprConstant(getConvertedGgmlOffset(op.getValue()));
    const int64_t elementBytes = bitWidth / 8;
    if (bitWidth == 0 || bitWidth % 8 != 0 || !offset ||
        *offset % elementBytes != 0)
      return op.emitOpError("HIP lowering requires whole elements at a fixed "
                            "offset");
    // Each part's elements: a static part, times at most one varying extent;
    // the parts before the last static, so each begins at a fixed element.
    SmallVector<Value> parts = storedParts(op.getValue());
    struct Part {
      Value value;
      int64_t staticElements = 1;
      int64_t dynamicDimension = -1;
      int64_t first = 0; // its first element in the state
    };
    SmallVector<Part> spans;
    int64_t next = *offset / elementBytes;
    for (Value value : parts) {
      auto type = cast<RankedTensorType>(value.getType());
      if (type.getElementType() != element)
        return op.emitOpError("HIP lowering requires the state's element type");
      Part part{value};
      part.first = next;
      for (int64_t dimension : llvm::seq<int64_t>(type.getRank())) {
        if (!type.isDynamicDim(dimension)) {
          part.staticElements *= type.getDimSize(dimension);
          continue;
        }
        if (part.dynamicDimension >= 0)
          return op.emitOpError("HIP lowering takes one varying extent");
        part.dynamicDimension = dimension;
      }
      if (!spans.empty() && spans.back().dynamicDimension >= 0)
        return op.emitOpError("HIP lowering takes a varying extent in the "
                              "last part only");
      next += part.staticElements;
      spans.push_back(part);
    }
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    const int64_t stateWidth = storageType.getDimSize(3);
    auto flatType =
        RankedTensorType::get({storageType.getNumElements()}, element);
    const SmallVector<ReassociationIndices> all{{0, 1, 2, 3}},
        triple{{0, 1, 2}}, fold{{0, 1}, {2}, {3}};
    // The result at the public state type, as SET_ROWS keeps it: a state
    // updated in place is not copied onto itself. A state another store made
    // first (llama.cpp's two stores into one cache) is written in place.
    Value written = op.getStorage();
    const bool storedBefore = [&] {
      Value state = written;
      while (Operation *producer = state.getDefiningOp()) {
        if (!isa<ggml::ReshapeOp, tensor::ExpandShapeOp,
                 tensor::CollapseShapeOp, tensor::ReshapeOp>(producer))
          return true;
        state = producer->getOperand(0);
      }
      return false;
    }();
    Value into = bufferization::AllocTensorOp::create(
        rewriter, loc, storageType, ValueRange{});
    for (const Part &part : spans) {
      // Rows as wide as the state's that tile the part: the state's own when
      // the part is whole rows.
      const int64_t width =
          std::gcd(std::gcd(stateWidth, part.first), part.staticElements);
      const int64_t capacity = storageType.getNumElements() / width;
      const int64_t first = part.first / width;
      const int64_t staticRows = part.dynamicDimension < 0
                                     ? part.staticElements / width
                                     : ShapedType::kDynamic;
      if (part.dynamicDimension < 0 && first + staticRows > capacity)
        return op.emitOpError("writes rows past the state");
      Value rows;
      if (part.dynamicDimension >= 0) {
        // extent * static elements / width rows.
        Value extent = tensor::DimOp::create(rewriter, loc, part.value,
                                             part.dynamicDimension);
        Value elements = arith::MulIOp::create(
            rewriter, loc, extent,
            arith::ConstantIndexOp::create(rewriter, loc, part.staticElements));
        rows = arith::DivUIOp::create(
            rewriter, loc, elements,
            arith::ConstantIndexOp::create(rewriter, loc, width));
      }
      // The part as [1, rows, width], the state as [1, capacity, width]: the
      // block written along the rows.
      auto partType = cast<RankedTensorType>(part.value.getType());
      SmallVector<ReassociationIndices> flatten(1);
      for (int64_t dimension : llvm::seq<int64_t>(partType.getRank()))
        flatten.front().push_back(dimension);
      Value updates = tensor::CollapseShapeOp::create(
          rewriter, loc,
          RankedTensorType::get({part.dynamicDimension < 0
                                     ? part.staticElements
                                     : ShapedType::kDynamic},
                                element),
          part.value, flatten);
      updates = tensor::ExpandShapeOp::create(
          rewriter, loc, RankedTensorType::get({1, staticRows, width}, element),
          updates, triple,
          SmallVector<OpFoldResult>{
              rewriter.getIndexAttr(1),
              rows ? OpFoldResult(rows)
                   : OpFoldResult(rewriter.getIndexAttr(staticRows)),
              rewriter.getIndexAttr(width)});
      // The first row, unless it is the state's first.
      Value offsets;
      if (first != 0 && written == op.getStorage() && !storedBefore) {
        auto offsetsType = RankedTensorType::get({1}, rewriter.getI64Type());
        offsets = hip::ConstantOp::create(
            rewriter, loc, offsetsType,
            DenseElementsAttr::get(offsetsType, ArrayRef<int64_t>{first}));
      }
      // The state as the rows of `width` - its own rows, or narrower ones of
      // its elements in order - and back.
      auto stateType = RankedTensorType::get({1, capacity, width}, element);
      const bool ownRows = width == stateWidth;
      const auto asRows = [&](Value value) -> Value {
        if (ownRows)
          return tensor::CollapseShapeOp::create(rewriter, loc, stateType,
                                                 value, fold);
        Value flat = tensor::CollapseShapeOp::create(rewriter, loc, flatType,
                                                     value, all);
        return tensor::ExpandShapeOp::create(rewriter, loc, stateType, flat,
                                             triple);
      };
      // The first part written over the state into the result; the others
      // into the result as it is, where they go.
      Value block;
      if (written == op.getStorage() && !storedBefore) {
        block = hip::TensorScatterOp::create(
                    rewriter, loc, *context, asRows(written), updates, offsets,
                    asRows(into), rewriter.getI64IntegerAttr(1),
                    rewriter.getBoolAttr(false))
                    ->getResult(0);
      } else {
        block = tensor::InsertSliceOp::create(
            rewriter, loc, updates, asRows(written),
            SmallVector<OpFoldResult>{rewriter.getIndexAttr(0),
                                      rewriter.getIndexAttr(first),
                                      rewriter.getIndexAttr(0)},
            tensor::getMixedSizes(rewriter, loc, updates),
            SmallVector<OpFoldResult>(3, rewriter.getIndexAttr(1)));
      }
      if (ownRows) {
        written = tensor::ExpandShapeOp::create(rewriter, loc, storageType,
                                                block, fold);
      } else {
        Value flat = tensor::CollapseShapeOp::create(rewriter, loc, flatType,
                                                     block, triple);
        written = tensor::ExpandShapeOp::create(rewriter, loc, storageType,
                                                flat, all);
      }
    }
    rewriter.replaceOp(op, written);
    return success();
  }
};

struct SetRowsToHip final : OpRewritePattern<ggml::SetRowsOp> {
  using OpRewritePattern::OpRewritePattern;

  /// SET_ROWS into each table of a batch: updates [1, B, R, W] into a
  /// destination [1, B, C, W], the indices [1, 1, 1 or B, R] one vector for
  /// every table or one each (GGML broadcasts them). The tables are one of
  /// B * C rows, each update's row index b * C + its index: hip.set_rows of
  /// B * R rows. (A draft model's logits over its own vocabulary placed in
  /// the target's, rows of one column, a token's vocabulary a table.)
  static LogicalResult lowerBatched(ggml::SetRowsOp op,
                                    PatternRewriter &rewriter, Value context) {
    const Location loc = op.getLoc();
    auto updatesType = cast<RankedTensorType>(op.getUpdates().getType());
    auto indicesType = cast<RankedTensorType>(op.getIndices().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    if (!haveEquivalentGgmlDimensionExtent(op.getUpdates(), 1,
                                           op.getDestination(), 1) ||
        !haveEquivalentGgmlDimensionExtent(op.getUpdates(), 2, op.getIndices(),
                                           3) ||
        !haveEquivalentGgmlDimensionExtent(op.getUpdates(), 3,
                                           op.getDestination(), 3) ||
        (indicesType.getDimSize(2) != 1 &&
         !haveEquivalentGgmlDimensionExtent(op.getIndices(), 2, op.getUpdates(),
                                            1)))
      return op.emitOpError("HIP lowering cannot prove a batch of SET_ROWS "
                            "tables of compatible rows, width and indices");
    const auto extent = [&](Value value, int64_t dimension) -> Value {
      return tensor::DimOp::create(rewriter, loc, value, dimension);
    };
    const auto foldedProduct = [&](Value a, Value b) -> OpFoldResult {
      std::optional<int64_t> x = getConstantIntValue(a);
      std::optional<int64_t> y = getConstantIntValue(b);
      if (x && y)
        return rewriter.getIndexAttr(*x * *y);
      return arith::MulIOp::create(rewriter, loc, a, b).getResult();
    };
    const auto staticProduct = [](int64_t a, int64_t b) {
      return ShapedType::isDynamic(a) || ShapedType::isDynamic(b)
                 ? ShapedType::kDynamic
                 : a * b;
    };
    const int64_t width = resultType.getDimSize(3);
    Value batch = extent(op.getUpdates(), 1);
    Value rows = extent(op.getUpdates(), 2);
    Value capacity = extent(op.getDestination(), 2);
    Value lists = extent(op.getIndices(), 2);
    const OpFoldResult updateRows = foldedProduct(batch, rows);
    const OpFoldResult tableRows = foldedProduct(batch, capacity);
    const int64_t staticTableRows =
        staticProduct(resultType.getDimSize(1), resultType.getDimSize(2));

    auto updatesFlatType = RankedTensorType::get(
        {staticProduct(updatesType.getDimSize(1), updatesType.getDimSize(2)),
         width},
        updatesType.getElementType());
    Value updates =
        reshapeTensor(rewriter, loc, op.getUpdates(), updatesFlatType,
                      {updateRows, rewriter.getIndexAttr(width)});
    auto tablesType = RankedTensorType::get({staticTableRows, width},
                                            resultType.getElementType());
    Value tables = reshapeTensor(rewriter, loc, op.getDestination(), tablesType,
                                 {tableRows, rewriter.getIndexAttr(width)});

    // Each table's first row, b * C, beside each of its indices.
    auto i64 = rewriter.getI64Type();
    const auto scalar = [&](OpFoldResult value) -> Value {
      Value index = getValueOrCreateConstantIndexOp(rewriter, loc, value);
      return tensor::FromElementsOp::create(
          rewriter, loc, RankedTensorType::get({}, i64),
          ValueRange{arith::IndexCastOp::create(rewriter, loc, i64, index)});
    };
    auto firstsType = RankedTensorType::get({resultType.getDimSize(1)}, i64);
    SmallVector<Value> firstsSizes;
    if (firstsType.isDynamicDim(0))
      firstsSizes.push_back(batch);
    Value firsts =
        hip::RangeOp::create(rewriter, loc, TypeRange{firstsType}, context,
                             scalar(rewriter.getIndexAttr(0)),
                             scalar(tableRows), scalar(capacity),
                             tensor::EmptyOp::create(rewriter, loc,
                                                     firstsType.getShape(), i64,
                                                     firstsSizes))
            ->getResult(0);
    auto firstsColumnType =
        RankedTensorType::get({firstsType.getDimSize(0), 1}, i64);
    firsts = reshapeTensor(rewriter, loc, firsts, firstsColumnType,
                           {batch, rewriter.getIndexAttr(1)});
    Value indices = castTensor(rewriter, loc, context, op.getIndices(), i64);
    if (!indices)
      return op.emitOpError("cannot widen the SET_ROWS indices to i64");
    auto listsType = RankedTensorType::get(
        {indicesType.getDimSize(2), indicesType.getDimSize(3)}, i64);
    indices = reshapeTensor(rewriter, loc, indices, listsType, {lists, rows});
    auto placedType = RankedTensorType::get(
        {updatesType.getDimSize(1), updatesType.getDimSize(2)}, i64);
    SmallVector<Value> placedSizes;
    if (placedType.isDynamicDim(0))
      placedSizes.push_back(batch);
    if (placedType.isDynamicDim(1))
      placedSizes.push_back(rows);
    const auto emptyList = [&](Type element) {
      SmallVector<Value> sizes;
      if (listsType.isDynamicDim(0))
        sizes.push_back(lists);
      if (listsType.isDynamicDim(1))
        sizes.push_back(rows);
      return tensor::EmptyOp::create(rewriter, loc, listsType.getShape(),
                                     element, sizes);
    };
    Value negative = hip::LessOp::create(rewriter, loc, context, indices,
                                         scalar(rewriter.getIndexAttr(0)),
                                         emptyList(rewriter.getI1Type()))
                         ->getResult(0);
    Value belowCapacity =
        hip::LessOp::create(rewriter, loc, context, indices, scalar(capacity),
                            emptyList(rewriter.getI1Type()))
            ->getResult(0);
    Value invalid = scalar(tableRows);
    indices = hip::WhereOp::create(rewriter, loc, context, negative, invalid,
                                   indices, emptyList(i64))
                  ->getResult(0);
    indices = hip::WhereOp::create(rewriter, loc, context, belowCapacity,
                                   indices, invalid, emptyList(i64))
                  ->getResult(0);
    Value placed = hip::AddOp::create(rewriter, loc, context, firsts, indices,
                                      tensor::EmptyOp::create(
                                          rewriter, loc, placedType.getShape(),
                                          i64, placedSizes))
                       .getResultTensors()
                       .front();
    placed = reshapeTensor(
        rewriter, loc, placed,
        RankedTensorType::get({updatesFlatType.getDimSize(0)}, i64),
        {updateRows});

    // The result at the public state type, as the unbatched write keeps it.
    SmallVector<Value> dynamicSizes;
    for (int64_t dimension : llvm::seq<int64_t>(resultType.getRank()))
      if (resultType.isDynamicDim(dimension))
        dynamicSizes.push_back(extent(op.getDestination(), dimension));
    Value resultInit = bufferization::AllocTensorOp::create(
        rewriter, loc, resultType, dynamicSizes);
    Value init = reshapeTensor(rewriter, loc, resultInit, tablesType,
                               {tableRows, rewriter.getIndexAttr(width)});
    Value written = hip::SetRowsOp::create(
                        rewriter, loc, TypeRange{tablesType}, context, updates,
                        placed, tables, /*cos=*/Value(), /*sin=*/Value(),
                        /*norm=*/Value(), init, /*interleaved=*/0,
                        /*rope_heads=*/1, /*rotary_dim=*/0,
                        /*epsilon=*/APFloat(0.0f))
                        .getResultTensors()
                        .front();
    SmallVector<OpFoldResult> resultSizes;
    for (int64_t dimension : llvm::seq<int64_t>(resultType.getRank()))
      resultSizes.push_back(
          resultType.isDynamicDim(dimension)
              ? OpFoldResult(extent(op.getDestination(), dimension))
              : OpFoldResult(
                    rewriter.getIndexAttr(resultType.getDimSize(dimension))));
    rewriter.replaceOp(
        op, reshapeTensor(rewriter, loc, written, resultType, resultSizes));
    return success();
  }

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
    if (!indicesType.getElementType().isInteger(64) &&
        !indicesType.getElementType().isInteger(32)) {
      return op.emitOpError(
          "HIP lowering requires i32 or i64 SET_ROWS indices");
    }
    if (!updatesType.getElementType().isF32() ||
        !(destinationType.getElementType().isF16() ||
          destinationType.getElementType().isF32())) {
      return rewriter.notifyMatchFailure(
          op, "requires f32 rows written into an f16 or f32 state");
    }
    // The outermost dimension is one; the next may be a batch of row
    // tables (below). Accepting another non-unit outer dimension here would
    // silently merge independent cache updates.
    if (updatesType.getDimSize(0) != 1 || indicesType.getDimSize(0) != 1 ||
        indicesType.getDimSize(1) != 1 || destinationType.getDimSize(0) != 1) {
      return op.emitOpError(
          "HIP lowering requires updates, indices and destination dimension "
          "0, and indices dimension 1, to be statically equal to one");
    }
    // The capacity may be the session's: the cache's slots then come from
    // the cache itself.
    if (destinationType.isDynamicDim(3) || updatesType.isDynamicDim(3)) {
      return rewriter.notifyMatchFailure(op, "requires a static row width");
    }
    if (updatesType.getDimSize(1) != 1 || indicesType.getDimSize(2) != 1 ||
        destinationType.getDimSize(1) != 1)
      return lowerBatched(op, rewriter, *context);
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

    // Keep the allocation root at the public rank-4 state type. The output
    // allocator recognizes that root directly; allocating rank 2 here and
    // reshaping only after the write would expose the wrong ABI rank.
    SmallVector<Value> dynamicSizes;
    if (ShapedType::isDynamic(capacity))
      dynamicSizes.push_back(cast<Value>(slots));
    Value resultInit = bufferization::AllocTensorOp::create(
        rewriter, op.getLoc(), resultType, dynamicSizes);
    Value init =
        reshapeTensor(rewriter, op.getLoc(), resultInit, destination2Type,
                      {slots, rewriter.getIndexAttr(width)});

    // The rows rounded to the state's type as they are written: a state
    // updated in place (its output donated the input's buffer) is not
    // copied.
    Value written = hip::SetRowsOp::create(
                        rewriter, op.getLoc(), TypeRange{destination2Type},
                        *context, updates2, indices1, destination2,
                        /*cos=*/Value(), /*sin=*/Value(),
                        /*norm=*/Value(), init, /*interleaved=*/0,
                        /*rope_heads=*/1, /*rotary_dim=*/0,
                        /*epsilon=*/APFloat(0.0f))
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

/// An empty tensor of `type` for `op`'s result, each varying extent as the
/// result's layout states it in the request's symbols.
static FailureOr<Value> emptyOfResult(Operation *op, RankedTensorType type,
                                      PatternRewriter &rewriter) {
  SmallVector<Value> sizes;
  if (!type.hasStaticShape()) {
    SymbolValues symbols(op, rewriter);
    for (int64_t dimension : llvm::seq<int64_t>(type.getRank())) {
      if (!type.isDynamicDim(dimension))
        continue;
      std::optional<ggml::ShapeExprView> extent =
          ggml::getShapeExprView(getGgmlDimensionExpression(
              op->getResult(0), dimension, type.getRank()));
      OpFoldResult size = extent && !extent->isConstant()
                              ? symbols.materializeSize(*extent)
                              : OpFoldResult();
      if (!size)
        return failure();
      sizes.push_back(
          getValueOrCreateConstantIndexOp(rewriter, op->getLoc(), size));
    }
  }
  return tensor::EmptyOp::create(rewriter, op->getLoc(), type.getShape(),
                                 type.getElementType(), sizes)
      .getResult();
}

/// GGML's POOL_2D of an image [batch, channels, height, width] (GGML's
/// [width, height, channels, batch]): ONNX's MaxPool or AveragePool,
/// hip.pool. GGML's average divides by the whole window, padding included.
struct Pool2dToHip final : OpRewritePattern<ggml::Pool2dOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::Pool2dOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = cast<RankedTensorType>(op.getInput().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    if (!inputType.getElementType().isF32())
      return op.emitOpError("HIP lowering requires an f32 input");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    FailureOr<Value> init = emptyOfResult(op, resultType, rewriter);
    if (failed(init))
      return op.emitOpError("cannot size the pooled windows");
    const bool maximum = op.getPoolKind() == ggml::PoolKind::Maximum;
    auto pooled = hip::PoolOp::create(
        rewriter, op.getLoc(), TypeRange{resultType}, *context, op.getInput(),
        ValueRange{*init}, rewriter.getI64IntegerAttr(maximum ? 1 : 0),
        rewriter.getI64ArrayAttr({static_cast<int64_t>(op.getKernel1()),
                                  static_cast<int64_t>(op.getKernel0())}),
        rewriter.getI64ArrayAttr({static_cast<int64_t>(op.getStride1()),
                                  static_cast<int64_t>(op.getStride0())}),
        rewriter.getI64ArrayAttr({static_cast<int64_t>(op.getPadding1()),
                                  static_cast<int64_t>(op.getPadding0()),
                                  static_cast<int64_t>(op.getPadding1()),
                                  static_cast<int64_t>(op.getPadding0())}),
        rewriter.getI64ArrayAttr({1, 1}), rewriter.getI64IntegerAttr(0),
        rewriter.getI64IntegerAttr(0), rewriter.getI64IntegerAttr(1),
        rewriter.getI64IntegerAttr(2),
        /*channels_last=*/rewriter.getI64IntegerAttr(0),
        /*qdq_input_scale=*/nullptr,
        /*qdq_input_zp=*/nullptr, /*qdq_output_scale=*/nullptr,
        /*qdq_output_zp=*/nullptr);
    rewriter.replaceOp(op, pooled.getResultTensors());
    return success();
  }
};

/// GGML's bilinear UPSCALE of dimensions zero and one (an image's position
/// embeddings fitted to its patches): ONNX's linear Resize, hip.resize, with
/// GGML's half-pixel or aligned-corner sampling.
struct UpscaleToHip final : OpRewritePattern<ggml::UpscaleOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::UpscaleOp op,
                                PatternRewriter &rewriter) const override {
    constexpr int64_t kBilinear = 1, kAlignCorners = 1 << 8;
    const int64_t mode = op.getMode();
    if ((mode & ~kAlignCorners) != kBilinear)
      return op.emitOpError("HIP lowering takes a bilinear interpolation");
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    for (int64_t dimension : {0, 1})
      if (!haveEquivalentGgmlDimensionExtent(op.getInput(), dimension,
                                             op.getResult(), dimension))
        return op.emitOpError("HIP lowering interpolates GGML dimensions "
                              "zero and one alone");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    FailureOr<Value> init = emptyOfResult(op, resultType, rewriter);
    if (failed(init))
      return op.emitOpError("cannot size the interpolated image");
    // hip.resize's coordinate transformations: 0 half pixel, 2 align corners.
    auto resized = hip::ResizeOp::create(
        rewriter, op.getLoc(), TypeRange{resultType}, *context, op.getInput(),
        ValueRange{}, *init, rewriter.getI64IntegerAttr(1),
        rewriter.getI64IntegerAttr((mode & kAlignCorners) ? 2 : 0),
        rewriter.getI64IntegerAttr(0), /*scales=*/nullptr);
    // The launch is known whatever the extents: batch and channels copied,
    // height and width resized. Planned from the types, an image's extents
    // that vary would not be.
    resized->setAttr("prefix_count", rewriter.getI64IntegerAttr(2));
    resized->setAttr("spatial_rank", rewriter.getI64IntegerAttr(2));
    rewriter.replaceOp(op, resized.getResultTensors());
    return success();
  }
};

/// GGML's 2-D IM2COL of windows that tile the image (a vision encoder's
/// patches: the stride the kernel, no padding or dilation): the image
/// [batch, channels, height, width] read as [batch, channels, output height,
/// kernel height, output width, kernel width], hip.transpose to [batch,
/// output height, output width, channels, kernel height, kernel width] - a
/// window's elements in GGML's order -, rows past the last window left out.
struct Im2colToHip final : OpRewritePattern<ggml::Im2colOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::Im2colOp op,
                                PatternRewriter &rewriter) const override {
    auto kernelType = cast<RankedTensorType>(op.getKernel().getType());
    auto imageType = cast<RankedTensorType>(op.getImage().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    const int64_t kernelHeight = kernelType.getDimSize(2);
    const int64_t kernelWidth = kernelType.getDimSize(3);
    if (!op.getTwoD() || ShapedType::isDynamic(kernelHeight) ||
        ShapedType::isDynamic(kernelWidth) || op.getStride0() != kernelWidth ||
        op.getStride1() != kernelHeight || op.getPadding0() != 0 ||
        op.getPadding1() != 0 || op.getDilation0() != 1 ||
        op.getDilation1() != 1 || imageType.isDynamicDim(1))
      return op.emitOpError("HIP lowering takes a 2-D im2col of windows "
                            "that tile the image");
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    const Location loc = op.getLoc();
    Type element = imageType.getElementType();
    const auto size = [&](Value value, int64_t dimension) -> OpFoldResult {
      auto type = cast<RankedTensorType>(value.getType());
      return type.isDynamicDim(dimension)
                 ? OpFoldResult(
                       tensor::DimOp::create(rewriter, loc, value, dimension)
                           .getResult())
                 : OpFoldResult(
                       rewriter.getIndexAttr(type.getDimSize(dimension)));
    };
    const auto windowsOf = [&](int64_t dimension,
                               int64_t kernel) -> OpFoldResult {
      if (!imageType.isDynamicDim(dimension))
        return rewriter.getIndexAttr(imageType.getDimSize(dimension) / kernel);
      Value extent =
          tensor::DimOp::create(rewriter, loc, op.getImage(), dimension);
      return arith::DivUIOp::create(
                 rewriter, loc, extent,
                 arith::ConstantIndexOp::create(rewriter, loc, kernel))
          .getResult();
    };
    const auto staticWindows = [&](int64_t dimension, int64_t kernel) {
      return imageType.isDynamicDim(dimension)
                 ? ShapedType::kDynamic
                 : imageType.getDimSize(dimension) / kernel;
    };
    const OpFoldResult batch = size(op.getImage(), 0);
    const OpFoldResult channels = size(op.getImage(), 1);
    const OpFoldResult rows = windowsOf(2, kernelHeight);
    const OpFoldResult columns = windowsOf(3, kernelWidth);
    const int64_t staticRows = staticWindows(2, kernelHeight);
    const int64_t staticColumns = staticWindows(3, kernelWidth);
    const auto times = [&](OpFoldResult windows, int64_t kernel) {
      if (std::optional<int64_t> count = getConstantIntValue(windows))
        return OpFoldResult(rewriter.getIndexAttr(*count * kernel));
      return OpFoldResult(
          arith::MulIOp::create(
              rewriter, loc,
              getValueOrCreateConstantIndexOp(rewriter, loc, windows),
              arith::ConstantIndexOp::create(rewriter, loc, kernel))
              .getResult());
    };
    // The rows and columns the windows cover.
    auto coveredType = RankedTensorType::get(
        {imageType.getDimSize(0), imageType.getDimSize(1),
         ShapedType::isDynamic(staticRows) ? ShapedType::kDynamic
                                           : staticRows * kernelHeight,
         ShapedType::isDynamic(staticColumns) ? ShapedType::kDynamic
                                              : staticColumns * kernelWidth},
        element);
    Value covered = tensor::ExtractSliceOp::create(
        rewriter, loc, coveredType, op.getImage(),
        SmallVector<OpFoldResult>(4, rewriter.getIndexAttr(0)),
        SmallVector<OpFoldResult>{batch, channels, times(rows, kernelHeight),
                                  times(columns, kernelWidth)},
        SmallVector<OpFoldResult>(4, rewriter.getIndexAttr(1)));
    auto blocksType = RankedTensorType::get(
        {imageType.getDimSize(0), imageType.getDimSize(1), staticRows,
         kernelHeight, staticColumns, kernelWidth},
        element);
    Value blocks = tensor::ExpandShapeOp::create(
        rewriter, loc, blocksType, covered,
        SmallVector<ReassociationIndices>{{0}, {1}, {2, 3}, {4, 5}},
        SmallVector<OpFoldResult>{batch, channels, rows,
                                  rewriter.getIndexAttr(kernelHeight), columns,
                                  rewriter.getIndexAttr(kernelWidth)});
    auto windowsType = RankedTensorType::get(
        {imageType.getDimSize(0), staticRows, staticColumns,
         imageType.getDimSize(1), kernelHeight, kernelWidth},
        element);
    SmallVector<Value> dynamicSizes;
    for (auto [dimension, extent] : llvm::enumerate(
             SmallVector<OpFoldResult>{batch, rows, columns, channels,
                                       rewriter.getIndexAttr(kernelHeight),
                                       rewriter.getIndexAttr(kernelWidth)}))
      if (windowsType.isDynamicDim(dimension))
        dynamicSizes.push_back(
            getValueOrCreateConstantIndexOp(rewriter, loc, extent));
    Value windowsInit = tensor::EmptyOp::create(
        rewriter, loc, windowsType.getShape(), element, dynamicSizes);
    Value windows =
        hip::TransposeOp::create(rewriter, loc, TypeRange{windowsType},
                                 *context, blocks, windowsInit,
                                 rewriter.getI64ArrayAttr({0, 2, 4, 1, 3, 5}))
            .getResultTensors()
            .front();
    auto collapsedType = RankedTensorType::get(resultType.getShape(), element);
    Value collapsed = tensor::CollapseShapeOp::create(
        rewriter, loc, collapsedType, windows,
        SmallVector<ReassociationIndices>{{0}, {1}, {2}, {3, 4, 5}});
    Value result = castTensor(rewriter, loc, *context, collapsed,
                              resultType.getElementType());
    if (!result)
      return failure();
    rewriter.replaceOp(op, result);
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

/// Whether `rotation` is GGML's vision RoPE: a head of twice `dimensions`,
/// each pair of it turned by the row position (its first section) or the
/// column position (its second), counting powers from each section's start.
static bool isVisionRotation(ggml::RopeOp rotation) {
  return rotation.getMode() == ggml::RopeMode::Vision;
}

static FailureOr<RotationConstants> rotationConstants(ggml::RopeOp rotation) {
  const int64_t dimensions = rotation.getDimensions();
  const bool vision = isVisionRotation(rotation);
  const int64_t pairs = vision ? dimensions : dimensions / 2;
  const float base = rotation.getFrequencyBase().convertToFloat();
  RotationConstants constants;
  constants.amplitude = rotation.getAttentionFactor().convertToFloat();

  const float thetaScale =
      std::pow(base, -2.0f / static_cast<float>(dimensions));
  const int64_t firstSection =
      vision && rotation.getSectionsAttr()
          ? cast<IntegerAttr>(rotation.getSectionsAttr()[0]).getInt()
          : pairs;
  for (int64_t pair = 0; pair < pairs; ++pair)
    constants.powers.push_back(std::pow(
        thetaScale,
        static_cast<float>(pair < firstSection ? pair : pair - firstSection)));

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
  // One f32 a rotary pair - or more, one a pair of the whole head, of which a
  // rotation of only its first dimensions reads the first (ggml's rope reads
  // freq_factors[i0 / 2] for i0 below n_dims).
  auto type = dyn_cast<RankedTensorType>(given.getType());
  if (!type || !type.hasStaticShape() || !type.getElementType().isF32() ||
      type.getNumElements() != type.getShape().back() ||
      type.getNumElements() < pairs)
    return rotation.emitOpError(
        "frequency factors are not one f32 a rotary pair");
  constants.frequencyFactors = given;
  return constants;
}

/// Attributes tagging the ops that make a rotation's cosines and sines with
/// the rotation's key (rotationAnglesKey).
constexpr StringLiteral kRopeCosinesAttr = "ggml.rope_cosines";
constexpr StringLiteral kRopeSinesAttr = "ggml.rope_sines";

/// What a rotation's cosines and sines depend on: its positions, its
/// frequency factors and its parameters (its attributes but GGML's own).
static std::string rotationAnglesKey(ggml::RopeOp op) {
  std::string key;
  llvm::raw_string_ostream stream(key);
  stream << op.getPositions().getAsOpaquePointer() << '|'
         << (op.getFrequencyFactors()
                 ? op.getFrequencyFactors().getAsOpaquePointer()
                 : nullptr);
  for (NamedAttribute attribute : op->getAttrs()) {
    if (attribute.getName().getValue().starts_with("ggml."))
      continue;
    stream << '|' << attribute.getName().getValue() << '=';
    attribute.getValue().print(stream);
  }
  return key;
}

/// The cosines and sines an earlier rotation of the same key made, where they
/// dominate `op`: rotations by the same positions and parameters share them,
/// made once a step whatever CSE merges later. The conversion goes in order,
/// so the first rotation's dominate the later ones.
static std::optional<std::pair<Value, Value>>
findSharedRotationAngles(ggml::RopeOp op, StringRef key) {
  auto function = op->getParentOfType<func::FuncOp>();
  if (!function)
    return std::nullopt;
  DominanceInfo dominance(function);
  Value cosines, sines;
  function.walk([&](Operation *candidate) {
    const auto tagged = [&](StringRef name) {
      auto tag = candidate->getAttrOfType<StringAttr>(name);
      return tag && tag.getValue() == key &&
             dominance.properlyDominates(candidate, op);
    };
    if (tagged(kRopeCosinesAttr))
      cosines = candidate->getResult(0);
    if (tagged(kRopeSinesAttr))
      sines = candidate->getResult(0);
  });
  if (!cosines || !sines)
    return std::nullopt;
  return std::make_pair(cosines, sines);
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
  // One position a row, or (multi-section RoPE) an f32 one a row and pair.
  const bool pairPositions = positionsType.getRank() == 3 &&
                             positionsType.getElementType().isF32() &&
                             positionsType.getDimSize(2) == pairs;
  if (positionsType.getRank() != 3 ||
      (positionsType.getDimSize(2) != 1 && !pairPositions))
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

  Value rowPositions = pairPositions
                           ? positions
                           : castTensor(rewriter, loc, context, positions,
                                        rewriter.getF32Type());
  if (!rowPositions)
    return failure();
  // theta_base = pos * powf(theta_scale, i); theta_extrap = theta_base / ff.
  Value unscaled = mul(rowPositions, perPair(constants->powers, "powers"));
  if (constants->frequencyFactors) {
    const int64_t given =
        cast<RankedTensorType>(constants->frequencyFactors.getType())
            .getNumElements();
    auto givenType =
        RankedTensorType::get({1, 1, given}, rewriter.getF32Type());
    Value factors =
        reshapeTensor(rewriter, loc, constants->frequencyFactors, givenType,
                      {rewriter.getIndexAttr(1), rewriter.getIndexAttr(1),
                       rewriter.getIndexAttr(given)});
    if (!factors)
      return op.emitOpError("cannot read its frequency factors as one a pair");
    if (given != pairs)
      factors = tensor::ExtractSliceOp::create(
          rewriter, loc,
          RankedTensorType::get({1, 1, pairs}, rewriter.getF32Type()), factors,
          ArrayRef<OpFoldResult>{rewriter.getIndexAttr(0),
                                 rewriter.getIndexAttr(0),
                                 rewriter.getIndexAttr(0)},
          ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1),
                                 rewriter.getIndexAttr(1),
                                 rewriter.getIndexAttr(pairs)},
          ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1),
                                 rewriter.getIndexAttr(1),
                                 rewriter.getIndexAttr(1)});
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
/// The head dimensions of `value` [B, S, H, D] in the order `order` names
/// them (hip.gather along D).
static Value permuteHeadDimensions(PatternRewriter &rewriter, Location loc,
                                   Value context, Value value,
                                   ArrayRef<int32_t> order) {
  auto orderType = RankedTensorType::get({static_cast<int64_t>(order.size())},
                                         rewriter.getI32Type());
  Value indices = hip::ConstantOp::create(
      rewriter, loc, orderType, DenseElementsAttr::get(orderType, order));
  Value init = createGgmlEmptyTensor(
      rewriter, loc, cast<RankedTensorType>(value.getType()), value);
  if (!init)
    return {};
  return hip::GatherOp::create(rewriter, loc, context, value, indices, init,
                               rewriter.getI64IntegerAttr(3))
      .getResultTensors()
      .front();
}

static FailureOr<Value> rotateRows(PatternRewriter &rewriter, ggml::RopeOp op,
                                   Value context, Value cosine, Value sine,
                                   bool interleaved) {
  const Location loc = op.getLoc();
  auto inputType = cast<RankedTensorType>(op.getInput().getType());
  auto resultType = cast<RankedTensorType>(op.getResult().getType());
  // A rotation of the head dimensions from n_offs on (a 2-D rotation's
  // second axis): those first, rotated as hip.rope rotates a head's first
  // dimensions, then put back.
  const int64_t offset = op.getNOffs();
  const int64_t headDimensions = inputType.getDimSize(3);
  SmallVector<int32_t> order, inverse(headDimensions);
  if (offset != 0) {
    for (int64_t d : llvm::seq<int64_t>(offset, offset + op.getDimensions()))
      order.push_back(static_cast<int32_t>(d));
    for (int64_t d : llvm::seq<int64_t>(0, headDimensions))
      if (d < offset || d >= offset + op.getDimensions())
        order.push_back(static_cast<int32_t>(d));
    for (auto [place, d] : llvm::enumerate(order))
      inverse[d] = static_cast<int32_t>(place);
  }
  Value input = op.getInput();
  if (offset != 0) {
    input = permuteHeadDimensions(rewriter, loc, context, input, order);
    if (!input)
      return failure();
  }
  int64_t hiddenSize = 0;
  if (llvm::MulOverflow(inputType.getDimSize(2), inputType.getDimSize(3),
                        hiddenSize))
    return rewriter.notifyMatchFailure(op, "RoPE hidden size overflow");
  // GGML presents RoPE input in contiguous [B, S, H, D] order. hip.rope's
  // rank-3 form interprets the identical storage as [B, S, H*D], so flatten
  // the two static inner dimensions instead of materializing BNSH before
  // RoPE and transposing it back afterwards.
  Value tokens = tensor::DimOp::create(rewriter, loc, input, 1);
  auto bshType = RankedTensorType::get(
      {inputType.getDimSize(0), inputType.getDimSize(1), hiddenSize},
      inputType.getElementType());
  Value bsh =
      reshapeTensor(rewriter, loc, input, bshType,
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
      rewriter.getI64IntegerAttr(isVisionRotation(op) ? 2 * op.getDimensions()
                                                      : op.getDimensions()));
  Value restored = reshapeTensor(
      rewriter, loc, rope.getResultTensors().front(), resultType,
      {rewriter.getIndexAttr(resultType.getDimSize(0)), OpFoldResult(tokens),
       rewriter.getIndexAttr(resultType.getDimSize(2)),
       rewriter.getIndexAttr(resultType.getDimSize(3))});
  if (!restored || restored.getType() != resultType)
    return rewriter.notifyMatchFailure(op, "cannot restore GGML RoPE layout");
  if (offset != 0) {
    restored = permuteHeadDimensions(rewriter, loc, context, restored, inverse);
    if (!restored)
      return failure();
  }
  return restored;
}

/// Multi-section RoPE's positions, [1, rows, pairs] f32: GGML's positions
/// hold four rows of the step's, one a section (time, height, width, extra),
/// and each rotary pair turns by its section's - by the pair's place in the
/// sections, interleaved (IMROPE) or one section after another (MROPE).
static FailureOr<Value> sectionPositions(PatternRewriter &rewriter,
                                         ggml::RopeOp op, Value context,
                                         RankedTensorType positionsType) {
  const Location loc = op.getLoc();
  ArrayAttr sectionsAttr = op.getSectionsAttr();
  if (!sectionsAttr || sectionsAttr.size() != 4 ||
      !positionsType.getElementType().isInteger(32))
    return op.emitOpError("multi-section RoPE takes four sections and i32 "
                          "positions");
  int64_t sections[4];
  int64_t sectionDims = 0;
  for (int i : llvm::seq<int>(4)) {
    sections[i] = cast<IntegerAttr>(sectionsAttr[i]).getInt();
    sectionDims += sections[i];
  }
  const bool vision = isVisionRotation(op);
  const int64_t pairs = vision ? op.getDimensions() : op.getDimensions() / 2;
  // Vision RoPE's sections are its first two (the row's and the column's).
  if (vision)
    sectionDims = sections[0] + sections[1];
  if (sectionDims <= 0 || pairs <= 0)
    return op.emitOpError("multi-section RoPE takes rotary sections");
  const bool interleaved = op.getMode() == ggml::RopeMode::Imrope;
  // ggml's rope_multi: the section of each rotary pair.
  SmallVector<SmallVector<float>> masks(4, SmallVector<float>(pairs, 0.0f));
  for (int64_t pair : llvm::seq<int64_t>(pairs)) {
    const int64_t sector = pair % sectionDims;
    int section = 3;
    if (interleaved) {
      if (sector % 3 == 1 && sector < 3 * sections[1])
        section = 1;
      else if (sector % 3 == 2 && sector < 3 * sections[2])
        section = 2;
      else if (sector % 3 == 0 && sector < 3 * sections[0])
        section = 0;
    } else if (sector < sections[0]) {
      section = 0;
    } else if (sector < sections[0] + sections[1]) {
      section = 1;
    } else if (!vision && sector < sections[0] + sections[1] + sections[2]) {
      section = 2;
    } else if (vision) {
      continue;
    }
    masks[section][pair] = 1.0f;
  }
  auto inputType = cast<RankedTensorType>(op.getInput().getType());
  const int64_t rows = inputType.getDimSize(1);
  const OpFoldResult tokens =
      ShapedType::isDynamic(rows)
          ? OpFoldResult(tensor::DimOp::create(rewriter, loc, op.getInput(), 1)
                             .getResult())
          : OpFoldResult(rewriter.getIndexAttr(rows));
  Value sectioned =
      reshapeTensor(rewriter, loc, op.getPositions(),
                    RankedTensorType::get({4, rows}, rewriter.getI32Type()),
                    {rewriter.getIndexAttr(4), tokens});
  if (!sectioned)
    return op.emitOpError("cannot read its positions as four sections");
  auto rowType = RankedTensorType::get({1, rows, pairs}, rewriter.getF32Type());
  SmallVector<Value> dynamicRows;
  if (rowType.isDynamicDim(1))
    dynamicRows.push_back(cast<Value>(tokens));
  Value total;
  for (int section : llvm::seq<int>(4)) {
    if (llvm::all_of(masks[section], [](float m) { return m == 0.0f; }))
      continue;
    Value slice = tensor::ExtractSliceOp::create(
        rewriter, loc, RankedTensorType::get({rows}, rewriter.getI32Type()),
        sectioned,
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(section),
                                  rewriter.getIndexAttr(0)},
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(1), tokens},
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(1),
                                  rewriter.getIndexAttr(1)});
    Value column = tensor::ExpandShapeOp::create(
        rewriter, loc,
        RankedTensorType::get({1, rows, 1}, rewriter.getI32Type()), slice,
        SmallVector<ReassociationIndices>{{0, 1, 2}},
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(1), tokens,
                                  rewriter.getIndexAttr(1)});
    Value positions =
        castTensor(rewriter, loc, context, column, rewriter.getF32Type());
    if (!positions)
      return failure();
    auto maskType = RankedTensorType::get({1, 1, pairs}, rewriter.getF32Type());
    Value mask = hip::ConstantOp::create(
        rewriter, loc, maskType,
        DenseElementsAttr::get(maskType, ArrayRef<float>(masks[section])));
    Value init = tensor::EmptyOp::create(rewriter, loc, rowType.getShape(),
                                         rewriter.getF32Type(), dynamicRows);
    Value masked =
        hip::MulOp::create(rewriter, loc, context, positions, mask, init)
            .getResultTensors()
            .front();
    if (!total) {
      total = masked;
      continue;
    }
    Value sumInit = tensor::EmptyOp::create(rewriter, loc, rowType.getShape(),
                                            rewriter.getF32Type(), dynamicRows);
    total = hip::AddOp::create(rewriter, loc, context, total, masked, sumInit)
                .getResultTensors()
                .front();
  }
  return total;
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
    const bool multiSection = op.getMode() == ggml::RopeMode::Mrope ||
                              op.getMode() == ggml::RopeMode::Imrope ||
                              op.getMode() == ggml::RopeMode::Vision;
    if ((op.getMode() != ggml::RopeMode::Normal &&
         op.getMode() != ggml::RopeMode::Neox && !multiSection) ||
        op.getNPast() != 0 || op.getLegacyContext() != 0 || op.getNOffs() < 0 ||
        op.getNOffs() % 2 != 0 || (op.getNOffs() != 0 && multiSection) ||
        hasSections != multiSection || !std::isfinite(extension) ||
        (isVisionRotation(op) && extension != 0.0f) ||
        (extension != 0.0f &&
         (!(frequencyScale > 0.0f) || op.getOriginalContext() <= 0))) {
      return rewriter.notifyMatchFailure(
          op, "supports only normal, NEOX and multi-section GGML RoPE, with "
              "truncated YaRN");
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
    if (op.getNOffs() + op.getDimensions() > inputType.getDimSize(3))
      return op.emitOpError("rotates head dimensions past the head");
    if (!positionsType.getElementType().isInteger(32)) {
      return op.emitOpError(
          "HIP lowering requires i32 GGML RoPE position indices");
    }
    if (!multiSection && !op->hasAttr("ggml.positions_cover_rows") &&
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

    const std::string key = rotationAnglesKey(op);
    if (std::optional<std::pair<Value, Value>> shared =
            findSharedRotationAngles(op, key)) {
      FailureOr<Value> rotated =
          rotateRows(rewriter, op, *context, shared->first, shared->second,
                     /*interleaved=*/op.getMode() == ggml::RopeMode::Normal);
      if (failed(rotated))
        return failure();
      rewriter.replaceOp(op, *rotated);
      return success();
    }

    // One position a row. Every extent below comes from the positions alone.
    Value positions;
    if (multiSection) {
      FailureOr<Value> sectioned =
          sectionPositions(rewriter, op, *context, positionsType);
      if (failed(sectioned))
        return failure();
      positions = *sectioned;
    } else {
      Value tokens =
          tensor::DimOp::create(rewriter, op.getLoc(), op.getPositions(), 3);
      positions = reshapeTensor(
          rewriter, op.getLoc(), op.getPositions(),
          RankedTensorType::get({1, positionsType.getDimSize(3), 1},
                                positionsType.getElementType()),
          {rewriter.getIndexAttr(1), OpFoldResult(tokens),
           rewriter.getIndexAttr(1)});
    }
    FailureOr<std::pair<Value, Value>> angles =
        rotationAngles(rewriter, op, *context, positions);
    if (failed(angles))
      return failure();
    if (Operation *producer = angles->first.getDefiningOp())
      producer->setAttr(kRopeCosinesAttr, rewriter.getStringAttr(key));
    if (Operation *producer = angles->second.getDefiningOp())
      producer->setAttr(kRopeSinesAttr, rewriter.getStringAttr(key));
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

void populateGgmlStoreFoldingPatterns(RewritePatternSet &patterns) {
  patterns.add<FoldWholeStateStore>(patterns.getContext());
}

void populateGgmlComputeConversionPatterns(RewritePatternSet &patterns) {
  patterns.add<SumRowsToHip, ClampToHip, ScaleToHip, SoftMaxToHip, ArgsortToHip,
               TopKToHip, GluToHip, PadToHip, UnaryToHip, SqrToHip, SqrtToHip,
               LogToHip, Pool1dToHip, Conv2dDwToHip, ContToHip, ArangeToHip,
               FillToHip, SetRowsToHip, StoreToHip, RopeToHip, RepeatToHip,
               Pool2dToHip, UpscaleToHip, Im2colToHip>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
