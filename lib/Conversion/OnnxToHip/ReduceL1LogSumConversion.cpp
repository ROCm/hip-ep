/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- ReduceL1LogSumConversion.cpp - ReduceL1 / LogSum / LogSumExp -------===//
//
// Three ONNX reductions are rewritten to ops that already have HIP
// converters. ReduceL1 and ReduceLogSum become their ONNX function bodies:
//
//   onnx.ReduceL1(%x, %axes)      ->  onnx.ReduceSum(onnx.Abs(%x), %axes)
//   onnx.ReduceLogSum(%x, %axes)  ->  onnx.Log(onnx.ReduceSum(%x, %axes))
//
// The function body of ReduceLogSumExp exponentiates in f64 so that exp(x)
// does not overflow. There is no f64 path here, so the largest element is
// subtracted first, which keeps every exponential in (0, 1] and the sum at 1
// or above in any float type. (The sum is at most the number of elements of
// a slice, which f16 cannot hold from 65520 on: f16 slices that long, or of
// unknown length, are summed in f32 and the logarithm is cast back.)
//
//   %m = onnx.Clip(onnx.ReduceMax(%x, %axes) {keepdims = 1}, lowest, largest)
//   %s = onnx.ReduceSum(onnx.Exp(onnx.Sub(%x, %m)), %axes)
//   %y = onnx.Add(onnx.Log(%s), %m)    // %m without the kept axes when
//                                      // keepdims = 0
//
// The axes operand and the reduce attributes pass through unchanged to every
// reduction created, so the ReduceSum / ReduceMax converters own the reduced
// axes, the destination shape and the attributes they do not support.
//
// Like ReduceSumSquare, these live in the convert-onnx-to-hip pre-lowering
// loop: the main compute-op driver is single-shot and would leave the freshly
// created onnx.* ops unconverted.
//
//===----------------------------------------------------------------------===//

#include "ReduceConversionUtils.h"

namespace mlir {
namespace hip {

namespace {

mlir::Value createUnary(mlir::PatternRewriter &rewriter, mlir::Location loc,
                        llvm::StringRef name, mlir::Value operand) {
  mlir::OperationState state(loc, name);
  state.addOperands(operand);
  state.addTypes(operand.getType());
  return rewriter.create(state)->getResult(0);
}

mlir::Value createBinary(mlir::PatternRewriter &rewriter, mlir::Location loc,
                         llvm::StringRef name, mlir::Value lhs, mlir::Value rhs,
                         mlir::Type resultType) {
  mlir::OperationState state(loc, name);
  state.addOperands({lhs, rhs});
  state.addTypes(resultType);
  return rewriter.create(state)->getResult(0);
}

/// onnx.`name`(`data`, axes of `op`) with the attributes of `op`. `keepdims`,
/// when given, replaces the attribute of `op`.
mlir::Value createReduction(mlir::PatternRewriter &rewriter,
                            mlir::Operation *op, llvm::StringRef name,
                            mlir::Value data, mlir::Type resultType,
                            std::optional<int64_t> keepdims = std::nullopt) {
  mlir::OperationState state(op->getLoc(), name);
  state.addOperands(data);
  if (op->getNumOperands() == 2)
    state.addOperands(op->getOperand(1));
  for (mlir::NamedAttribute attr : op->getAttrs())
    if (!keepdims || attr.getName().getValue() != "keepdims")
      state.addAttribute(attr.getName(), attr.getValue());
  if (keepdims) {
    auto si64 = mlir::IntegerType::get(rewriter.getContext(), 64,
                                       mlir::IntegerType::Signed);
    state.addAttribute("keepdims", rewriter.getIntegerAttr(si64, *keepdims));
  }
  state.addTypes(resultType);
  return rewriter.create(state)->getResult(0);
}

/// onnx.Clip of `value` to the finite range of its float element type.
mlir::Value clipToFinite(mlir::PatternRewriter &rewriter, mlir::Location loc,
                         mlir::Value value) {
  auto type = mlir::cast<mlir::RankedTensorType>(value.getType());
  auto floatType = mlir::cast<mlir::FloatType>(type.getElementType());
  auto scalarType = mlir::RankedTensorType::get({}, floatType);
  auto bound = [&](bool negative) {
    mlir::OperationState state(loc, "onnx.Constant");
    state.addTypes(scalarType);
    state.addAttribute(
        "value", mlir::DenseElementsAttr::get(
                     scalarType, llvm::APFloat::getLargest(
                                     floatType.getFloatSemantics(), negative)));
    return rewriter.create(state)->getResult(0);
  };
  mlir::OperationState state(loc, "onnx.Clip");
  state.addOperands({value, bound(/*negative=*/true), bound(false)});
  state.addTypes(type);
  return rewriter.create(state)->getResult(0);
}

bool hasReductionArity(mlir::Operation *op) {
  return op->getNumOperands() >= 1 && op->getNumOperands() <= 2 &&
         op->getNumResults() == 1;
}

struct ReduceL1Decompose : public mlir::RewritePattern {
  ReduceL1Decompose(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.ReduceL1", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (!hasReductionArity(op))
      return rewriter.notifyMatchFailure(op, "reduce_l1.arity");
    mlir::Value magnitude =
        createUnary(rewriter, op->getLoc(), "onnx.Abs", op->getOperand(0));
    rewriter.replaceOp(op,
                       createReduction(rewriter, op, "onnx.ReduceSum",
                                       magnitude, op->getResult(0).getType()));
    return mlir::success();
  }
};

struct ReduceLogSumDecompose : public mlir::RewritePattern {
  ReduceLogSumDecompose(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.ReduceLogSum", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (!hasReductionArity(op))
      return rewriter.notifyMatchFailure(op, "reduce_log_sum.arity");
    mlir::Value sum =
        createReduction(rewriter, op, "onnx.ReduceSum", op->getOperand(0),
                        op->getResult(0).getType());
    rewriter.replaceOp(op,
                       createUnary(rewriter, op->getLoc(), "onnx.Log", sum));
    return mlir::success();
  }
};

struct ReduceLogSumExpDecompose : public mlir::RewritePattern {
  ReduceLogSumExpDecompose(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.ReduceLogSumExp", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (!hasReductionArity(op))
      return rewriter.notifyMatchFailure(op, "reduce_log_sum_exp.arity");
    mlir::Value x = op->getOperand(0);
    auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!inputType || !resultType ||
        !mlir::isa<mlir::FloatType>(inputType.getElementType()))
      return rewriter.notifyMatchFailure(op, "reduce_log_sum_exp.type");

    int64_t keepdims = 1;
    if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("keepdims"))
      keepdims = attr.getSInt();
    int64_t noopWithEmptyAxes = 0;
    if (auto attr =
            op->getAttrOfType<mlir::IntegerAttr>("noop_with_empty_axes"))
      noopWithEmptyAxes = attr.getSInt();

    // The maximum is subtracted from every element, so it keeps the reduced
    // axes. With keepdims that is the result type; without, it follows from
    // the axes, which then have to be known here.
    mlir::RankedTensorType keptType = resultType;
    if (!keepdims) {
      llvm::SmallVector<int64_t> axes;
      int64_t rank = inputType.getRank();
      if (op->getNumOperands() == 2) {
        mlir::DenseI64ArrayAttr reduced = getConstantReducedAxesAttr(
            rewriter, x, op->getOperand(1), noopWithEmptyAxes);
        if (!reduced)
          return rewriter.notifyMatchFailure(
              op, "reduce_log_sum_exp.runtime_axes_without_keepdims");
        llvm::append_range(axes, reduced.asArrayRef());
      } else if (auto attr = op->getAttrOfType<mlir::ArrayAttr>("axes")) {
        for (mlir::Attribute a : attr) {
          int64_t axis = mlir::cast<mlir::IntegerAttr>(a).getSInt();
          if (axis < 0)
            axis += rank;
          if (axis < 0 || axis >= rank)
            return rewriter.notifyMatchFailure(op,
                                               "reduce_log_sum_exp.axis_range");
          axes.push_back(axis);
        }
      } else if (!noopWithEmptyAxes) {
        llvm::append_range(axes, llvm::seq<int64_t>(0, rank));
      }
      llvm::sort(axes);
      axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
      keptType = reducedType(inputType, axes, /*keepdims=*/1);
    }

    mlir::Location loc = op->getLoc();
    mlir::Value keptMaximum = createReduction(rewriter, op, "onnx.ReduceMax", x,
                                              keptType, /*keepdims=*/1);
    // An infinite maximum would turn x - max into inf - inf. Clipped to the
    // finite range it still does its job: a slice of -inf gives exp(-inf) = 0
    // everywhere, log(0) = -inf and -inf + lowest = -inf; a slice with a
    // +inf gives exp(+inf) and so +inf. A NaN passes through the clip.
    keptMaximum = clipToFinite(rewriter, loc, keptMaximum);
    mlir::Value shifted =
        createBinary(rewriter, loc, "onnx.Sub", x, keptMaximum, inputType);
    mlir::Value exponentials = createUnary(rewriter, loc, "onnx.Exp", shifted);
    // The sum of n terms of at most 1 is at most n. f16 holds that with room
    // to spare up to this many elements per slice; a longer slice, or one of
    // unknown length, is summed in f32 and the logarithm cast back.
    constexpr int64_t kLongestF16Slice = 32768;
    bool widen = inputType.getElementType().isF16() &&
                 (!inputType.hasStaticShape() || !resultType.hasStaticShape() ||
                  inputType.getNumElements() /
                          std::max<int64_t>(resultType.getNumElements(), 1) >
                      kLongestF16Slice);
    mlir::Value logSum;
    if (widen) {
      mlir::Type f32 = rewriter.getF32Type();
      auto cast = [&](mlir::Value value, mlir::Type elementType) {
        mlir::OperationState state(loc, "onnx.Cast");
        state.addOperands(value);
        state.addTypes(mlir::cast<mlir::RankedTensorType>(value.getType())
                           .clone(elementType));
        return rewriter.create(state)->getResult(0);
      };
      mlir::Value sum =
          createReduction(rewriter, op, "onnx.ReduceSum",
                          cast(exponentials, f32), resultType.clone(f32));
      logSum = cast(createUnary(rewriter, loc, "onnx.Log", sum),
                    resultType.getElementType());
    } else {
      mlir::Value sum = createReduction(rewriter, op, "onnx.ReduceSum",
                                        exponentials, resultType);
      logSum = createUnary(rewriter, loc, "onnx.Log", sum);
    }
    mlir::Value maximum =
        keepdims ? keptMaximum
                 : clipToFinite(rewriter, loc,
                                createReduction(rewriter, op, "onnx.ReduceMax",
                                                x, resultType));
    rewriter.replaceOp(op, createBinary(rewriter, loc, "onnx.Add", logSum,
                                        maximum, resultType));
    return mlir::success();
  }
};

} // namespace

void populateReduceL1LogSumConversionPatterns(RewritePatternSet &patterns,
                                              MLIRContext *ctx) {
  patterns
      .add<ReduceL1Decompose, ReduceLogSumDecompose, ReduceLogSumExpDecompose>(
          ctx);
}

} // namespace hip
} // namespace mlir
