/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- LogSoftmaxConversion.cpp - onnx.LogSoftmax -------------------------===//
//
// `onnx.LogSoftmax` over the last axis in f16, bf16 or f32 becomes
// `hip.miopen.softmax {log_output = true}`: the softmax kernels compute
// x - max - log(sum(exp(x - max))) in fp32 in one pass over the row. Another
// float type is rewritten to ops that already have HIP converters:
//
//   %m = onnx.ReduceMax(%x, [-1]) {keepdims = 1}
//   %d = onnx.Sub(%x, %m)                    // <= 0, and 0 at the maximum
//   %e = onnx.Exp(%d)                        // in (0, 1]
//   %s = onnx.ReduceSum(%e, [-1]) {keepdims = 1}   // >= 1
//   %l = onnx.Log(%s)                        // >= 0
//   %y = onnx.Sub(%d, %l)
//
// which is x - max - log(sum(exp(x - max))). Log(Softmax(x)) is the same value
// on paper, but a probability that rounds to zero becomes -inf there: in f16
// that is every element more than about 17 below the maximum. Subtracting the
// maximum first keeps every intermediate in range, except the sum of a long
// f16 row: its terms are at most 1, so it is at most the row length, which
// f16 cannot hold from 65520 on. A row that long (or of unknown length) is
// summed in f32:
//
//   %s = onnx.ReduceSum(onnx.Cast(%e) : f32, [-1]) {keepdims = 1}
//   %l = onnx.Cast(onnx.Log(%s)) : f16
//
// Only the last axis is taken, for the reason the Softmax converter gives: a
// normalized `axis` of rank-1 means the same under the opset < 13 rule
// (flatten from `axis`) and the opset >= 13 rule (one axis), and the op does
// not carry its opset. A missing `axis` defaults to 1 before opset 13 and to
// -1 from it, which is the last axis under both only for rank 2.
//
// `onnx.Log(onnx.Softmax(x))` over the last axis, the softmax read by the log
// only, becomes `onnx.LogSoftmax(x)`. It is the same value wherever the
// probability is representable; where it rounds to zero the log of it is
// -inf, and the log softmax gives the finite value instead.
//
// Like LpNormalization, this lives in the convert-onnx-to-hip pre-lowering
// loop: the main compute-op driver is single-shot and would leave the freshly
// created onnx.* ops unconverted.
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

namespace mlir {
namespace hip {

namespace {

// Whether a (Log)Softmax `op` of a rank-`rank` operand normalizes over the
// last axis under both the opset < 13 and the opset >= 13 rule.
bool isLastAxisSoftmax(mlir::Operation *op, int64_t rank) {
  if (auto axisAttr = op->getAttrOfType<mlir::IntegerAttr>("axis")) {
    int64_t axis = axisAttr.getSInt();
    if (axis < 0)
      axis += rank;
    return axis == rank - 1;
  }
  return rank == 2;
}

struct LogSoftmaxDecompose : public mlir::RewritePattern {
  LogSoftmaxDecompose(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.LogSoftmax", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "log_softmax.arity");
    mlir::Value x = op->getOperand(0);
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
    if (!type || type.getRank() < 1 ||
        !mlir::isa<mlir::FloatType>(type.getElementType()) ||
        op->getResult(0).getType() != type)
      return rewriter.notifyMatchFailure(op, "log_softmax.type");
    int64_t rank = type.getRank();
    if (!isLastAxisSoftmax(op, rank))
      return rewriter.notifyMatchFailure(op, "log_softmax.axis_not_last");

    mlir::Location loc = op->getLoc();
    mlir::Type elem = type.getElementType();
    if (elem.isF16() || elem.isBF16() || elem.isF32()) {
      auto ctxOrFailure = getContextArg(op, rewriter);
      if (mlir::failed(ctxOrFailure))
        return rewriter.notifyMatchFailure(op, "missing context argument");
      mlir::Value init = createEmptyTensor(rewriter, loc, type, x);
      rewriter.replaceOp(op, mlir::hip::MiopenSoftmaxOp::create(
                                 rewriter, loc, *ctxOrFailure, x, init,
                                 /*log_output=*/true)
                                 ->getResult(0));
      return mlir::success();
    }

    // The row-wise maximum and sum keep the reduced axis, so they broadcast
    // back onto the rows.
    llvm::SmallVector<int64_t> reducedShape(type.getShape());
    reducedShape.back() = 1;
    auto reducedType =
        mlir::RankedTensorType::get(reducedShape, type.getElementType());
    auto si64 = mlir::IntegerType::get(rewriter.getContext(), 64,
                                       mlir::IntegerType::Signed);

    auto axesType = mlir::RankedTensorType::get({1}, rewriter.getI64Type());
    mlir::OperationState axesState(loc, "onnx.Constant");
    axesState.addTypes(axesType);
    axesState.addAttribute("value",
                           mlir::DenseIntElementsAttr::get(
                               axesType, llvm::ArrayRef<int64_t>{rank - 1}));
    mlir::Value axes = rewriter.create(axesState)->getResult(0);

    auto create = [&](llvm::StringRef name,
                      llvm::ArrayRef<mlir::Value> operands,
                      mlir::Type resultType, bool reduction) {
      mlir::OperationState state(loc, name);
      state.addOperands(operands);
      state.addTypes(resultType);
      if (reduction)
        state.addAttribute("keepdims", rewriter.getIntegerAttr(si64, 1));
      return rewriter.create(state)->getResult(0);
    };
    mlir::Value maximum =
        create("onnx.ReduceMax", {x, axes}, reducedType, /*reduction=*/true);
    mlir::Value shifted = create("onnx.Sub", {x, maximum}, type, false);
    mlir::Value exponentials = create("onnx.Exp", {shifted}, type, false);
    // The sum of n terms of at most 1 is at most n, which f16 holds with
    // room to spare up to this length.
    constexpr int64_t kLongestF16Row = 32768;
    int64_t rowLength = type.getShape().back();
    bool widen =
        type.getElementType().isF16() &&
        (mlir::ShapedType::isDynamic(rowLength) || rowLength > kLongestF16Row);
    mlir::Value logSum;
    if (widen) {
      mlir::Type f32 = rewriter.getF32Type();
      auto wideReducedType = mlir::RankedTensorType::get(reducedShape, f32);
      mlir::Value wide =
          create("onnx.Cast", {exponentials},
                 mlir::RankedTensorType::get(type.getShape(), f32), false);
      mlir::Value sum = create("onnx.ReduceSum", {wide, axes}, wideReducedType,
                               /*reduction=*/true);
      logSum = create("onnx.Cast",
                      {create("onnx.Log", {sum}, wideReducedType, false)},
                      reducedType, false);
    } else {
      mlir::Value sum = create("onnx.ReduceSum", {exponentials, axes},
                               reducedType, /*reduction=*/true);
      logSum = create("onnx.Log", {sum}, reducedType, false);
    }
    rewriter.replaceOp(op, create("onnx.Sub", {shifted, logSum}, type, false));
    return mlir::success();
  }
};

// onnx.Log(onnx.Softmax(x)) -> onnx.LogSoftmax(x), both over the last axis.
struct LogOfSoftmax : public mlir::RewritePattern {
  LogOfSoftmax(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Log", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "log.arity");
    mlir::Operation *softmax = op->getOperand(0).getDefiningOp();
    if (!softmax || softmax->getName().getStringRef() != "onnx.Softmax" ||
        softmax->getNumOperands() != 1 || !softmax->getResult(0).hasOneUse())
      return rewriter.notifyMatchFailure(op, "log.not_of_a_softmax");
    mlir::Value x = softmax->getOperand(0);
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
    if (!type || type.getRank() < 1 || op->getResult(0).getType() != type ||
        softmax->getResult(0).getType() != type ||
        !isLastAxisSoftmax(softmax, type.getRank()))
      return rewriter.notifyMatchFailure(op, "log.softmax_not_last_axis");
    mlir::OperationState state(op->getLoc(), "onnx.LogSoftmax");
    state.addOperands(x);
    state.addTypes(type);
    auto si64 = mlir::IntegerType::get(rewriter.getContext(), 64,
                                       mlir::IntegerType::Signed);
    state.addAttribute("axis",
                       rewriter.getIntegerAttr(si64, type.getRank() - 1));
    rewriter.replaceOp(op, rewriter.create(state)->getResult(0));
    rewriter.eraseOp(softmax);
    return mlir::success();
  }
};

} // namespace

void populateLogSoftmaxConversionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx) {
  patterns.add<LogSoftmaxDecompose, LogOfSoftmax>(ctx);
}

} // namespace hip
} // namespace mlir
