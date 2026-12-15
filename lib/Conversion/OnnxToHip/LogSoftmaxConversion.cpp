/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- LogSoftmaxConversion.cpp - Decompose onnx.LogSoftmax ---------------===//
//
// `onnx.LogSoftmax` over the last axis is rewritten to ops that already have
// HIP converters:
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
// maximum first keeps every intermediate in range.
//
// Only the last axis is taken, for the reason the Softmax converter gives: a
// normalized `axis` of rank-1 means the same under the opset < 13 rule
// (flatten from `axis`) and the opset >= 13 rule (one axis), and the op does
// not carry its opset. A missing `axis` defaults to 1 before opset 13 and to
// -1 from it, which is the last axis under both only for rank 2.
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
    if (auto axisAttr = op->getAttrOfType<mlir::IntegerAttr>("axis")) {
      int64_t axis = axisAttr.getSInt();
      if (axis < 0)
        axis += rank;
      if (axis != rank - 1)
        return rewriter.notifyMatchFailure(op, "log_softmax.axis_not_last");
    } else if (rank != 2) {
      return rewriter.notifyMatchFailure(op,
                                         "log_softmax.default_axis_ambiguous");
    }

    mlir::Location loc = op->getLoc();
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
    mlir::Value sum = create("onnx.ReduceSum", {exponentials, axes},
                             reducedType, /*reduction=*/true);
    mlir::Value logSum = create("onnx.Log", {sum}, reducedType, false);
    rewriter.replaceOp(op, create("onnx.Sub", {shifted, logSum}, type, false));
    return mlir::success();
  }
};

} // namespace

void populateLogSoftmaxConversionPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx) {
  patterns.add<LogSoftmaxDecompose>(ctx);
}

} // namespace hip
} // namespace mlir
