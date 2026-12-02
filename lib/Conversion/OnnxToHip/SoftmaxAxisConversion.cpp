/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- SoftmaxAxisConversion.cpp - non-last-axis onnx.Softmax
//--------------===//
//
// hip.miopen.softmax normalizes over the last dimension only, so SoftmaxToHip
// (ActivationConversion.cpp) rejects any other axis. Detection heads with a
// distribution-focal-loss box decoder apply Softmax over axis 1 of
// [N, 16, 4, A], which left the whole graph unconverted ("op was not
// bufferized").
//
// From opset 13 `axis` names one dimension, so Softmax over axis k equals
//   Transpose(swap k, last) -> Softmax(axis = -1) -> Transpose(swap k, last)
// (the swap is its own inverse). Before opset 13 `axis` flattens [axis:] into
// one dimension, which a single transpose does not express, so the rewrite
// requires the `onnx_since_version` attribute the MorphiZen importer stamps
// (ir-converter-imp.cpp) to be 13 or newer; otherwise the op is left as is.
//
// Emitted from the pre-lowering loop so the new Transpose and last-axis Softmax
// reach their own converters (see HardSigmoidConversion.cpp).
//
//   Before:
//     %y = "onnx.Softmax"(%x) {axis = 1 : si64, onnx_since_version = 13 : si64}
//            : (tensor<1x16x4x8400xf32>) -> tensor<1x16x4x8400xf32>
//   After:
//     %t = "onnx.Transpose"(%x) {perm = [0, 3, 2, 1]} ->
//     tensor<1x8400x4x16xf32> %s = "onnx.Softmax"(%t) {axis = -1 : si64} ->
//     tensor<1x8400x4x16xf32> %y = "onnx.Transpose"(%s) {perm = [0, 3, 2, 1]}
//     -> tensor<1x16x4x8400xf32>
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/Statistic.h"

#define DEBUG_TYPE "convert-onnx-to-hip"

STATISTIC(NumSoftmaxAxisRewrites,
          "Number of non-last-axis onnx.Softmax ops moved to the last axis");

namespace mlir {
namespace hip {

namespace {

struct SoftmaxAxisToLast : public mlir::RewritePattern {
  SoftmaxAxisToLast(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Softmax", /*benefit=*/2, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    auto type =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!type || type.getRank() < 2 || op->getNumOperands() != 1)
      return rewriter.notifyMatchFailure(op, "softmax.axis: ranked >= 2 only");
    auto axisAttr = op->getAttrOfType<mlir::IntegerAttr>("axis");
    if (!axisAttr)
      return rewriter.notifyMatchFailure(op, "softmax.axis: no explicit axis");
    const int64_t rank = type.getRank();
    int64_t axis = axisAttr.getValue().getSExtValue();
    if (axis < 0)
      axis += rank;
    if (axis < 0 || axis >= rank)
      return rewriter.notifyMatchFailure(op, "softmax.axis: out of range");
    if (axis == rank - 1)
      return rewriter.notifyMatchFailure(op, "softmax.axis: already last");
    auto since = op->getAttrOfType<mlir::IntegerAttr>("onnx_since_version");
    if (!since || since.getValue().getSExtValue() < 13)
      return rewriter.notifyMatchFailure(
          op, "softmax.axis: opset < 13 or unknown (axis flattens [axis:])");

    llvm::SmallVector<int64_t> perm;
    for (int64_t i = 0; i < rank; ++i)
      perm.push_back(i);
    std::swap(perm[axis], perm[rank - 1]);
    llvm::SmallVector<int64_t> tShape(type.getShape());
    std::swap(tShape[axis], tShape[rank - 1]);
    auto tType = mlir::RankedTensorType::get(tShape, type.getElementType());

    mlir::Location loc = op->getLoc();
    auto permAttr = rewriter.getI64ArrayAttr(perm);
    auto transpose = [&](mlir::Value in, mlir::Type out) -> mlir::Value {
      mlir::OperationState state(loc, "onnx.Transpose");
      state.addOperands(in);
      state.addTypes(out);
      state.addAttribute("perm", permAttr);
      return rewriter.create(state)->getResult(0);
    };
    mlir::Value t = transpose(op->getOperand(0), tType);
    mlir::OperationState sm(loc, "onnx.Softmax");
    sm.addOperands(t);
    sm.addTypes(tType);
    sm.addAttribute("axis",
                    rewriter.getIntegerAttr(
                        rewriter.getIntegerType(64, /*isSigned=*/true), -1));
    mlir::Value s = rewriter.create(sm)->getResult(0);
    rewriter.replaceOp(op, transpose(s, type));
    ++NumSoftmaxAxisRewrites;
    return mlir::success();
  }
};

} // namespace

void populateSoftmaxAxisConversionPatterns(RewritePatternSet &patterns,
                                           MLIRContext *ctx) {
  patterns.add<SoftmaxAxisToLast>(ctx);
}

} // namespace hip
} // namespace mlir
