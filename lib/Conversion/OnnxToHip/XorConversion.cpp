/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

/// onnx.Xor -> hip.not(hip.equal(A, B))
///
/// ONNX Xor takes two boolean tensors with NumPy-style broadcasting. A boolean
/// is stored as one byte holding 0 or 1, so the exclusive or is the complement
/// of equality:
///   A xor B  <=>  !(A == B)
/// The decomposition emits the hip.* ops directly (rather than onnx.Equal /
/// onnx.Not). convert-onnx-to-hip runs its greedy rewrite with
/// GreedyRewriteStrictness::ExistingOps, so freshly created onnx.* ops would
/// not be revisited by the onnx.Equal / onnx.Not patterns and would survive to
/// bufferization ("op was not bufferized"). No new hip.* op, lowering or
/// runtime is required: hip.equal (with its broadcast handling) and hip.not
/// already exist, and both lower to TOSA for rocMLIR fusion.
///
/// This relies on the operands being normalized booleans (0 or 1), which is
/// what ONNX requires of a bool tensor.
struct XorDecompose : public mlir::RewritePattern {
  XorDecompose(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Xor", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 2 || op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "expected 2 inputs and 1 output");

    auto ctxOrFailure = getContextArg(op, rewriter);
    if (mlir::failed(ctxOrFailure))
      return mlir::failure();
    mlir::Value context = *ctxOrFailure;

    mlir::Location loc = op->getLoc();
    mlir::Value a = op->getOperand(0);
    mlir::Value b = op->getOperand(1);

    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    auto aType = mlir::dyn_cast<mlir::RankedTensorType>(a.getType());
    auto bType = mlir::dyn_cast<mlir::RankedTensorType>(b.getType());
    if (!resultType || !aType || !bType)
      return rewriter.notifyMatchFailure(
          op, "Xor: expected ranked tensor inputs and output");
    if (aType.getElementType() != bType.getElementType())
      return rewriter.notifyMatchFailure(
          op, "Xor: operands must have the same boolean element type");

    // equal = (A == B), same (boolean, broadcasted) type as the final result.
    mlir::FailureOr<mlir::Value> equalInit =
        createBroadcastEmptyTensor(rewriter, loc, resultType, {a, b});
    if (mlir::failed(equalInit))
      return rewriter.notifyMatchFailure(
          op, "Xor: no ranked operand spans dynamic result dim");
    mlir::Value equal =
        mlir::hip::EqualOp::create(rewriter, loc, context, a, b, *equalInit)
            ->getResult(0);

    // result = !equal
    mlir::Value notInit = createEmptyTensor(rewriter, loc, resultType, equal);
    auto notOp =
        mlir::hip::NotOp::create(rewriter, loc, context, equal, notInit);
    rewriter.replaceOp(op, notOp->getResult(0));
    return mlir::success();
  }
};

} // namespace

void populateXorConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx) {
  patterns.add<XorDecompose>(ctx);
}

} // namespace hip
} // namespace mlir
