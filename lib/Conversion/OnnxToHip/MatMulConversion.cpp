/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

namespace mlir {
namespace hip {
namespace {

/// onnx.MatMul -> hip.matmul (custom dense GEMM).
struct MatMulToHip : public mlir::RewritePattern {
  MatMulToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.MatMul", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
MatMulToHip::matchAndRewrite(mlir::Operation *op,
                             mlir::PatternRewriter &rewriter) const {
  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return mlir::failure();
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value a = op->getOperand(0);
  mlir::Value b = op->getOperand(1);
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());

  int64_t transA = 0;
  int64_t transB = 0;
  // TransposeMatMulFold stamps these with getI64IntegerAttr, i.e. signless i64,
  // so read through getValue(); getSInt() asserts on a non-signed type.
  if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("hipdnn.transA"))
    transA = attr.getValue().getSExtValue();
  if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("hipdnn.transB"))
    transB = attr.getValue().getSExtValue();

  // MatMul: result[..., M, N] = A[..., M, K] @ B[..., K, N]. The destination
  // takes its extents from the same rule as hip.matmul's result-shape
  // reification: a batch dim comes from the operand that carries it, which is
  // B's when A has no such dim or it is 1.
  FailureOr<mlir::Value> init =
      createMatmulEmptyTensor(rewriter, loc, resultType, a, b, transA, transB);
  if (failed(init))
    return rewriter.notifyMatchFailure(
        op, "matmul destination does not match the operand shapes");
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(
      rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(transA)));
  attrs.push_back(
      rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(transB)));
  llvm::SmallVector<mlir::Value> operands = {context, a, b, *init};
  auto hipOp = mlir::hip::MatmulOp::create(rewriter, loc, operands, attrs);
  rewriter.replaceOp(op, hipOp.getResult(0));
  return mlir::success();
}

} // namespace

void populateMatMulConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx) {
  patterns.add<MatMulToHip>(ctx);
}

} // namespace hip
} // namespace mlir
