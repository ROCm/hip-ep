/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Recognize an L2 norm written as Sqrt(ReduceSum(x * x)).
//
// Exporters write the norm of a vector with three ops when the framework
// squares, sums and takes the root itself (and ONNX defines ReduceSumSquare
// and an integer Pow as that square, which the conversion lowers the same
// way):
//
//   %q = hip.mul(%ctx) ins(%x, %x : tensor<8x512xf16>, tensor<8x512xf16>)
//                      outs(%e0 : tensor<8x512xf16>)
//   %s = hip.reduce_sum(%ctx) ins(%q, %axes : tensor<8x512xf16>, tensor<1xi64>)
//                             outs(%e1 : tensor<8x1xf16>)
//        {reduced_axes = array<i64: 1>}
//   %y = hip.sqrt(%ctx) ins(%s : tensor<8x1xf16>) outs(%e2 : tensor<8x1xf16>)
//
// That is three kernels, and the square is written to memory at the size of
// the input only to be read back once. hip.reduce_l2 computes the same value
// in one kernel that reads %x once:
//
//   %y = hip.reduce_l2(%ctx) ins(%x, %axes : tensor<8x512xf16>, tensor<1xi64>)
//                            outs(%e2 : tensor<8x1xf16>)
//        {reduced_axes = array<i64: 1>}
//
// The reduce_l2 kernel accumulates an f16 input in f32, so it does not
// overflow where the f16 square does (an element above 255.9), and it rounds
// to f16 once instead of after each of the three ops.
//
// The pattern runs in the tensor domain, on the canonicalizer Pipelines.cpp
// schedules before bufferization and CompilerDriver.cpp schedules before the
// rocMLIR fusion, which would otherwise outline the square and the root into
// elementwise kernels. In memref form the ops have no results, so it fails
// closed.
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace mlir::hip;

namespace {

struct SqrtOfSumOfSquaresToReduceL2 : public OpRewritePattern<SqrtOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SqrtOp root,
                                PatternRewriter &rewriter) const override {
    if (root->getNumResults() != 1)
      return rewriter.notifyMatchFailure(root, "not in tensor form");
    auto sum = root.getX().getDefiningOp<ReduceSumOp>();
    if (!sum || !root.getX().hasOneUse())
      return rewriter.notifyMatchFailure(root, "no sum that only it reads");
    auto square = sum.getData().getDefiningOp<MulOp>();
    // The square reads x twice, and the sum is its only reader.
    if (!square || square.getLhs() != square.getRhs() ||
        !sum.getData().hasOneUse())
      return rewriter.notifyMatchFailure(root, "sum is not of a square");
    if (root.getCtx() != sum.getCtx() || sum.getCtx() != square.getCtx())
      return rewriter.notifyMatchFailure(root, "ops on another context");

    Value x = square.getLhs();
    auto inputType = dyn_cast<RankedTensorType>(x.getType());
    Type resultType = root->getResult(0).getType();
    // The types the reduce_l2 kernel has. Neither the square nor the root
    // changes the type, so the sum already has the result type.
    if (!inputType || square->getResult(0).getType() != inputType ||
        sum->getResult(0).getType() != resultType ||
        !(inputType.getElementType().isF16() ||
          inputType.getElementType().isF32()))
      return rewriter.notifyMatchFailure(root, "no reduce_l2 kernel");

    // With `noop_with_empty_axes` an empty axis list makes the sum a copy and
    // the chain |x|, where ReduceL2 returns x. A known, non-empty axis list
    // rules that out.
    DenseI64ArrayAttr reducedAxes = sum.getReducedAxesAttr();
    if (sum.getNoopWithEmptyAxes() != 0 &&
        (!reducedAxes || reducedAxes.empty()))
      return rewriter.notifyMatchFailure(root, "the sum may be a copy");

    rewriter.replaceOpWithNewOp<ReduceL2Op>(
        root, TypeRange{resultType}, root.getCtx(), x, sum.getAxes(),
        root.getY(), sum.getKeepdimsAttr(), sum.getNoopWithEmptyAxesAttr(),
        reducedAxes);
    return success();
  }
};

} // namespace

void SqrtOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                         MLIRContext *context) {
  patterns.add<SqrtOfSumOfSquaresToReduceL2>(context);
}
