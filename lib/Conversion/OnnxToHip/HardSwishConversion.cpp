/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- HardSwishConversion.cpp - onnx.HardSwish decomposition ------------===//
//
// ONNX HardSwish: y = x * HardSigmoid(x) with HardSigmoid alpha = 1/6 and
// beta = 0.5, i.e. y = x * max(0, min(1, x/6 + 0.5)). The spec defines it in
// exactly these terms, so the decomposition below is spec-exact.
//
// Decomposed into onnx.HardSigmoid and onnx.Mul rather than given a HIP op of
// its own. HardSigmoidConversion already turns the inner HardSigmoid into
// Mul/Add/Clip, so the only new arithmetic is one Mul, and MobileNetV3's
// h-swish blocks (the common HardSwish user) reuse that path unchanged.
//
// f16 and f32 only, matching HardSigmoid. The inner HardSigmoid carries the
// same element-type gate, so accepting bf16 or f64 here would leave an
// onnx.HardSigmoid behind for bufferization to fail on. Declining the whole op
// keeps the rejection at compile time, where the node can go to another EP.
//
// Emitted from the pre-lowering loop, not convertComputeOps, for the same
// reason as HardSigmoid: the emitted onnx.HardSigmoid is only converted because
// that loop runs to a fixed point (see the note in HardSigmoidConversion.cpp).
//
//   Before:
//     %y = "onnx.HardSwish"(%x)
//            : (tensor<1x16x14x14xf32>) -> tensor<1x16x14x14xf32>
//   After:
//     %g = "onnx.HardSigmoid"(%x) {alpha = 0.166666672 : f32,
//                                  beta = 5.000000e-01 : f32}
//     %y = "onnx.Mul"(%x, %g)
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "convert-onnx-to-hip"

STATISTIC(NumHardSwishRewrites,
          "Number of onnx.HardSwish ops decomposed into HardSigmoid/Mul");

namespace mlir {
namespace hip {

namespace {

struct HardSwishDecompose : public mlir::RewritePattern {
  HardSwishDecompose(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.HardSwish", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(
          op, "onnx.HardSwish expects 1 input, 1 output");

    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "expected a ranked tensor result");
    auto elemType =
        mlir::dyn_cast<mlir::FloatType>(resultType.getElementType());
    if (!elemType)
      return rewriter.notifyMatchFailure(
          op, "onnx.HardSwish expects a float element type");

    // Same gate as HardSigmoid, and for the same reason: the inner
    // HardSigmoid would decline bf16 and f64, leaving an unconverted op.
    if (!elemType.isF16() && !elemType.isF32())
      return rewriter.notifyMatchFailure(
          op, "onnx.HardSwish lowers only f16 and f32 element types");

    mlir::Location loc = op->getLoc();
    mlir::Value x = op->getOperand(0);

    // The spec's alpha is 1/6 and beta is 0.5. Both are binary32 attributes,
    // which is how HardSigmoid reads them back.
    auto f32 = rewriter.getF32Type();
    mlir::OperationState gateState(loc, "onnx.HardSigmoid");
    gateState.addOperands({x});
    gateState.addTypes(resultType);
    gateState.addAttribute("alpha", rewriter.getFloatAttr(f32, 1.0 / 6.0));
    gateState.addAttribute("beta", rewriter.getFloatAttr(f32, 0.5));
    mlir::Value gate = rewriter.create(gateState)->getResult(0);

    mlir::OperationState mulState(loc, "onnx.Mul");
    mulState.addOperands({x, gate});
    mulState.addTypes(resultType);
    rewriter.replaceOp(op, rewriter.create(mulState)->getResult(0));

    LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "] decomposed HardSwish\n");
    ++NumHardSwishRewrites;
    return mlir::success();
  }
};

} // namespace

void populateHardSwishConversionPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx) {
  patterns.add<HardSwishDecompose>(ctx);
}

} // namespace hip
} // namespace mlir
