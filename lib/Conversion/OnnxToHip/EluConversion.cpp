/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- EluConversion.cpp - onnx.Elu decomposition -------------------------===//
//
// ONNX Elu: y = x for x > 0, alpha * (exp(x) - 1) otherwise; alpha defaults to
// 1.0.
//
// Decomposed into ONNX primitives that already lower, as HardSigmoid is:
//
//   y = Max(x, 0) + alpha * (Exp(Min(x, 0)) - 1)
//
// For x > 0 the second term is alpha * (exp(0) - 1) = 0; for x <= 0 the first
// term is 0. Exp only ever sees non-positive values, so it cannot overflow to
// inf for large positive x. f16 and f32 only, for the same reason as
// HardSigmoid: the emitted elementwise primitives have no bf16 or f64 runtime
// path, so other types are left unconverted and can go to another EP.
//
// Emitted from the pre-lowering loop so the primitives reach their own
// converters (see HardSigmoidConversion.cpp).
//
//   Before:
//     %y = "onnx.Elu"(%x) {alpha = 1.0 : f32}
//            : (tensor<1x32x64x32xf32>) -> tensor<1x32x64x32xf32>
//   After:
//     %z   = onnx.Constant {value = dense<0.0> : tensor<f32>}
//     %pos = "onnx.Max"(%x, %z)
//     %neg = "onnx.Min"(%x, %z)
//     %e   = "onnx.Exp"(%neg)
//     %one = onnx.Constant {value = dense<1.0> : tensor<f32>}
//     %em1 = "onnx.Sub"(%e, %one)
//     %a   = onnx.Constant {value = dense<1.0> : tensor<f32>}
//     %s   = "onnx.Mul"(%em1, %a)
//     %y   = "onnx.Add"(%pos, %s)
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "convert-onnx-to-hip"

STATISTIC(NumEluRewrites,
          "Number of onnx.Elu ops decomposed into Max/Min/Exp/Sub/Mul/Add");

namespace mlir {
namespace hip {

namespace {

struct EluDecompose : public mlir::RewritePattern {
  EluDecompose(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Elu", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op,
                                         "onnx.Elu expects 1 input, 1 output");

    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "expected a ranked tensor result");
    auto elemType =
        mlir::dyn_cast<mlir::FloatType>(resultType.getElementType());
    if (!elemType || (!elemType.isF16() && !elemType.isF32()))
      return rewriter.notifyMatchFailure(
          op, "onnx.Elu lowers only f16 and f32 element types");

    // ONNX schema default, a binary32 literal (see HardSigmoidConversion.cpp).
    double alpha = static_cast<double>(1.0f);
    if (auto attr = op->getAttrOfType<mlir::FloatAttr>("alpha"))
      alpha = attr.getValueAsDouble();

    mlir::Location loc = op->getLoc();
    mlir::Value x = op->getOperand(0);

    auto scalar = [&](double value) -> mlir::Value {
      llvm::APFloat converted(value);
      bool losesInfo = false;
      converted.convert(elemType.getFloatSemantics(),
                        llvm::APFloat::rmNearestTiesToEven, &losesInfo);
      auto type = mlir::RankedTensorType::get({}, elemType);
      mlir::OperationState state(loc, "onnx.Constant");
      state.addTypes(type);
      state.addAttribute("value",
                         mlir::DenseElementsAttr::get(
                             type, llvm::ArrayRef<llvm::APFloat>{converted}));
      return rewriter.create(state)->getResult(0);
    };

    auto onnxOp = [&](llvm::StringRef name,
                      llvm::ArrayRef<mlir::Value> operands) -> mlir::Value {
      mlir::OperationState state(loc, name);
      state.addOperands(operands);
      state.addTypes(resultType);
      return rewriter.create(state)->getResult(0);
    };

    mlir::Value zero = scalar(0.0);
    mlir::Value pos = onnxOp("onnx.Max", {x, zero});
    mlir::Value neg = onnxOp("onnx.Min", {x, zero});
    mlir::Value e = onnxOp("onnx.Exp", {neg});
    mlir::Value em1 = onnxOp("onnx.Sub", {e, scalar(1.0)});
    mlir::Value scaled = onnxOp("onnx.Mul", {em1, scalar(alpha)});
    rewriter.replaceOp(op, onnxOp("onnx.Add", {pos, scaled}));

    LLVM_DEBUG(llvm::dbgs()
               << "[" DEBUG_TYPE "] decomposed Elu alpha=" << alpha << "\n");
    ++NumEluRewrites;
    return mlir::success();
  }
};

} // namespace

void populateEluConversionPatterns(RewritePatternSet &patterns,
                                   MLIRContext *ctx) {
  patterns.add<EluDecompose>(ctx);
}

} // namespace hip
} // namespace mlir
