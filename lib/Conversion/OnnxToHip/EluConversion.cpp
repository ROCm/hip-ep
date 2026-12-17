/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- EluConversion.cpp - onnx.Elu decomposition -------------------------===//
//
// ONNX Elu: y = x for x >= 0, alpha * (exp(x) - 1) for x < 0 (alpha = 1.0 by
// default). Without this pattern onnx.Elu survives convert-onnx-to-hip and
// one-shot-bufferize aborts with "op was not bufferized".
//
// Decomposed into ONNX primitives, like HardSigmoidConversion.cpp, from the
// pre-lowering loop so Exp/Sub/Mul/Less/Where reach their own converters.
// exp(x) overflows to +inf for large x, but Where only selects it for x < 0.
// f16 and f32 only: see HardSigmoidConversion.cpp for why.
//
//   %e = onnx.Exp(%x); %m = onnx.Sub(%e, 1); %n = onnx.Mul(%m, alpha)
//   %c = onnx.Less(%x, 0); %y = onnx.Where(%c, %n, %x)
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/Statistic.h"

#define DEBUG_TYPE "convert-onnx-to-hip"

STATISTIC(NumEluRewrites,
          "Number of onnx.Elu ops decomposed into Exp/Sub/Mul/Less/Where");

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

    double alpha = 1.0; // ONNX schema default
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
    auto onnxOp = [&](llvm::StringRef name, mlir::Type type,
                      llvm::ArrayRef<mlir::Value> operands) -> mlir::Value {
      mlir::OperationState state(loc, name);
      state.addOperands(operands);
      state.addTypes(type);
      return rewriter.create(state)->getResult(0);
    };

    mlir::Value e = onnxOp("onnx.Exp", resultType, {x});
    mlir::Value m = onnxOp("onnx.Sub", resultType, {e, scalar(1.0)});
    mlir::Value neg = onnxOp("onnx.Mul", resultType, {m, scalar(alpha)});
    auto condType = mlir::RankedTensorType::get(resultType.getShape(),
                                                rewriter.getI1Type());
    mlir::Value lt = onnxOp("onnx.Less", condType, {x, scalar(0.0)});
    rewriter.replaceOp(op, onnxOp("onnx.Where", resultType, {lt, neg, x}));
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
