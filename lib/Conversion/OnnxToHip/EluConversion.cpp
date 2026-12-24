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
// pre-lowering loop so Cast/Tanh/Mul/Sub/Div/Less/Where reach their own
// converters. Computes exp(x) - 1 in f32 via the identity
//   exp(x) - 1 = 2 * tanh(x / 2) / (1 - tanh(x / 2)),
// avoiding catastrophic cancellation near zero (for x < 0, tanh(x / 2) lies in
// [-1, 0], so 1 - tanh(x / 2) lies in [1, 2]). For f16, widening the negative
// branch (including alpha) to f32 also keeps small negative inputs and f32
// alphas outside f16 range accurate before casting back. For x > 0 the
// denominator may reach 0 (+inf), which Where never selects. Below the smallest
// normal f32, expm1(x) == x to within rounding, and halving x would flush the
// smallest subnormals to zero, so those inputs take the linear alpha * x.
// Supports f16 and f32 only; other element types are left unconverted.
//
//   f32: %h = onnx.Mul(%x, 0.5); %t = onnx.Tanh(%h)
//        %m = onnx.Div(onnx.Mul(%t, 2), onnx.Sub(1, %t))
//        %n = onnx.Mul(%m, alpha); %l = onnx.Mul(%x, alpha)
//        %s = onnx.Less(%x, -FLT_MIN); %n2 = onnx.Where(%s, %n, %l)
//        %c = onnx.Less(%x, 0); %y = onnx.Where(%c, %n2, %x)
//   f16: %x32 = onnx.Cast(%x) : f32; ... in f32 ...; %n = onnx.Cast(%n2) : f16
//        %c = onnx.Less(%x, 0); %y = onnx.Where(%c, %n, %x)
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/Statistic.h"

#include <limits>

#define DEBUG_TYPE "convert-onnx-to-hip"

STATISTIC(NumEluRewrites,
          "Number of onnx.Elu ops decomposed into Tanh/Mul/Sub/Div/Less/Where");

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

    auto scalar = [&](double value, mlir::FloatType targetType) -> mlir::Value {
      llvm::APFloat converted(value);
      bool losesInfo = false;
      converted.convert(targetType.getFloatSemantics(),
                        llvm::APFloat::rmNearestTiesToEven, &losesInfo);
      auto type = mlir::RankedTensorType::get({}, targetType);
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

    mlir::FloatType f32Type = rewriter.getF32Type();
    auto f32TensorType =
        mlir::RankedTensorType::get(resultType.getShape(), f32Type);
    mlir::Value x32 =
        elemType.isF16() ? onnxOp("onnx.Cast", f32TensorType, {x}) : x;
    mlir::Value halfX =
        onnxOp("onnx.Mul", f32TensorType, {x32, scalar(0.5, f32Type)});
    mlir::Value t = onnxOp("onnx.Tanh", f32TensorType, {halfX});
    mlir::Value twoT =
        onnxOp("onnx.Mul", f32TensorType, {t, scalar(2.0, f32Type)});
    mlir::Value denom =
        onnxOp("onnx.Sub", f32TensorType, {scalar(1.0, f32Type), t});
    mlir::Value expm1 = onnxOp("onnx.Div", f32TensorType, {twoT, denom});
    mlir::Value alphaVal = scalar(alpha, f32Type);
    mlir::Value scaledExpm1 =
        onnxOp("onnx.Mul", f32TensorType, {expm1, alphaVal});
    mlir::Value scaledX =
        onnxOp("onnx.Mul", f32TensorType, {x32, alphaVal});
    auto belowNormalType = mlir::RankedTensorType::get(resultType.getShape(),
                                                     rewriter.getI1Type());
    mlir::Value belowNormal = onnxOp(
        "onnx.Less", belowNormalType,
        {x32, scalar(-static_cast<double>(std::numeric_limits<float>::min()),
                     f32Type)});
    mlir::Value n32 = onnxOp("onnx.Where", f32TensorType,
                             {belowNormal, scaledExpm1, scaledX});
    mlir::Value neg =
        elemType.isF16() ? onnxOp("onnx.Cast", resultType, {n32}) : n32;
    auto condType = mlir::RankedTensorType::get(resultType.getShape(),
                                                rewriter.getI1Type());
    mlir::Value lt = onnxOp("onnx.Less", condType, {x, scalar(0.0, elemType)});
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
