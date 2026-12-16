/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include <cmath>
#include <optional>

namespace mlir {
namespace hip {
namespace {

/// onnx.Reciprocal -> hip.reciprocal
/// Converts ONNX reciprocal (y = 1/x, full signed IEEE domain) to HIP.
/// Runtime uses a HIP elementwise kernel (not MIOpen POWER activation).
struct ReciprocalToHip : public mlir::RewritePattern {
  ReciprocalToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Reciprocal", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

/// onnx.Sqrt -> hip.sqrt
/// ONNX element-wise sqrt; lowered to @wrap_power(0, 1, 0.5) and executed
/// with hip_elementwise_sqrt at runtime (not MIOpen POWER).
struct SqrtToHip : public mlir::RewritePattern {
  SqrtToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Sqrt", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult
ReciprocalToHip::matchAndRewrite(mlir::Operation *op,
                                 mlir::PatternRewriter &rewriter) const {
  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return mlir::failure();
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);
  if (!mlir::isa<mlir::RankedTensorType>(input.getType()))
    return rewriter.notifyMatchFailure(
        op, "onnx.Reciprocal lowering expects a ranked tensor input");
  if (!mlir::isa<mlir::RankedTensorType>(op->getResult(0).getType()))
    return rewriter.notifyMatchFailure(
        op, "onnx.Reciprocal lowering expects a ranked tensor result");
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  mlir::Value init = createEmptyTensor(rewriter, loc, resultType, input);
  auto hipOp =
      mlir::hip::ReciprocalOp::create(rewriter, loc, context, input, init);
  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

mlir::LogicalResult
SqrtToHip::matchAndRewrite(mlir::Operation *op,
                           mlir::PatternRewriter &rewriter) const {
  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return mlir::failure();
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);
  if (!mlir::isa<mlir::RankedTensorType>(input.getType()))
    return rewriter.notifyMatchFailure(
        op, "onnx.Sqrt lowering expects a ranked tensor input");
  if (!mlir::isa<mlir::RankedTensorType>(op->getResult(0).getType()))
    return rewriter.notifyMatchFailure(
        op, "onnx.Sqrt lowering expects a ranked tensor result");
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
  mlir::Value init = createEmptyTensor(rewriter, loc, resultType, input);
  auto hipOp = mlir::hip::SqrtOp::create(rewriter, loc, context, input, init);
  rewriter.replaceOp(op, hipOp->getResult(0));
  return mlir::success();
}

/// onnx.Neg -> hip.neg
/// Negation: y = -x. Lowered via wrap_power(alpha=0, beta=-1, gamma=1).
struct NegToHip : public mlir::RewritePattern {
  NegToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Neg", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    auto ctxOrFailure = getContextArg(op, rewriter);
    if (mlir::failed(ctxOrFailure))
      return mlir::failure();
    mlir::Value context = *ctxOrFailure;

    mlir::Location loc = op->getLoc();
    mlir::Value input = op->getOperand(0);
    if (!mlir::isa<mlir::RankedTensorType>(input.getType()))
      return rewriter.notifyMatchFailure(
          op, "onnx.Neg lowering expects a ranked tensor input");
    auto resultType =
        mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
    mlir::Value init = createEmptyTensor(rewriter, loc, resultType, input);
    auto hipOp = mlir::hip::NegOp::create(rewriter, loc, context, input, init);
    rewriter.replaceOp(op, hipOp->getResult(0));
    return mlir::success();
  }
};

/// The one element of an inline integer or float `onnx.Constant`, as an
/// APInt or APFloat, or nullopt.
template <typename T> std::optional<T> getInlineScalar(mlir::Value v) {
  mlir::Operation *def = v.getDefiningOp();
  if (!def || def->getName().getStringRef() != "onnx.Constant")
    return std::nullopt;
  auto dense =
      mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(def->getAttr("value"));
  bool isFloat = std::is_same<T, llvm::APFloat>::value;
  if (!dense || dense.getNumElements() != 1 ||
      mlir::isa<mlir::FloatType>(dense.getElementType()) != isFloat ||
      (!isFloat && !dense.getElementType().isIntOrIndex()))
    return std::nullopt;
  return *dense.getValues<T>().begin();
}

/// onnx.Pow whose exponent is a DequantizeLinear of scalar constants.
///
/// A QDQ model stores the exponent as a quantized scalar. The exponent of
/// hip.pow is a compile-time attribute and PowToHip reads a constant, so
/// such a Pow was left unconverted. The dequantized scalar is known here:
///
/// Before:
///   %q = "onnx.Constant"() {value = dense<4> : tensor<ui8>}
///   %s = "onnx.Constant"() {value = dense<5.000000e-01> : tensor<f32>}
///   %z = "onnx.Constant"() {value = dense<0> : tensor<ui8>}
///   %e = "onnx.DequantizeLinear"(%q, %s, %z) : (...) -> tensor<f32>
///   %y = "onnx.Pow"(%x, %e) : (tensor<4x8xf16>, tensor<f32>) ->
///   tensor<4x8xf16>
/// After:
///   %e = "onnx.Constant"() {value = dense<2.000000e+00> : tensor<f32>}
///   %y = "onnx.Pow"(%x, %e) : (tensor<4x8xf16>, tensor<f32>) ->
///   tensor<4x8xf16>
///
/// which PowToHip then takes. The value is (q - zero_point) *
/// scale in fp32, the arithmetic of the DequantizeLinear kernel, rounded to
/// the exponent's element type. Only the Pow operand changes: a
/// DequantizeLinear with other readers stays for them.
struct PowDequantizedExponentFold : public mlir::RewritePattern {
  PowDequantizedExponentFold(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Pow", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 2)
      return rewriter.notifyMatchFailure(op, "onnx.Pow expects 2 operands");
    mlir::Operation *dequant = op->getOperand(1).getDefiningOp();
    if (!dequant ||
        dequant->getName().getStringRef() != "onnx.DequantizeLinear" ||
        dequant->getNumOperands() < 2 || dequant->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "exponent is not a dequantize");
    auto exponentType =
        mlir::dyn_cast<mlir::RankedTensorType>(dequant->getResult(0).getType());
    if (!exponentType || !exponentType.hasStaticShape() ||
        exponentType.getNumElements() != 1 ||
        !mlir::isa<mlir::FloatType>(exponentType.getElementType()))
      return rewriter.notifyMatchFailure(op, "exponent is not a float scalar");

    auto quantized = getInlineScalar<llvm::APInt>(dequant->getOperand(0));
    auto scale = getInlineScalar<llvm::APFloat>(dequant->getOperand(1));
    if (!quantized || !scale)
      return rewriter.notifyMatchFailure(
          op, "dequantize operands are not scalar constants");
    // Signedness comes from the quantized type: ui8 255 is not i8 -1.
    auto integerValue = [](mlir::Value v, const llvm::APInt &bits) {
      mlir::Type type =
          mlir::cast<mlir::ShapedType>(v.getType()).getElementType();
      return type.isUnsignedInteger()
                 ? static_cast<int64_t>(bits.getZExtValue())
                 : bits.getSExtValue();
    };
    int64_t code = integerValue(dequant->getOperand(0), *quantized);
    int64_t zeroPoint = 0;
    if (dequant->getNumOperands() > 2 &&
        !mlir::isa<mlir::NoneType>(dequant->getOperand(2).getType())) {
      auto zero = getInlineScalar<llvm::APInt>(dequant->getOperand(2));
      if (!zero)
        return rewriter.notifyMatchFailure(
            op, "zero point is not a scalar constant");
      zeroPoint = integerValue(dequant->getOperand(2), *zero);
    }

    float value = static_cast<float>(code - zeroPoint) *
                  static_cast<float>(scale->convertToDouble());
    llvm::APFloat exponent(value);
    bool losesInfo = false;
    exponent.convert(mlir::cast<mlir::FloatType>(exponentType.getElementType())
                         .getFloatSemantics(),
                     llvm::APFloat::rmNearestTiesToEven, &losesInfo);

    mlir::OperationState state(dequant->getLoc(), "onnx.Constant");
    state.addTypes(exponentType);
    state.addAttribute("value",
                       mlir::DenseElementsAttr::get(exponentType, exponent));
    mlir::Value constant = rewriter.create(state)->getResult(0);
    rewriter.modifyOpInPlace(op, [&] { op->setOperand(1, constant); });
    return mlir::success();
  }
};

} // namespace

void populatePowerConversionPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx) {
  patterns.add<ReciprocalToHip, SqrtToHip, NegToHip>(ctx);
}

void populatePowExponentFoldPatterns(RewritePatternSet &patterns,
                                     MLIRContext *ctx) {
  patterns.add<PowDequantizedExponentFold>(ctx);
}

} // namespace hip
} // namespace mlir
