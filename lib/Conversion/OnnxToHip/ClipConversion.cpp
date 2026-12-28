/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- ClipConversion.cpp - onnx.Clip -> hip.max + hip.min ---------------===//
//
// ONNX Clip (opset 11+): takes the input plus two optional 0-rank scalar
// operands `min` and `max`. When either is absent the spec defaults it to
// `numeric_limits::lowest()` / `numeric_limits::max()` of the element type.
//
// Clip-6 (opsets 6..10) has a single operand and carries the bounds as float
// attributes `min` / `max` instead; the importer keeps them on the op. An
// absent Clip-6 attribute defaults to -FLT_MAX / +FLT_MAX. Clip-6 bounds are
// materialized as 0-D `onnx.Constant`s, so both spellings lower the same way.
//
// Decompose:
//   clip(x, lo, hi) == min(max(x, lo), hi)
// We emit the HIP-dialect ops directly (hip.max then hip.min) rather than
// going through onnx.Max / onnx.Min, because the convert-onnx-to-hip driver
// runs with GreedyRewriteStrictness::ExistingOps — any onnx.* op we
// synthesize here would not be picked up by MaxToHip / MinToHip and would
// trip "op was not bufferized" downstream. Omitted bounds simply skip the
// corresponding step; if both are missing the Clip is pure identity.
//
//   Before:
//     %y = "onnx.Clip"(%x, %lo, %hi) : (tensor<...xT>, tensor<T>, tensor<T>)
//                                          -> tensor<...xT>
//
//   After:
//     %i0 = tensor.empty(...) : tensor<...xT>
//     %t  = hip.max(%ctx) ins(%x, %lo : ..., tensor<T>) outs(%i0 : ...)
//     %i1 = tensor.empty(...) : tensor<...xT>
//     %y  = hip.min(%ctx) ins(%t, %hi : ..., tensor<T>) outs(%i1 : ...)
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "mlir/IR/BuiltinTypes.h"

#include <limits>

namespace mlir {
namespace hip {
namespace {

/// `onnx.Clip` may carry an `onnx.NoValue` as a placeholder for an omitted
/// optional operand. Treat such operands as missing.
static bool isNoValue(mlir::Value v) {
  if (!v)
    return true;
  if (mlir::Operation *def = v.getDefiningOp())
    return def->getName().getStringRef() == "onnx.NoValue";
  return false;
}

/// Clip-6 is the only form that carries bound attributes.
static bool isLegacyClip(mlir::Operation *op) {
  return op->hasAttr("min") || op->hasAttr("max");
}

/// Clip-6 bound: the float attribute `name` (default -FLT_MAX for `min`,
/// +FLT_MAX for `max`) as a 0-D `onnx.Constant` of the input's float element
/// type. Returns null for a non-float input, or for a defaulted bound that
/// rounds to infinity in the element type (e.g. f16), where it clamps nothing.
static mlir::Value boundFromAttr(mlir::PatternRewriter &rewriter,
                                 mlir::Operation *op, llvm::StringRef name,
                                 mlir::Type elemType) {
  auto fpType = mlir::dyn_cast<mlir::FloatType>(elemType);
  if (!fpType)
    return nullptr;
  auto attr = op->getAttrOfType<mlir::FloatAttr>(name);
  llvm::APFloat value(std::numeric_limits<float>::max());
  if (attr)
    value = attr.getValue();
  else if (name == "min")
    value.changeSign();
  bool losesInfo = false;
  value.convert(fpType.getFloatSemantics(), llvm::APFloat::rmNearestTiesToEven,
                &losesInfo);
  if (!attr && value.isInfinity())
    return nullptr;
  auto scalarType = mlir::RankedTensorType::get({}, fpType);
  mlir::OperationState state(op->getLoc(), "onnx.Constant");
  state.addTypes(scalarType);
  state.addAttribute("value", mlir::DenseElementsAttr::get(scalarType, value));
  return rewriter.create(state)->getResult(0);
}

struct ClipToHipMinMax : public mlir::RewritePattern {
  ClipToHipMinMax(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Clip", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "onnx.Clip expects 1 result");
    unsigned n = op->getNumOperands();
    if (n < 1 || n > 3)
      return rewriter.notifyMatchFailure(op, "onnx.Clip expects 1..3 operands");

    mlir::Location loc = op->getLoc();
    mlir::Value x = op->getOperand(0);

    mlir::Value loV =
        (n >= 2 && !isNoValue(op->getOperand(1))) ? op->getOperand(1) : nullptr;
    mlir::Value hiV =
        (n >= 3 && !isNoValue(op->getOperand(2))) ? op->getOperand(2) : nullptr;

    // Clip preserves the input shape, so a result the importer left unranked
    // (`tensor<*xT>`) takes its rank from a ranked input. UnrankedOpGuard only
    // declines ops unranked on both sides, so this cast must be checked.
    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!resultType) {
      auto xType = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
      auto unrankedResult =
          mlir::dyn_cast<mlir::UnrankedTensorType>(op->getResult(0).getType());
      if (!xType || !unrankedResult)
        return rewriter.notifyMatchFailure(op, "clip.unranked_result");
      resultType = mlir::RankedTensorType::get(xType.getShape(),
                                               unrankedResult.getElementType());
    }

    // Users of an unranked result still expect `tensor<*xT>`.
    mlir::Type origResultType = op->getResult(0).getType();
    auto replaceWith = [&](mlir::Value value) {
      if (value.getType() != origResultType)
        value =
            mlir::tensor::CastOp::create(rewriter, loc, origResultType, value);
      rewriter.replaceOp(op, value);
      return mlir::success();
    };

    // Both bounds missing: pure identity.
    bool legacy = isLegacyClip(op);
    if (!loV && !hiV && !legacy)
      return replaceWith(x);

    auto ctxOrFailure = getContextArg(op, rewriter);
    if (mlir::failed(ctxOrFailure))
      return mlir::failure();
    mlir::Value context = *ctxOrFailure;

    if (legacy) {
      mlir::Type elemType = resultType.getElementType();
      if (!loV)
        loV = boundFromAttr(rewriter, op, "min", elemType);
      if (!hiV)
        hiV = boundFromAttr(rewriter, op, "max", elemType);
      if (!loV && !hiV)
        return replaceWith(x);
    }

    mlir::Value cur = x;
    if (loV) {
      mlir::Value init = createEmptyTensor(rewriter, loc, resultType, cur);
      cur = mlir::hip::MaxOp::create(rewriter, loc, resultType, context, cur,
                                     loV, init)
                ->getResult(0);
    }
    if (hiV) {
      mlir::Value init = createEmptyTensor(rewriter, loc, resultType, cur);
      cur = mlir::hip::MinOp::create(rewriter, loc, resultType, context, cur,
                                     hiV, init)
                ->getResult(0);
    }

    return replaceWith(cur);
  }
};

} // namespace

void populateClipConversionPatterns(RewritePatternSet &patterns,
                                    MLIRContext *ctx) {
  patterns.add<ClipToHipMinMax>(ctx);
}

} // namespace hip
} // namespace mlir
