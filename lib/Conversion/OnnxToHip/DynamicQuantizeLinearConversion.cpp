/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- DynamicQuantizeLinearConversion.cpp - onnx.DynamicQuantizeLinear --===//
//
// ONNX DynamicQuantizeLinear (opset 11), f32 input, uint8 output:
//   x_min = min(min(x), 0)
//   x_max = max(max(x), 0)
//   y_scale = (x_max - x_min) / 255          // 0 becomes 1
//   y_zero_point = saturate(round((0 - x_min) / y_scale), 0, 255)  // uint8
//   y = saturate(round(x / y_scale) + y_zero_point)                // uint8
//
// Decomposition into ops that already bufferize and already lower through
// both HipToLLVM and HipToTosa. A static range takes two single-axis
// reductions: the input viewed as [outer, inner], then the outer partials
// (the runtime reduce path is defined for one axis). The data quantization is
// hip.quantize_linear, which rounds ties-to-even and saturates. There is no
// f32->ui8 cast kernel, so the zero point is rounded and clipped in f32, then
// cast f32->i32->ui8.
//
// The range, scale and zero point are tensor<1xT>, not rank 0: the rocMLIR
// elementwise fusion takes no rank-0 op, and with one-element vectors the
// whole scale / zero-point chain becomes one kernel instead of about fourteen
// launches. The results are reshaped back to the ONNX result types.
//
// The quantize is marked hip.exact_quantize and stays on the HIP kernel,
// which divides by the scale as ONNX does; the TOSA form multiplies by its
// reciprocal, which rounds some values to the neighbouring step, and every
// such step feeds the next layer. The scale is span / 255 rounded once (see
// divideBy255), as the reference computes it, not span times 1/255.
//
// When the input is known non-negative (a Relu, or pooling / concatenation of
// Relu outputs), x_min is 0: no min reduction, and the zero point is the
// constant 0, which lets a following ConvInteger fold its input zero-point
// correction and read the quantized bytes as signed (RebiasUnsignedQuantize).
//
//   Before:
//     %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
//         : (tensor<NxCxHxWxf32>) -> (tensor<NxCxHxWxui8>, tensor<f32>,
//         tensor<ui8>)
//
//   After:
//     %xmin = hip.reduce_min ...          // [outer, inner] -> [outer] -> [1]
//     %xmax = hip.reduce_max ...
//     %scale = hip.where(%eq, %one, %raw)  // raw == 0 selects 1
//     %zp = hip.cast(hip.cast(clip(hip.round(...))))
//     %y = hip.quantize_linear(%x, %scale, %zp) {hip.exact_quantize}
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"

#include "mlir/IR/BuiltinAttributes.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace hip {
namespace {

/// One-element `onnx.Constant` (tensor<1xf32>). Phase-2 constant lowering
/// consumes it; this pass runs with ExistingOps, so a synthesized onnx
/// elementwise op would not be rewritten here.
static mlir::Value buildScalarConstant(mlir::PatternRewriter &rewriter,
                                       mlir::Location loc,
                                       llvm::APFloat value) {
  auto scalarType = mlir::RankedTensorType::get({1}, rewriter.getF32Type());
  auto attr = mlir::DenseElementsAttr::get(scalarType, value);
  mlir::OperationState state(loc, "onnx.Constant");
  state.addTypes(scalarType);
  state.addAttribute("value", attr);
  return rewriter.create(state)->getResult(0);
}

/// True when \p type is a static tensor of one element (rank 0, or a
/// degenerate shape such as `tensor<1x1xf32>`).
static bool isSingleElement(mlir::RankedTensorType type) {
  return type.hasStaticShape() && type.getNumElements() == 1;
}

static mlir::Value reshapeTo(mlir::PatternRewriter &rewriter,
                             mlir::Location loc, mlir::Value src,
                             mlir::RankedTensorType dstType) {
  if (src.getType() == dstType)
    return src;
  llvm::SmallVector<mlir::Value> dims;
  for (int64_t dim : dstType.getShape())
    dims.push_back(mlir::arith::ConstantIndexOp::create(rewriter, loc, dim));
  auto shapeType =
      mlir::RankedTensorType::get({dstType.getRank()}, rewriter.getIndexType());
  mlir::Value shape =
      mlir::tensor::FromElementsOp::create(rewriter, loc, shapeType, dims);
  return mlir::tensor::ReshapeOp::create(rewriter, loc, dstType, src, shape)
      .getResult();
}

/// Fold the last axis, repeating until the value is tensor<1xT>. One axis per
/// reduce matches the HIP reduce lowering, which infers a single reduced
/// axis from the trailing shape. The last fold keeps its axis (keepdims), so
/// a rank-1 input of N elements, or a leading extent other than 1, also ends
/// as [1]; a [1, ...] input stops at [1] without reducing the unit axis.
/// A static input is first reshaped to two axes (or one), see below.
template <typename ReduceOp>
static mlir::Value reduceToScalar(mlir::PatternRewriter &rewriter,
                                  mlir::Location loc, mlir::Value context,
                                  mlir::Value input) {
  mlir::Value current = input;
  auto inputType = mlir::cast<mlir::RankedTensorType>(input.getType());
  auto elemType = inputType.getElementType();
  auto isOneElementVector = [](mlir::RankedTensorType type) {
    return type.getRank() == 1 && type.getDimSize(0) == 1;
  };
  // A static input is viewed as [outer, inner] first, so the range takes two
  // launches whatever the rank: inner is the longest run of trailing axes
  // that still leaves kMinPartials rows for the first reduction to spread
  // over the GPU. With fewer rows than that even for the last axis alone,
  // one reduction over all elements.
  constexpr int64_t kMinPartials = 256;
  if (inputType.hasStaticShape() && inputType.getRank() >= 2 &&
      inputType.getNumElements() > 0) {
    int64_t total = inputType.getNumElements();
    int64_t inner = 1, chosen = 0;
    for (int64_t axis = inputType.getRank() - 1; axis >= 1; --axis) {
      inner *= inputType.getDimSize(axis);
      if (total / inner < kMinPartials)
        break;
      chosen = inner;
    }
    llvm::SmallVector<int64_t, 2> view;
    if (chosen > 0)
      view = {total / chosen, chosen};
    else
      view = {total};
    current = reshapeTo(rewriter, loc, current,
                        mlir::RankedTensorType::get(view, elemType));
  }
  if (mlir::cast<mlir::RankedTensorType>(current.getType()).getRank() == 0)
    current = reshapeTo(rewriter, loc, current,
                        mlir::RankedTensorType::get({1}, elemType));
  while (!isOneElementVector(
      mlir::cast<mlir::RankedTensorType>(current.getType()))) {
    auto curType = mlir::cast<mlir::RankedTensorType>(current.getType());
    int64_t axis = curType.getRank() - 1;
    bool keep = curType.getRank() == 1;
    llvm::SmallVector<int64_t> outShape(curType.getShape().drop_back());
    if (keep)
      outShape.push_back(1);
    auto outType = mlir::RankedTensorType::get(outShape, elemType);
    mlir::Value init = createEmptyTensor(rewriter, loc, outType, current);

    auto axesType = mlir::RankedTensorType::get({1}, rewriter.getI64Type());
    llvm::SmallVector<int64_t, 1> axesVec = {axis};
    auto axesAttr = mlir::DenseIntElementsAttr::get(axesType, axesVec);
    mlir::Value axes =
        mlir::arith::ConstantOp::create(rewriter, loc, axesType, axesAttr);

    auto reduced =
        ReduceOp::create(rewriter, loc, context, current, axes, init,
                         rewriter.getI64IntegerAttr(keep ? 1 : 0),
                         rewriter.getI64IntegerAttr(/*noop_with_empty_axes=*/0),
                         getConstantReducedAxesAttr(rewriter, current, axes,
                                                    /*noopWithEmptyAxes=*/0));
    current = reduced->getResult(0);
  }
  return current;
}

static mlir::Value castSameShape(mlir::PatternRewriter &rewriter,
                                 mlir::Location loc, mlir::Value context,
                                 mlir::Value input, mlir::Type elemType,
                                 int64_t onnxTo) {
  auto srcType = mlir::cast<mlir::RankedTensorType>(input.getType());
  auto dstType = mlir::RankedTensorType::get(srcType.getShape(), elemType);
  mlir::Value init = createEmptyTensor(rewriter, loc, dstType, input);
  auto casted = mlir::hip::CastOp::create(rewriter, loc, context, input, init,
                                          rewriter.getI64IntegerAttr(onnxTo));
  return casted->getResult(0);
}

/// span / 255 rounded once, as the reference divides, from element-wise ops
/// the rocMLIR fusion takes (it has no float division; hip.div becomes a
/// multiply by the reciprocal, which differs from span / 255 by one unit for
/// some spans). With r = 1/255 in f32 and q0 = span * r:
///   rho = (span - q0 * 256) + q0 = span - 255 * q0
/// is exact for span >= 0: q0 * 256 is exact, and each subtraction cancels
/// two values within a factor of two of each other (Sterbenz). Then
/// q0 + rho * r is span / 255 correctly rounded: the error of rho * r is far
/// below the distance from span / 255 to any rounding boundary, which is at
/// least half a unit / 255 because a quotient by 255 is never a midpoint.
static mlir::Value divideBy255(mlir::PatternRewriter &rewriter,
                               mlir::Location loc, mlir::Value context,
                               mlir::Value span) {
  auto type = mlir::cast<mlir::RankedTensorType>(span.getType());
  auto binary = [&](auto opTag, mlir::Value lhs, mlir::Value rhs) {
    using OpT = decltype(opTag);
    mlir::Value init = createEmptyTensor(rewriter, loc, type, lhs);
    return OpT::create(rewriter, loc, context, lhs, rhs, init)->getResult(0);
  };
  mlir::Value r =
      buildScalarConstant(rewriter, loc, llvm::APFloat(1.0f / 255.0f));
  mlir::Value c256 = buildScalarConstant(rewriter, loc, llvm::APFloat(256.0f));
  mlir::Value q0 = binary(mlir::hip::MulOp{}, span, r);
  mlir::Value scaled = binary(mlir::hip::MulOp{}, q0, c256);
  mlir::Value diff = binary(mlir::hip::SubOp{}, span, scaled);
  mlir::Value rho = binary(mlir::hip::AddOp{}, diff, q0);
  mlir::Value correction = binary(mlir::hip::MulOp{}, rho, r);
  return binary(mlir::hip::AddOp{}, q0, correction);
}

/// onnx.DynamicQuantizeLinear -> reductions + hip.quantize_linear.
struct DynamicQuantizeLinearToHip : public mlir::RewritePattern {
  DynamicQuantizeLinearToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.DynamicQuantizeLinear", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

mlir::LogicalResult DynamicQuantizeLinearToHip::matchAndRewrite(
    mlir::Operation *op, mlir::PatternRewriter &rewriter) const {
  if (op->getNumOperands() != 1 || op->getNumResults() != 3)
    return rewriter.notifyMatchFailure(
        op, "DynamicQuantizeLinear expects 1 input and 3 results");

  auto inputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  auto yType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  auto scaleType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(1).getType());
  auto zpType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(2).getType());
  // The importer types a scale or zero point that nothing reads as `none`.
  // Such a result is computed at its ONNX type and dropped.
  auto droppedResult = [&](unsigned index) {
    return mlir::isa<mlir::NoneType>(op->getResult(index).getType()) &&
           op->getResult(index).use_empty();
  };
  if (!scaleType && droppedResult(1))
    scaleType = mlir::RankedTensorType::get({}, rewriter.getF32Type());
  if (!zpType && droppedResult(2))
    zpType = mlir::RankedTensorType::get(
        {}, mlir::IntegerType::get(rewriter.getContext(), 8,
                                   mlir::IntegerType::Unsigned));
  if (!inputType || !yType || !scaleType || !zpType)
    return rewriter.notifyMatchFailure(
        op, "DynamicQuantizeLinear requires ranked tensors");
  if (!inputType.getElementType().isF32())
    return rewriter.notifyMatchFailure(
        op, "DynamicQuantizeLinear input must be f32");
  if (!yType.getElementType().isUnsignedInteger(8) ||
      yType.getShape() != inputType.getShape())
    return rewriter.notifyMatchFailure(
        op, "DynamicQuantizeLinear y must be ui8 with the input shape");
  if (!scaleType.getElementType().isF32() || !isSingleElement(scaleType))
    return rewriter.notifyMatchFailure(
        op, "DynamicQuantizeLinear y_scale must be a single f32 element");
  if (!zpType.getElementType().isUnsignedInteger(8) || !isSingleElement(zpType))
    return rewriter.notifyMatchFailure(
        op, "DynamicQuantizeLinear y_zero_point must be a single ui8 element");

  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return mlir::failure();
  mlir::Value context = *ctxOrFailure;
  mlir::Location loc = op->getLoc();
  mlir::Value input = op->getOperand(0);

  const bool nonNegative = isKnownNonNegative(input);
  mlir::Value xMax =
      reduceToScalar<mlir::hip::ReduceMaxOp>(rewriter, loc, context, input);

  auto scalarF32 = mlir::RankedTensorType::get({1}, rewriter.getF32Type());
  mlir::Value zero = buildScalarConstant(rewriter, loc, llvm::APFloat(0.0f));
  mlir::Value one = buildScalarConstant(rewriter, loc, llvm::APFloat(1.0f));
  mlir::Value c255 = buildScalarConstant(rewriter, loc, llvm::APFloat(255.0f));

  auto scalarInit = [&](mlir::Value like) {
    return createEmptyTensor(rewriter, loc, scalarF32, like);
  };

  // Force the range through 0, matching the ONNX reference (an all-positive
  // tensor still has x_min 0, an all-negative tensor still has x_max 0). A
  // non-negative input has x_min 0 and x_max >= 0 already.
  mlir::Value minAdj, span;
  if (nonNegative) {
    span = xMax;
  } else {
    mlir::Value xMin =
        reduceToScalar<mlir::hip::ReduceMinOp>(rewriter, loc, context, input);
    minAdj = mlir::hip::MinOp::create(rewriter, loc, scalarF32, context, xMin,
                                      zero, scalarInit(xMin))
                 ->getResult(0);
    mlir::Value maxAdj =
        mlir::hip::MaxOp::create(rewriter, loc, scalarF32, context, xMax, zero,
                                 scalarInit(xMax))
            ->getResult(0);
    span = mlir::hip::SubOp::create(rewriter, loc, context, maxAdj, minAdj,
                                    scalarInit(maxAdj))
               ->getResult(0);
  }
  mlir::Value scaleRaw = divideBy255(rewriter, loc, context, span);

  // A zero span (every element is 0) is defined as scale 1, not a division
  // by zero in the zero-point formula.
  auto i1Type = mlir::RankedTensorType::get({1}, rewriter.getI1Type());
  mlir::Value eqInit = createEmptyTensor(rewriter, loc, i1Type, scaleRaw);
  mlir::Value isZero =
      mlir::hip::EqualOp::create(rewriter, loc, context, scaleRaw, zero, eqInit)
          ->getResult(0);
  mlir::Value scale =
      mlir::hip::WhereOp::create(rewriter, loc, context, isZero, one, scaleRaw,
                                 scalarInit(scaleRaw))
          ->getResult(0);

  mlir::Value zpUi8;
  if (nonNegative) {
    auto zpVecType = mlir::RankedTensorType::get({1}, zpType.getElementType());
    zpUi8 = mlir::hip::ConstantOp::create(
        rewriter, loc, zpVecType,
        mlir::DenseElementsAttr::get(
            zpVecType, rewriter.getIntegerAttr(zpType.getElementType(), 0)));
  } else {
    mlir::Value negMin = mlir::hip::SubOp::create(rewriter, loc, context, zero,
                                                  minAdj, scalarInit(minAdj))
                             ->getResult(0);
    mlir::Value zpDiv = mlir::hip::DivOp::create(rewriter, loc, context, negMin,
                                                 scale, scalarInit(negMin))
                            ->getResult(0);
    mlir::Value zpRound =
        mlir::hip::RoundOp::create(rewriter, loc, scalarF32, context, zpDiv,
                                   scalarInit(zpDiv))
            ->getResult(0);
    mlir::Value zpHi =
        mlir::hip::MinOp::create(rewriter, loc, scalarF32, context, zpRound,
                                 c255, scalarInit(zpRound))
            ->getResult(0);
    mlir::Value zpLo =
        mlir::hip::MaxOp::create(rewriter, loc, scalarF32, context, zpHi, zero,
                                 scalarInit(zpHi))
            ->getResult(0);

    // ONNX UINT8 is datatype 2, INT32 is 6. hip.cast selects the kernel from
    // the buffer element types; `to` records the ONNX destination code.
    mlir::Value zpI32 =
        castSameShape(rewriter, loc, context, zpLo, rewriter.getI32Type(),
                      /*onnxTo=*/6);
    zpUi8 = castSameShape(rewriter, loc, context, zpI32,
                          zpType.getElementType(), /*onnxTo=*/2);
  }

  mlir::Value yInit = createEmptyTensor(rewriter, loc, yType, input);
  // Per-tensor quantization. Axis 0 is in range for every non-scalar input,
  // including rank 1. HipToTosa checks the axis before it notices that the
  // scale and zero point are scalars, so axis 1 rejects a vector.
  auto quantized = mlir::hip::QuantizeLinearOp::create(
      rewriter, loc, mlir::TypeRange{yType}, context, input, scale, zpUi8,
      yInit, rewriter.getI64IntegerAttr(/*axis=*/0),
      rewriter.getI64IntegerAttr(/*block_size=*/0),
      rewriter.getI64IntegerAttr(/*precision=*/0),
      rewriter.getI64IntegerAttr(/*saturate=*/1));
  quantized->setAttr(kExactQuantizeAttrName, rewriter.getUnitAttr());

  mlir::Value results[] = {quantized->getResult(0),
                           reshapeTo(rewriter, loc, scale, scaleType),
                           reshapeTo(rewriter, loc, zpUi8, zpType)};
  for (auto [index, value] : llvm::enumerate(results))
    if (!droppedResult(index))
      rewriter.replaceAllUsesWith(op->getResult(index), value);
  rewriter.eraseOp(op);
  return mlir::success();
}

/// True when \p value is the scale of a DynamicQuantizeLinear: result 1 of
/// the ONNX op, or, once converted, a reshape of the one-element scale that
/// the exact quantize reads.
static bool isDynamicQuantizeScale(mlir::Value value) {
  mlir::Value src = lookThroughReshapes(value);
  mlir::Operation *def = src.getDefiningOp();
  if (def && def->getName().getStringRef() == "onnx.DynamicQuantizeLinear" &&
      def->getNumResults() == 3 && def->getResult(1) == src)
    return true;
  return llvm::any_of(src.getUsers(), [&](mlir::Operation *user) {
    auto q = mlir::dyn_cast<mlir::hip::QuantizeLinearOp>(user);
    return q && q.getScale() == src && q->hasAttr(kExactQuantizeAttrName);
  });
}

/// onnx.Mul of a rank-0 DynamicQuantizeLinear scale and another rank-0 f32
/// value (the weight scale of the ConvInteger / MatMulInteger it feeds):
/// computed on tensor<1xf32>, so the rocMLIR fusion takes it into the kernel
/// that computes the scale. As a rank-0 op it would be a HIP launch of its own
/// for every layer.
struct DynamicQuantizeScaleMulToHip : public mlir::RewritePattern {
  DynamicQuantizeScaleMulToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Mul", /*benefit=*/2, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 2 || op->getNumResults() != 1)
      return mlir::failure();
    auto isRankZeroF32 = [](mlir::Value v) {
      auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
      return type && type.getRank() == 0 && type.getElementType().isF32();
    };
    mlir::Value lhs = op->getOperand(0), rhs = op->getOperand(1);
    if (!isRankZeroF32(op->getResult(0)) || !isRankZeroF32(lhs) ||
        !isRankZeroF32(rhs))
      return mlir::failure();
    if (!isDynamicQuantizeScale(lhs) && !isDynamicQuantizeScale(rhs))
      return mlir::failure();

    auto ctxOrFailure = getContextArg(op, rewriter);
    if (mlir::failed(ctxOrFailure))
      return mlir::failure();
    mlir::Value context = *ctxOrFailure;
    mlir::Location loc = op->getLoc();
    auto vecType = mlir::RankedTensorType::get({1}, rewriter.getF32Type());
    // A constant operand becomes a one-element constant rather than a reshape
    // the kernel would read as a buffer.
    auto toVector = [&](mlir::Value v) -> mlir::Value {
      if (auto attr = mlir::dyn_cast_if_present<mlir::DenseFPElementsAttr>(
              getInlineConstantAttr(v));
          attr && attr.getNumElements() == 1)
        return mlir::hip::ConstantOp::create(
            rewriter, loc, vecType,
            mlir::DenseElementsAttr::get(
                vecType, *attr.getValues<llvm::APFloat>().begin()));
      return reshapeTo(rewriter, loc, v, vecType);
    };
    mlir::Value a = toVector(lhs);
    mlir::Value b = toVector(rhs);
    mlir::Value init = createEmptyTensor(rewriter, loc, vecType, a);
    mlir::Value product =
        mlir::hip::MulOp::create(rewriter, loc, context, a, b, init)
            ->getResult(0);
    rewriter.replaceOp(op, reshapeTo(rewriter, loc, product,
                                     mlir::cast<mlir::RankedTensorType>(
                                         op->getResult(0).getType())));
    return mlir::success();
  }
};

} // namespace

void populateDynamicQuantizeLinearConversionPatterns(
    RewritePatternSet &patterns, MLIRContext *ctx) {
  patterns.add<DynamicQuantizeLinearToHip, DynamicQuantizeScaleMulToHip>(ctx);
}

} // namespace hip
} // namespace mlir
