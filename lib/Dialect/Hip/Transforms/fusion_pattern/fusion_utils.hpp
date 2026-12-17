/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- fusion_utils.hpp - helpers shared by hip-fusion-transform patterns -===//
#pragma once

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cmath>
#include <cstdint>
#include <optional>

namespace hip {
namespace fusion_transform {

inline void retargetShapeQueries(mlir::PatternRewriter &rewriter,
                                 mlir::Value from, mlir::Value to) {
  rewriter.replaceUsesWithIf(from, to, [](mlir::OpOperand &operand) {
    return mlir::isa<mlir::tensor::DimOp>(operand.getOwner());
  });
}

/// True when every use of `value` is either `consumer` or a tensor.dim.
/// tensor.dim only reads the type, so a fusion that preserves the type may
/// retarget it. A consumer that reads `value` twice is not a single use.
inline bool hasSingleValueUse(mlir::Value value, mlir::Operation *consumer) {
  mlir::Operation *seen = nullptr;
  for (mlir::OpOperand &use : value.getUses()) {
    if (mlir::isa<mlir::tensor::DimOp>(use.getOwner()))
      continue;
    if (seen)
      return false;
    seen = use.getOwner();
  }
  return seen == consumer;
}

/// The op that defines `value` when it is an `OpTy` whose only value use is
/// `consumer`.
template <typename OpTy>
OpTy singleUseDef(mlir::Value value, mlir::Operation *consumer) {
  if (!value)
    return {};
  auto op = value.getDefiningOp<OpTy>();
  return op && hasSingleValueUse(value, consumer) ? op : OpTy();
}

inline std::optional<llvm::APFloat>
singleFloatValue(mlir::DenseElementsAttr attr) {
  if (!attr || attr.getNumElements() != 1 ||
      !mlir::isa<mlir::FloatType>(attr.getElementType()))
    return std::nullopt;
  return *attr.getValues<llvm::APFloat>().begin();
}

inline std::optional<llvm::APFloat>
getScalarFloatConstantValue(mlir::Value value) {
  mlir::Type type = value.getType();
  if (auto shaped = mlir::dyn_cast<mlir::ShapedType>(type)) {
    if (!mlir::isa<mlir::RankedTensorType>(shaped) ||
        !shaped.hasStaticShape() || shaped.getNumElements() != 1)
      return std::nullopt;
    type = shaped.getElementType();
  }
  auto floatType = mlir::dyn_cast<mlir::FloatType>(type);
  if (!floatType)
    return std::nullopt;

  mlir::Operation *def = value.getDefiningOp();
  if (!def)
    return std::nullopt;
  if (auto constant = mlir::dyn_cast<mlir::hip::ConstantOp>(def))
    return singleFloatValue(mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
        constant.getValueAttr()));
  if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(def)) {
    if (auto scalar = mlir::dyn_cast<mlir::FloatAttr>(constant.getValue()))
      return scalar.getValue();
    return singleFloatValue(
        mlir::dyn_cast<mlir::DenseElementsAttr>(constant.getValue()));
  }
  if (auto splat = mlir::dyn_cast<mlir::tensor::SplatOp>(def))
    return getScalarFloatConstantValue(splat.getInput());

  mlir::Value input;
  llvm::APFloat::roundingMode rounding = llvm::APFloat::rmNearestTiesToEven;
  if (auto cast = mlir::dyn_cast<mlir::hip::CastOp>(def)) {
    input = cast.getInput();
    auto inputType = mlir::dyn_cast<mlir::ShapedType>(input.getType());
    // The bf16 runtime conversion passes through f32.
    if (inputType && inputType.getElementType().isF64() && floatType.isBF16())
      return std::nullopt;
  } else if (auto trunc = mlir::dyn_cast<mlir::arith::TruncFOp>(def)) {
    input = trunc.getIn();
    if (auto mode = trunc.getRoundingmode()) {
      switch (*mode) {
      case mlir::arith::RoundingMode::to_nearest_even:
        break;
      case mlir::arith::RoundingMode::downward:
        rounding = llvm::APFloat::rmTowardNegative;
        break;
      case mlir::arith::RoundingMode::upward:
        rounding = llvm::APFloat::rmTowardPositive;
        break;
      case mlir::arith::RoundingMode::toward_zero:
        rounding = llvm::APFloat::rmTowardZero;
        break;
      case mlir::arith::RoundingMode::to_nearest_away:
        rounding = llvm::APFloat::rmNearestTiesToAway;
        break;
      }
    }
  } else if (auto ext = mlir::dyn_cast<mlir::arith::ExtFOp>(def)) {
    input = ext.getIn();
  } else {
    return std::nullopt;
  }
  std::optional<llvm::APFloat> result = getScalarFloatConstantValue(input);
  if (!result)
    return std::nullopt;
  bool lostInfo = false;
  result->convert(floatType.getFloatSemantics(), rounding, &lostInfo);
  return result;
}

/// Read a scalar or statically one-element floating-point constant, applying
/// supported casts before returning its value in double precision. A
/// hip.reciprocal or hip.sqrt of such a constant is evaluated too, except the
/// reciprocal of zero and the square root of a negative value.
inline std::optional<double> getScalarFloatConstant(mlir::Value value) {
  if (auto reciprocal = value.getDefiningOp<mlir::hip::ReciprocalOp>()) {
    std::optional<double> input = getScalarFloatConstant(reciprocal.getX());
    if (!input || *input == 0.0)
      return std::nullopt;
    return 1.0 / *input;
  }
  if (auto sqrt = value.getDefiningOp<mlir::hip::SqrtOp>()) {
    std::optional<double> input = getScalarFloatConstant(sqrt.getX());
    if (!input || *input < 0.0)
      return std::nullopt;
    return std::sqrt(*input);
  }
  std::optional<llvm::APFloat> result = getScalarFloatConstantValue(value);
  if (!result)
    return std::nullopt;
  bool lostInfo = false;
  result->convert(llvm::APFloat::IEEEdouble(),
                  llvm::APFloat::rmNearestTiesToEven, &lostInfo);
  return result->convertToDouble();
}

/// The value of a statically one-element integer constant, extended by the
/// signedness of its element type.
inline std::optional<int64_t> getScalarIntConstant(mlir::Value value) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape() || type.getNumElements() != 1)
    return std::nullopt;
  auto intType = mlir::dyn_cast<mlir::IntegerType>(type.getElementType());
  if (!intType)
    return std::nullopt;
  mlir::DenseElementsAttr attr;
  mlir::Operation *def = value.getDefiningOp();
  if (auto constant = mlir::dyn_cast_or_null<mlir::hip::ConstantOp>(def))
    attr = mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
        constant.getValueAttr());
  else if (auto constant = mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(def))
    attr = mlir::dyn_cast<mlir::DenseElementsAttr>(constant.getValue());
  if (!attr)
    return std::nullopt;
  llvm::APInt v = *attr.getValues<llvm::APInt>().begin();
  return intType.isUnsigned() ? static_cast<int64_t>(v.getZExtValue())
                              : v.getSExtValue();
}

/// Like getScalarFloatConstant, and also reads a one-element constant behind a
/// per-tensor `hip.dequantize_linear` as (q - zero_point) * scale. A quantized
/// graph stores the coefficients of an activation chain that way.
inline std::optional<double>
getScalarFloatConstantOrDequantized(mlir::Value value) {
  auto dq = value.getDefiningOp<mlir::hip::DequantizeLinearOp>();
  if (!dq)
    return getScalarFloatConstant(value);
  if (dq.getPackedInt4())
    return std::nullopt;
  std::optional<int64_t> q = getScalarIntConstant(dq.getInput());
  std::optional<double> scale = getScalarFloatConstant(dq.getScale());
  if (!q || !scale)
    return std::nullopt;
  int64_t zeroPoint = 0;
  if (mlir::Value zp = dq.getZeroPoint()) {
    std::optional<int64_t> z = getScalarIntConstant(zp);
    if (!z)
      return std::nullopt;
    zeroPoint = *z;
  }
  return static_cast<double>(*q - zeroPoint) * *scale;
}

/// True when two quantization scales are one value or equal one-element float
/// constants.
inline bool sameQuantScale(mlir::Value a, mlir::Value b) {
  if (a == b)
    return true;
  std::optional<double> va = getScalarFloatConstant(a);
  std::optional<double> vb = getScalarFloatConstant(b);
  return va && vb && *va == *vb;
}

/// True when two optional zero points are one value or equal one-element
/// integer constants; an absent zero point is 0.
inline bool sameQuantZeroPoint(mlir::Value a, mlir::Value b) {
  if (a == b)
    return true;
  std::optional<int64_t> va =
      a ? getScalarIntConstant(a) : std::optional<int64_t>(0);
  std::optional<int64_t> vb =
      b ? getScalarIntConstant(b) : std::optional<int64_t>(0);
  return va && vb && *va == *vb;
}

/// True when a quantize or dequantize uses one scale and zero point for the
/// whole tensor.
template <typename QdqOp> bool isPerTensorQdq(QdqOp op) {
  auto scaleType =
      mlir::dyn_cast<mlir::RankedTensorType>(op.getScale().getType());
  return scaleType && scaleType.hasStaticShape() &&
         scaleType.getNumElements() == 1 && op.getBlockSize() == 0 &&
         !op.getPackedInt4();
}

/// The value a requantization round trip restores, else `value` itself.
///
/// A quantized graph stores every intermediate of an elementwise chain as
///   %q = hip.quantize_linear(%ctx) ins(%v, %s) zero_point(%z) outs(...)
///   %value = hip.dequantize_linear(%ctx) ins(%q, %s) zero_point(%z) outs(...)
/// When both use one per-tensor scale and zero point, %q is read only by the
/// dequantize and %value only by `consumer`, the pair is looked through: %v
/// is returned and the dequantize, then the quantize, are appended to `ops`.
/// A fusion that does so drops the rounding of %v to the quantized grid.
inline mlir::Value
lookThroughRequantization(mlir::Value value, mlir::Operation *consumer,
                          llvm::SmallVectorImpl<mlir::Operation *> &ops) {
  auto dq = value.getDefiningOp<mlir::hip::DequantizeLinearOp>();
  if (!dq || !hasSingleValueUse(value, consumer) || !isPerTensorQdq(dq))
    return value;
  auto q = dq.getInput().getDefiningOp<mlir::hip::QuantizeLinearOp>();
  if (!q || !hasSingleValueUse(dq.getInput(), dq) || !isPerTensorQdq(q) ||
      !sameQuantScale(q.getScale(), dq.getScale()) ||
      !sameQuantZeroPoint(q.getZeroPoint(), dq.getZeroPoint()) ||
      q.getInput().getType() != value.getType())
    return value;
  ops.push_back(dq);
  ops.push_back(q);
  return q.getInput();
}

/// True when `a` and `b` are one value, or two `hip.dequantize_linear` of one
/// quantized tensor with the same parameters: a quantized graph dequantizes a
/// shared tensor once per consumer.
inline bool sameValueModuloDequantize(mlir::Value a, mlir::Value b) {
  if (a == b)
    return true;
  if (!a || !b || a.getType() != b.getType())
    return false;
  auto da = a.getDefiningOp<mlir::hip::DequantizeLinearOp>();
  auto db = b.getDefiningOp<mlir::hip::DequantizeLinearOp>();
  return da && db && da.getInput() == db.getInput() &&
         sameQuantScale(da.getScale(), db.getScale()) &&
         sameQuantZeroPoint(da.getZeroPoint(), db.getZeroPoint()) &&
         da.getAxis() == db.getAxis() &&
         da.getBlockSize() == db.getBlockSize() &&
         da.getPackedInt4() == db.getPackedInt4();
}

/// Erase `ops` once nothing reads them, in whatever order that allows, then
/// the destinations that only fed them. Fusions append the ops of a matched
/// chain as they are found, which is not always consumers first.
inline void eraseDeadChain(mlir::PatternRewriter &rewriter,
                           llvm::ArrayRef<mlir::Operation *> ops) {
  llvm::SmallVector<mlir::Operation *> inits;
  for (mlir::Operation *op : ops)
    if (auto dps =
            mlir::dyn_cast_or_null<mlir::DestinationStyleOpInterface>(op))
      for (mlir::Value init : dps.getDpsInits())
        if (mlir::Operation *def = init.getDefiningOp())
          inits.push_back(def);
  llvm::SmallVector<mlir::Operation *> pending;
  for (mlir::Operation *op : ops)
    if (op && !llvm::is_contained(pending, op))
      pending.push_back(op);
  bool progress = true;
  while (progress && !pending.empty()) {
    progress = false;
    for (auto it = pending.begin(); it != pending.end();) {
      if ((*it)->use_empty()) {
        rewriter.eraseOp(*it);
        it = pending.erase(it);
        progress = true;
      } else {
        ++it;
      }
    }
  }
  llvm::SmallVector<mlir::Operation *> seen;
  for (mlir::Operation *def : inits)
    if (!llvm::is_contained(seen, def)) {
      seen.push_back(def);
      if (mlir::isOpTriviallyDead(def))
        rewriter.eraseOp(def);
    }
}

/// a copy of op reading newInput wherever op reads oldInput, writing into
/// newInit if op has a DPS init, and producing resultType
///
/// Every other operand and every attribute carries over, so the copy computes
/// the same thing on the new input. op must have a single result and at most
/// one DPS init.
inline mlir::Value
rebuildOnInputValue(mlir::PatternRewriter &rewriter, mlir::Operation *op,
                    mlir::Value oldInput, mlir::Value newInput,
                    mlir::Value newInit, mlir::Type resultType) {
  llvm::SmallVector<mlir::Value> operands(op->getOperands());
  for (mlir::Value &operand : operands)
    if (operand == oldInput)
      operand = newInput;

  // Done after the substitution above rather than folded into it: the init is
  // never the replaced input, so the two never touch the same operand.
  if (auto dps = mlir::dyn_cast<mlir::DestinationStyleOpInterface>(op))
    operands[dps.getDpsInitsMutable()[0].getOperandNumber()] = newInit;

  // Built generically because the mechanism is not tied to one op: the name,
  // the attributes and the remaining operands are all taken from op.
  mlir::OperationState state(op->getLoc(), op->getName());
  state.addOperands(operands);
  state.addTypes(resultType);
  state.addAttributes(op->getAttrs());
  return rewriter.create(state)->getResult(0);
}

} // namespace fusion_transform
} // namespace hip
