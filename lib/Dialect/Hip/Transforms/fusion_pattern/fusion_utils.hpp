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
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cmath>
#include <optional>

namespace hip {
namespace fusion_transform {

/// A conv between a hip.dequantize_linear and a hip.quantize_linear, on either
/// operand or on the result.
inline bool isQuantizedConv(mlir::hip::ConvOp conv) {
  auto fromDequant = [](mlir::Value v) {
    return v.getDefiningOp<mlir::hip::DequantizeLinearOp>() != nullptr;
  };
  return fromDequant(conv.getInput()) || fromDequant(conv.getWeights()) ||
         llvm::any_of(conv->getUsers(), [](mlir::Operation *user) {
           return mlir::isa<mlir::hip::QuantizeLinearOp>(user);
         });
}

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

/// The f16 source of a widening f16 -> f32 hip.cast on `ctx` defining `v`, or
/// null. The widening is exact, so an op reading the source sees the same
/// values.
inline mlir::hip::CastOp widenedF16Cast(mlir::Value v, mlir::Value ctx) {
  auto cast = v.getDefiningOp<mlir::hip::CastOp>();
  if (!cast || cast.getCtx() != ctx)
    return nullptr;
  auto src = mlir::dyn_cast<mlir::RankedTensorType>(cast.getInput().getType());
  auto dst = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!src || !dst || !src.getElementType().isF16() ||
      !dst.getElementType().isF32())
    return nullptr;
  return cast;
}

/// The only value reader of the f32 tensor `v` when it is an f32 -> f16
/// hip.cast on `ctx`, or null. An op that rounds its f32 result once can write
/// f16 directly and get the bytes the f32 store plus the cast produced.
inline mlir::hip::CastOp narrowingF16User(mlir::Value v, mlir::Value ctx) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!type || !type.getElementType().isF32())
    return nullptr;
  mlir::hip::CastOp cast;
  for (mlir::Operation *user : v.getUsers())
    if (!mlir::isa<mlir::tensor::DimOp>(user))
      cast = mlir::dyn_cast<mlir::hip::CastOp>(user);
  if (!cast || cast.getCtx() != ctx || !hasSingleValueUse(v, cast))
    return nullptr;
  auto out = mlir::dyn_cast<mlir::RankedTensorType>(cast.getType(0));
  if (!out || !out.getElementType().isF16())
    return nullptr;
  return cast;
}

/// Erases `cast` (and its init when that becomes dead) if its result is only
/// shape-queried, pointing those queries at its same-shaped input. Returns
/// whether it erased. The cast is erased with its first call, so a caller
/// whose operands may share one cast must visit each cast once.
inline bool eraseCastIfOnlyQueried(mlir::PatternRewriter &rewriter,
                                   mlir::hip::CastOp cast) {
  mlir::Value result = cast->getResult(0);
  if (!llvm::all_of(result.getUsers(), [](mlir::Operation *user) {
        return mlir::isa<mlir::tensor::DimOp>(user);
      }))
    return false;
  retargetShapeQueries(rewriter, result, cast.getInput());
  mlir::Operation *init = cast.getOutput().getDefiningOp();
  rewriter.eraseOp(cast);
  if (init && mlir::isOpTriviallyDead(init))
    rewriter.eraseOp(init);
  return true;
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
