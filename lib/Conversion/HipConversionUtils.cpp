/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Conversion/HipConversionUtils.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipShapeUtils.h"

#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

#include <cmath>

namespace mlir::hip {

bool isResultTypeCompatibleWithInferredShape(
    RankedTensorType resultType, llvm::ArrayRef<int64_t> inferredShape) {
  if (resultType.getRank() != static_cast<int64_t>(inferredShape.size()))
    return false;
  for (auto [actual, inferred] :
       llvm::zip_equal(resultType.getShape(), inferredShape)) {
    if (!ShapedType::isDynamic(actual) && !ShapedType::isDynamic(inferred) &&
        actual != inferred)
      return false;
  }
  return true;
}

FailureOr<Value> createBroadcastEmptyTensor(OpBuilder &builder, Location loc,
                                            RankedTensorType resultType,
                                            ValueRange operands) {
  llvm::SmallVector<llvm::ArrayRef<int64_t>> staticShapes;
  staticShapes.reserve(operands.size());
  for (Value operand : operands) {
    auto ranked = dyn_cast<RankedTensorType>(operand.getType());
    if (!ranked)
      return failure();
    staticShapes.push_back(ranked.getShape());
  }

  FailureOr<llvm::SmallVector<int64_t>> inferredShape =
      inferBroadcastShape(staticShapes, [&] { return emitError(loc); });
  if (failed(inferredShape) ||
      !isResultTypeCompatibleWithInferredShape(resultType, *inferredShape))
    return failure();

  // Use the same extents for the destination and result shape queries.
  // Before: empty(dim(a, 0)) for a: tensor<?xf32>, b: tensor<?xf32>.
  // After:  empty(select(dim(a, 0) == 1, dim(b, 0), dim(a, 0))).
  // A folded extent can contradict the imported result type. Keep all new
  // operations detached until these checks pass.
  Block pending;
  OpBuilder shapeBuilder(builder.getContext());
  shapeBuilder.setInsertionPointToEnd(&pending);
  auto shape = reifyBroadcastResultShape(shapeBuilder, loc, operands,
                                         [&] { return emitError(loc); });
  if (failed(shape))
    return failure();

  llvm::SmallVector<Value> dynSizes;
  for (auto [extent, inferred] :
       llvm::zip_equal(resultType.getShape(), *shape)) {
    auto constant = getConstantIntValue(inferred);
    if (constant && (*constant < 0 ||
                     (!ShapedType::isDynamic(extent) && extent != *constant)))
      return failure();
    if (ShapedType::isDynamic(extent))
      dynSizes.push_back(
          getValueOrCreateConstantIndexOp(shapeBuilder, loc, inferred));
  }
  Value result =
      tensor::EmptyOp::create(shapeBuilder, loc, resultType, dynSizes);
  // Insert through the caller's builder to notify its listener.
  while (!pending.empty()) {
    Operation *op = &pending.front();
    op->remove();
    builder.insert(op);
  }
  return result;
}

FailureOr<Value> createReductionEmptyTensor(
    OpBuilder &builder, Location loc, RankedTensorType resultType, Value data,
    llvm::ArrayRef<int64_t> axes, int64_t keepdims, int64_t noopWithEmptyAxes) {
  // As in createBroadcastEmptyTensor, build detached until the checks pass.
  Block pending;
  OpBuilder shapeBuilder(builder.getContext());
  shapeBuilder.setInsertionPointToEnd(&pending);
  llvm::SmallVector<OpFoldResult> shape;
  if (failed(reifyReductionWithKeepdims(shapeBuilder, loc, data, axes, keepdims,
                                        noopWithEmptyAxes, shape)) ||
      static_cast<int64_t>(shape.size()) != resultType.getRank())
    return failure();

  llvm::SmallVector<Value> dynSizes;
  for (auto [extent, reified] : llvm::zip_equal(resultType.getShape(), shape)) {
    auto constant = getConstantIntValue(reified);
    if (constant && !ShapedType::isDynamic(extent) && extent != *constant)
      return failure();
    if (ShapedType::isDynamic(extent))
      dynSizes.push_back(
          getValueOrCreateConstantIndexOp(shapeBuilder, loc, reified));
  }
  Value result =
      tensor::EmptyOp::create(shapeBuilder, loc, resultType, dynSizes);
  while (!pending.empty()) {
    Operation *op = &pending.front();
    op->remove();
    builder.insert(op);
  }
  return result;
}

FailureOr<Value> createMatmulEmptyTensor(OpBuilder &builder, Location loc,
                                         RankedTensorType resultType, Value a,
                                         Value b, int64_t transA,
                                         int64_t transB) {
  // As in createBroadcastEmptyTensor, build detached until the checks pass.
  Block pending;
  OpBuilder shapeBuilder(builder.getContext());
  shapeBuilder.setInsertionPointToEnd(&pending);
  FailureOr<llvm::SmallVector<OpFoldResult>> shape = reifyMatmulShape(
      shapeBuilder, loc, a, b, transA, transB, [&] { return emitError(loc); });
  if (failed(shape) ||
      static_cast<int64_t>(shape->size()) != resultType.getRank())
    return failure();

  llvm::SmallVector<Value> dynSizes;
  for (auto [extent, reified] :
       llvm::zip_equal(resultType.getShape(), *shape)) {
    auto constant = getConstantIntValue(reified);
    if (constant && !ShapedType::isDynamic(extent) && extent != *constant)
      return failure();
    if (ShapedType::isDynamic(extent))
      dynSizes.push_back(
          getValueOrCreateConstantIndexOp(shapeBuilder, loc, reified));
  }
  Value result =
      tensor::EmptyOp::create(shapeBuilder, loc, resultType, dynSizes);
  while (!pending.empty()) {
    Operation *op = &pending.front();
    op->remove();
    builder.insert(op);
  }
  return result;
}

std::optional<ConstPowKind> classifyConstPow(double exponent) {
  if (!std::isfinite(exponent))
    return std::nullopt;
  if (exponent == 1.0)
    return ConstPowKind::Identity;
  if (exponent == 0.5)
    return ConstPowKind::Sqrt;
  if (exponent == -1.0)
    return ConstPowKind::Reciprocal;
  if (exponent == -0.5)
    return ConstPowKind::RsqrtChain;
  if (exponent == std::floor(exponent)) {
    if (exponent >= 2.0 && exponent <= static_cast<double>(kMaxConstPowUnroll))
      return ConstPowKind::MulChain;
    if (exponent <= -2.0 &&
        exponent >= -static_cast<double>(kMaxConstPowUnroll))
      return ConstPowKind::NegMulChain;
  }
  return ConstPowKind::Pow;
}

FailureOr<Value> emitConstPow(OpBuilder &builder, Location loc, Value ctx,
                              Value x, double exponent,
                              RankedTensorType resultType) {
  std::optional<ConstPowKind> kind = classifyConstPow(exponent);
  auto xType = dyn_cast<RankedTensorType>(x.getType());
  if (!kind || !xType || !resultType || !isa<hip::ContextType>(ctx.getType()))
    return failure();
  if (xType.getElementType() != resultType.getElementType() ||
      xType.getRank() != resultType.getRank())
    return failure();
  for (int64_t i : llvm::seq<int64_t>(xType.getRank()))
    if (!xType.isDynamicDim(i) && !resultType.isDynamicDim(i) &&
        xType.getDimSize(i) != resultType.getDimSize(i))
      return failure();

  if (*kind == ConstPowKind::Identity)
    return x;

  auto createInit = [&]() -> Value {
    SmallVector<Value> dynSizes;
    for (int64_t i : llvm::seq<int64_t>(resultType.getRank()))
      if (resultType.isDynamicDim(i))
        dynSizes.push_back(tensor::DimOp::create(builder, loc, x, i));
    return tensor::EmptyOp::create(builder, loc, resultType.getShape(),
                                   resultType.getElementType(), dynSizes);
  };
  auto mulChain = [&](int64_t n) -> Value {
    Value acc = x;
    for (int64_t i : llvm::seq<int64_t>(1, n))
      acc =
          MulOp::create(builder, loc, ctx, acc, x, createInit())->getResult(0);
    return acc;
  };
  auto sqrt = [&](Value v) -> Value {
    return SqrtOp::create(builder, loc, ctx, v, createInit())->getResult(0);
  };
  auto reciprocal = [&](Value v) -> Value {
    return ReciprocalOp::create(builder, loc, ctx, v, createInit())
        ->getResult(0);
  };

  switch (*kind) {
  case ConstPowKind::Identity:
    break;
  case ConstPowKind::MulChain:
    return mulChain(static_cast<int64_t>(exponent));
  case ConstPowKind::Sqrt:
    return sqrt(x);
  case ConstPowKind::Reciprocal:
    return reciprocal(x);
  case ConstPowKind::RsqrtChain:
    return reciprocal(sqrt(x));
  case ConstPowKind::NegMulChain:
    return reciprocal(mulChain(-static_cast<int64_t>(exponent)));
  case ConstPowKind::Pow:
    return PowOp::create(builder, loc, resultType, ctx, x, createInit(),
                         builder.getF64FloatAttr(exponent))
        ->getResult(0);
  }
  return failure();
}

FailureOr<Value> getContextArg(Operation *op, PatternRewriter &rewriter) {
  auto funcOp = op->getParentOfType<func::FuncOp>();
  if (!funcOp)
    return rewriter.notifyMatchFailure(op, "not inside a function");
  auto &entry = funcOp.getBody().front();
  if (entry.getNumArguments() == 0)
    return rewriter.notifyMatchFailure(op, "function has no arguments");
  Value ctx = entry.getArgument(0);
  if (!isa<hip::ContextType>(ctx.getType()))
    return rewriter.notifyMatchFailure(op,
                                       "first argument is not !hip.context");
  return ctx;
}

} // namespace mlir::hip
