/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/Transforms/WinogradRewrite.h"

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/Transforms/FusionPredicates.h"
#include "hip/Dialect/Hip/Transforms/WinogradConfig.h"
#include "hip/artifact_abi.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>

#include <optional>

namespace mlir::hip::winograd {

bool isI64Array(ArrayAttr attr, ArrayRef<int64_t> want) {
  if (!attr || attr.size() != want.size())
    return false;
  for (auto [a, w] : llvm::zip_equal(attr, want)) {
    auto i = dyn_cast<IntegerAttr>(a);
    if (!i || i.getInt() != w)
      return false;
  }
  return true;
}

bool isCandidate(ConvOp conv) {
  auto input = dyn_cast<RankedTensorType>(conv.getInput().getType());
  auto weights = dyn_cast<RankedTensorType>(conv.getWeights().getType());
  auto output = dyn_cast<RankedTensorType>(conv.getOutput().getType());
  if (!input || !weights || !output || !input.hasStaticShape() ||
      !weights.hasStaticShape() || !output.hasStaticShape() ||
      input.getRank() != 4 || weights.getRank() != 4)
    return false;
  // The launcher requires positive N, C, H and W even with the gate off.
  if (llvm::is_contained(input.getShape(), 0))
    return false;
  if (!input.getElementType().isF16() || !weights.getElementType().isF16() ||
      !output.getElementType().isF16())
    return false;
  if (!isI64Array(conv.getKernelShape(), {3, 3}) ||
      !isI64Array(conv.getStrides(), {1, 1}) ||
      !isI64Array(conv.getDilations(), {1, 1}) ||
      !isI64Array(conv.getPads(), {1, 1, 1, 1}) || conv.getGroup() != 1)
    return false;
  // The runtime builds the filter store once per session, so the filter must
  // be a model constant.
  if (!conv.getWeights().getDefiningOp<ConstantOp>())
    return false;
  if (Value bias = conv.getBias()) {
    auto b = dyn_cast<RankedTensorType>(bias.getType());
    if (!b || !b.getElementType().isF16())
      return false;
  }
  // The kernel reads a few bytes around its input, so the input must sit in
  // a runtime pool (hip-winograd-guard-inputs). hip-pool-allocs only pools
  // allocations in the function's entry block, so a conv in a nested region
  // could not get a pooled copy of its input.
  auto func = conv->getParentOfType<func::FuncOp>();
  if (!func || conv->getBlock() != &func.getBody().front())
    return false;
  // The kernel addresses its input with 32-bit byte offsets, and the
  // descriptor range includes the guard bytes on each side.
  if (input.getNumElements() * 2 + 2 * hipdnn::abi::kWinogradInputGuardBytes >=
      (int64_t{1} << 31))
    return false;
  // The output and the filter store are indexed with 32-bit offsets too.
  if (output.getNumElements() >= (int64_t{1} << 31) ||
      !winogradFilterFits(weights.getDimSize(0), input.getDimSize(1)))
    return false;
  return true;
}

bool isViewProducer(Value input) {
  Operation *def = input.getDefiningOp();
  if (!def)
    return false;
  return isa<ResizeOp, TransposeOp, tensor::ExtractSliceOp,
             tensor::ExpandShapeOp, tensor::CollapseShapeOp>(def);
}

namespace {

// The splat value of a constant with at most 64 elements.
std::optional<double> splatValue(Value value) {
  if (!value)
    return std::nullopt;
  auto constant = value.getDefiningOp<ConstantOp>();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!constant || !type || !type.hasStaticShape() ||
      type.getNumElements() > 64 || !type.getElementType().isF16())
    return std::nullopt;
  FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
  if (failed(data))
    return std::nullopt;
  auto values = data->getValues<APFloat>();
  if (values.empty())
    return std::nullopt;
  const APFloat first = *values.begin();
  if (!llvm::all_of(values,
                    [&](const APFloat &v) { return v.bitwiseIsEqual(first); }))
    return std::nullopt;
  return first.convertToDouble();
}

// The single reader of `value` when it keeps the type and sits in the block
// that defines `value`, else null. A reader in a nested region stays its own
// op: the fused op would replace it there, outside the entry block.
Operation *soleReader(Value value) {
  if (!value.hasOneUse())
    return nullptr;
  Operation *user = *value.getUsers().begin();
  if (user->getBlock() != value.getParentBlock() ||
      user->getNumResults() != 1 ||
      user->getResult(0).getType() != value.getType())
    return nullptr;
  return user;
}

// The other operand of a binary `op` that reads `value`.
Value otherOperand(Operation *op, Value value) {
  if (op->getNumOperands() < 3)
    return {};
  // Binary hip ops: (ctx, lhs, rhs, output).
  Value lhs = op->getOperand(1), rhs = op->getOperand(2);
  if (lhs == value && rhs != value)
    return rhs;
  if (rhs == value && lhs != value)
    return lhs;
  return {};
}

// `user` as an activation of `value`: a LeakyRelu or a ReLU (max with 0).
// The kernel computes it as max(s, s * alpha), which is a LeakyRelu only for
// alpha <= 1: a steeper one stays its own op.
bool matchActivation(Operation *user, Value value, StringRef &activation,
                     double &alpha) {
  if (!user)
    return false;
  if (auto leaky = dyn_cast<LeakyReluOp>(user)) {
    if (leaky.getInput() != value)
      return false;
    const double slope = leaky.getAlpha().convertToDouble();
    if (!(slope <= 1.0))
      return false;
    activation = "leaky_relu";
    alpha = slope;
    return true;
  }
  if (auto max = dyn_cast<MaxOp>(user)) {
    Value other = otherOperand(max, value);
    if (other && splatValue(other) == 0.0) {
      activation = "relu";
      alpha = 0.0;
      return true;
    }
  }
  return false;
}

// Whether the residual instances take this conv's shape.
bool residualShapeOk(ConvOp conv) {
  auto x = cast<RankedTensorType>(conv.getInput().getType()).getShape();
  const int64_t k =
      cast<RankedTensorType>(conv.getWeights().getType()).getDimSize(0);
  return WinogradConvOp::isResidualClass(static_cast<bool>(conv.getBias()),
                                         x[2], x[3], k);
}

} // namespace

Epilogue matchEpilogue(ConvOp conv, bool fuseResidual, bool anyShape) {
  Epilogue e;
  Value value = conv->getResult(0);
  Operation *user = soleReader(value);
  if (matchActivation(user, value, e.activation, e.alpha)) {
    e.ops.push_back(user);
    value = user->getResult(0);
    user = soleReader(value);
  }
  if (!fuseResidual || !user || !(anyShape || residualShapeOk(conv)))
    return e;
  Epilogue r = e;
  if (isa<MulOp>(user)) {
    std::optional<double> scale = splatValue(otherOperand(user, value));
    if (!scale)
      return e;
    r.scale = *scale;
    r.ops.push_back(user);
    value = user->getResult(0);
    user = soleReader(value);
  }
  if (!user || !isa<AddOp>(user))
    return e;
  Value residual = otherOperand(user, value);
  // Fuse only a matching residual tensor, without broadcasting.
  if (!residual || residual.getType() != value.getType() ||
      isViewProducer(residual))
    return e;
  r.residual = residual;
  r.ops.push_back(user);
  value = user->getResult(0);
  user = soleReader(value);
  if (matchActivation(user, value, r.postActivation, r.postAlpha))
    r.ops.push_back(user);
  return r;
}

bool hasOnlySliceConsumers(ConvOp conv) {
  Value result = conv->getResult(0);
  while (Operation *user = soleReader(result)) {
    if (!isFusablePointwise(user))
      break;
    result = user->getResult(0);
  }
  return !result.use_empty() &&
         llvm::all_of(result.getUsers(), [&](Operation *user) {
           auto slice = dyn_cast<tensor::ExtractSliceOp>(user);
           return slice && slice.getSource() == result;
         });
}

} // namespace mlir::hip::winograd
