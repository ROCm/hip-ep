/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- silu_swish_fusion.cpp - x * sigmoid(alpha * x) chains to hip.swish -===//
//
// A frontend that cannot emit SiLU or Swish as one op writes it out as a
// sigmoid and a multiply. Fuse the chain back into the hip.swish kernel, so
// the product is computed in one pass instead of two or three.
//
// SiLU:
//   Before:
//     %s = hip.sigmoid(%ctx) ins(%x) outs(%e0)
//     %y = hip.mul(%ctx) ins(%x, %s) outs(%e1)
//   After:
//     %y = hip.swish(%ctx) ins(%x) outs(%e1) {alpha = 1.0}
//
// Swish (QuickGelu is alpha = 1.702):
//   Before:
//     %a = hip.mul(%ctx) ins(%x, %c_alpha) outs(%e0)
//     %s = hip.sigmoid(%ctx) ins(%a) outs(%e1)
//     %y = hip.mul(%ctx) ins(%x, %s) outs(%e2)
//   After:
//     %y = hip.swish(%ctx) ins(%x) outs(%e2) {alpha = <c_alpha>}
//
// Quantized, the sigmoid's result passes through a per-tensor requantization
// round trip and x is dequantized once per consumer:
//     %x0 = hip.dequantize_linear(%ctx) ins(%xq, %s_sig, %z)
//     %s  = hip.sigmoid(%ctx) ins(%x0)
//     %sq = hip.quantize_linear(%ctx) ins(%s, %s1, %z1)
//     %sd = hip.dequantize_linear(%ctx) ins(%sq, %s1, %z1)
//     %x1 = hip.dequantize_linear(%ctx) ins(%xq, %s_mul, %z)
//     %y  = hip.mul(%ctx) ins(%x1, %sd)
// With s_sig == s_mul this is a SiLU of %x1. Otherwise
//   sigmoid(s_sig * (xq - z)) = sigmoid((s_sig / s_mul) * x1),
// a Swish of %x1 with alpha = s_sig / s_mul. The fused op does not round the
// sigmoid to the quantized grid.
//
// Safety: every intermediate must have a single value use (a tensor.dim query
// is retargeted to x), and x, the sigmoid and the product must have one type,
// so hip.swish, a flat elementwise kernel, computes what the chain computed.
//
//===----------------------------------------------------------------------===//

#include "silu_swish_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/SmallVector.h"

#include <optional>
#include <utility>

namespace hip {
namespace fusion_transform {
namespace {

struct SwishChain {
  mlir::Value x;
  double alpha = 1.0;
  // Matched ops, requantization round trips included.
  llvm::SmallVector<mlir::Operation *> ops;
  // Other dequantizes of x's quantized tensor that the chain reads.
  llvm::SmallVector<mlir::Value> xCopies;
};

/// The op of type OpTy that produces `value` for `consumer` alone, possibly
/// through one requantization round trip, which is then added to the chain.
template <typename OpTy>
OpTy chainDef(mlir::Value value, mlir::Operation *consumer, SwishChain &chain) {
  if (!value)
    return {};
  llvm::SmallVector<mlir::Operation *, 2> requant;
  mlir::Value inner = lookThroughRequantization(value, consumer, requant);
  OpTy op =
      singleUseDef<OpTy>(inner, requant.empty() ? consumer : requant.back());
  if (op)
    chain.ops.append(requant.begin(), requant.end());
  return op;
}

/// True when `value` is x or another dequantize of x's quantized tensor.
bool matchesX(SwishChain &chain, mlir::Value value, mlir::Value x) {
  if (value == x)
    return true;
  if (!sameValueModuloDequantize(value, x))
    return false;
  chain.xCopies.push_back(value);
  return true;
}

/// alpha when the sigmoid's operand `arg` is alpha * x.
std::optional<double> matchSigmoidArgument(mlir::Value arg,
                                           mlir::hip::SigmoidOp sigmoid,
                                           mlir::Value x, SwishChain &chain) {
  if (matchesX(chain, arg, x))
    return 1.0;

  // arg = x * alpha, either operand order, alpha a scalar constant.
  size_t mark = chain.ops.size();
  if (auto scaled = chainDef<mlir::hip::MulOp>(arg, sigmoid, chain)) {
    for (auto [value, factor] : {std::pair(scaled.getLhs(), scaled.getRhs()),
                                 std::pair(scaled.getRhs(), scaled.getLhs())}) {
      std::optional<double> alpha = getScalarFloatConstantOrDequantized(factor);
      if (alpha && matchesX(chain, value, x)) {
        chain.ops.push_back(scaled);
        return alpha;
      }
    }
    chain.ops.resize(mark);
  }

  // arg and x dequantize one tensor with one zero point and different scales.
  auto argDq = arg.getDefiningOp<mlir::hip::DequantizeLinearOp>();
  auto xDq = x.getDefiningOp<mlir::hip::DequantizeLinearOp>();
  if (!argDq || !xDq || !hasSingleValueUse(arg, sigmoid) ||
      arg.getType() != x.getType() || argDq.getInput() != xDq.getInput() ||
      !isPerTensorQdq(argDq) || !isPerTensorQdq(xDq) ||
      argDq.getAxis() != xDq.getAxis() ||
      !sameQuantZeroPoint(argDq.getZeroPoint(), xDq.getZeroPoint()))
    return std::nullopt;
  std::optional<double> argScale = getScalarFloatConstant(argDq.getScale());
  std::optional<double> xScale = getScalarFloatConstant(xDq.getScale());
  if (!argScale || !xScale || *xScale == 0.0)
    return std::nullopt;
  chain.ops.push_back(argDq);
  return *argScale / *xScale;
}

/// The SiLU or Swish chain that ends at `root`.
std::optional<SwishChain> matchSwish(mlir::hip::MulOp root) {
  for (auto [sigmoidValue, x] : {std::pair(root.getLhs(), root.getRhs()),
                                 std::pair(root.getRhs(), root.getLhs())}) {
    SwishChain chain;
    auto sigmoid = chainDef<mlir::hip::SigmoidOp>(sigmoidValue, root, chain);
    if (!sigmoid)
      continue;
    chain.ops.push_back(sigmoid);
    std::optional<double> alpha =
        matchSigmoidArgument(sigmoid.getX(), sigmoid, x, chain);
    if (!alpha)
      continue;
    chain.x = x;
    chain.alpha = *alpha;
    return chain;
  }
  return std::nullopt;
}

/// True when the only value use of `product` is a hip.mul.
bool feedsOnlyMul(mlir::Value product) {
  mlir::Operation *user = nullptr;
  for (mlir::OpOperand &use : product.getUses()) {
    if (mlir::isa<mlir::tensor::DimOp>(use.getOwner()))
      continue;
    if (user)
      return false;
    user = use.getOwner();
  }
  return user && mlir::isa<mlir::hip::MulOp>(user);
}

struct SiluSwishFusion : public mlir::OpRewritePattern<mlir::hip::MulOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::MulOp root,
                  mlir::PatternRewriter &rewriter) const override {
    std::optional<SwishChain> chain = matchSwish(root);
    if (!chain)
      return rewriter.notifyMatchFailure(root, "not a SiLU or Swish chain");

    if (chain->alpha == 1.0 && feedsOnlyMul(root->getResult(0)))
      return rewriter.notifyMatchFailure(
          root, "a SiLU gate is left to the gated-activation fusions");

    mlir::Value x = chain->x;
    auto xType = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(root->getResult(0).getType());
    if (!xType || xType != resultType)
      return rewriter.notifyMatchFailure(root, "Swish does not broadcast");
    mlir::Type elemType = xType.getElementType();
    if (!elemType.isF16() && !elemType.isF32() && !elemType.isBF16() &&
        !elemType.isF64())
      return rewriter.notifyMatchFailure(
          root, "Swish supports only f16, f32, bf16, f64");
    for (mlir::Operation *op : chain->ops) {
      // The HIP context is operand 0 of every HIP op.
      if (op->getOperand(0) != root.getCtx() ||
          !mlir::isa<mlir::hip::ContextType>(op->getOperand(0).getType()))
        return rewriter.notifyMatchFailure(root,
                                           "Swish ops must share a context");
      auto type =
          mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
      bool sameType = mlir::isa<mlir::hip::QuantizeLinearOp>(op)
                          ? type && type.getShape() == xType.getShape()
                          : type == xType;
      if (!sameType)
        return rewriter.notifyMatchFailure(
            root, "Swish intermediates must have the shape of x");
    }

    for (mlir::Operation *op : chain->ops)
      retargetShapeQueries(rewriter, op->getResult(0), x);
    for (mlir::Value copy : chain->xCopies)
      retargetShapeQueries(rewriter, copy, x);
    auto swish = mlir::hip::SwishOp::create(
        rewriter, root.getLoc(), resultType, root.getCtx(), x, root.getOutput(),
        rewriter.getF64FloatAttr(chain->alpha), rewriter.getF64FloatAttr(1.0));
    rewriter.replaceOp(root, swish->getResult(0));

    llvm::SmallVector<mlir::Operation *> dead(chain->ops);
    for (mlir::Value copy : chain->xCopies)
      dead.push_back(copy.getDefiningOp());
    eraseDeadChain(rewriter, dead);
    return mlir::success();
  }
};

} // namespace

void populateSiluSwishFusionPattern(mlir::RewritePatternSet &patterns,
                                    mlir::PatternBenefit benefit) {
  patterns.add<SiluSwishFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
