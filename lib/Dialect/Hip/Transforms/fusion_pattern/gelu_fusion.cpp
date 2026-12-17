/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- gelu_fusion.cpp - elementwise GELU chains to hip.gelu --------------===//
//
// Some frontends, such as torch-mlir, may not be able to emit GELU as a
// singular op. This leads to the op being decomposed into multiple primitive
// HIP ops. Fuse them back together, so that the op can be described as a
// singular hip.gelu.
//
// Tanh form:
//   Before:
//     %h  = hip.mul(%ctx) ins(%x, %c0_5)          // 0.5 * x
//     %x2 = hip.mul(%ctx) ins(%x, %x)             // x^3, or hip.pow {3.0}
//     %x3 = hip.mul(%ctx) ins(%x2, %x)
//     %c  = hip.mul(%ctx) ins(%x3, %c0_044715)
//     %s  = hip.add(%ctx) ins(%x, %c)
//     %t  = hip.mul(%ctx) ins(%s, %c0_7979)       // sqrt(2 / pi)
//     %th = hip.tanh(%ctx) ins(%t)
//     %p  = hip.add(%ctx) ins(%th, %c1)
//     %y  = hip.mul(%ctx) ins(%h, %p)
//   After:
//     %y = hip.gelu(%ctx) ins(%x) outs(%init) {approximate = "tanh"}
//
// The tanh form may also be distributed, x * (0.5 * tanh(...) + 0.5):
//     %th = hip.tanh(%ctx) ins(%t)
//     %ht = hip.mul(%ctx) ins(%th, %c0_5)
//     %p  = hip.add(%ctx) ins(%ht, %c0_5)
//     %y  = hip.mul(%ctx) ins(%x, %p)
//
// Erf form:
//   Before:
//     %h  = hip.mul(%ctx) ins(%x, %c0_5)
//     %d  = hip.div(%ctx) ins(%x, %c1_4142)       // or hip.mul by 0.7071
//     %e  = hip.erf(%ctx) ins(%d)
//     %p  = hip.add(%ctx) ins(%e, %c1)
//     %y  = hip.mul(%ctx) ins(%h, %p)
//   After:
//     %y = hip.gelu(%ctx) ins(%x) outs(%init) {approximate = "none"}
//
// Every multiply and add commutes, so each operand order is matched. A scalar
// constant is a rank-0 or one-element tensor that is a hip.constant, an
// arith.constant, a tensor.splat of one, or a hip.cast, arith.truncf,
// arith.extf, hip.reciprocal, hip.sqrt or per-tensor hip.dequantize_linear of
// any of those. The factor 0.5 may multiply x first, multiply
// x * (1 + activation), or multiply the activation factor first.
//
// Quantized chains: a quantized graph stores every intermediate through a
// hip.quantize_linear -> hip.dequantize_linear round trip with one per-tensor
// scale and zero point, and dequantizes x once per consumer:
//     %x  = hip.dequantize_linear(%ctx) ins(%xq, %s, %z)
//     %d  = hip.div(%ctx) ins(%x, %c1_4142)
//     %dq = hip.quantize_linear(%ctx) ins(%d, %s1, %z1)
//     %dd = hip.dequantize_linear(%ctx) ins(%dq, %s1, %z1)
//     %e  = hip.erf(%ctx) ins(%dd)
//     ...                                         // and so on to the root
//     %x2 = hip.dequantize_linear(%ctx) ins(%xq, %s, %z)
//     %m  = hip.mul(%ctx) ins(%x2, ...)
// Such a round trip between two links of the chain is looked through, and the
// copies of x are treated as x. The fused op computes the chain without
// rounding its intermediates to the quantized grid; the dequantize of x and
// whatever quantizes the root's result stay.
//
// Safety: each intermediate must have a single value use (a tensor.dim query
// is not a value use; it is retargeted to x). Every intermediate must have the
// type of x, so hip.gelu, a flat elementwise kernel, computes what the chain
// computed; the only other operands are the scalar constants, so the dynamic
// extents of the intermediates are those of x.
//
//===----------------------------------------------------------------------===//

#include "gelu_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/SmallVector.h"

#include <cmath>
#include <optional>
#include <utility>

namespace hip {
namespace fusion_transform {
namespace {

// An f16 round trip moves sqrt(2/pi) and 0.044715 in the fourth digit.
constexpr double kConstantTolerance = 1e-3;
constexpr double kHalf = 0.5;
constexpr double kOne = 1.0;
constexpr double kCubic = 0.044715;
constexpr double kSqrt2OverPi = 0.7978845608028654;
constexpr double kSqrt2 = 1.4142135623730951;

bool nearlyEqual(double a, double b) {
  return std::abs(a - b) <= kConstantTolerance * std::abs(b);
}

bool isScalar(mlir::Value value, double expected) {
  std::optional<double> v = getScalarFloatConstantOrDequantized(value);
  return v && nearlyEqual(*v, expected);
}

/// For a commutative binary op with one scalar constant operand equal to
/// `expected`, the other operand; null when that does not hold.
template <typename BinaryOp>
mlir::Value otherThanConstant(BinaryOp op, double expected) {
  if (!op)
    return {};
  bool lhsConst = isScalar(op.getLhs(), expected);
  bool rhsConst = isScalar(op.getRhs(), expected);
  if (lhsConst == rhsConst)
    return {};
  return lhsConst ? op.getRhs() : op.getLhs();
}

struct Chain {
  mlir::Value x;
  mlir::StringRef approximate;
  // Matched ops, requantization round trips included, in the order found.
  llvm::SmallVector<mlir::Operation *> ops;
  // Other dequantizes of x's quantized tensor that the chain reads.
  llvm::SmallVector<mlir::Value> xCopies;
};

/// The op of type OpTy that produces `value` for `consumer` alone, possibly
/// through one requantization round trip, which is then added to the chain.
template <typename OpTy>
OpTy chainDef(mlir::Value value, mlir::Operation *consumer, Chain &chain) {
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
bool matchesX(Chain &chain, mlir::Value value, mlir::Value x) {
  if (!value || !x)
    return false;
  if (value == x)
    return true;
  if (!sameValueModuloDequantize(value, x))
    return false;
  chain.xCopies.push_back(value);
  return true;
}

/// x^3 as hip.pow {3.0}(x), or as x*x*x in either grouping.
bool matchCube(mlir::Value cube, mlir::Operation *consumer, mlir::Value x,
               Chain &chain) {
  size_t mark = chain.ops.size();
  if (auto pow = chainDef<mlir::hip::PowOp>(cube, consumer, chain)) {
    if (!matchesX(chain, pow.getInput(), x) ||
        !nearlyEqual(pow.getExponent().convertToDouble(), 3.0))
      return false;
    chain.ops.push_back(pow);
    return true;
  }
  auto outer = chainDef<mlir::hip::MulOp>(cube, consumer, chain);
  if (!outer)
    return false;
  size_t outerMark = chain.ops.size();
  for (auto [square, rest] : {std::pair(outer.getLhs(), outer.getRhs()),
                              std::pair(outer.getRhs(), outer.getLhs())}) {
    chain.ops.resize(outerMark);
    if (!matchesX(chain, rest, x))
      continue;
    auto inner = chainDef<mlir::hip::MulOp>(square, outer, chain);
    if (!inner || !matchesX(chain, inner.getLhs(), x) ||
        !matchesX(chain, inner.getRhs(), x))
      continue;
    chain.ops.push_back(outer);
    chain.ops.push_back(inner);
    return true;
  }
  chain.ops.resize(mark);
  return false;
}

/// tanh(sqrt(2/pi) * (x + 0.044715 * x^3)): `argument` is tanh's operand.
bool matchTanhArgument(mlir::Value argument, mlir::Operation *consumer,
                       mlir::Value x, Chain &chain) {
  auto scale = chainDef<mlir::hip::MulOp>(argument, consumer, chain);
  if (!scale)
    return false;
  mlir::Value inner = otherThanConstant(scale, kSqrt2OverPi);
  auto sum = chainDef<mlir::hip::AddOp>(inner, scale, chain);
  if (!sum)
    return false;
  mlir::Value cubicTerm;
  if (matchesX(chain, sum.getLhs(), x))
    cubicTerm = sum.getRhs();
  else if (matchesX(chain, sum.getRhs(), x))
    cubicTerm = sum.getLhs();
  else
    return false;
  auto cubicScale = chainDef<mlir::hip::MulOp>(cubicTerm, sum, chain);
  mlir::Value cube = otherThanConstant(cubicScale, kCubic);
  if (!cube)
    return false;
  chain.ops.push_back(scale);
  chain.ops.push_back(sum);
  chain.ops.push_back(cubicScale);
  return matchCube(cube, cubicScale, x, chain);
}

/// erf(x / sqrt(2)) or erf(x * (1 / sqrt(2))): `argument` is erf's operand.
bool matchErfArgument(mlir::Value argument, mlir::Operation *consumer,
                      mlir::Value x, Chain &chain) {
  if (auto div = chainDef<mlir::hip::DivOp>(argument, consumer, chain)) {
    if (!matchesX(chain, div.getLhs(), x) || !isScalar(div.getRhs(), kSqrt2))
      return false;
    chain.ops.push_back(div);
    return true;
  }
  if (auto mul = chainDef<mlir::hip::MulOp>(argument, consumer, chain)) {
    if (!matchesX(chain, otherThanConstant(mul, 1.0 / kSqrt2), x))
      return false;
    chain.ops.push_back(mul);
    return true;
  }
  return false;
}

/// (1 + tanh(...)) or (1 + erf(...)) of x: `plusOne` adds 1 to the activation.
bool matchActivation(mlir::Value x, mlir::hip::AddOp plusOne, Chain &chain) {
  mlir::Value activation = otherThanConstant(plusOne, kOne);
  if (!x || !activation)
    return false;
  chain.x = x;
  if (auto tanh = chainDef<mlir::hip::TanhOp>(activation, plusOne, chain)) {
    chain.ops.push_back(tanh);
    chain.approximate = "tanh";
    return matchTanhArgument(tanh.getX(), tanh, x, chain);
  }
  if (auto erf = chainDef<mlir::hip::ErfOp>(activation, plusOne, chain)) {
    chain.ops.push_back(erf);
    chain.approximate = "none";
    return matchErfArgument(erf.getX(), erf, x, chain);
  }
  return false;
}

/// The GELU chain that ends at `root`, in one of the supported arrangements.
std::optional<Chain> matchGelu(mlir::hip::MulOp root) {
  auto operandOrders = {std::pair(root.getLhs(), root.getRhs()),
                        std::pair(root.getRhs(), root.getLhs())};

  // root = (0.5 * x) * (1 + activation), either operand order.
  for (auto [halfValue, restValue] : operandOrders) {
    Chain chain;
    auto half = chainDef<mlir::hip::MulOp>(halfValue, root, chain);
    auto plusOne = chainDef<mlir::hip::AddOp>(restValue, root, chain);
    if (!half || !plusOne)
      continue;
    chain.ops.push_back(half);
    chain.ops.push_back(plusOne);
    if (matchActivation(otherThanConstant(half, kHalf), plusOne, chain))
      return chain;
  }

  // root = (x * (1 + activation)) * 0.5, either inner operand order.
  {
    Chain base;
    mlir::Value combined = otherThanConstant(root, kHalf);
    if (auto inner = chainDef<mlir::hip::MulOp>(combined, root, base)) {
      for (auto [x, plusValue] : {std::pair(inner.getLhs(), inner.getRhs()),
                                  std::pair(inner.getRhs(), inner.getLhs())}) {
        Chain chain = base;
        auto plusOne = chainDef<mlir::hip::AddOp>(plusValue, inner, chain);
        if (!plusOne)
          continue;
        chain.ops.push_back(inner);
        chain.ops.push_back(plusOne);
        if (matchActivation(x, plusOne, chain))
          return chain;
      }
    }
  }

  // root = x * ((1 + activation) * 0.5), either outer operand order.
  for (auto [x, halfValue] : operandOrders) {
    Chain chain;
    auto half = chainDef<mlir::hip::MulOp>(halfValue, root, chain);
    auto plusOne =
        chainDef<mlir::hip::AddOp>(otherThanConstant(half, kHalf), half, chain);
    if (!plusOne)
      continue;
    chain.ops.push_back(half);
    chain.ops.push_back(plusOne);
    if (matchActivation(x, plusOne, chain))
      return chain;
  }

  // root = x * (0.5 * tanh(argument) + 0.5), either operand order of each op.
  for (auto [x, plusValue] : operandOrders) {
    Chain chain;
    auto plusHalf = chainDef<mlir::hip::AddOp>(plusValue, root, chain);
    auto halfTanh = chainDef<mlir::hip::MulOp>(
        otherThanConstant(plusHalf, kHalf), plusHalf, chain);
    auto tanh = chainDef<mlir::hip::TanhOp>(otherThanConstant(halfTanh, kHalf),
                                            halfTanh, chain);
    if (!tanh)
      continue;
    chain.ops.push_back(plusHalf);
    chain.ops.push_back(halfTanh);
    chain.ops.push_back(tanh);
    chain.x = x;
    chain.approximate = "tanh";
    if (matchTanhArgument(tanh.getX(), tanh, x, chain))
      return chain;
  }
  return std::nullopt;
}

struct GeluFusion : public mlir::OpRewritePattern<mlir::hip::MulOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::MulOp root,
                  mlir::PatternRewriter &rewriter) const override {
    std::optional<Chain> chain = matchGelu(root);
    if (!chain)
      return rewriter.notifyMatchFailure(root, "not a GELU chain");

    mlir::Value x = chain->x;
    auto xType = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(root->getResult(0).getType());
    if (!xType || xType != resultType)
      return rewriter.notifyMatchFailure(root, "GELU does not broadcast");
    mlir::Type elemType = xType.getElementType();
    if (!elemType.isF16() && !elemType.isF32() && !elemType.isBF16())
      return rewriter.notifyMatchFailure(root,
                                         "GELU supports only f16, f32, bf16");
    for (mlir::Operation *op : chain->ops) {
      // The HIP context is operand 0 of every HIP op.
      if (op->getOperand(0) != root.getCtx() ||
          !mlir::isa<mlir::hip::ContextType>(op->getOperand(0).getType()))
        return rewriter.notifyMatchFailure(root,
                                           "GELU ops must share a context");
      // A requantized intermediate keeps x's shape in a quantized element
      // type; every other intermediate has x's type.
      auto type =
          mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
      bool sameType = mlir::isa<mlir::hip::QuantizeLinearOp>(op)
                          ? type && type.getShape() == xType.getShape()
                          : type == xType;
      if (!sameType)
        return rewriter.notifyMatchFailure(
            root, "GELU intermediates must have the shape of x");
    }

    for (mlir::Operation *op : chain->ops)
      retargetShapeQueries(rewriter, op->getResult(0), x);
    for (mlir::Value copy : chain->xCopies)
      retargetShapeQueries(rewriter, copy, x);
    mlir::hip::GeluOp gelu = mlir::hip::GeluOp::create(
        rewriter, root.getLoc(), resultType, root.getCtx(), x, root.getOutput(),
        rewriter.getStringAttr(chain->approximate));
    rewriter.replaceOp(root, gelu.getResult(0));

    llvm::SmallVector<mlir::Operation *> dead(chain->ops);
    for (mlir::Value copy : chain->xCopies)
      dead.push_back(copy.getDefiningOp());
    eraseDeadChain(rewriter, dead);
    return mlir::success();
  }
};

} // namespace

void populateGeluFusionPattern(mlir::RewritePatternSet &patterns,
                               mlir::PatternBenefit benefit) {
  patterns.add<GeluFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
