/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- decompose_constant_pow.cpp - constant-exponent hip.pow -------------===//
//
// See decompose_constant_pow.hpp for the rewrite.
//===----------------------------------------------------------------------===//

#include "decompose_constant_pow.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipShapeUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"

#include <cmath>
#include <cstdint>
#include <optional>

namespace mlir::hip::normalize {
namespace {

/// Largest |n| of an integer exponent that is multiplied out. Squaring needs
/// at most 6 hip.mul up to 16 (n = 15), and the rounding error of the product
/// grows with |n|, while hip.pow is one powf kernel that rounds once.
constexpr uint64_t kMaxDecomposedPower = 16;

/// hip.mul lowers through the 4-D shape-passing elementwise ABI
/// (ElementwiseOpLowering); hip.pow, hip.sqrt and hip.reciprocal pass an
/// element count and take any rank, so a higher rank packs to rank 1 around
/// the multiplies.
constexpr int64_t kMaxMulRank = 4;

/// x^e as reciprocal(base^power) with base = sqrt(x) or x. The reciprocal and
/// the sqrt are optional; power 0 is a fill of ones and power 1 is the base.
struct PowPlan {
  uint64_t power;
  bool sqrt;
  bool reciprocal;

  bool isOnes() const { return power == 0; }
  bool isIdentity() const { return power == 1 && !sqrt && !reciprocal; }
  /// Squarings plus multiplies by the base.
  unsigned numMuls() const {
    return power < 2 ? 0 : llvm::Log2_64(power) + llvm::popcount(power) - 1;
  }
};

/// The plan for \p exponent: +-0.5, or an integer n with |n| <=
/// kMaxDecomposedPower. nullopt for anything else, which keeps hip.pow.
std::optional<PowPlan> planPow(double exponent) {
  if (std::fabs(exponent) == 0.5)
    return PowPlan{1, /*sqrt=*/true, /*reciprocal=*/exponent < 0};
  if (!std::isfinite(exponent) || exponent != std::trunc(exponent) ||
      std::fabs(exponent) > static_cast<double>(kMaxDecomposedPower))
    return std::nullopt;
  return PowPlan{static_cast<uint64_t>(std::fabs(exponent)), /*sqrt=*/false,
                 /*reciprocal=*/exponent < 0};
}

/// f16, f32 and bf16: the types of the hip.sqrt and hip.reciprocal kernels
/// (power.cpp) and of the float hip.mul kernel (wrap_elementwise).
bool isElementwiseFloat(Type type) {
  return type.isF16() || type.isF32() || type.isBF16();
}

/// True when the ops of \p plan have runtime kernels for \p elementType.
/// hip.mul also takes i16/i32/i64, and the fill of ones (hip.expand) copies
/// elements of any integer or float type. hip.pow takes f64, so f64 keeps
/// hip.pow whenever a multiply, sqrt or reciprocal would be needed.
bool hasRuntimeKernels(const PowPlan &plan, Type elementType) {
  if (plan.isOnes())
    return isa<FloatType, IntegerType>(elementType);
  if (plan.sqrt || plan.reciprocal)
    return isElementwiseFloat(elementType);
  if (plan.numMuls() > 0)
    return isElementwiseFloat(elementType) || elementType.isInteger(16) ||
           elementType.isInteger(32) || elementType.isInteger(64);
  return true;
}

/// The 1-D i64 shape of \p source, the target shape operand of hip.expand.
Value shapeOf(OpBuilder &builder, Location loc, Value source) {
  auto type = cast<RankedTensorType>(source.getType());
  auto shapeType =
      RankedTensorType::get({type.getRank()}, builder.getI64Type());
  if (type.hasStaticShape())
    return arith::ConstantOp::create(
        builder, loc, shapeType,
        DenseIntElementsAttr::get(shapeType, type.getShape()));
  SmallVector<Value> dims;
  for (int64_t dim : llvm::seq<int64_t>(type.getRank())) {
    if (!type.isDynamicDim(dim)) {
      dims.push_back(arith::ConstantOp::create(
          builder, loc, builder.getI64IntegerAttr(type.getDimSize(dim))));
      continue;
    }
    Value size = tensor::DimOp::create(builder, loc, source, dim);
    dims.push_back(
        arith::IndexCastOp::create(builder, loc, builder.getI64Type(), size));
  }
  return tensor::FromElementsOp::create(builder, loc, shapeType, dims);
}

/// The number of elements of a tensor with the mixed sizes \p sizes: an index
/// attribute when every size is static, else an index value, the product of
/// the dynamic sizes times the static ones.
OpFoldResult elementCount(OpBuilder &builder, Location loc,
                          ArrayRef<OpFoldResult> sizes) {
  int64_t staticCount = 1;
  Value dynCount;
  for (OpFoldResult size : sizes) {
    if (auto attr = dyn_cast<Attribute>(size)) {
      staticCount *= cast<IntegerAttr>(attr).getInt();
      continue;
    }
    Value dynSize = cast<Value>(size);
    dynCount =
        dynCount
            ? arith::MulIOp::create(builder, loc, dynCount, dynSize).getResult()
            : dynSize;
  }
  if (!dynCount)
    return builder.getIndexAttr(staticCount);
  if (staticCount != 1) {
    Value factor = arith::ConstantIndexOp::create(builder, loc, staticCount);
    dynCount = arith::MulIOp::create(builder, loc, dynCount, factor);
  }
  return dynCount;
}

/// The 1-D i64 shape [\p count], the target shape operand of hip.expand for
/// a flat fill.
Value flatShape(OpBuilder &builder, Location loc, OpFoldResult count) {
  auto shapeType = RankedTensorType::get({1}, builder.getI64Type());
  if (auto attr = dyn_cast<Attribute>(count))
    return arith::ConstantOp::create(
        builder, loc, shapeType,
        DenseIntElementsAttr::get(
            shapeType, ArrayRef<int64_t>{cast<IntegerAttr>(attr).getInt()}));
  Value count64 = arith::IndexCastOp::create(builder, loc, builder.getI64Type(),
                                             cast<Value>(count));
  return tensor::FromElementsOp::create(builder, loc, shapeType, count64);
}

struct DecomposeConstantPow : public OpRewritePattern<PowOp> {
  using OpRewritePattern<PowOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(PowOp op,
                                PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "expects the tensor form");
    auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
    auto outputType = dyn_cast<RankedTensorType>(op.getOutput().getType());
    auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!inputType || !outputType || !resultType)
      return rewriter.notifyMatchFailure(op, "expects ranked tensors");
    if (inputType != resultType)
      return rewriter.notifyMatchFailure(op, "input and result types differ");

    std::optional<PowPlan> plan = planPow(op.getExponent().convertToDouble());
    if (!plan)
      return rewriter.notifyMatchFailure(op, "exponent is not decomposable");
    if (!hasRuntimeKernels(*plan, resultType.getElementType()))
      return rewriter.notifyMatchFailure(
          op, "no runtime kernel for the replacement ops on this type");

    Value x = op.getInput();
    if (plan->isIdentity()) {
      rewriter.replaceOp(op, x);
      return success();
    }

    Location loc = op.getLoc();
    Value ctx = op.getCtx();
    if (plan->isOnes()) {
      rewriter.replaceOp(op, fillOnes(rewriter, loc, ctx, op, resultType));
      return success();
    }

    // A rank above the hip.mul limit packs to rank 1 around the whole chain,
    // the way the elementwise ops do.
    RankedTensorType workType = resultType;
    Value dest = op.getOutput();
    SmallVector<OpFoldResult> sizes;
    SmallVector<ReassociationIndices> all;
    bool packed = plan->numMuls() > 0 && resultType.getRank() > kMaxMulRank;
    if (packed) {
      sizes = tensor::getMixedSizes(rewriter, loc, dest);
      all = {llvm::to_vector(llvm::seq<int64_t>(resultType.getRank()))};
      workType = RankedTensorType::get({resultType.hasStaticShape()
                                            ? resultType.getNumElements()
                                            : ShapedType::kDynamic},
                                       resultType.getElementType());
      x = tensor::CollapseShapeOp::create(rewriter, loc, workType, x, all);
      dest =
          tensor::CollapseShapeOp::create(rewriter, loc, workType, dest, all);
    }

    // Every op but the last writes a fresh buffer; the last one takes over
    // the pow's own destination.
    unsigned numOps =
        (plan->sqrt ? 1 : 0) + plan->numMuls() + (plan->reciprocal ? 1 : 0);
    unsigned emitted = 0;
    auto initFor = [&]() -> Value {
      return ++emitted == numOps ? dest
                                 : createEmptyLike(rewriter, loc, workType, x);
    };
    auto mul = [&](Value lhs, Value rhs) -> Value {
      return MulOp::create(rewriter, loc, TypeRange{workType}, ctx, lhs, rhs,
                           initFor())
          ->getResult(0);
    };

    Value base = x;
    if (plan->sqrt)
      base =
          SqrtOp::create(rewriter, loc, TypeRange{workType}, ctx, x, initFor())
              ->getResult(0);
    // Left-to-right binary exponentiation: below the leading bit, square,
    // then multiply by the base where the bit is set.
    Value acc = base;
    for (int bit = static_cast<int>(llvm::Log2_64(plan->power)) - 1; bit >= 0;
         --bit) {
      acc = mul(acc, acc);
      if ((plan->power >> bit) & 1)
        acc = mul(acc, base);
    }
    if (plan->reciprocal)
      acc = ReciprocalOp::create(rewriter, loc, TypeRange{workType}, ctx, acc,
                                 initFor())
                ->getResult(0);
    if (packed)
      acc = tensor::ExpandShapeOp::create(rewriter, loc, resultType, acc, all,
                                          sizes)
                .getResult();
    rewriter.replaceOp(op, acc);
    return success();
  }

private:
  /// x^0: a fill of ones at any rank, dtype and (dynamic) shape. A rank-0
  /// result is the constant itself and a rank-1 result is the rank-0 one
  /// broadcast by hip.expand into the pow's destination. A higher rank packs
  /// to rank 1 the way the elementwise ops do, so the fill does not depend on
  /// the rank limit of the hip.expand kernel:
  ///
  ///   flat = tensor.collapse_shape dest        // [d0, .., dn] -> [N]
  ///   fill = hip.expand(one, [N]) outs(flat)
  ///   ones = tensor.expand_shape fill          // [N] -> [d0, .., dn]
  static Value fillOnes(PatternRewriter &rewriter, Location loc, Value ctx,
                        PowOp op, RankedTensorType resultType) {
    Type elementType = resultType.getElementType();
    auto scalarType = RankedTensorType::get({}, elementType);
    Attribute oneAttr = rewriter.getOneAttr(elementType);
    Value one = ConstantOp::create(rewriter, loc, scalarType,
                                   DenseElementsAttr::get(scalarType, oneAttr))
                    .getResult();
    int64_t rank = resultType.getRank();
    if (rank == 0)
      return one;
    Value dest = op.getOutput();
    if (rank == 1) {
      Value shape = shapeOf(rewriter, loc, dest);
      return ExpandOp::create(rewriter, loc, ctx, one, shape, dest)
          ->getResult(0);
    }

    SmallVector<OpFoldResult> sizes =
        tensor::getMixedSizes(rewriter, loc, dest);
    ReassociationIndices allDims = llvm::to_vector(llvm::seq<int64_t>(rank));
    SmallVector<ReassociationIndices> all = {allDims};
    auto flatType = RankedTensorType::get({resultType.hasStaticShape()
                                               ? resultType.getNumElements()
                                               : ShapedType::kDynamic},
                                          elementType);
    Value flat =
        tensor::CollapseShapeOp::create(rewriter, loc, flatType, dest, all);
    Value shape = flatShape(rewriter, loc, elementCount(rewriter, loc, sizes));
    Value fill =
        ExpandOp::create(rewriter, loc, ctx, one, shape, flat)->getResult(0);
    return tensor::ExpandShapeOp::create(rewriter, loc, resultType, fill, all,
                                         sizes)
        .getResult();
  }
};

} // namespace

void populateDecomposeConstantPowPattern(RewritePatternSet &patterns) {
  patterns.add<DecomposeConstantPow>(patterns.getContext());
}

} // namespace mlir::hip::normalize
