/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- Normalize.cpp - front-end-neutral hip rewrites ---------------------===//
//
// hip-normalize runs right after the front-end conversion. It rewrites:
//
// Constant-exponent hip.pow. The pattern rewrites hip.pow with a constant
// exponent into ops that compute it exactly for every input sign. Integer
// powers multiply by squaring:
//
//   hip.pow {0}    -> hip.expand of a one (a fill of ones)
//   hip.pow {1}    -> x
//   hip.pow {2}    -> x2 = hip.mul(x, x)
//   hip.pow {3}    -> hip.mul(x2, x)
//   hip.pow {5}    -> x4 = hip.mul(x2, x2); hip.mul(x4, x)
//   hip.pow {16}   -> four squarings
//   hip.pow {-3}   -> hip.reciprocal(hip.pow {3})
//   hip.pow {0.5}  -> hip.sqrt(x)
//   hip.pow {-0.5} -> hip.reciprocal(hip.sqrt(x))
//
// Any other exponent stays hip.pow, which lowers to powf.
//
// Elementwise rank packing. hip.add/sub/mul/div/max/min/and/or/equal/less/mod
// take rank <= 4. One of static rank above 4 becomes the same op on
// contiguous axis groups, with tensor.collapse_shape around the operands and
// the destination and tensor.expand_shape around the result:
//
//   Before: hip.add ins(tensor<2x3x4x5x6x7xf32>, tensor<2x3x4x5x6x7xf32>)
//   After:  hip.add ins(tensor<2x3x4x210xf32>, tensor<2x3x4x210xf32>)
//           tensor.expand_shape -> tensor<2x3x4x5x6x7xf32>
//
// A dynamic rank above 4 or a broadcast with no safe grouping stays.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipShapeUtils.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/bit.h>
#include <llvm/Support/MathExtras.h>

#include <cmath>
#include <cstdint>
#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_NORMALIZEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// Largest |n| of an integer exponent that is multiplied out. Squaring needs
/// at most 6 hip.mul up to 16 (n = 15), and the rounding error of the product
/// grows with |n|, while hip.pow is one powf kernel that rounds once.
constexpr uint64_t kMaxDecomposedPower = 16;

/// hip.add/sub/mul/div/max/min/and/or/equal/less/mod lower through the 4-D
/// shape-passing broadcast ABI; hip.pow, hip.sqrt and hip.reciprocal pass an
/// element count and take any rank.
constexpr int64_t kMaxElementwiseRank = 4;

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

/// A tensor.empty shaped like \p resultType; each dynamic dimension is read
/// from \p source with tensor.dim.
Value emptyLike(OpBuilder &builder, Location loc, RankedTensorType resultType,
                Value source) {
  SmallVector<Value> dynSizes;
  for (int64_t dim : llvm::seq<int64_t>(resultType.getRank()))
    if (resultType.isDynamicDim(dim))
      dynSizes.push_back(tensor::DimOp::create(builder, loc, source, dim));
  return tensor::EmptyOp::create(builder, loc, resultType.getShape(),
                                 resultType.getElementType(), dynSizes);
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
    if (plan->numMuls() > 0 && resultType.getRank() > kMaxElementwiseRank &&
        !resultType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "hip.mul takes rank <= 4 and a dynamic rank > 4 cannot be "
              "packed; hip.pow keeps it");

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

    // Every op but the last writes a fresh buffer; the last one takes over
    // the pow's own destination.
    unsigned numOps =
        (plan->sqrt ? 1 : 0) + plan->numMuls() + (plan->reciprocal ? 1 : 0);
    unsigned emitted = 0;
    auto initFor = [&]() -> Value {
      return ++emitted == numOps ? op.getOutput()
                                 : emptyLike(rewriter, loc, resultType, x);
    };
    auto mul = [&](Value lhs, Value rhs) -> Value {
      return MulOp::create(rewriter, loc, TypeRange{resultType}, ctx, lhs, rhs,
                           initFor())
          ->getResult(0);
    };

    Value base = x;
    if (plan->sqrt)
      base = SqrtOp::create(rewriter, loc, TypeRange{resultType}, ctx, x,
                            initFor())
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
      acc = ReciprocalOp::create(rewriter, loc, TypeRange{resultType}, ctx, acc,
                                 initFor())
                ->getResult(0);
    rewriter.replaceOp(op, acc);
    return success();
  }

private:
  /// x^0: a rank-0 one broadcast by hip.expand into the pow's destination.
  /// A rank-0 result is the constant itself.
  static Value fillOnes(PatternRewriter &rewriter, Location loc, Value ctx,
                        PowOp op, RankedTensorType resultType) {
    Type elementType = resultType.getElementType();
    auto scalarType = RankedTensorType::get({}, elementType);
    Attribute oneAttr = rewriter.getOneAttr(elementType);
    Value one = ConstantOp::create(rewriter, loc, scalarType,
                                   DenseElementsAttr::get(scalarType, oneAttr))
                    .getResult();
    if (resultType.getRank() == 0)
      return one;
    Value shape = shapeOf(rewriter, loc, op.getInput());
    return ExpandOp::create(rewriter, loc, ctx, one, shape, op.getOutput())
        ->getResult(0);
  }
};

/// Right-align v to rank with leading unit dims (rank-0 passes through), then
/// collapse it along groups.
Value packOperand(OpBuilder &b, Location loc, Value v, int64_t rank,
                  ArrayRef<ReassociationIndices> groups) {
  auto type = cast<RankedTensorType>(v.getType());
  if (type.getRank() == 0)
    return v;
  if (type.getRank() < rank) {
    int64_t leadingOnes = rank - type.getRank();
    SmallVector<int64_t> alignedShape(leadingOnes, 1);
    llvm::append_range(alignedShape, type.getShape());
    auto alignedType = RankedTensorType::get(
        alignedShape, type.getElementType(), type.getEncoding());
    SmallVector<ReassociationIndices> reassociation;
    ReassociationIndices first;
    for (int64_t i = 0; i <= leadingOnes; ++i)
      first.push_back(i);
    reassociation.push_back(std::move(first));
    for (int64_t i = 1; i < type.getRank(); ++i)
      reassociation.push_back({leadingOnes + i});
    SmallVector<OpFoldResult> outputShape;
    for (int64_t dim : alignedShape)
      outputShape.push_back(b.getIndexAttr(dim));
    v = tensor::ExpandShapeOp::create(b, loc, alignedType, v, reassociation,
                                      outputShape);
    type = alignedType;
  }
  SmallVector<int64_t> packedShape;
  for (const ReassociationIndices &group : groups) {
    int64_t product = 1;
    for (int64_t dim : group)
      product *= type.getDimSize(dim);
    packedShape.push_back(product);
  }
  auto packedType = RankedTensorType::get(packedShape, type.getElementType(),
                                          type.getEncoding());
  return tensor::CollapseShapeOp::create(b, loc, packedType, v, groups);
}

/// A tensor.empty destination is recreated at the packed shape; any other
/// destination keeps its buffer through a collapse.
Value packDestination(OpBuilder &b, Location loc, Value output,
                      RankedTensorType packedType,
                      ArrayRef<ReassociationIndices> groups) {
  if (output.getDefiningOp<tensor::EmptyOp>())
    return tensor::EmptyOp::create(b, loc, packedType.getShape(),
                                   packedType.getElementType());
  return tensor::CollapseShapeOp::create(b, loc, packedType, output, groups);
}

/// Rewrites a static rank > 4 broadcast op into the same op at rank <= 4.
template <typename OpTy>
struct PackElementwiseRank : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "expects the tensor form");
    auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!resultType || resultType.getRank() <= kMaxElementwiseRank)
      return rewriter.notifyMatchFailure(op,
                                         "rank <= 4 takes the kernel as is");
    if (!resultType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "packing groups dims by static extents; a dynamic rank > 4 "
              "stays");
    if (op.getOutput().getType() != resultType)
      return rewriter.notifyMatchFailure(op,
                                         "destination and result types differ");
    auto lhsType = dyn_cast<RankedTensorType>(op.getLhs().getType());
    auto rhsType = dyn_cast<RankedTensorType>(op.getRhs().getType());
    if (!lhsType || !rhsType || !lhsType.hasStaticShape() ||
        !rhsType.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "expects static ranked operands");

    FailureOr<SmallVector<ReassociationIndices>> groups = packBroadcastAxes(
        resultType.getShape(), {lhsType.getShape(), rhsType.getShape()},
        kMaxElementwiseRank);
    if (failed(groups))
      return rewriter.notifyMatchFailure(
          op, "no grouping keeps every operand fully broadcast or fully "
              "present");

    SmallVector<int64_t> packedShape;
    for (const ReassociationIndices &group : *groups) {
      int64_t product = 1;
      for (int64_t dim : group)
        product *= resultType.getDimSize(dim);
      packedShape.push_back(product);
    }
    auto packedType = RankedTensorType::get(
        packedShape, resultType.getElementType(), resultType.getEncoding());

    Location loc = op.getLoc();
    int64_t rank = resultType.getRank();
    Value lhs = packOperand(rewriter, loc, op.getLhs(), rank, *groups);
    Value rhs = packOperand(rewriter, loc, op.getRhs(), rank, *groups);
    Value init =
        packDestination(rewriter, loc, op.getOutput(), packedType, *groups);

    // Rebuild generically so every attribute (hip.mod's fmod) is kept.
    OperationState state(loc, op->getName());
    state.addOperands({op.getCtx(), lhs, rhs, init});
    state.addTypes(packedType);
    state.addAttributes(op->getAttrs());
    Operation *packed = rewriter.create(state);

    SmallVector<OpFoldResult> outputShape;
    for (int64_t dim : resultType.getShape())
      outputShape.push_back(rewriter.getIndexAttr(dim));
    rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
        op, resultType, packed->getResult(0), *groups, outputShape);
    return success();
  }
};

struct NormalizePass : public impl::NormalizePassBase<NormalizePass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<DecomposeConstantPow, PackElementwiseRank<AddOp>,
                 PackElementwiseRank<SubOp>, PackElementwiseRank<MulOp>,
                 PackElementwiseRank<DivOp>, PackElementwiseRank<MaxOp>,
                 PackElementwiseRank<MinOp>, PackElementwiseRank<AndOp>,
                 PackElementwiseRank<OrOp>, PackElementwiseRank<EqualOp>,
                 PackElementwiseRank<LessOp>, PackElementwiseRank<ModOp>>(
        &getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
