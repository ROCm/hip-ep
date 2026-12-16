/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- DecomposePow.cpp - constant-exponent hip.pow decomposition ---------===//
//
// Rewrites hip.pow with an exponent that decomposePowExponent can compute
// exactly into hip.mul, hip.sqrt and hip.reciprocal:
//
//   hip.pow {2}    -> hip.mul(x, x)
//   hip.pow {-2}   -> hip.reciprocal(hip.mul(x, x))
//   hip.pow {0.5}  -> hip.sqrt(x)
//   hip.pow {-0.5} -> hip.reciprocal(hip.sqrt(x))
//   hip.pow {1}    -> x
//
// Any other exponent stays hip.pow, which lowers to powf.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/Dialect/Hip/Transforms/PowDecomposition.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>

namespace mlir::hip {
#define GEN_PASS_DEF_DECOMPOSEPOWPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// hip.mul lowers through the 4-D shape-passing elementwise ABI
/// (ElementwiseOpLowering); hip.pow, hip.sqrt and hip.reciprocal pass an
/// element count and take any rank, so a higher rank keeps hip.pow.
constexpr int64_t kMaxMulRank = 4;

/// True when the ops that replace the pow have runtime kernels for
/// \p elementType: wrap_elementwise (hip.mul) and the sqrt/reciprocal dtype
/// map in power.cpp take f16/f32/bf16, and hip.mul alone also takes i16/i32/
/// i64. hip.pow (wrap_pow) takes more types, e.g. f64 and i8, so those keep
/// hip.pow.
bool hasRuntimeKernels(const PowDecomposition &plan, Type elementType) {
  if (elementType.isF16() || elementType.isF32() || elementType.isBF16())
    return true;
  return !plan.sqrt && !plan.reciprocal &&
         (elementType.isInteger(16) || elementType.isInteger(32) ||
          elementType.isInteger(64));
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

    std::optional<PowDecomposition> plan =
        decomposePowExponent(op.getExponent().convertToDouble());
    if (!plan)
      return rewriter.notifyMatchFailure(op, "exponent is not decomposable");
    if (!plan->isIdentity() &&
        !hasRuntimeKernels(*plan, resultType.getElementType()))
      return rewriter.notifyMatchFailure(
          op, "no runtime kernel for the replacement ops on this type");
    if (plan->power > 1 && resultType.getRank() > kMaxMulRank)
      return rewriter.notifyMatchFailure(
          op, "hip.mul takes rank <= 4; hip.pow keeps the higher rank");

    Value x = op.getInput();
    if (plan->isIdentity()) {
      rewriter.replaceOp(op, x);
      return success();
    }

    Location loc = op.getLoc();
    Value ctx = op.getCtx();
    // Every op but the last writes a fresh buffer; the last one takes over
    // the pow's own destination.
    int64_t numOps = (plan->sqrt ? 1 : 0) + (plan->power - 1) +
                     (plan->reciprocal ? 1 : 0);
    int64_t emitted = 0;
    auto initFor = [&]() -> Value {
      return ++emitted == numOps ? op.getOutput()
                                 : emptyLike(rewriter, loc, resultType, x);
    };

    Value v = x;
    if (plan->sqrt)
      v = SqrtOp::create(rewriter, loc, TypeRange{resultType}, ctx, x,
                         initFor())
              ->getResult(0);
    Value acc = v;
    for (int64_t i : llvm::seq<int64_t>(1, plan->power))
      acc = MulOp::create(rewriter, loc, TypeRange{resultType}, ctx, acc, v,
                          initFor())
                ->getResult(0);
    if (plan->reciprocal)
      acc = ReciprocalOp::create(rewriter, loc, TypeRange{resultType}, ctx,
                                 acc, initFor())
                ->getResult(0);
    rewriter.replaceOp(op, acc);
    return success();
  }
};

struct DecomposePowPass : public impl::DecomposePowPassBase<DecomposePowPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<DecomposeConstantPow>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
