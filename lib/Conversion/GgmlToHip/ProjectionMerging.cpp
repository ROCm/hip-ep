/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ProjectionMerging.cpp - Projections of one input, one launch -*- C++
//-*-===//
//
// A layer projects one input several times - query, key and value, or the
// parts of a fused projection's weight (row ranges) - each a
// hip.kquant_matmul_q8_1 of the same Q8_1 activation. Those of one format
// and K become one hip.kquant_matmul_q8_1_parts, up to four: a decode step
// runs them in one launch.
//
// It runs after the other fusions, which may want those products themselves
// (a gate and up projection's SwiGLU).
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"
#include "mlir/IR/Dominance.h"

namespace mlir {
namespace hip {
namespace {

bool mergeable(KQuantMatmulQ8_1Op op) {
  return op.hasPureTensorSemantics() && op.getResultTensors().size() == 1 &&
         !op.getActivationValues();
}

/// Whether `value` dominates `point`, or is a reshape in its block of values
/// that do, which can then move before it.
bool isAvailableAt(Value value, Operation *point, DominanceInfo &dominance) {
  if (dominance.properlyDominates(value, point))
    return true;
  Operation *definition = value.getDefiningOp();
  return definition && definition->getBlock() == point->getBlock() &&
         isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(definition) &&
         llvm::all_of(definition->getOperands(), [&](Value operand) {
           return dominance.properlyDominates(operand, point);
         });
}

struct MergeProjections final : OpRewritePattern<KQuantMatmulQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(KQuantMatmulQ8_1Op first,
                                PatternRewriter &rewriter) const override {
    if (!mergeable(first))
      return rewriter.notifyMatchFailure(first, "not a tensor product");
    Value activation = first.getQuantizedActivation();
    // The products of the same activation, format and K in this block, in
    // order; `first` must be the first of them.
    SmallVector<KQuantMatmulQ8_1Op> parts;
    for (Operation *user : activation.getUsers()) {
      auto other = dyn_cast<KQuantMatmulQ8_1Op>(user);
      if (!other || !mergeable(other) ||
          other->getBlock() != first->getBlock() ||
          other.getK() != first.getK() ||
          other.getFormat() != first.getFormat())
        continue;
      parts.push_back(other);
    }
    llvm::sort(parts, [](KQuantMatmulQ8_1Op a, KQuantMatmulQ8_1Op b) {
      return a->isBeforeInBlock(b);
    });
    if (parts.size() < 2 || parts.front() != first)
      return rewriter.notifyMatchFailure(first, "not the first of several");
    DominanceInfo dominance(first->getParentOp());
    SmallVector<KQuantMatmulQ8_1Op> merged{first};
    for (KQuantMatmulQ8_1Op part : llvm::drop_begin(parts)) {
      if (merged.size() == HIP_KQUANT_MAX_PARTS)
        break;
      if (isAvailableAt(part.getPackedWeights(), first, dominance))
        merged.push_back(part);
    }
    if (merged.size() < 2)
      return rewriter.notifyMatchFailure(first, "no other weight available");

    // A weight reshaped after `first` is reshaped before it instead.
    for (KQuantMatmulQ8_1Op part : merged)
      if (!dominance.properlyDominates(part.getPackedWeights(), first))
        rewriter.moveOpBefore(part.getPackedWeights().getDefiningOp(), first);

    Location loc = first.getLoc();
    rewriter.setInsertionPoint(first);
    SmallVector<Value> weights, inits;
    SmallVector<Type> types;
    SmallVector<int64_t> ns, offsets;
    for (KQuantMatmulQ8_1Op part : merged) {
      auto type = cast<RankedTensorType>(part.getResultTensors()[0].getType());
      // The output's extents are the activation's but for its last.
      SmallVector<Value> dynamic;
      for (int64_t dimension : llvm::seq<int64_t>(type.getRank() - 1))
        if (type.isDynamicDim(dimension))
          dynamic.push_back(
              tensor::DimOp::create(rewriter, loc, activation, dimension));
      inits.push_back(tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                              type.getElementType(), dynamic));
      weights.push_back(part.getPackedWeights());
      types.push_back(type);
      ns.push_back(part.getN());
      offsets.push_back(part.getRowOffset());
    }
    auto parted = KQuantMatmulQ8_1PartsOp::create(
        rewriter, loc, types, first.getCtx(), activation, weights, inits,
        first.getKAttr(), first.getFormatAttr(),
        rewriter.getDenseI64ArrayAttr(ns),
        rewriter.getDenseI64ArrayAttr(offsets));
    for (auto [part, result] :
         llvm::zip_equal(merged, parted.getResultTensors()))
      rewriter.replaceOp(part, result);
    return success();
  }
};

} // namespace

void populateHipProjectionMergingPatterns(RewritePatternSet &patterns) {
  patterns.add<MergeProjections>(patterns.getContext());
}

} // namespace hip
} // namespace mlir
