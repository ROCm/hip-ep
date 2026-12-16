/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- RelaxMultiDynExpandShape.cpp - multi-dyn expand-shape rewrite ------===//
//
// Lower multi-dynamic groups and folded inner extents that would produce
// inconsistent strides before upstream `expand-strided-metadata` runs.
//
// Why this pass exists
// --------------------
// Older versions of upstream `expand-strided-metadata` lower
// `memref.expand_shape` by reading the source's strides and reverse-deriving
// each output dim's stride.  Its algorithm asserts on encountering a second
// dynamic output dim within a single reassociation group:
//
//     assert(!dynSizeIdx && "There must be at most one dynamic size per
//     group");
//
// These versions do not consult the explicit `output_shape` operands.
//
// The canonical IR that hits this assert in practice is the ONNX
// `Range -> Reshape([bs, ss])` pattern used to materialise 2-D position_ids:
//
//   %R   = hip.range ... : memref<?xi64>             // size = bs * ss
//   %pos = memref.expand_shape %R [[0, 1]]
//          output_shape [%bs, %ss]
//          : memref<?xi64> into memref<?x?xi64>      // both dyn in one group
//
// The user-supplied `%bs` and `%ss` are sufficient to compute every output
// dim's stride directly — no reverse-derivation needed.  This pass does
// exactly that and emits a `memref.reinterpret_cast`, which the existing
// downstream LLVM-conversion patterns already know how to lower.
//
// With a constant SSA extent, even a single dynamic dim in a group can
// cause a mismatch: expanding ? to 1x? with output_shape [1, %cN] folds
// the outer stride to N, but the result type still requires a dynamic stride.
//
// Example IR
// ----------
// Before:
//
//   %expand = memref.expand_shape %src [[0, 1]]
//             output_shape [%bs, %ss]
//             : memref<?xi64> into memref<?x?xi64>
//
// After (source is identity-layout, contiguous, offset 0):
//
//   %c1   = arith.constant 1 : index
//   // stride[1] = src stride[0] = 1
//   // stride[0] = stride[1] * size[1] = %ss
//   %cast = memref.reinterpret_cast %src to
//             offset: [0], sizes: [%bs, %ss], strides: [%ss, 1]
//             : memref<?xi64> to memref<?x?xi64>
//
// Pipeline placement
// ------------------
// Runs as the very first sub-pass of `buildHipToLLVMPipeline`, immediately
// before `memref::createExpandStridedMetadataPass()`.  Any later position
// would either miss its window or fight with upstream lowering.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hip-relax-multi-dyn-expand-shape"

STATISTIC(NumExpandShapesRewritten,
          "Number of dynamic memref.expand_shape ops rewritten "
          "to memref.reinterpret_cast");

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_RELAXMULTIDYNEXPANDSHAPEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

struct RelaxMultiDynExpandShapePattern
    : public OpRewritePattern<memref::ExpandShapeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::ExpandShapeOp op,
                                PatternRewriter &rewriter) const override {
    MemRefType srcType = op.getSrcType();
    MemRefType resType = op.getType();
    SmallVector<ReassociationIndices> reassoc = op.getReassociationIndices();

    if (resType.hasStaticShape())
      return failure();
    SmallVector<OpFoldResult> mixedSizes = op.getMixedOutputShape();
    auto isDynOutDim = [&](int64_t outIdx) {
      return resType.isDynamicDim(outIdx);
    };
    bool hasMultiDynGroup = llvm::any_of(reassoc, [&](ArrayRef<int64_t> group) {
      return llvm::count_if(group, isDynOutDim) > 1;
    });
    int64_t srcOffset = 0;
    SmallVector<int64_t> srcStrides;
    if (failed(srcType.getStridesAndOffset(srcStrides, srcOffset)) ||
        ShapedType::isDynamic(srcOffset) || srcStrides.size() != reassoc.size())
      return failure();

    // A stride can fold if the source stride is static and the group's
    // rightmost dynamic extent is a constant SSA value, not its first axis.
    bool foldedInner = false;
    for (auto [s, group] : llvm::enumerate(reassoc)) {
      if (ShapedType::isDynamic(srcStrides[s]))
        continue;
      auto inner = llvm::reverse(ArrayRef<int64_t>(group).drop_front());
      auto dim = llvm::find_if(inner, isDynOutDim);
      if (dim != inner.end() && getConstantIntValue(mixedSizes[*dim])) {
        foldedInner = true;
        break;
      }
    }
    const bool dynamicStrides = llvm::any_of(srcStrides, ShapedType::isDynamic);
    if (!(hasMultiDynGroup && !dynamicStrides) && !foldedInner)
      return failure();

    Location loc = op.getLoc();
    memref::ExtractStridedMetadataOp metadata;
    if (dynamicStrides)
      metadata =
          memref::ExtractStridedMetadataOp::create(rewriter, loc, op.getSrc());

    // Per-output-dim strides, computed group-by-group in row-major order.
    //    For a group covering output dims `g[0..k-1]` (outer..inner) rooted at
    //    source dim `s`, the inner stride is the source stride and each outer
    //    stride is the running product of the strides/sizes to its right:
    //
    //      stride[g[k-1]] = srcStride[s]
    //      stride[g[i]]   = stride[g[i+1]] * size[g[i+1]]   for i = k-2 .. 0
    //
    //    `makeComposedFoldedAffineApply` folds the product to a constant when
    //    both operands are static and otherwise emits a single `affine.apply`
    //    (lowered later by the pipeline's `lower-affine` pass) — mirroring
    //    upstream `getExpandedStrides`.
    AffineExpr s0, s1;
    bindSymbols(rewriter.getContext(), s0, s1);
    auto mul = [&](OpFoldResult lhs, OpFoldResult rhs) -> OpFoldResult {
      return affine::makeComposedFoldedAffineApply(rewriter, loc, s0 * s1,
                                                   {lhs, rhs});
    };

    SmallVector<OpFoldResult> mixedStrides(resType.getRank());
    auto resultStrides = resType.getStridesAndOffset().first;
    for (auto [s, group] : llvm::enumerate(reassoc)) {
      OpFoldResult runningStride;
      if (ShapedType::isDynamic(srcStrides[s]))
        runningStride = metadata.getStrides()[s];
      else
        runningStride = rewriter.getIndexAttr(srcStrides[s]);
      for (int64_t i = static_cast<int64_t>(group.size()) - 1; i >= 0; --i) {
        int64_t d = group[i];
        // The cast's static_strides must agree with the original layout even
        // if affine folding proved a dynamic stride to be constant.
        if (ShapedType::isDynamic(resultStrides[d]))
          mixedStrides[d] =
              getValueOrCreateConstantIndexOp(rewriter, loc, runningStride);
        else
          mixedStrides[d] = runningStride;
        if (i > 0)
          runningStride = mul(runningStride, mixedSizes[d]);
      }
    }

    OpFoldResult mixedOffset = rewriter.getIndexAttr(srcOffset);
    auto cast = memref::ReinterpretCastOp::create(rewriter, loc, resType,
                                                  op.getSrc(), mixedOffset,
                                                  mixedSizes, mixedStrides);

    LLVM_DEBUG({
      llvm::dbgs() << "[relax-multi-dyn-expand-shape] rewrote " << op << " -> "
                   << cast << "\n";
    });
    rewriter.replaceOp(op, cast.getResult());
    ++NumExpandShapesRewritten;
    return success();
  }
};

struct RelaxMultiDynExpandShapePass
    : public impl::RelaxMultiDynExpandShapePassBase<
          RelaxMultiDynExpandShapePass> {

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<RelaxMultiDynExpandShapePattern>(&getContext());
    // Greedy driver; the pattern is single-shot per op and never produces a
    // new `memref.expand_shape`, so it converges in one pass over the func.
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace hip
} // namespace mlir
