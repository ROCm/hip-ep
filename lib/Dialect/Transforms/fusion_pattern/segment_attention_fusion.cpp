/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- segment_attention_fusion.cpp - frame-masked vision attention -------===//
//
//   Before:
//     %qt = hip.transpose(%ctx) ins(%q : [S,H,D]) outs(%e0 : [H,S,D])
//             {perm = [1, 0, 2]}
//     %kt = hip.transpose(%ctx) ins(%k : [S,H,D]) outs(%e1 : [H,D,S])
//             {perm = [1, 2, 0]}
//     %vt = hip.transpose(%ctx) ins(%v : [S,H,D]) outs(%e2 : [H,S,D])
//             {perm = [1, 0, 2]}
//     %s  = hip.matmul(%ctx) ins(%qt, %kt) outs(%e3 : [H,S,S])
//     %p  = hip.scaled_masked_softmax(%ctx) ins(%s, %ids, %ids)
//             outs(%e4 : [H,S,S]) {scale = ..., fill = ...}
//     %c  = hip.matmul(%ctx) ins(%p, %vt) outs(%e5 : [H,S,D])
//     %o  = hip.transpose(%ctx) ins(%c) outs(%e6 : [S,H,D]) {perm = [1, 0, 2]}
//   After:
//     %kh = hip.transpose(%ctx) ins(%k : [S,H,D]) outs(%e0 : [H,S,D])
//             {perm = [1, 0, 2]}
//     %vt = (unchanged)
//     %o  = hip.segment_attention(%ctx) ins(%q, %kh, %vt, %ids, %ids)
//             outs(%e6 : [S,H,D]) {scale = ...}
//
// The kernel reads query in [S,H,D] and key / value head-major [H,S,D], so the
// key transpose is retargeted from [1,2,0] to [1,0,2] (into the query
// transpose's buffer, which has that shape when q and k do) and the query and
// output transposes disappear.
//
// Exactness. hip.scaled_masked_softmax gives masked scores the finite `fill`;
// the kernel skips them. The two agree when every row keeps at least one score
// and exp(fill - row max) is an exact zero in fp32. Requiring the row and
// column ids to be one value makes every query keep itself, and requiring
// fill <= kMaxFill (-1e4) puts exp() at or below exp(-1e4 + max |score|),
// which underflows for any fp16 score. Anything else is left alone.
//
// The kernel instances stop at a padded head dim of kMaxHeadDim (wider ones
// spill), so the head dim must be static and at most that.
//
//===----------------------------------------------------------------------===//

#include "segment_attention_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"

namespace hip {
namespace fusion_transform {
namespace {

constexpr float kMaxFill = -1.0e4f;
constexpr int64_t kMaxHeadDim = 80;

/// Each axis of an erased value as (source value, source axis) it equals.
using AxisSources = llvm::SmallVector<std::pair<mlir::Value, int64_t>, 3>;

/// True when every tensor.dim on `value` names a constant axis, so it can be
/// re-pointed at the equivalent axis of a surviving value.
bool dimsHaveConstantAxis(mlir::Value value) {
  for (mlir::Operation *user : value.getUsers())
    if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user))
      if (!dim.getConstantIndex())
        return false;
  return true;
}

/// Replace each tensor.dim on `value` with the same query on the value and
/// axis that `axes` maps its axis to.
void retargetDims(mlir::PatternRewriter &rewriter, mlir::Value value,
                  const AxisSources &axes) {
  for (mlir::Operation *user : llvm::make_early_inc_range(value.getUsers())) {
    auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user);
    if (!dim)
      continue;
    auto [src, axis] = axes[*dim.getConstantIndex()];
    rewriter.setInsertionPoint(dim);
    mlir::Value repl =
        mlir::tensor::DimOp::create(rewriter, dim.getLoc(), src, axis);
    rewriter.replaceOp(dim, repl);
  }
}

bool hasPerm(mlir::hip::TransposeOp op, std::initializer_list<int64_t> perm) {
  mlir::ArrayAttr attr = op.getPerm();
  if (attr.size() != perm.size())
    return false;
  auto it = perm.begin();
  for (mlir::Attribute a : attr) {
    auto i = mlir::dyn_cast<mlir::IntegerAttr>(a);
    if (!i || i.getInt() != *it++)
      return false;
  }
  return true;
}

/// The transpose behind `value` when it has `perm` and `consumer` is the only
/// op reading `value` besides tensor.dim shape queries, or null.
mlir::hip::TransposeOp onlyUseTranspose(mlir::Value value,
                                        mlir::Operation *consumer,
                                        std::initializer_list<int64_t> perm) {
  auto op = value.getDefiningOp<mlir::hip::TransposeOp>();
  if (!op || !hasSingleValueUse(value, consumer) || !hasPerm(op, perm))
    return {};
  return op;
}

bool isRank3F16(mlir::Value value) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  return type && type.getRank() == 3 && type.getElementType().isF16();
}

struct SegmentAttentionFusion
    : public mlir::OpRewritePattern<mlir::hip::TransposeOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::TransposeOp outT,
                  mlir::PatternRewriter &rewriter) const override {
    if (!hasPerm(outT, {1, 0, 2}) || !isRank3F16(outT.getInput()))
      return rewriter.notifyMatchFailure(outT, "not a rank-3 f16 [1,0,2]");
    // Besides the next op of the chain, each intermediate may only feed
    // tensor.dim shape queries (dynamic shapes size the next op's buffer from
    // them); those are re-pointed at q / k below.
    auto pv = outT.getInput().getDefiningOp<mlir::hip::MatmulOp>();
    if (!pv || !hasSingleValueUse(outT.getInput(), outT) ||
        pv.getTransA() != 0 || pv.getTransB() != 0)
      return rewriter.notifyMatchFailure(outT, "input is not a plain matmul");
    auto sms = pv.getA().getDefiningOp<mlir::hip::ScaledMaskedSoftmaxOp>();
    if (!sms || !hasSingleValueUse(pv.getA(), pv))
      return rewriter.notifyMatchFailure(
          outT, "matmul lhs is not hip.scaled_masked_softmax");
    auto qk = sms.getInput().getDefiningOp<mlir::hip::MatmulOp>();
    if (!qk || !hasSingleValueUse(sms.getInput(), sms) || qk.getTransA() != 0 ||
        qk.getTransB() != 0)
      return rewriter.notifyMatchFailure(outT, "scores are not a plain matmul");
    mlir::hip::TransposeOp qT = onlyUseTranspose(qk.getA(), qk, {1, 0, 2});
    mlir::hip::TransposeOp kT = onlyUseTranspose(qk.getB(), qk, {1, 2, 0});
    auto vT = pv.getB().getDefiningOp<mlir::hip::TransposeOp>();
    if (!qT || !kT || !vT || !hasPerm(vT, {1, 0, 2}))
      return rewriter.notifyMatchFailure(
          outT, "q / k / v are not the [S,H,D] head transposes");
    for (mlir::Value v :
         {qk.getA(), qk.getB(), sms.getInput(), pv.getA(), outT.getInput()})
      if (!dimsHaveConstantAxis(v))
        return rewriter.notifyMatchFailure(
            outT, "a shape query on the chain has a dynamic axis");

    mlir::Value ctx = outT.getCtx();
    for (mlir::Operation *op :
         {pv.getOperation(), sms.getOperation(), qk.getOperation(),
          qT.getOperation(), kT.getOperation(), vT.getOperation()})
      if (op->getOperand(0) != ctx)
        return rewriter.notifyMatchFailure(outT, "ops must share a context");

    mlir::Value q = qT.getInput(), k = kT.getInput(), v = vT.getInput();
    if (!isRank3F16(q) || q.getType() != k.getType() ||
        q.getType() != v.getType())
      return rewriter.notifyMatchFailure(
          outT, "q, k and v must share one rank-3 f16 type");
    if (outT->getResult(0).getType() != q.getType())
      return rewriter.notifyMatchFailure(outT, "output must be [S,H,D]");
    const int64_t headDim =
        mlir::cast<mlir::RankedTensorType>(q.getType()).getDimSize(2);
    if (mlir::ShapedType::isDynamic(headDim) || headDim > kMaxHeadDim)
      return rewriter.notifyMatchFailure(outT, "head dim must be static <= 80");
    if (sms.getRowIds() != sms.getColIds())
      return rewriter.notifyMatchFailure(
          outT, "row and column ids must be one vector");
    if (sms.getFill().convertToFloat() > kMaxFill)
      return rewriter.notifyMatchFailure(outT, "fill too high to drop");

    // Shape queries on the values about to go: [H,S,D] qt and ctx, [H,D,S]
    // kt, [H,S,S] scores and probabilities, with q and k [S,H,D].
    const AxisSources hsd = {{q, 1}, {q, 0}, {q, 2}};
    const AxisSources hds = {{k, 1}, {k, 2}, {k, 0}};
    const AxisSources hss = {{q, 1}, {q, 0}, {k, 0}};
    retargetDims(rewriter, qk.getA(), hsd);
    retargetDims(rewriter, qk.getB(), hds);
    retargetDims(rewriter, sms.getInput(), hss);
    retargetDims(rewriter, pv.getA(), hss);
    retargetDims(rewriter, outT.getInput(), hsd);

    // Head-major key into the query transpose's [H,S,D] buffer.
    rewriter.setInsertionPoint(outT);
    auto keyHeads = mlir::hip::TransposeOp::create(
        rewriter, kT.getLoc(), qT->getResult(0).getType(), ctx, k,
        qT.getOutput(), rewriter.getI64ArrayAttr({1, 0, 2}));
    auto fused = mlir::hip::SegmentAttentionOp::create(
        rewriter, outT.getLoc(), outT->getResult(0).getType(), ctx, q,
        keyHeads->getResult(0), vT->getResult(0), sms.getRowIds(),
        sms.getColIds(), outT.getOutput(), sms.getScaleAttr());
    rewriter.replaceOp(outT, fused->getResult(0));
    rewriter.eraseOp(pv);
    rewriter.eraseOp(sms);
    rewriter.eraseOp(qk);
    rewriter.eraseOp(kT);
    rewriter.eraseOp(qT);
    // vT now feeds the fused op; the greedy driver drops the old buffers.
    return mlir::success();
  }
};

} // namespace

void populateSegmentAttentionFusionPattern(mlir::RewritePatternSet &patterns,
                                           mlir::PatternBenefit benefit) {
  patterns.add<SegmentAttentionFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
