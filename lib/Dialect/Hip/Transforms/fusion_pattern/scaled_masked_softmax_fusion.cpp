/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- scaled_masked_softmax_fusion.cpp - scale, id mask, softmax ---------===//
//
//   Before:
//     %s = hip.mul(%ctx) ins(%scores, %scale : t, tensor<f16>) outs(%e0) : t
//     %r = tensor.expand_shape %ids [[0, 1]] : tensor<?xi64> into
//     tensor<?x1xi64> %c = tensor.expand_shape %ids [[0, 1]] : tensor<?xi64>
//     into tensor<1x?xi64> %m = hip.equal(%ctx) ins(%r, %c) outs(%e1 :
//     tensor<?x?xui8>) %w = hip.where(%ctx) ins(%m, %s, %fill : ..., t,
//     tensor<f16>) outs(%e2) : t %p = hip.miopen.softmax(%ctx) ins(%w : t)
//     outs(%e3 : t) : t
//   After:
//     %p = hip.scaled_masked_softmax(%ctx) ins(%scores, %ids, %ids : t,
//            tensor<?xi64>, tensor<?xi64>) outs(%e3 : t)
//            {scale = ..., fill = ...} : t
//
// Where broadcasts its operands to its output, and the output type equals the
// scores type here, so a mask axis is either the matching scores axis or 1.
// That cannot be proven for dynamic axes at compile time; the runtime checks
// each id vector's length against the scores axis it indexes and accepts 1 as
// a broadcast, which is exactly Where's rule.
//
// Either equal operand may carry the row ids: lhs[r][0] == rhs[0][c] and
// rhs[r][0] == lhs[0][c] are the same mask once the roles are assigned.
//
//===----------------------------------------------------------------------===//

#include "scaled_masked_softmax_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include <optional>

namespace hip {
namespace fusion_transform {
namespace {

/// The 1-D integer vector a [?,1] (unitAxis = 1) or [1,?] (unitAxis = 0)
/// expand_shape was built from, or null.
mlir::Value idVectorBehind(mlir::Value expanded, int64_t unitAxis) {
  auto expand = expanded.getDefiningOp<mlir::tensor::ExpandShapeOp>();
  if (!expand)
    return {};
  auto srcType =
      mlir::dyn_cast<mlir::RankedTensorType>(expand.getSrc().getType());
  auto dstType = mlir::dyn_cast<mlir::RankedTensorType>(expand.getType());
  if (!srcType || !dstType || srcType.getRank() != 1 ||
      dstType.getRank() != 2 || dstType.getDimSize(unitAxis) != 1)
    return {};
  if (!srcType.getElementType().isInteger(64))
    return {};
  return expand.getSrc();
}

std::optional<float> scalarConstant(mlir::Value value, mlir::Type elemType) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  if (!type || type.getElementType() != elemType)
    return std::nullopt;
  std::optional<llvm::APFloat> v = getScalarFloatConstantValue(value);
  if (!v)
    return std::nullopt;
  bool lostInfo = false;
  v->convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven,
             &lostInfo);
  // f16 and f32 values are exact in f32; anything wider would be rounded.
  if (lostInfo)
    return std::nullopt;
  return v->convertToFloat();
}

struct ScaledMaskedSoftmaxFusion
    : public mlir::OpRewritePattern<mlir::hip::MiopenSoftmaxOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::MiopenSoftmaxOp softmax,
                  mlir::PatternRewriter &rewriter) const override {
    // The fused kernel writes probabilities, not their logarithm.
    if (softmax.getLogOutput())
      return rewriter.notifyMatchFailure(softmax, "log softmax");
    auto where = softmax.getInput().getDefiningOp<mlir::hip::WhereOp>();
    if (!where)
      return rewriter.notifyMatchFailure(softmax, "input is not hip.where");
    auto mul = where.getX().getDefiningOp<mlir::hip::MulOp>();
    if (!mul)
      return rewriter.notifyMatchFailure(softmax, "where x is not hip.mul");
    auto equal = where.getCondition().getDefiningOp<mlir::hip::EqualOp>();
    if (!equal)
      return rewriter.notifyMatchFailure(softmax,
                                         "where condition is not hip.equal");
    mlir::Value ctx = softmax.getCtx();
    if (!ctx || where.getCtx() != ctx || mul.getCtx() != ctx ||
        equal.getCtx() != ctx)
      return rewriter.notifyMatchFailure(softmax, "ops must share a context");
    if (!hasSingleValueUse(where->getResult(0), softmax) ||
        !hasSingleValueUse(mul->getResult(0), where))
      return rewriter.notifyMatchFailure(
          softmax, "scaled and masked scores must have one value use");

    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(softmax->getResult(0).getType());
    if (!resultType || resultType.getRank() < 2)
      return rewriter.notifyMatchFailure(softmax, "needs rank >= 2 scores");
    // The fused kernel masks the last two axes and normalizes the last one, so
    // a softmax over any other axis must not be fused.
    if (softmax.getAxis() != -1 &&
        softmax.getAxis() != resultType.getRank() - 1)
      return rewriter.notifyMatchFailure(softmax,
                                         "softmax axis is not the last axis");
    mlir::Type elemType = resultType.getElementType();
    if (!elemType.isF16() && !elemType.isF32())
      return rewriter.notifyMatchFailure(softmax, "only f16 and f32");
    if (where->getResult(0).getType() != resultType ||
        mul->getResult(0).getType() != resultType)
      return rewriter.notifyMatchFailure(
          softmax, "mul, where and softmax must share one type");

    mlir::Value scores;
    std::optional<float> scale;
    if ((scale = scalarConstant(mul.getRhs(), elemType)))
      scores = mul.getLhs();
    else if ((scale = scalarConstant(mul.getLhs(), elemType)))
      scores = mul.getRhs();
    else
      return rewriter.notifyMatchFailure(softmax,
                                         "mul has no scalar constant scale");
    if (scores.getType() != resultType)
      return rewriter.notifyMatchFailure(softmax, "scale must not broadcast");

    std::optional<float> fill = scalarConstant(where.getY(), elemType);
    if (!fill)
      return rewriter.notifyMatchFailure(softmax,
                                         "where y is not a scalar constant");

    auto condType =
        mlir::dyn_cast<mlir::RankedTensorType>(equal->getResult(0).getType());
    if (!condType || condType.getRank() != 2)
      return rewriter.notifyMatchFailure(softmax, "mask must be rank 2");
    mlir::Value rowIds = idVectorBehind(equal.getLhs(), /*unitAxis=*/1);
    mlir::Value colIds = idVectorBehind(equal.getRhs(), /*unitAxis=*/0);
    if (!rowIds || !colIds) {
      rowIds = idVectorBehind(equal.getRhs(), /*unitAxis=*/1);
      colIds = idVectorBehind(equal.getLhs(), /*unitAxis=*/0);
    }
    if (!rowIds || !colIds)
      return rewriter.notifyMatchFailure(
          softmax, "mask is not an outer comparison of two id vectors");

    retargetShapeQueries(rewriter, where->getResult(0), scores);
    retargetShapeQueries(rewriter, mul->getResult(0), scores);
    auto fused = mlir::hip::ScaledMaskedSoftmaxOp::create(
        rewriter, softmax.getLoc(), resultType, ctx, scores, rowIds, colIds,
        softmax.getOutput(), rewriter.getF32FloatAttr(*scale),
        rewriter.getF32FloatAttr(*fill));
    rewriter.replaceOp(softmax, fused.getResult(0));
    rewriter.eraseOp(where);
    rewriter.eraseOp(mul);
    // The mask and its expansions may also feed another block's where; the
    // greedy driver drops them once nothing reads them.
    return mlir::success();
  }
};

/// True when `op` has exactly the permutation `perm`.
bool hasPerm(mlir::hip::TransposeOp op, llvm::ArrayRef<int64_t> perm) {
  auto attr = op.getPerm();
  if (attr.size() != perm.size())
    return false;
  for (size_t i = 0; i < perm.size(); ++i)
    if (mlir::cast<mlir::IntegerAttr>(attr[i]).getInt() != perm[i])
      return false;
  return true;
}

/// hip.transpose of `input` with `perm`, shape-inferred from `input`.
mlir::Value emitTranspose(mlir::PatternRewriter &rewriter, mlir::Location loc,
                          mlir::Value ctx, mlir::Value input,
                          llvm::ArrayRef<int64_t> perm) {
  auto inType = mlir::cast<mlir::RankedTensorType>(input.getType());
  llvm::SmallVector<int64_t> shape;
  llvm::SmallVector<mlir::Value> dyn;
  for (int64_t p : perm)
    shape.push_back(inType.getDimSize(p));
  for (size_t i = 0; i < perm.size(); ++i)
    if (mlir::ShapedType::isDynamic(shape[i]))
      dyn.push_back(mlir::tensor::DimOp::create(rewriter, loc, input, perm[i]));
  mlir::Value init = mlir::tensor::EmptyOp::create(
      rewriter, loc, shape, inType.getElementType(), dyn);
  auto transposed = mlir::hip::TransposeOp::create(
      rewriter, loc, ctx, input, init, rewriter.getI64ArrayAttr(perm));
  return transposed.getResult(0);
}

/// Collapse Q @ K_t -> hip.scaled_masked_softmax -> @ V into one
/// hip.scaled_masked_attention (FlashAttention-2 WMMA) without materializing
/// the [H, R, C] score/probability tensors.
///
/// The fused kernel takes K as [H, C, D] and V as [H, D, C]. Those are the
/// orders WMMA reads without a scatter, and they are exactly the transposes
/// that already exist in the graph (K: perm [1,2,0] of [S,H,D], V: perm
/// [1,0,2]) with their permutations swapped, so no extra pass is added.
struct ScaledMaskedAttentionFusion
    : public mlir::OpRewritePattern<mlir::hip::MatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::MatmulOp pv,
                  mlir::PatternRewriter &rewriter) const override {
    if (pv.getTransA() || pv.getTransB())
      return rewriter.notifyMatchFailure(pv,
                                         "pv matmul must be non-transposed");
    auto sm = pv.getA().getDefiningOp<mlir::hip::ScaledMaskedSoftmaxOp>();
    if (!sm)
      return rewriter.notifyMatchFailure(pv,
                                         "lhs is not scaled_masked_softmax");
    auto qk = sm.getInput().getDefiningOp<mlir::hip::MatmulOp>();
    if (!qk || qk.getTransA() || qk.getTransB())
      return rewriter.notifyMatchFailure(
          pv, "softmax input is not non-transposed hip.matmul");

    mlir::Value ctx = pv.getCtx();
    if (!ctx || sm.getCtx() != ctx || qk.getCtx() != ctx)
      return rewriter.notifyMatchFailure(pv, "ops must share a context");
    if (!hasSingleValueUse(sm->getResult(0), pv) ||
        !hasSingleValueUse(qk->getResult(0), sm))
      return rewriter.notifyMatchFailure(
          pv, "scores and probabilities must have one value use");
    if (sm.getFill().convertToFloat() > -1e4f)
      return rewriter.notifyMatchFailure(pv, "fill must represent -inf mask");

    mlir::Value q = qk.getA();
    mlir::Value kt = qk.getB();
    mlir::Value v = pv.getB();
    auto qType = mlir::dyn_cast<mlir::RankedTensorType>(q.getType());
    auto ktType = mlir::dyn_cast<mlir::RankedTensorType>(kt.getType());
    auto vType = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    auto oType =
        mlir::dyn_cast<mlir::RankedTensorType>(pv->getResult(0).getType());
    if (!qType || !ktType || !vType || !oType || qType.getRank() != 3 ||
        ktType.getRank() != 3 || vType.getRank() != 3 || oType.getRank() != 3)
      return rewriter.notifyMatchFailure(pv, "requires rank-3 [H, S, D]");
    if (!qType.getElementType().isF16() || !ktType.getElementType().isF16() ||
        !vType.getElementType().isF16() || !oType.getElementType().isF16())
      return rewriter.notifyMatchFailure(pv, "requires f16");

    int64_t d = qType.getDimSize(2);
    if (mlir::ShapedType::isDynamic(d) || d <= 0 || d > 128 ||
        ktType.getDimSize(1) != d || vType.getDimSize(2) != d ||
        oType.getDimSize(2) != d)
      return rewriter.notifyMatchFailure(pv, "requires static head_dim <= 128");

    auto ktTr = kt.getDefiningOp<mlir::hip::TransposeOp>();
    auto vTr = v.getDefiningOp<mlir::hip::TransposeOp>();
    if (!ktTr || !hasPerm(ktTr, {1, 2, 0}) || !vTr || !hasPerm(vTr, {1, 0, 2}))
      return rewriter.notifyMatchFailure(
          pv, "K must be hip.transpose perm [1,2,0] and V perm [1,0,2]");
    // K as [H,S,D] goes right after its transpose, which precedes every op
    // that can query qk or sm. V as [H,D,S] feeds only the fused op.
    rewriter.setInsertionPointAfter(ktTr);
    mlir::Value kNat =
        emitTranspose(rewriter, ktTr.getLoc(), ctx, ktTr.getInput(), {1, 0, 2});
    rewriter.setInsertionPoint(pv);
    mlir::Value vT =
        emitTranspose(rewriter, pv.getLoc(), ctx, vTr.getInput(), {1, 2, 0});

    // Retarget any tensor.dim queries on sm or qk so both become dead.
    auto retarget3d = [&](mlir::Value oldVal) {
      for (mlir::OpOperand &use :
           llvm::make_early_inc_range(oldVal.getUses())) {
        auto dimOp = mlir::dyn_cast<mlir::tensor::DimOp>(use.getOwner());
        if (!dimOp || dimOp.getSource() != oldVal)
          continue;
        auto idx = dimOp.getConstantIndex();
        if (!idx)
          continue;
        if (*idx == 0) {
          rewriter.modifyOpInPlace(dimOp,
                                   [&] { dimOp.getSourceMutable().assign(q); });
        } else if (*idx == 1) {
          rewriter.modifyOpInPlace(dimOp,
                                   [&] { dimOp.getSourceMutable().assign(q); });
        } else if (*idx == 2) {
          rewriter.setInsertionPoint(dimOp);
          auto c1 =
              mlir::arith::ConstantIndexOp::create(rewriter, dimOp.getLoc(), 1);
          rewriter.modifyOpInPlace(dimOp, [&] {
            dimOp.getSourceMutable().assign(kNat);
            dimOp.getIndexMutable().assign(c1);
          });
        }
      }
    };
    retarget3d(sm->getResult(0));
    retarget3d(qk->getResult(0));

    rewriter.setInsertionPoint(pv);
    auto fused = mlir::hip::ScaledMaskedAttentionOp::create(
        rewriter, pv.getLoc(), oType, ctx, q, kNat, vT, sm.getRowIds(),
        sm.getColIds(), pv.getOutput(), sm.getScaleAttr());
    rewriter.replaceOp(pv, fused.getResult(0));
    if (sm->use_empty())
      rewriter.eraseOp(sm);
    if (qk->use_empty())
      rewriter.eraseOp(qk);
    if (ktTr->use_empty())
      rewriter.eraseOp(ktTr);
    if (vTr->use_empty())
      rewriter.eraseOp(vTr);
    return mlir::success();
  }
};

} // namespace

void populateScaledMaskedSoftmaxFusionPattern(mlir::RewritePatternSet &patterns,
                                              mlir::PatternBenefit benefit) {
  patterns.add<ScaledMaskedSoftmaxFusion, ScaledMaskedAttentionFusion>(
      patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
