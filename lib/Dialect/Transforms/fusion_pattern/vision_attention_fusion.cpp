/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- vision_attention_fusion.cpp - frame-masked attention to MHA --------===//
//
//   Before:
//     %qt = hip.transpose(%ctx) ins(%q : tensor<?x16x72xf16>)
//             outs(...) {perm = [1, 0, 2]} : tensor<16x?x72xf16>
//     %kt = hip.transpose(%ctx) ins(%k : tensor<?x16x72xf16>)
//             outs(...) {perm = [1, 2, 0]} : tensor<16x72x?xf16>
//     %s  = hip.matmul(%ctx) ins(%qt, %kt) outs(...) : tensor<16x?x?xf16>
//     %p  = hip.scaled_masked_softmax(%ctx) ins(%s, %ids, %ids) outs(...)
//             {scale = ..., fill = 0xFF800000 : f32} : tensor<16x?x?xf16>
//     %vt = hip.transpose(%ctx) ins(%v : tensor<?x16x72xf16>)
//             outs(...) {perm = [1, 0, 2]} : tensor<16x?x72xf16>
//     %o  = hip.matmul(%ctx) ins(%p, %vt) outs(...) : tensor<16x?x72xf16>
//     %r  = hip.transpose(%ctx) ins(%o) outs(...) {perm = [1, 0, 2]}
//             : tensor<?x16x72xf16>
//   After:
//     %q3 = (%q viewed as tensor<1x?x1152xf16>), likewise %k3, %v3
//     %a  = hip.multi_head_attention(%ctx) ins(%q3, %k3, %v3 : ...)
//             ids(%ids, %ids : tensor<?xi64>, tensor<?xi64>)
//             outs(%e : tensor<1x?x1152xf16>)
//             {num_heads = 16, scale = ..., unidirectional = 0}
//     %r  = (%a viewed as tensor<?x16x72xf16>)
//
// The scores matmul may also read K through the [1, 0, 2] transpose with
// transB = 1, the form matmul-transpose folding leaves behind.
//
// Only one id vector for both axes is accepted: every query then keeps at
// least its own key, so no row is fully masked. The fused kernel computes the
// scores and probabilities in fp32 where the decomposed chain rounds both to
// fp16, so results differ in the last fp16 ulps.
//
//===----------------------------------------------------------------------===//

#include "vision_attention_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/STLExtras.h"

#include <array>

namespace hip {
namespace fusion_transform {
namespace {

constexpr std::array<int64_t, 3> kSwapLeading = {1, 0, 2};
constexpr std::array<int64_t, 3> kHeadsKeysLast = {1, 2, 0};

/// Smallest finite f16. A fill at or below it vanishes in the softmax as soon
/// as the row keeps one key, which a shared id vector guarantees.


bool hasPerm(mlir::hip::TransposeOp op, llvm::ArrayRef<int64_t> perm) {
  mlir::ArrayAttr attr = op.getPerm();
  if (attr.size() != perm.size())
    return false;
  return llvm::all_of(llvm::zip_equal(attr, perm), [](auto pair) {
    auto value = mlir::dyn_cast<mlir::IntegerAttr>(std::get<0>(pair));
    return value && value.getInt() == std::get<1>(pair);
  });
}

/// The f16 [S, H, D] tensor (H and D static) that a `perm` transpose on `ctx`
/// turns into the head-major operand `value`, or null.
mlir::Value sequenceMajorSource(mlir::Value value, llvm::ArrayRef<int64_t> perm,
                                mlir::Value ctx) {
  auto transpose = value.getDefiningOp<mlir::hip::TransposeOp>();
  if (!transpose || transpose.getCtx() != ctx || !hasPerm(transpose, perm))
    return {};
  auto type =
      mlir::dyn_cast<mlir::RankedTensorType>(transpose.getInput().getType());
  if (!type || type.getRank() != 3 || !type.getElementType().isF16() ||
      mlir::ShapedType::isDynamic(type.getDimSize(1)) ||
      mlir::ShapedType::isDynamic(type.getDimSize(2)))
    return {};
  return transpose.getInput();
}

struct VisionAttentionFusion
    : public mlir::OpRewritePattern<mlir::hip::TransposeOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::TransposeOp out,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Value ctx = out.getCtx();
    if (out->getNumResults() != 1 || !hasPerm(out, kSwapLeading))
      return rewriter.notifyMatchFailure(out,
                                         "not a [1, 0, 2] tensor transpose");
    auto pv = out.getInput().getDefiningOp<mlir::hip::MatmulOp>();
    if (!pv || pv.getCtx() != ctx || pv.getTransA() != 0 || pv.getTransB() != 0)
      return rewriter.notifyMatchFailure(out,
                                         "input is not a plain hip.matmul");
    auto softmax = pv.getA().getDefiningOp<mlir::hip::ScaledMaskedSoftmaxOp>();
    if (!softmax || softmax.getCtx() != ctx)
      return rewriter.notifyMatchFailure(
          out, "probabilities are not hip.scaled_masked_softmax");
    auto qk = softmax.getInput().getDefiningOp<mlir::hip::MatmulOp>();
    if (!qk || qk.getCtx() != ctx || qk.getTransA() != 0)
      return rewriter.notifyMatchFailure(out, "scores are not hip.matmul");

    mlir::Value q = sequenceMajorSource(qk.getA(), kSwapLeading, ctx);
    mlir::Value k = sequenceMajorSource(
        qk.getB(),
        qk.getTransB() != 0 ? llvm::ArrayRef<int64_t>(kSwapLeading)
                            : llvm::ArrayRef<int64_t>(kHeadsKeysLast),
        ctx);
    mlir::Value v = sequenceMajorSource(pv.getB(), kSwapLeading, ctx);
    if (!q || !k || !v)
      return rewriter.notifyMatchFailure(
          out, "q, k and v are not head-major transposes of f16 [S, H, D]");
    auto qType = mlir::cast<mlir::RankedTensorType>(q.getType());
    auto kType = mlir::cast<mlir::RankedTensorType>(k.getType());
    auto vType = mlir::cast<mlir::RankedTensorType>(v.getType());
    const int64_t heads = qType.getDimSize(1);
    const int64_t headDim = qType.getDimSize(2);
    if (kType.getDimSize(1) != heads || vType.getDimSize(1) != heads ||
        kType.getDimSize(2) != headDim || vType.getDimSize(2) != headDim)
      return rewriter.notifyMatchFailure(
          out, "q, k and v must share the head count and head size");

    if (softmax.getRowIds() != softmax.getColIds())
      return rewriter.notifyMatchFailure(
          out, "queries and keys must share one id vector");
    if (softmax.getScale().isZero() ||
        !softmax.getFill().isInfinity() || !softmax.getFill().isNegative())
      return rewriter.notifyMatchFailure(
          out, "masked scores must vanish in the softmax");

    if (!hasSingleValueUse(qk->getResult(0), softmax) ||
        !hasSingleValueUse(softmax->getResult(0), pv) ||
        !hasSingleValueUse(pv->getResult(0), out))
      return rewriter.notifyMatchFailure(
          out, "scores, probabilities and context must have one value use");
    for (mlir::Operation *op :
         {qk.getOperation(), softmax.getOperation(), pv.getOperation()})
      for (mlir::Operation *user : op->getResult(0).getUsers())
        if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user);
            dim && !dim.getConstantIndex())
          return rewriter.notifyMatchFailure(
              out, "an intermediate is queried at a runtime axis");

    auto outType =
        mlir::dyn_cast<mlir::RankedTensorType>(out->getResult(0).getType());
    if (!outType || outType.getRank() != 3 ||
        outType.getElementType() != qType.getElementType() ||
        outType.getDimSize(1) != heads || outType.getDimSize(2) != headDim)
      return rewriter.notifyMatchFailure(out, "context is not f16 [S, H, D]");

    mlir::Location loc = out.getLoc();
    mlir::Type f16 = qType.getElementType();
    const int64_t hidden = heads * headDim;
    auto toBatchSeqHidden = [&](mlir::Value x) -> mlir::Value {
      const int64_t seq =
          mlir::cast<mlir::RankedTensorType>(x.getType()).getDimSize(0);
      mlir::Value flat = mlir::tensor::CollapseShapeOp::create(
          rewriter, loc, mlir::RankedTensorType::get({seq, hidden}, f16), x,
          llvm::ArrayRef<mlir::ReassociationIndices>{{0}, {1, 2}});
      return mlir::tensor::ExpandShapeOp::create(
          rewriter, loc, mlir::RankedTensorType::get({1, seq, hidden}, f16),
          flat, llvm::ArrayRef<mlir::ReassociationIndices>{{0, 1}, {2}});
    };
    mlir::Value q3 = toBatchSeqHidden(q);
    mlir::Value k3 = toBatchSeqHidden(k);
    mlir::Value v3 = toBatchSeqHidden(v);

    const int64_t seqQ = qType.getDimSize(0);
    auto resultType = mlir::RankedTensorType::get({1, seqQ, hidden}, f16);
    llvm::SmallVector<mlir::Value> initDims;
    if (mlir::ShapedType::isDynamic(seqQ))
      initDims.push_back(mlir::tensor::DimOp::create(rewriter, loc, q, 0));
    mlir::Value init =
        mlir::tensor::EmptyOp::create(rewriter, loc, resultType, initDims);

    mlir::Value ids = softmax.getRowIds();
    auto mha = mlir::hip::MultiHeadAttentionOp::create(
        rewriter, loc, mlir::TypeRange{resultType}, ctx, q3, k3, v3,
        /*bias=*/mlir::Value(), /*key_padding_mask=*/mlir::Value(),
        /*attention_bias=*/mlir::Value(), /*past_key=*/mlir::Value(),
        /*past_value=*/mlir::Value(), /*past_sequence_length=*/mlir::Value(),
        /*cache_indirection=*/mlir::Value(), /*row_ids=*/ids,
        /*col_ids=*/ids, init, /*present_key=*/mlir::Value(),
        /*present_value=*/mlir::Value(), /*qk=*/mlir::Value(),
        rewriter.getI64IntegerAttr(heads), rewriter.getF32FloatAttr(-1.0e4f),
        softmax.getScaleAttr(), rewriter.getI64IntegerAttr(0));

    mlir::Value flat = mlir::tensor::CollapseShapeOp::create(
        rewriter, loc, mlir::RankedTensorType::get({seqQ, hidden}, f16),
        mha->getResult(0),
        llvm::ArrayRef<mlir::ReassociationIndices>{{0, 1}, {2}});
    mlir::Value context = mlir::tensor::ExpandShapeOp::create(
        rewriter, loc, outType, flat,
        llvm::ArrayRef<mlir::ReassociationIndices>{{0}, {1, 2}});
    rewriter.replaceOp(out, context);

    // Scores and probabilities are [H, Sq, Skv], the context [H, Sq, D]:
    // answer their size queries from q and k so the chain can be erased.
    auto axisSize = [&](mlir::Value x, int64_t axis) -> mlir::Value {
      const int64_t size =
          mlir::cast<mlir::RankedTensorType>(x.getType()).getDimSize(axis);
      if (mlir::ShapedType::isDynamic(size))
        return mlir::tensor::DimOp::create(rewriter, loc, x, axis);
      return mlir::arith::ConstantIndexOp::create(rewriter, loc, size);
    };
    auto answerDims = [&](mlir::Operation *op, mlir::Value lastAxisSource,
                          int64_t lastAxis) {
      for (mlir::Operation *user :
           llvm::make_early_inc_range(op->getResult(0).getUsers())) {
        auto dim = mlir::cast<mlir::tensor::DimOp>(user);
        rewriter.setInsertionPoint(dim);
        const int64_t axis = *dim.getConstantIndex();
        mlir::Value size = axis == 0   ? axisSize(q, 1)
                           : axis == 1 ? axisSize(q, 0)
                                       : axisSize(lastAxisSource, lastAxis);
        rewriter.replaceOp(dim, size);
      }
    };
    answerDims(pv, q, 2);
    rewriter.eraseOp(pv);
    answerDims(softmax, k, 0);
    rewriter.eraseOp(softmax);
    answerDims(qk, k, 0);
    rewriter.eraseOp(qk);
    return mlir::success();
  }
};

} // namespace

void populateVisionAttentionFusionPattern(mlir::RewritePatternSet &patterns,
                                          mlir::PatternBenefit benefit) {
  patterns.add<VisionAttentionFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
