/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- decomposed_attention_fusion.cpp - matmul/softmax/matmul to MHA -----===//
//
//   Before (%q, %k, %v are [B, S, N*H]; %cq, %ck scalar constants):
//     %q4 = tensor.expand_shape %q [[0], [1], [2, 3]]
//     %qt = hip.transpose(%ctx) ins(%q4) outs(%e0) {perm = [0, 2, 1, 3]}
//     %qs = hip.mul(%ctx) ins(%qt, %cq) outs(%e1)
//     %k4 = tensor.expand_shape %k [[0], [1], [2, 3]]
//     %kt = hip.transpose(%ctx) ins(%k4) outs(%e2) {perm = [0, 2, 3, 1]}
//     %ks = hip.mul(%ctx) ins(%kt, %ck) outs(%e3)
//     %v4 = tensor.expand_shape %v [[0], [1], [2, 3]]
//     %vt = hip.transpose(%ctx) ins(%v4) outs(%e4) {perm = [0, 2, 1, 3]}
//     %s  = hip.matmul(%ctx) ins(%qs, %ks) outs(%e5)
//     %p  = hip.miopen.softmax(%ctx) ins(%s) outs(%e6)
//     %o  = hip.matmul(%ctx) ins(%p, %vt) outs(%e7)
//     %ot = hip.transpose(%ctx) ins(%o) outs(%e8) {perm = [0, 2, 1, 3]}
//   After:
//     %a  = hip.multi_head_attention(%ctx) ins(%q, %k, %v) outs(%e)
//             {num_heads = N, scale = cq * ck}
//     %ot = tensor.expand_shape %a [[0], [1], [2, 3]]
//
// The scores and the probabilities are two [B, N, Sq, Skv] tensors in DRAM
// that exist only to be reduced. hip.multi_head_attention reads Q, K and V in
// their [B, S, N*H] layout and writes only the output.
//
// The scale may be split over Q and K, sit on the scores, or be absent. Each
// factor is a hip.mul or hip.div by a scalar constant, read through casts,
// hip.reciprocal and hip.sqrt, and the factors multiply into the op's one
// scale. K^T may be the [0, 2, 3, 1] transpose above, a [0, 2, 1, 3] one
// under the matmul's transB, or any chain of transposes that composes to it.
//
// A tensor that reaches its transpose through the expand_shape that split its
// heads feeds the op directly; any other [B, S, N, H] tensor gets a
// collapse_shape view. When the only reader of the output is the transpose
// back to [B, Sq, N, H], that transpose goes; otherwise the result is
// transposed to the [B, N, Sq, H] the chain produced.
//
// Rooted at hip.miopen.softmax, which normalizes over the last axis only.
// Every check precedes the first IR change.
//
//===----------------------------------------------------------------------===//

#include "decomposed_attention_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

#include <cmath>
#include <optional>
#include <utility>

namespace hip {
namespace fusion_transform {
namespace {

/// Head dims the BSND flash kernel of wrap_multi_head_attention takes:
/// multiples of 8 up to 160. The transposing kernel takes others, but without
/// a mask it carries the unnormalized output in fp16, which overflows to inf
/// over a long key range where the unfused chain does not.
bool bsndTakesHeadDim(int64_t headDim) {
  return headDim > 0 && headDim % 8 == 0 && headDim <= 160;
}

/// What the MultiHeadAttention conversion sets when the attribute is absent;
/// without a mask the op never reads it.
constexpr float kMaskFilterValue = -10000.0f;

/// Dimension orders relative to a [B, S, N, H] tensor: Q and V are read as
/// [B, N, S, H], K^T as [B, N, H, S].
constexpr int64_t kHeadsMajor[] = {0, 2, 1, 3};
constexpr int64_t kHeadsMajorKeysLast[] = {0, 2, 3, 1};

mlir::RankedTensorType staticF16Rank4(mlir::Value value) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  if (!type || type.getRank() != 4 || !type.hasStaticShape() ||
      !type.getElementType().isF16())
    return nullptr;
  return type;
}

/// A tensor-form hip.mul or hip.div of a tensor by a scalar constant, typed
/// like the tensor, as (tensor, factor).
std::optional<std::pair<mlir::Value, double>>
matchScalarScale(mlir::Operation *op) {
  if (!op || op->getNumResults() != 1)
    return std::nullopt;
  mlir::Type type = op->getResult(0).getType();
  if (auto mul = mlir::dyn_cast<mlir::hip::MulOp>(op)) {
    for (auto [tensor, factor] : {std::make_pair(mul.getLhs(), mul.getRhs()),
                                  std::make_pair(mul.getRhs(), mul.getLhs())}) {
      if (tensor.getType() != type)
        continue;
      if (std::optional<double> c = getScalarFloatConstant(factor))
        return std::make_pair(tensor, *c);
    }
    return std::nullopt;
  }
  if (auto div = mlir::dyn_cast<mlir::hip::DivOp>(op)) {
    std::optional<double> c = getScalarFloatConstant(div.getRhs());
    if (div.getLhs().getType() == type && c && *c != 0.0)
      return std::make_pair(div.getLhs(), 1.0 / *c);
  }
  return std::nullopt;
}

/// An attention operand traced back through the transposes and scalar scales
/// between it and the tensor holding its data. Dimension i of the operand, as
/// its matmul multiplies it, is dimension perm[i] of base.
struct TracedOperand {
  mlir::Value base;
  llvm::SmallVector<int64_t, 4> perm;
  double scale = 1.0;
  /// The transposes and scales passed, the one feeding the matmul first.
  llvm::SmallVector<mlir::Operation *> ops;
};

/// The rank-4 `operand` of a matmul that swaps its last two dimensions first
/// when `transposed` is set.
std::optional<TracedOperand> traceOperand(mlir::Value operand,
                                          bool transposed) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(operand.getType());
  if (!type || type.getRank() != 4)
    return std::nullopt;
  TracedOperand traced{operand, {0, 1, 2, 3}};
  if (transposed)
    std::swap(traced.perm[2], traced.perm[3]);
  while (mlir::Operation *def = traced.base.getDefiningOp()) {
    if (auto transpose = mlir::dyn_cast<mlir::hip::TransposeOp>(def);
        transpose && transpose->getNumResults() == 1) {
      // The verifier guarantees a permutation of the input's dimensions.
      llvm::SmallVector<int64_t> perm =
          mlir::extractFromIntegerArrayAttr<int64_t>(transpose.getPermAttr());
      for (int64_t &dim : traced.perm)
        dim = perm[dim];
      traced.base = transpose.getInput();
    } else if (auto scaled = matchScalarScale(def)) {
      traced.scale *= scaled->second;
      traced.base = scaled->first;
    } else {
      break;
    }
    traced.ops.push_back(def);
  }
  return traced;
}

/// `tensor` [B, S, N, H] as [B, S, N*H]: the source of the expand_shape that
/// split its heads when there is one, else a new collapse_shape.
mlir::Value projectionView(mlir::PatternRewriter &rewriter, mlir::Location loc,
                           mlir::Value tensor) {
  auto type = mlir::cast<mlir::RankedTensorType>(tensor.getType());
  auto viewType =
      mlir::RankedTensorType::get({type.getDimSize(0), type.getDimSize(1),
                                   type.getDimSize(2) * type.getDimSize(3)},
                                  type.getElementType());
  if (auto expand = tensor.getDefiningOp<mlir::tensor::ExpandShapeOp>();
      expand && expand.getSrc().getType() == viewType)
    return expand.getSrc();
  return mlir::tensor::CollapseShapeOp::create(
      rewriter, loc, viewType, tensor,
      llvm::SmallVector<mlir::ReassociationIndices>{{0}, {1}, {2, 3}});
}

/// Erase each op of `chain` once nothing but shape queries reads its result.
/// The queries move to the op's destination, which has the result's type.
/// Erasing one op can free the next one up the chain, hence the fixed point.
void eraseDeadChain(mlir::PatternRewriter &rewriter,
                    llvm::ArrayRef<mlir::Operation *> chain) {
  llvm::SmallVector<mlir::Operation *> live(chain);
  bool changed = true;
  while (changed) {
    changed = false;
    for (mlir::Operation *&op : live) {
      if (!op || !llvm::all_of(op->getUsers(), [](mlir::Operation *user) {
            return mlir::isa<mlir::tensor::DimOp>(user);
          }))
        continue;
      mlir::Value init =
          mlir::cast<mlir::DestinationStyleOpInterface>(op).getDpsInits()[0];
      retargetShapeQueries(rewriter, op->getResult(0), init);
      rewriter.eraseOp(op);
      op = nullptr;
      changed = true;
      if (auto empty = init.getDefiningOp<mlir::tensor::EmptyOp>();
          empty && empty->use_empty())
        rewriter.eraseOp(empty);
    }
  }
}

struct DecomposedAttentionFusion
    : public mlir::OpRewritePattern<mlir::hip::MiopenSoftmaxOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::MiopenSoftmaxOp softmax,
                  mlir::PatternRewriter &rewriter) const override {
    if (softmax->getNumResults() != 1)
      return rewriter.notifyMatchFailure(softmax, "expected tensor form");
    mlir::Value probs = softmax->getResult(0);
    mlir::RankedTensorType scoresType = staticF16Rank4(probs);
    if (!scoresType || softmax.getInput().getType() != scoresType)
      return rewriter.notifyMatchFailure(softmax,
                                         "scores are not static rank-4 f16");
    if (softmax.getAxis() != -1 &&
        softmax.getAxis() != scoresType.getRank() - 1)
      return rewriter.notifyMatchFailure(softmax,
                                         "softmax axis is not the last axis");

    // Up from the softmax: scalar scales, then the score matmul.
    double scale = 1.0;
    llvm::SmallVector<mlir::Operation *> scoreOps;
    mlir::Value scores = softmax.getInput();
    mlir::Operation *reader = softmax;
    while (true) {
      if (!hasSingleValueUse(scores, reader))
        return rewriter.notifyMatchFailure(softmax,
                                           "the scores have another reader");
      mlir::Operation *def = scores.getDefiningOp();
      std::optional<std::pair<mlir::Value, double>> scaled =
          matchScalarScale(def);
      if (!scaled)
        break;
      scale *= scaled->second;
      scoreOps.push_back(def);
      reader = def;
      scores = scaled->first;
    }
    auto qk = scores.getDefiningOp<mlir::hip::MatmulOp>();
    if (!qk || qk->getNumResults() != 1)
      return rewriter.notifyMatchFailure(softmax,
                                         "the scores are not a hip.matmul");
    scoreOps.push_back(qk);

    // Down from the softmax: the value matmul, the probabilities' one reader.
    mlir::hip::MatmulOp pv;
    for (mlir::Operation *user : probs.getUsers()) {
      if (mlir::isa<mlir::tensor::DimOp>(user))
        continue;
      pv = mlir::dyn_cast<mlir::hip::MatmulOp>(user);
      break;
    }
    if (!pv || pv->getNumResults() != 1 || !hasSingleValueUse(probs, pv) ||
        pv.getA() != probs || pv.getTransA() != 0)
      return rewriter.notifyMatchFailure(
          softmax, "the probabilities do not feed one value matmul");

    mlir::Value ctx = softmax.getCtx();
    if (qk.getCtx() != ctx || pv.getCtx() != ctx)
      return rewriter.notifyMatchFailure(softmax, "ops must share a context");

    // Q, K and V back to the [B, S, N, H] tensors they are views of.
    std::optional<TracedOperand> q =
        traceOperand(qk.getA(), qk.getTransA() != 0);
    std::optional<TracedOperand> k =
        traceOperand(qk.getB(), qk.getTransB() != 0);
    std::optional<TracedOperand> v =
        traceOperand(pv.getB(), pv.getTransB() != 0);
    if (!q || !k || !v || !llvm::equal(q->perm, kHeadsMajor) ||
        !llvm::equal(k->perm, kHeadsMajorKeysLast) ||
        !llvm::equal(v->perm, kHeadsMajor))
      return rewriter.notifyMatchFailure(
          softmax, "Q, K and V are not head-major views of [B, S, N, H]");
    if (v->scale != 1.0)
      return rewriter.notifyMatchFailure(softmax, "V is scaled");
    scale *= q->scale * k->scale;

    mlir::RankedTensorType qType = staticF16Rank4(q->base);
    mlir::RankedTensorType kType = staticF16Rank4(k->base);
    if (!qType || !kType || v->base.getType() != kType)
      return rewriter.notifyMatchFailure(
          softmax, "Q, K and V are not static rank-4 f16, or K and V differ");
    const int64_t batch = qType.getDimSize(0);
    const int64_t sq = qType.getDimSize(1);
    const int64_t heads = qType.getDimSize(2);
    const int64_t headDim = qType.getDimSize(3);
    const int64_t skv = kType.getDimSize(1);
    if (kType.getDimSize(0) != batch || kType.getDimSize(2) != heads ||
        kType.getDimSize(3) != headDim)
      return rewriter.notifyMatchFailure(
          softmax, "Q and K disagree on batch, heads or head dim");
    if (scoresType.getShape() !=
        llvm::ArrayRef<int64_t>({batch, heads, sq, skv}))
      return rewriter.notifyMatchFailure(softmax,
                                         "the scores are not [B, N, Sq, Skv]");
    mlir::Type f16 = qType.getElementType();
    auto headsMajorType =
        mlir::RankedTensorType::get({batch, heads, sq, headDim}, f16);
    mlir::Value out = pv->getResult(0);
    if (out.getType() != headsMajorType)
      return rewriter.notifyMatchFailure(softmax,
                                         "the output is not [B, N, Sq, H]");
    // Outside these shapes the op leaves the BSND kernel.
    if (sq <= 1 || !bsndTakesHeadDim(headDim))
      return rewriter.notifyMatchFailure(softmax,
                                         "shape outside the BSND flash kernel");
    // The op reads a scale of 0 as 1/sqrt(H), so it must stay positive in f32.
    const float scaleAttr = static_cast<float>(scale);
    if (!std::isfinite(scaleAttr) || !(scaleAttr > 0.0f))
      return rewriter.notifyMatchFailure(softmax, "the scale is not positive");

    mlir::hip::TransposeOp outTranspose;
    for (mlir::Operation *user : out.getUsers()) {
      if (mlir::isa<mlir::tensor::DimOp>(user))
        continue;
      auto transpose = mlir::dyn_cast<mlir::hip::TransposeOp>(user);
      if (transpose && transpose->getNumResults() == 1 &&
          hasSingleValueUse(out, transpose) &&
          llvm::equal(mlir::extractFromIntegerArrayAttr<int64_t>(
                          transpose.getPermAttr()),
                      kHeadsMajor))
        outTranspose = transpose;
      break;
    }

    llvm::SetVector<mlir::Operation *> chain;
    chain.insert(pv);
    chain.insert(softmax);
    chain.insert(scoreOps.begin(), scoreOps.end());
    for (const TracedOperand *traced : {&*q, &*k, &*v})
      chain.insert(traced->ops.begin(), traced->ops.end());

    mlir::Location loc = softmax.getLoc();
    rewriter.setInsertionPoint(pv);
    mlir::Value query = projectionView(rewriter, loc, q->base);
    mlir::Value key = projectionView(rewriter, loc, k->base);
    mlir::Value value = projectionView(rewriter, loc, v->base);
    auto attentionType =
        mlir::RankedTensorType::get({batch, sq, heads * headDim}, f16);
    mlir::Value init = mlir::tensor::EmptyOp::create(
        rewriter, loc, attentionType.getShape(), f16);
    auto attention = mlir::hip::MultiHeadAttentionOp::create(
        rewriter, loc, attentionType, ctx, query, key, value,
        /*bias=*/nullptr, /*key_padding_mask=*/nullptr,
        /*attention_bias=*/nullptr, /*past_key=*/nullptr,
        /*past_value=*/nullptr, /*past_sequence_length=*/nullptr,
        /*cache_indirection=*/nullptr, /*row_ids=*/nullptr,
        /*col_ids=*/nullptr, init, /*present_key=*/nullptr,
        /*present_value=*/nullptr, /*qk=*/nullptr,
        rewriter.getI64IntegerAttr(heads),
        rewriter.getF32FloatAttr(kMaskFilterValue),
        rewriter.getF32FloatAttr(scaleAttr), rewriter.getI64IntegerAttr(0));
    mlir::Value tokenMajor = mlir::tensor::ExpandShapeOp::create(
        rewriter, loc,
        mlir::RankedTensorType::get({batch, sq, heads, headDim}, f16),
        attention->getResult(0),
        llvm::SmallVector<mlir::ReassociationIndices>{{0}, {1}, {2, 3}});

    if (outTranspose) {
      mlir::Value transposeInit = outTranspose.getOutput();
      rewriter.replaceOp(outTranspose, tokenMajor);
      if (auto empty = transposeInit.getDefiningOp<mlir::tensor::EmptyOp>();
          empty && empty->use_empty())
        rewriter.eraseOp(empty);
    } else {
      mlir::Value headsMajorInit = mlir::tensor::EmptyOp::create(
          rewriter, loc, headsMajorType.getShape(), f16);
      mlir::Value headsMajor =
          mlir::hip::TransposeOp::create(rewriter, loc, ctx, tokenMajor,
                                         headsMajorInit,
                                         rewriter.getI64ArrayAttr(kHeadsMajor))
              ->getResult(0);
      rewriter.replaceAllUsesWith(out, headsMajor);
    }
    eraseDeadChain(rewriter, chain.getArrayRef());
    return mlir::success();
  }
};

} // namespace

void populateDecomposedAttentionFusionPattern(mlir::RewritePatternSet &patterns,
                                              mlir::PatternBenefit benefit) {
  patterns.add<DecomposedAttentionFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
