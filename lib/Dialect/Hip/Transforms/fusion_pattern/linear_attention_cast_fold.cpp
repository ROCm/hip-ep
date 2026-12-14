/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- linear_attention_cast_fold.cpp - fold f16 casts into the op -------===//
//
//   Before:
//     %q32 = hip.cast(%ctx) ins(%q : tensor<?x?x2048xf16>) ... {to = 1}
//     %k32 = hip.cast(%ctx) ins(%k : ...)   %v32 = hip.cast(%ctx) ins(%v : ...)
//     %b32 = hip.cast(%ctx) ins(%b : tensor<?x?x16xf16>) ... {to = 1}
//     %y:2 = hip.linear_attention(%ctx) ins(%q32, %k32, %v32 : ...f32)
//            past_state(%s : f32) decay(%g : f32) beta(%b32 : f32)
//            outs(%o32, %st : f32, f32)
//     %o = hip.cast(%ctx) ins(%y#0 : tensor<?x?x2048xf32>) ... {to = 10}
//   After:
//     %y:2 = hip.linear_attention(%ctx) ins(%q, %k, %v : ...f16)
//            past_state(%s : f32) decay(%g : f32) beta(%b : f16)
//            outs(%o16, %st : f16, f32)
//
// The fold is all-or-nothing: the runtime takes one element type for the
// per-token tensors and another for decay and the states.
//
//===----------------------------------------------------------------------===//

#include "linear_attention_cast_fold.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/SetVector.h"

namespace hip {
namespace fusion_transform {
namespace {

bool hasElementType(mlir::Value v, bool (mlir::Type::*is)() const) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  return type && (type.getElementType().*is)();
}

/// The f16 -> f32 hip.cast defining \p v, or null.
mlir::hip::CastOp widening(mlir::Value v, mlir::Value ctx) {
  auto cast = v.getDefiningOp<mlir::hip::CastOp>();
  if (!cast || cast.getCtx() != ctx ||
      !hasElementType(cast.getInput(), &mlir::Type::isF16) ||
      !hasElementType(v, &mlir::Type::isF32))
    return nullptr;
  return cast;
}

/// The only value reader of \p v when it is an f32 -> f16 hip.cast, or null.
mlir::hip::CastOp narrowingUser(mlir::Value v, mlir::Value ctx) {
  mlir::hip::CastOp cast;
  for (mlir::Operation *user : v.getUsers())
    if (!mlir::isa<mlir::tensor::DimOp>(user))
      cast = mlir::dyn_cast<mlir::hip::CastOp>(user);
  if (!cast || cast.getCtx() != ctx || !hasSingleValueUse(v, cast) ||
      !hasElementType(cast->getResult(0), &mlir::Type::isF16))
    return nullptr;
  return cast;
}

struct LinearAttentionCastFold
    : public mlir::OpRewritePattern<mlir::hip::LinearAttentionOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::LinearAttentionOp op,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Value ctx = op.getCtx();
    if (!hasElementType(op.getPresentState(), &mlir::Type::isF32) ||
        !hasElementType(op.getOutput(), &mlir::Type::isF32))
      return rewriter.notifyMatchFailure(op, "not an f32 tensor op");
    // beta_sigmoid rounds sigmoid(beta) to the per-token element type. An f32
    // op took that sigmoid in f32; narrowing the type would round it to f16.
    if (op.getBetaSigmoid())
      return rewriter.notifyMatchFailure(op, "beta_sigmoid rounds to io type");

    llvm::SmallVector<mlir::OpOperand *, 5> operands = {
        &op.getQueryMutable(), &op.getKeyMutable(), &op.getValueMutable()};
    if (op.getBeta())
      operands.push_back(&op.getBetaMutable()[0]);
    // A gated decay is a per-token tensor like the query.
    if (op.getDecayScale())
      operands.push_back(&op.getDecayMutable()[0]);
    llvm::SmallVector<mlir::hip::CastOp, 5> casts;
    for (mlir::OpOperand *operand : operands) {
      mlir::hip::CastOp cast = widening(operand->get(), ctx);
      if (!cast)
        return rewriter.notifyMatchFailure(op, "operand is not a widened f16");
      casts.push_back(cast);
    }
    mlir::Value result = op->getResult(0);
    mlir::Value state = op->getResult(1);
    mlir::hip::CastOp narrow = narrowingUser(result, ctx);
    if (!narrow)
      return rewriter.notifyMatchFailure(op, "output is not narrowed to f16");

    // The folded op replaces the state at the narrowing cast, so every state
    // reader must already follow it.
    for (mlir::Operation *user : state.getUsers()) {
      mlir::Operation *ancestor =
          narrow->getBlock()->findAncestorOpInBlock(*user);
      if (!ancestor || ancestor == narrow.getOperation() ||
          !narrow->isBeforeInBlock(ancestor))
        return rewriter.notifyMatchFailure(op, "state read before the cast");
    }

    rewriter.setInsertionPoint(narrow);
    auto folded = mlir::cast<mlir::hip::LinearAttentionOp>(rewriter.clone(*op));
    rewriter.modifyOpInPlace(folded, [&] {
      for (auto [i, operand] : llvm::enumerate(operands))
        folded->getOpOperand(operand->getOperandNumber())
            .set(casts[i].getInput());
      folded.getOutputMutable().assign(narrow.getOutput());
      folded->getResult(0).setType(narrow->getResult(0).getType());
    });

    // Shape queries of the old f32 result read its same-shaped init.
    mlir::Operation *oldInit = op.getOutput().getDefiningOp();
    retargetShapeQueries(rewriter, result, op.getOutput());
    rewriter.replaceOp(narrow, folded->getResult(0));
    rewriter.replaceAllUsesWith(state, folded->getResult(1));
    rewriter.eraseOp(op);
    if (oldInit && mlir::isOpTriviallyDead(oldInit))
      rewriter.eraseOp(oldInit);

    // Several operands may share one cast; erase each cast once.
    llvm::SmallSetVector<mlir::hip::CastOp, 5> uniqueCasts(casts.begin(),
                                                           casts.end());
    for (mlir::hip::CastOp cast : uniqueCasts) {
      mlir::Value widened = cast->getResult(0);
      if (!llvm::all_of(widened.getUsers(), [](mlir::Operation *user) {
            return mlir::isa<mlir::tensor::DimOp>(user);
          }))
        continue;
      retargetShapeQueries(rewriter, widened, cast.getInput());
      mlir::Operation *init = cast.getOutput().getDefiningOp();
      rewriter.eraseOp(cast);
      if (init && mlir::isOpTriviallyDead(init))
        rewriter.eraseOp(init);
    }
    return mlir::success();
  }
};

/// \p v when it is a rank-1 f32 tensor of \p heads elements, else null.
mlir::Value headVector(mlir::Value v, int64_t heads) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!type || type.getRank() != 1 || type.getDimSize(0) != heads ||
      !type.getElementType().isF32())
    return nullptr;
  return v;
}

/// The defining op of \p v when it is an \p OpTy on \p ctx read only by
/// \p reader, else null.
template <typename OpTy>
OpTy soleProducer(mlir::Value v, mlir::Value ctx, mlir::Operation *reader) {
  auto op = v.getDefiningOp<OpTy>();
  if (!op || op.getCtx() != ctx || !hasSingleValueUse(v, reader))
    return nullptr;
  return op;
}

/// Folds the elementwise gate prologue of a gated delta rule into the op:
///
///   %a32 = hip.cast(%a : f16 -> f32)
///   %x   = hip.add(%a32, %dt_bias : [B,T,H], [H])
///   %sp  = hip.softplus(%x)
///   %g   = hip.mul(%A, %sp : [H], [B,T,H])
///   %b   = hip.sigmoid(%braw)
///   hip.linear_attention ... decay(%g) beta(%b)
/// becomes
///   hip.linear_attention ... decay(%a) beta(%braw)
///       decay_bias(%dt_bias) decay_scale(%A) {beta_sigmoid}
///
/// The op evaluates the same f32 expressions in the same order and rounds the
/// sigmoid to beta's element type, so the result is unchanged.
struct LinearAttentionGateFold
    : public mlir::OpRewritePattern<mlir::hip::LinearAttentionOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::LinearAttentionOp op,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Value ctx = op.getCtx();
    auto queryType =
        mlir::dyn_cast<mlir::RankedTensorType>(op.getQuery().getType());
    if (!queryType || !hasElementType(op.getPresentState(), &mlir::Type::isF32))
      return rewriter.notifyMatchFailure(op, "not a tensor op with f32 state");
    mlir::Type ioElem = queryType.getElementType();
    int64_t heads = static_cast<int64_t>(op.getKvNumHeads());

    llvm::SmallVector<mlir::Operation *, 6> chain;
    mlir::Value decay, bias, scale;
    if (op.getDecay() && !op.getDecayScale()) {
      mlir::Value g = op.getDecay();
      auto gType = mlir::dyn_cast<mlir::RankedTensorType>(g.getType());
      auto mul = soleProducer<mlir::hip::MulOp>(g, ctx, op);
      auto softplus = mul ? soleProducer<mlir::hip::SoftplusOp>(
                                headVector(mul.getLhs(), heads) ? mul.getRhs()
                                                                : mul.getLhs(),
                                ctx, mul)
                          : nullptr;
      auto add = softplus ? soleProducer<mlir::hip::AddOp>(softplus.getX(), ctx,
                                                           softplus)
                          : nullptr;
      if (gType && gType.getElementType().isF32() && gType.getRank() >= 1 &&
          gType.getDimSize(gType.getRank() - 1) == heads && add) {
        scale = headVector(mul.getLhs(), heads)
                    ? mul.getLhs()
                    : headVector(mul.getRhs(), heads);
        bias = headVector(add.getRhs(), heads)
                   ? add.getRhs()
                   : headVector(add.getLhs(), heads);
        mlir::Value raw = bias == add.getRhs() ? add.getLhs() : add.getRhs();
        if (scale && bias && raw.getType() == g.getType() &&
            softplus->getResult(0).getType() == g.getType()) {
          if (ioElem.isF32()) {
            decay = raw;
          } else if (auto cast = widening(raw, ctx);
                     cast && cast.getInput().getType() ==
                                 mlir::RankedTensorType::get(gType.getShape(),
                                                             ioElem)) {
            decay = cast.getInput();
            chain.append({mul, softplus, add, cast});
          }
          if (decay && chain.empty())
            chain.append({mul, softplus, add});
        }
      }
    }

    mlir::hip::SigmoidOp sigmoid;
    if (op.getBeta() && !op.getBetaSigmoid())
      sigmoid = soleProducer<mlir::hip::SigmoidOp>(op.getBeta(), ctx, op);
    if (!decay && !sigmoid)
      return rewriter.notifyMatchFailure(op, "no gate prologue to fold");

    mlir::OperationState state(op.getLoc(), op->getName());
    state.addOperands({ctx, op.getQuery(), op.getKey(), op.getValue()});
    auto optional = [&](mlir::Value v) {
      if (v)
        state.addOperands(v);
      return v ? 1 : 0;
    };
    int32_t past = optional(op.getPastState());
    int32_t hasDecay = optional(decay ? decay : op.getDecay());
    int32_t hasBeta = optional(sigmoid ? sigmoid.getX() : op.getBeta());
    int32_t hasBias = optional(decay ? bias : op.getDecayBias());
    int32_t hasScale = optional(decay ? scale : op.getDecayScale());
    state.addOperands({op.getOutput(), op.getPresentState()});
    state.addTypes(op->getResultTypes());
    for (mlir::NamedAttribute attr : op->getAttrs())
      if (attr.getName() != "operand_segment_sizes" &&
          attr.getName() != "operandSegmentSizes")
        state.addAttribute(attr.getName(), attr.getValue());
    if (sigmoid)
      state.addAttribute("beta_sigmoid", rewriter.getUnitAttr());
    state.addAttribute(
        "operand_segment_sizes",
        rewriter.getDenseI32ArrayAttr(
            {1, 1, 1, 1, past, hasDecay, hasBeta, hasBias, hasScale, 1, 1}));
    rewriter.setInsertionPoint(op);
    mlir::Operation *folded = rewriter.create(state);
    rewriter.replaceOp(op, folded->getResults());

    if (sigmoid)
      chain.push_back(sigmoid);
    for (mlir::Operation *dead : chain) {
      if (!llvm::all_of(dead->getUsers(), [](mlir::Operation *user) {
            return mlir::isa<mlir::tensor::DimOp>(user);
          }))
        continue;
      auto dps = mlir::cast<mlir::DestinationStyleOpInterface>(dead);
      mlir::Value init = dps.getDpsInits().front();
      retargetShapeQueries(rewriter, dead->getResult(0), init);
      rewriter.eraseOp(dead);
      if (mlir::Operation *initOp = init.getDefiningOp();
          initOp && mlir::isOpTriviallyDead(initOp))
        rewriter.eraseOp(initOp);
    }
    return mlir::success();
  }
};

} // namespace

void populateLinearAttentionCastFoldPattern(mlir::RewritePatternSet &patterns,
                                            mlir::PatternBenefit benefit) {
  patterns.add<LinearAttentionCastFold, LinearAttentionGateFold>(
      patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
