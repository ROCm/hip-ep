/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "joint_rounded_rms.hpp"
#include "hip/Dialect/IR/HipDialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

using namespace mlir;
using namespace mlir::hip;

namespace {
RankedTensorType plainTensor(Value value) {
  auto ty = dyn_cast<RankedTensorType>(value.getType());
  return ty && !ty.getEncoding() && ty.hasStaticShape() ? ty
                                                        : RankedTensorType{};
}

bool hasPerm(TransposeOp op, ArrayRef<int64_t> perm) {
  return op && op.getPerm() == Builder(op.getContext()).getI64ArrayAttr(perm);
}

// concat(rms_scaled(x0,g0,a), rms_scaled(x1,g1,a)) -> joint(x0,g0,x1,g1,a).
// Also recognize mul(transpose(concat(rms0,rms1)),a): the scalar multiply
// commutes with the permutation; its result still has the original transpose.
struct JointRoundedRms : OpRewritePattern<ConcatOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ConcatOp cat,
                                PatternRewriter &rw) const override {
    auto out = plainTensor(cat.getOutput());
    if (!JointRoundedRmsOp::supportsOutput(out) || cat.getAxis() != 2 ||
        cat.getInputs().size() != 2 ||
        !cat.getOutput().getDefiningOp<tensor::EmptyOp>())
      return failure();
    RoundedRmsNormOp rms[2];
    Value x[2];
    TransposeOp trans[2];
    for (unsigned i : {0u, 1u}) {
      Value v = cat.getInputs()[i];
      rms[i] = v.getDefiningOp<RoundedRmsNormOp>();
      if (!rms[i] || !v.hasOneUse() || rms[i]->getBlock() != cat->getBlock() ||
          rms[i].getCtx() != cat.getCtx() || !plainTensor(v) ||
          !plainTensor(rms[i].getGain()))
        return failure();
      x[i] = rms[i].getInput();
      auto ty = plainTensor(x[i]);
      if (!ty || ty != v.getType() || ty.getRank() != 4 ||
          ty.getDimSize(0) != out.getDimSize(0) ||
          ty.getDimSize(1) != out.getDimSize(1) || ty.getDimSize(2) <= 0 ||
          ty.getDimSize(2) >= out.getDimSize(2))
        return failure();
      trans[i] = x[i].getDefiningOp<TransposeOp>();
      if (!hasPerm(trans[i], {0, 2, 1, 3}) || !x[i].hasOneUse() ||
          trans[i]->getBlock() != cat->getBlock() ||
          trans[i].getCtx() != cat.getCtx() ||
          !plainTensor(trans[i].getInput()))
        trans[i] = nullptr;
    }
    if (plainTensor(x[0]).getDimSize(2) + plainTensor(x[1]).getDimSize(2) !=
            out.getDimSize(2) ||
        rms[0].getEpsilonAttr() != rms[1].getEpsilonAttr() ||
        rms[0].getPostScale() != rms[1].getPostScale())
      return failure();
    Value scale = rms[0].getPostScale();
    MulOp trailing;
    if (!scale) {
      if (!cat->getResult(0).hasOneUse())
        return failure();
      auto t = dyn_cast<TransposeOp>(*cat->getResult(0).getUsers().begin());
      if (!hasPerm(t, {0, 1, 3, 2}) || t.getInput() != cat->getResult(0) ||
          t.getCtx() != cat.getCtx() || t->getBlock() != cat->getBlock() ||
          !plainTensor(t.getOutput()) || !t->getResult(0).hasOneUse())
        return failure();
      trailing = dyn_cast<MulOp>(*t->getResult(0).getUsers().begin());
      if (!trailing || trailing->getBlock() != cat->getBlock() ||
          trailing.getCtx() != cat.getCtx() ||
          trailing.getLhs() != t->getResult(0) ||
          trailing.getOutput().getType() != trailing.getLhs().getType())
        return failure();
      scale = trailing.getRhs();
      // The new joint is placed at the concat. Do not hoist the scale's
      // producer, even when it is a scalar expression.
      if (scale.getParentBlock() != cat->getBlock() ||
          (scale.getDefiningOp() &&
           !scale.getDefiningOp()->isBeforeInBlock(cat)))
        return failure();
    }
    auto s = plainTensor(scale);
    if (!s || !s.getElementType().isF16() || s.getRank() > 4 ||
        !llvm::all_of(s.getShape(), [](int64_t n) { return n == 1; }))
      return failure();
    // If a transpose was already absorbed by an upstream projection (or
    // is shared), consume the actual BHSD values. Never duplicate a producer.
    bool tokenMajor = trans[0] && trans[1];
    if (tokenMajor)
      for (unsigned i : {0u, 1u})
        x[i] = trans[i].getInput();
    if (trailing)
      rw.replaceOp(trailing, trailing.getLhs());
    rw.replaceOpWithNewOp<JointRoundedRmsOp>(
        cat, cat.getCtx(), x[0], rms[0].getGain(), x[1], rms[1].getGain(),
        scale, cat.getOutput(), rms[0].getEpsilonAttr(),
        rw.getBoolAttr(tokenMajor));
    for (unsigned i : {0u, 1u}) {
      rw.eraseOp(rms[i]);
      if (tokenMajor)
        rw.eraseOp(trans[i]);
    }
    return success();
  }
};
} // namespace

void ::hip::fusion_transform::populateJointRoundedRmsPattern(
    RewritePatternSet &patterns) {
  patterns.add<JointRoundedRms>(patterns.getContext());
}
