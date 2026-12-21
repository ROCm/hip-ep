/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- FoldNormEpilogue.cpp - fold a residual and activation into a norm --===//
//
// clang-format off
// Before:
//   %n = hip.instance_norm(%ctx) ins(%x, %s, %b) outs(%e0) {epsilon}
//   %a = hip.add(%ctx) ins(%n, %r) outs(%e1)
//   %y = hip.max(%ctx) ins(%a, %zero) outs(%e2)          // or hip.leaky_relu
// After:
//   %y = hip.group_norm(%ctx) ins(%x, %s, %b) residual(%r) outs(%e0)
//          {activation = 2, channels_last = 0, groups = C, epsilon}
// clang-format on
//
// The kernel applies y = act(norm + r) in its output pass, so the normalized
// tensor is never written and read back. The add and the activation fold
// separately, so either may be absent. The norm is a hip.group_norm or a
// hip.instance_norm, which is hip.group_norm with groups = C.
//
// An activation folds only when the kernel gives the result of the op's own
// HIP kernel on every input. That leaves two spellings as they are:
// hip.max(%zero, %a), which unlike hip.max(%a, %zero) returns a NaN or -0 %a,
// and a hip.leaky_relu over f64 elements whose slope is not an f32 value,
// since hip.group_norm holds its slope as an f32.
//
// hip.max(%a, %zero) gives +0 for a NaN %a as a HIP kernel, which is the
// norm's ReLU, but inside a rocMLIR kernel it is a maximum that returns the
// NaN. The `relu` option is therefore off where the rocMLIR fusion may still
// outline the max, and on after it, where every hip.max left is a HIP kernel.
//
// A hip.leaky_relu folds in both runs, so before the rocMLIR fusion as well.
// The norm multiplies by the f32 slope and rounds the product once, which is
// what the hip.leaky_relu kernel and ONNX Runtime's CPU kernel compute. A
// hip.leaky_relu that the rocMLIR fusion outlines multiplies by the slope
// rounded to the element type instead: in fp16 and bf16 its result can differ
// in the last place, and it is -0 for every negative value when the slope is
// below the type's range. Folding first keeps the HIP kernel's result on both
// paths, and the norm's output pass applies the slope where the kernel of a
// following conv would otherwise apply it as a prologue.
//
// The kernel reads r with the output's offsets. Equal dynamic types do not
// prove equal extents: [4, C, H, W] and [1, C, H, W] are both
// tensor<?xCx?x?>, and hip.add would broadcast where the kernel reads past
// r. sameRuntimeShape (runtime_shape.hpp) traces every dynamic axis of r and
// of the norm to one extent; an add it cannot prove is left alone.
// convert-onnx-to-hip folds the residuals of a static type, where the types
// are the proof.
//
// The pass runs twice. Without `relu` in the shared ONNX->HIP head, so on the
// rocMLIR path it runs before the fusion outlines the add into an elementwise
// kernel; and with it at the start of the tail, which follows the head
// directly on the library path and the rocMLIR fusion on that path.
//
//===----------------------------------------------------------------------===//

#include "fusion_pattern/fusion_utils.hpp"
#include "fusion_pattern/runtime_shape.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipQdqIo.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/APFloat.h"

#include <optional>

namespace hip {
namespace fusion_transform {
namespace {

using mlir::Operation;
using mlir::Value;

// Activation codes of hip.group_norm.
constexpr int64_t kActNone = 0;
constexpr int64_t kActRelu = 2;
constexpr int64_t kActLeakyRelu = 3;

/// A norm read as the operands and attributes of a hip.group_norm.
struct NormParts {
  Operation *op = nullptr;
  Value ctx;
  Value input;
  Value scale;
  Value bias;
  Value residual; // null when there is none
  Value init;
  mlir::IntegerAttr groups;
  mlir::IntegerAttr activation;
  mlir::IntegerAttr channelsLast;
  mlir::FloatAttr epsilon;
  mlir::FloatAttr alpha;
};

std::optional<NormParts> readNorm(Value value, mlir::Builder &builder) {
  NormParts p;
  // A norm with quantized I/O writes codes: its epilogue is not the float
  // kernel's, and the kernel takes no residual.
  if (Operation *def = value.getDefiningOp(); def && mlir::hip::getQdqIo(def))
    return std::nullopt;
  if (auto gn = value.getDefiningOp<mlir::hip::GroupNormOp>()) {
    p.op = gn;
    p.ctx = gn.getCtx();
    p.input = gn.getInput();
    p.scale = gn.getScale();
    p.bias = gn.getBias();
    p.residual = gn.getResidual();
    p.init = gn.getOutput();
    p.groups = gn.getGroupsAttr();
    p.activation = gn.getActivationAttr();
    p.channelsLast = gn.getChannelsLastAttr();
    p.epsilon = gn.getEpsilonAttr();
    p.alpha = gn.getAlphaAttr();
    return p;
  }
  auto in = value.getDefiningOp<mlir::hip::InstanceNormOp>();
  if (!in)
    return std::nullopt;
  // One channel per group. Only a static C can become `groups`, and
  // hip.group_norm needs at least one group. The kernel multiplies by
  // scale * inv_std, as hip.instance_norm does on its large rows (see
  // matchInstanceNormAsGroupNorm in NormConversion.cpp).
  auto inputType =
      mlir::dyn_cast<mlir::RankedTensorType>(in.getInput().getType());
  if (!inputType || inputType.getRank() < 3 || inputType.isDynamicDim(1) ||
      inputType.getDimSize(1) < 1)
    return std::nullopt;
  for (Value v : {in.getScale(), in.getBias()}) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
    if (!type || type.getRank() != 1 ||
        type.getElementType() != inputType.getElementType() ||
        (!type.isDynamicDim(0) &&
         type.getDimSize(0) != inputType.getDimSize(1)))
      return std::nullopt;
  }
  p.op = in;
  p.ctx = in.getCtx();
  p.input = in.getInput();
  p.scale = in.getScale();
  p.bias = in.getBias();
  p.init = in.getOutput();
  p.groups = builder.getI64IntegerAttr(inputType.getDimSize(1));
  p.activation = builder.getI64IntegerAttr(kActNone);
  p.channelsLast = builder.getI64IntegerAttr(0);
  p.epsilon = in.getEpsilonAttr();
  p.alpha = builder.getF32FloatAttr(0.01f);
  return p;
}

/// Replaces \p consumer, which writes \p consumerInit, by the hip.group_norm
/// \p p and erases the norm \p p was read from. The caller has checked that
/// the consumer's result has the norm's type and shape.
void replaceWithGroupNorm(mlir::PatternRewriter &rewriter, Operation *consumer,
                          Value consumerInit, const NormParts &p) {
  // The consumer's destination may be sized from the norm's result, which
  // has its input's shape.
  retargetShapeQueries(rewriter, p.op->getResult(0), p.input);
  rewriter.setInsertionPoint(consumer);
  // The norm's own destination is kept: it is sized from the input alone,
  // where a hip.add destination carries the broadcast of both operands.
  auto fused = mlir::hip::GroupNormOp::create(
      rewriter, rewriter.getFusedLoc({p.op->getLoc(), consumer->getLoc()}),
      p.ctx, p.input, p.scale, p.bias, p.residual, p.init, p.groups,
      p.activation, p.channelsLast, p.epsilon, p.alpha);
  rewriter.replaceOp(consumer, fused->getResult(0));
  rewriter.eraseOp(p.op);
  // A destination with side effects, such as a call that records, stays.
  Operation *consumerInitDef = consumerInit.getDefiningOp();
  if (consumerInitDef && mlir::isOpTriviallyDead(consumerInitDef))
    rewriter.eraseOp(consumerInitDef);
}

struct ResidualIntoNorm : public mlir::OpRewritePattern<mlir::hip::AddOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::AddOp add,
                  mlir::PatternRewriter &rewriter) const override {
    if (add->getNumResults() != 1)
      return rewriter.notifyMatchFailure(add, "expected one result");
    auto resultType =
        mlir::dyn_cast<mlir::RankedTensorType>(add->getResult(0).getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(add, "expected a ranked tensor");

    for (bool swapped : {false, true}) {
      Value normValue = swapped ? add.getRhs() : add.getLhs();
      Value residual = swapped ? add.getLhs() : add.getRhs();
      if (normValue.getType() != resultType || residual.getType() != resultType)
        continue;
      std::optional<NormParts> p = readNorm(normValue, rewriter);
      if (!p || p->residual || p->activation.getInt() != kActNone ||
          p->ctx != add.getCtx() || !hasSingleValueUse(normValue, add))
        continue;
      if (!sameRuntimeShape(normValue, residual))
        continue;
      p->residual = residual;
      replaceWithGroupNorm(rewriter, add, add.getOutput(), *p);
      return mlir::success();
    }
    return rewriter.notifyMatchFailure(
        add, "no single-use norm with a residual of its proven shape");
  }
};

/// Makes the activation \p act over \p x the activation of the norm that
/// defines \p x.
mlir::LogicalResult foldActivation(mlir::PatternRewriter &rewriter,
                                   Operation *act, Value ctx, Value x,
                                   Value init, int64_t activation,
                                   std::optional<float> alpha) {
  if (act->getNumResults() != 1 ||
      !mlir::isa<mlir::RankedTensorType>(x.getType()) ||
      act->getResult(0).getType() != x.getType())
    return rewriter.notifyMatchFailure(act, "activation changes the type");
  std::optional<NormParts> p = readNorm(x, rewriter);
  if (!p || p->activation.getInt() != kActNone || p->ctx != ctx ||
      !hasSingleValueUse(x, act))
    return rewriter.notifyMatchFailure(
        act, "operand is not a single-use norm without activation");
  p->activation = rewriter.getI64IntegerAttr(activation);
  if (alpha)
    p->alpha = rewriter.getF32FloatAttr(*alpha);
  replaceWithGroupNorm(rewriter, act, init, *p);
  return mlir::success();
}

/// onnx.Relu converts to hip.max(x, +0), which is the ReLU of hip.group_norm.
/// The elementwise max kernel keeps its left operand only where it is the
/// greater, so the operand order shows on a NaN or -0 x: hip.max(x, +0)
/// gives +0 and hip.max(+0, x) gives x. The second is left alone.
struct ReluIntoNorm : public mlir::OpRewritePattern<mlir::hip::MaxOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::MaxOp max,
                  mlir::PatternRewriter &rewriter) const override {
    std::optional<llvm::APFloat> zero =
        getScalarFloatConstantValue(max.getRhs());
    if (!zero || !zero->isPosZero())
      return rewriter.notifyMatchFailure(max, "right operand is not +0");
    return foldActivation(rewriter, max, max.getCtx(), max.getLhs(),
                          max.getOutput(), kActRelu, std::nullopt);
  }
};

struct LeakyReluIntoNorm
    : public mlir::OpRewritePattern<mlir::hip::LeakyReluOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::LeakyReluOp leaky,
                  mlir::PatternRewriter &rewriter) const override {
    auto type =
        mlir::dyn_cast<mlir::RankedTensorType>(leaky.getInput().getType());
    if (!type)
      return rewriter.notifyMatchFailure(leaky, "expected a ranked tensor");
    std::optional<float> alpha = mlir::hip::GroupNormOp::leakyReluAlpha(
        type.getElementType(), leaky.getAlpha().convertToDouble());
    if (!alpha)
      return rewriter.notifyMatchFailure(
          leaky, "f64 slope is not an f32, which is what hip.group_norm holds");
    return foldActivation(rewriter, leaky, leaky.getCtx(), leaky.getInput(),
                          leaky.getOutput(), kActLeakyRelu, alpha);
  }
};

} // namespace
} // namespace fusion_transform
} // namespace hip

namespace mlir::hip {
#define GEN_PASS_DEF_FOLDNORMEPILOGUEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

struct FoldNormEpiloguePass
    : public impl::FoldNormEpiloguePassBase<FoldNormEpiloguePass> {
  using FoldNormEpiloguePassBase::FoldNormEpiloguePassBase;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<::hip::fusion_transform::ResidualIntoNorm,
                 ::hip::fusion_transform::LeakyReluIntoNorm>(&getContext());
    if (relu)
      patterns.add<::hip::fusion_transform::ReluIntoNorm>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
