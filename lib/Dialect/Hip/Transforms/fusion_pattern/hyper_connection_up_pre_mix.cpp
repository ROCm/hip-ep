/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- hyper_connection_up_pre_mix.cpp - pre-mix gated by its projection --===//
//
// Why this exists and when it declines is in the header; what follows is the
// IR it emits.
//
//   Before:
//     %a = hip.swish(%ctx) ins(%x) outs(%ea) {alpha = 1, input_scale = 0.25}
//     %g = hip.matmul_nbits(%ctx) ins(%a, %W, %S) outs(%eg)
//         {K = 256, N = 8192, bits = 4, block_size = 32}
//     %y = hip.hyper_connection_pre_mix(%ctx) ins(%streams, %g) outs(%ey)
//         {branches = 4, hidden = 2048, flattened = 1,
//          gate_layout = "feature", gate_sigmoid = 1}
//   After:
//     %y = hip.hyper_connection_up_pre_mix(%ctx) ins(%streams, %x, %W, %S)
//         outs(%ey) {K = 256, alpha = 1, block_size = 32, branches = 4,
//                    hidden = 2048, input_scale = 0.25}
//
// A pre-mix that already writes a quantized copy keeps its quant_outs.
//===----------------------------------------------------------------------===//

#include "hyper_connection_up_pre_mix.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"

#include <cstdint>

namespace hip {
namespace fusion_transform {
namespace {

constexpr int64_t kBits = 4;
constexpr int64_t kBlockSize = 32;
constexpr int64_t kScaleElemSize = 2;

bool isF16(mlir::Value v) {
  auto type = mlir::dyn_cast<mlir::ShapedType>(v.getType());
  return type && type.getElementType().isF16();
}

/// tensor.dim users of `from` may read `to` instead when `to` has its type
/// and is defined before `from`, so it dominates every such user.
bool canRetargetDims(mlir::Value from, mlir::Value to) {
  if (llvm::none_of(from.getUsers(), [](mlir::Operation *user) {
        return mlir::isa<mlir::tensor::DimOp>(user);
      }))
    return true;
  if (from.getType() != to.getType())
    return false;
  mlir::Operation *toDef = to.getDefiningOp();
  mlir::Operation *fromDef = from.getDefiningOp();
  if (!toDef)
    return true;
  return fromDef && toDef->getBlock() == fromDef->getBlock() &&
         toDef->isBeforeInBlock(fromDef);
}

struct HyperConnectionUpPreMix final
    : public mlir::OpRewritePattern<mlir::hip::HyperConnectionPreMixOp> {
  using mlir::OpRewritePattern<
      mlir::hip::HyperConnectionPreMixOp>::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::HyperConnectionPreMixOp pre,
                  mlir::PatternRewriter &rewriter) const override {
    if (pre.getGateSigmoid() != 1 || pre.getFlattened() != 1 ||
        pre.getGateLayout() != "feature" || !isF16(pre.getStreams()) ||
        !isF16(pre.getOutput()))
      return rewriter.notifyMatchFailure(pre, "not an f16 feature-gate mix");

    auto up = singleUseDef<mlir::hip::MatMulNBitsOp>(pre.getPreMix(), pre);
    if (!up || up->getNumResults() != 1 || pre.getStreams() == pre.getPreMix())
      return rewriter.notifyMatchFailure(pre, "gate is not an own projection");
    int64_t span = pre.getBranches() * pre.getHidden();
    if (up.getBits() != kBits || up.getBlockSize() != kBlockSize ||
        up.getScaleElemSize() != kScaleElemSize || up.getZeroPoints() ||
        up.getGIdx() || up.getBias() || up.getN() != span ||
        up.getK() % kBlockSize != 0 || !isF16(up.getA()))
      return rewriter.notifyMatchFailure(pre, "unsupported projection");

    auto swish = singleUseDef<mlir::hip::SwishOp>(up.getA(), up);
    if (!swish || swish->getNumResults() != 1 || !isF16(swish.getInput()))
      return rewriter.notifyMatchFailure(pre, "activation is not a swish");

    mlir::Value gate = up->getResult(0);
    mlir::Value act = swish->getResult(0);
    if (!canRetargetDims(gate, pre.getStreams()) ||
        !canRetargetDims(act, swish.getInput()))
      return rewriter.notifyMatchFailure(pre, "shape queries cannot move");

    rewriter.setInsertionPoint(pre);
    auto fused = mlir::hip::HyperConnectionUpPreMixOp::create(
        rewriter, pre.getLoc(), pre->getResultTypes(), pre.getCtx(),
        pre.getStreams(), swish.getInput(), up.getB(), up.getScales(),
        pre.getOutput(), pre.getQuantOutputs(), pre.getBranchesAttr(),
        pre.getHiddenAttr(), up.getKAttr(), up.getBlockSizeAttr(),
        rewriter.getF64FloatAttr(swish.getAlpha().convertToDouble()),
        rewriter.getF64FloatAttr(swish.getInputScale().convertToDouble()),
        pre.getReductionScaleAttr(),
        rewriter.getI64IntegerAttr(pre.getQuantBlockSize()));
    retargetShapeQueries(rewriter, gate, pre.getStreams());
    retargetShapeQueries(rewriter, act, swish.getInput());
    rewriter.replaceOp(pre, fused->getResults());
    rewriter.eraseOp(up);
    rewriter.eraseOp(swish);
    return mlir::success();
  }
};

} // namespace

void populateHyperConnectionUpPreMixPattern(mlir::RewritePatternSet &patterns,
                                            mlir::PatternBenefit benefit) {
  patterns.add<HyperConnectionUpPreMix>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
