/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- gated_delta_net_f16_gates.cpp - GDN reads its fp16 gates -----------===//
//
// When it fires is in the header; what follows is the IR it emits.
//
//   Before:
//     %d = hip.cast(%ctx) ins(%d16 : tensor<?x?x32xf16>) outs(...) {to = 1}
//     %b = hip.cast(%ctx) ins(%b16 : tensor<?x?x32xf16>) outs(...) {to = 1}
//     %o, %s = hip.gated_delta_net(%ctx) ins(%qkv, %d, %b, ...) outs(...)
//   After:
//     %o, %s = hip.gated_delta_net(%ctx) ins(%qkv, %d16, %b16, ...) outs(...)
//===----------------------------------------------------------------------===//

#include "gated_delta_net_f16_gates.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/IR/BuiltinTypes.h"

namespace hip {
namespace fusion_transform {
namespace {

/// The cast that defines `v` if it widens f16 to f32.
mlir::hip::CastOp widenedF16(mlir::Value v) {
  auto cast = v.getDefiningOp<mlir::hip::CastOp>();
  if (!cast)
    return {};
  auto in = mlir::dyn_cast<mlir::RankedTensorType>(cast.getInput().getType());
  auto out = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  return in && out && in.getElementType().isF16() &&
                 out.getElementType().isF32()
             ? cast
             : mlir::hip::CastOp();
}

/// Removes `cast` once only tensor.dim ops read it.
void eraseIfOnlyShapeRead(mlir::PatternRewriter &rewriter,
                          mlir::hip::CastOp cast) {
  mlir::Value result = cast->getResult(0);
  for (mlir::Operation *user : result.getUsers())
    if (!mlir::isa<mlir::tensor::DimOp>(user))
      return;
  retargetShapeQueries(rewriter, result, cast.getInput());
  rewriter.eraseOp(cast);
}

struct GatedDeltaNetF16Gates final
    : public mlir::OpRewritePattern<mlir::hip::GatedDeltaNetOp> {
  using mlir::OpRewritePattern<mlir::hip::GatedDeltaNetOp>::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::GatedDeltaNetOp gdn,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::hip::CastOp decay = widenedF16(gdn.getDecay());
    mlir::hip::CastOp beta = widenedF16(gdn.getBeta());
    if (!decay || !beta)
      return rewriter.notifyMatchFailure(gdn, "gates are not widened f16");
    rewriter.modifyOpInPlace(gdn, [&] {
      gdn.getDecayMutable().assign(decay.getInput());
      gdn.getBetaMutable().assign(beta.getInput());
    });
    eraseIfOnlyShapeRead(rewriter, decay);
    if (beta != decay)
      eraseIfOnlyShapeRead(rewriter, beta);
    return mlir::success();
  }
};

} // namespace

void populateGatedDeltaNetF16GatesPattern(mlir::RewritePatternSet &patterns,
                                          mlir::PatternBenefit benefit) {
  patterns.add<GatedDeltaNetF16Gates>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
