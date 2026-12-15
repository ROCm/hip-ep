/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- hc_pre_mix_gemm_fusion.cpp - gate GEMM into pre_mix ----------------===//
//
//   Before:
//     %g = hip.matmul_nbits(%ctx) ins(%a, %b, %s : tensor<?x?x320xf16>, ...)
//            outs(...) {K = 320, N = 10240, bits = 4, block_size = 32, ...}
//            : tensor<?x?x10240xf16>
//     %y = hip.hyper_connection_pre_mix(%ctx)
//            ins(%x, %g : tensor<?x?x10240xf16>, tensor<?x?x10240xf16>)
//            outs(%e : tensor<?x?x2560xf16>)
//            {branches = 4, hidden = 2560, flattened = 1,
//             gate_layout = "feature", gate_sigmoid = 1,
//             reduction_scale = 0.25} : tensor<?x?x2560xf16>
//   After:
//     %y = hip.matmul_nbits_hc_pre_mix(%ctx)
//            ins(%a, %b, %s, %x : tensor<?x?x320xf16>, ...,
//            tensor<?x?x10240xf16>) outs(%e : tensor<?x?x2560xf16>) {K = 320, N
//            = 10240, bits = 4, block_size = 32, branches = 4,
//             hidden = 2560, reduction_scale = 0.25} : tensor<?x?x2560xf16>
//
// Matches only a gate GEMM without zero points, g_idx or bias whose single
// consumer is the pre_mix, and whose A, the streams and the output have one
// rank. The fused op keeps the unfused rounding (gate and sigmoid to the
// element type), and the runtime falls back to the pair where its kernel
// does not apply, so the rewrite is always legal.
//
//===----------------------------------------------------------------------===//

#include "hc_pre_mix_gemm_fusion.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/SmallVector.h"

namespace hip {
namespace fusion_transform {
namespace {

struct HcPreMixGemmFusion
    : public mlir::OpRewritePattern<mlir::hip::HyperConnectionPreMixOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::HyperConnectionPreMixOp preMix,
                  mlir::PatternRewriter &rewriter) const override {
    if (preMix->getNumResults() != 1 + preMix.getQuantOutputs().size())
      return rewriter.notifyMatchFailure(preMix, "expected tensor mode");
    if (preMix.getFlattened() != 1 || preMix.getGateLayout() != "feature" ||
        preMix.getGateSigmoid() != 1)
      return rewriter.notifyMatchFailure(
          preMix, "needs a flattened sigmoid feature gate");

    auto gemm = preMix.getPreMix().getDefiningOp<mlir::hip::MatMulNBitsOp>();
    if (!gemm || gemm->getNumResults() != 1)
      return rewriter.notifyMatchFailure(preMix, "gate is not a matmul_nbits");
    if (gemm.getHandle() != preMix.getCtx())
      return rewriter.notifyMatchFailure(
          preMix, "gemm and pre_mix use different contexts");
    // The fused kernel starts at weight row zero.
    auto offset = gemm->getAttrOfType<mlir::IntegerAttr>("row_offset");
    if (offset && offset.getInt() != 0)
      return rewriter.notifyMatchFailure(gemm, "nonzero weight row offset");
    if (gemm.getZeroPoints() || gemm.getGIdx() || gemm.getBias())
      return rewriter.notifyMatchFailure(
          gemm, "zero points, g_idx and bias are not fused");
    mlir::Value gate = gemm->getResult(0);
    if (!hasSingleValueUse(gate, preMix))
      return rewriter.notifyMatchFailure(gemm, "gate has another consumer");

    auto branches = static_cast<int64_t>(preMix.getBranches());
    auto hidden = static_cast<int64_t>(preMix.getHidden());
    auto n = static_cast<int64_t>(gemm.getN());
    if (branches <= 0 || hidden <= 0 || n != branches * hidden)
      return rewriter.notifyMatchFailure(preMix, "N != branches * hidden");
    auto aType = mlir::dyn_cast<mlir::RankedTensorType>(gemm.getA().getType());
    auto xType =
        mlir::dyn_cast<mlir::RankedTensorType>(preMix.getStreams().getType());
    auto yType =
        mlir::dyn_cast<mlir::RankedTensorType>(preMix->getResult(0).getType());
    if (!aType || !xType || !yType || aType.getRank() < 1 ||
        xType.getRank() != aType.getRank() ||
        yType.getRank() != aType.getRank())
      return rewriter.notifyMatchFailure(preMix, "ranks differ");
    if (xType.getElementType() != aType.getElementType() ||
        yType.getElementType() != aType.getElementType())
      return rewriter.notifyMatchFailure(preMix, "element types differ");
    auto activationType = aType.getElementType();
    auto scaleType = mlir::cast<mlir::ShapedType>(gemm.getScales().getType())
                         .getElementType();
    if ((!activationType.isF16() && !activationType.isF32()) ||
        (!scaleType.isF16() && !scaleType.isF32()))
      return rewriter.notifyMatchFailure(gemm, "fused ABI requires f16 or f32");

    llvm::SmallVector<mlir::tensor::DimOp> dimUsers;
    for (mlir::Operation *user : gate.getUsers()) {
      auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user);
      if (!dim)
        continue;
      if (!dim.getConstantIndex())
        return rewriter.notifyMatchFailure(dim, "dynamic dim index");
      dimUsers.push_back(dim);
    }

    // The gate's leading extents are A's and its last is N.
    int64_t last = aType.getRank() - 1;
    for (mlir::tensor::DimOp dim : dimUsers) {
      rewriter.setInsertionPoint(dim);
      int64_t axis = *dim.getConstantIndex();
      mlir::Value extent =
          axis == last
              ? mlir::arith::ConstantIndexOp::create(rewriter, dim.getLoc(), n)
                    .getResult()
              : mlir::tensor::DimOp::create(rewriter, dim.getLoc(), gemm.getA(),
                                            axis)
                    .getResult();
      rewriter.replaceOp(dim, extent);
    }

    rewriter.setInsertionPoint(preMix);
    auto fused = mlir::hip::MatMulNBitsHcPreMixOp::create(
        rewriter, preMix.getLoc(), preMix->getResultTypes(), gemm.getHandle(),
        gemm.getA(), gemm.getB(), gemm.getScales(), preMix.getStreams(),
        preMix.getOutput(), preMix.getQuantOutputs(), gemm.getKAttr(),
        gemm.getNAttr(), gemm.getBitsAttr(), gemm.getBlockSizeAttr(),
        rewriter.getI64IntegerAttr(scaleType.getIntOrFloatBitWidth() / 8),
        preMix.getBranchesAttr(),
        preMix.getHiddenAttr(), preMix.getReductionScaleAttr(),
        preMix.getQuantBlockSizeAttr());
    rewriter.replaceOp(preMix, fused->getResults());
    rewriter.eraseOp(gemm);
    return mlir::success();
  }
};

} // namespace

void populateHcPreMixGemmFusionPattern(mlir::RewritePatternSet &patterns,
                                       mlir::PatternBenefit benefit) {
  patterns.add<HcPreMixGemmFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip
