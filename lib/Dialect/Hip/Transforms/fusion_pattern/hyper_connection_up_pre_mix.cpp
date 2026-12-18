/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- hyper_connection_up_pre_mix.cpp - HC up projection + pre-mix -------===//
//
// When it fires is in the header; what follows is the IR it emits.
//
//   Before:
//     %s = hip.swish(%ctx) ins(%x) outs(%es) {input_scale = 2.0}
//     %g = hip.matmul_nbits(%ctx) ins(%s, %B, %S) outs(%eg)
//     %y, %yq, %ys = hip.hyper_connection_pre_mix(%ctx) ins(%streams, %g)
//         outs(%ey) quant_outs(%eq, %esc) {gate_layout = "feature", ...}
//   After:
//     %s, %g, %y, %yq, %ys = hip.hyper_connection_up_pre_mix(%ctx)
//         ins(%x, %B, %S, %streams) outs(%es, %eg, %ey)
//         quant_outs(%eq, %esc) {silu_scale = 2.0, ...}
//
// The fused op takes the swish and matmul destinations as its own, for the
// rows its single-row kernel does not serve.
//===----------------------------------------------------------------------===//

#include "hyper_connection_up_pre_mix.hpp"

#include "fusion_utils.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace hip {
namespace fusion_transform {
namespace {

constexpr int64_t kMaxK = 512;
constexpr int64_t kMaxBranches = 16;
constexpr int64_t kMaxBranchesTimesK = 2048;

bool isF16(mlir::Value v) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  return type && type.getElementType().isF16();
}

bool isPowerOfTwo(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

struct HyperConnectionUpPreMix final
    : public mlir::OpRewritePattern<mlir::hip::HyperConnectionPreMixOp> {
  using mlir::OpRewritePattern<
      mlir::hip::HyperConnectionPreMixOp>::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::HyperConnectionPreMixOp pre,
                  mlir::PatternRewriter &rewriter) const override {
    if (pre.getGateLayout() != "feature" || pre.getFlattened() != 1)
      return rewriter.notifyMatchFailure(pre, "not a flattened feature gate");
    int64_t branches = pre.getBranches();
    int64_t hidden = pre.getHidden();
    if (branches > kMaxBranches || hidden % 32 != 0)
      return rewriter.notifyMatchFailure(pre, "unsupported branches/hidden");

    auto mm = singleUseDef<mlir::hip::MatMulNBitsOp>(pre.getPreMix(), pre);
    if (!mm || mm->getNumResults() != 1)
      return rewriter.notifyMatchFailure(pre, "gate is not a lone matmul");
    auto offset = mm->getAttrOfType<mlir::IntegerAttr>("row_offset");
    if (offset && offset.getInt() != 0)
      return rewriter.notifyMatchFailure(pre, "gate uses a weight row offset");
    int64_t k = mm.getK();
    if (mm.getBits() != 4 || mm.getZeroPoints() || mm.getGIdx() ||
        mm.getScaleElemSize() != 2 || !isPowerOfTwo(mm.getBlockSize()) ||
        mm.getBlockSize() < 32 || k % mm.getBlockSize() != 0 || k > kMaxK ||
        branches * k > kMaxBranchesTimesK || mm.getN() != branches * hidden)
      return rewriter.notifyMatchFailure(pre, "matmul shape not served");

    auto swish = singleUseDef<mlir::hip::SwishOp>(mm.getA(), mm);
    if (!swish || swish->getNumResults() != 1)
      return rewriter.notifyMatchFailure(pre, "matmul input is not a swish");
    if (!isF16(swish.getInput()) || !isF16(mm.getA()) ||
        !isF16(pre.getPreMix()) || !isF16(pre.getStreams()) ||
        !isF16(pre.getOutput()))
      return rewriter.notifyMatchFailure(pre, "not fp16");

    llvm::SmallVector<mlir::Type> resultTypes{swish->getResult(0).getType(),
                                              mm->getResult(0).getType()};
    llvm::append_range(resultTypes, pre->getResultTypes());
    rewriter.setInsertionPoint(pre);
    auto fused = mlir::hip::HyperConnectionUpPreMixOp::create(
        rewriter, pre.getLoc(), resultTypes, pre.getCtx(), swish.getInput(),
        mm.getB(), mm.getScales(), /*zero_points=*/mlir::Value(), mm.getBias(),
        pre.getStreams(), swish.getOutput(), mm.getOutput(), pre.getOutput(),
        pre.getQuantOutputs(), mm.getKAttr(), mm.getNAttr(), mm.getBitsAttr(),
        mm.getBlockSizeAttr(), mm.getAccuracyLevelAttr(),
        mm.getZpElemSizeAttr(), mm.getScaleElemSizeAttr(), swish.getAlphaAttr(),
        swish.getInputScaleAttr(), pre.getBranchesAttr(), pre.getHiddenAttr(),
        pre.getReductionScaleAttr(), pre.getGateSigmoidAttr(),
        pre.getQuantBlockSizeAttr());
    rewriter.replaceOp(pre, fused->getResults().drop_front(2));
    retargetShapeQueries(rewriter, mm->getResult(0), mm.getOutput());
    rewriter.eraseOp(mm);
    retargetShapeQueries(rewriter, swish->getResult(0), swish.getOutput());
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
