/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- ConvToGemm.cpp - hip.conv that is a GEMM, before rocMLIR outlining -===//
//
// The rewrites themselves live in `fusion_pattern/`; this pass only applies
// them on their own, ahead of the rocMLIR fusion. See ConvToGemmPass in
// Passes.td.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "fusion_pattern/patch_embed_conv_to_gemm.hpp"
#include "fusion_pattern/pointwise_conv_to_gemm.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::hip {
#define GEN_PASS_DEF_CONVTOGEMMPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

struct ConvToGemmPass : public impl::ConvToGemmPassBase<ConvToGemmPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    ::hip::fusion_transform::populatePatchEmbedConvToGemmPattern(
        patterns, PatternBenefit(2), /*skipQuantized=*/true);
    ::hip::fusion_transform::populatePointwiseConvToGemmPattern(
        patterns, PatternBenefit(1));
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
