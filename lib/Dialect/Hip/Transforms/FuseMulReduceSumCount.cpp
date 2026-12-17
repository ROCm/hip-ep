/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "fusion_pattern/mul_reduce_sum_count_fusion.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

namespace mlir::hip {
#define GEN_PASS_DEF_FUSEMULREDUCESUMCOUNTPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

struct FuseMulReduceSumCountPass
    : public impl::FuseMulReduceSumCountPassBase<FuseMulReduceSumCountPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    ::hip::fusion_transform::populateMulReduceSumCountFusionPattern(
        patterns, PatternBenefit(1));
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
