/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Applies the transpose-into-matmul-flag patterns of
// lib/Dialect/Hip/IR/HipMatmulTransposeFold.cpp.

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

namespace mlir::hip {
#define GEN_PASS_DEF_FOLDTRANSPOSEINTOMATMULPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

struct FoldTransposeIntoMatmulPass
    : public impl::FoldTransposeIntoMatmulPassBase<
          FoldTransposeIntoMatmulPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    populateFoldTransposeIntoMatmulPatterns(patterns);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
