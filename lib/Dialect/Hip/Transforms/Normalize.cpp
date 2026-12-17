/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- Normalize.cpp - front-end-neutral hip rewrites ---------------------===//
//
// hip-normalize runs right after the front-end conversion and rewrites hip ops
// into the forms the runtime kernels take. Each rewrite pattern lives in its
// own file under normalize_pattern/ and exposes a populate function; this file
// holds only the pass that applies them:
//
//   normalize_pattern/decompose_constant_pow.cpp  constant-exponent hip.pow
//   normalize_pattern/pack_elementwise_rank.cpp   elementwise rank packing
//
//===----------------------------------------------------------------------===//

#include "normalize_pattern/decompose_constant_pow.hpp"
#include "normalize_pattern/pack_elementwise_rank.hpp"

#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

namespace mlir::hip {
#define GEN_PASS_DEF_NORMALIZEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

struct NormalizePass : public impl::NormalizePassBase<NormalizePass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    normalize::populateDecomposeConstantPowPattern(patterns);
    normalize::populatePackElementwiseRankPattern(patterns);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip
