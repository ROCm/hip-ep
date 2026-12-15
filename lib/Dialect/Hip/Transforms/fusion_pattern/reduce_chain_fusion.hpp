/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- reduce_chain_fusion.hpp - one reduction for a chain of reductions --===//
//
// Merge two reductions of one kind, one reading the other,
//
//   %t = hip.reduce_max(%ctx) ins(%x, %a) {reduced_axes = [3]}
//   %y = hip.reduce_max(%ctx) ins(%t, %b) {reduced_axes = [2]}
//
// into one reduction over both sets of axes when together they are one run of
// consecutive axes, which is what one reduction kernel takes:
//
//   %y = hip.reduce_max(%ctx) ins(%x, %ab) {reduced_axes = [2, 3]}
//
// Sum, mean, max and min are taken: reducing in two steps or in one gives the
// same value for each of them.
//
// Before/After IR: reduce_chain_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateReduceChainFusionPattern(mlir::RewritePatternSet &patterns,
                                      mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
