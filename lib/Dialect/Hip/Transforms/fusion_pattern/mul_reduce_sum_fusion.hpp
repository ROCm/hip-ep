/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- mul_reduce_sum_fusion.hpp - one kernel for a weighted sum ---------===//
//
// Fuse a broadcast product that one reduction reads,
//
//   %p = hip.mul(%ctx) ins(%x, %w)              x [B,H,Q,K], w [B,1,Q,K]
//   %y = hip.reduce_sum(%ctx) ins(%p, %axes) {reduced_axes = [3]}
//
// into hip.mul_reduce_sum, which never writes the product. When x is the
// concatenation of several tensors along the axis that is then reduced
// (hip.concat, then a collapse of the joined axes), the concatenation is
// read in place and not written either.
//
// The pattern declines unless every shape is static, the element type is f16
// or f32, the product has one use, and the layout is one the runtime handles
// (see hip_mul_reduce_sum). A product of a value with itself is left for the
// reduce_l2 rewrite.
//
// Before/After IR: mul_reduce_sum_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/ArrayRef.h"

namespace hip {
namespace fusion_transform {

/// True when the runtime kernel handles weights `w` against a product of shape
/// `x` reduced over `count` axes from `first`: `w` is 1 or `x` per axis, equal
/// to `x` on the reduced axes, and the axes before and after them merge into at
/// most 4 and 3 runs the weights treat alike (matched or 1). Mirrors
/// hip_mul_reduce_sum.
bool isMulReduceSumLayout(llvm::ArrayRef<int64_t> x, llvm::ArrayRef<int64_t> w,
                          int64_t first, int64_t count);

void populateMulReduceSumFusionPattern(mlir::RewritePatternSet &patterns,
                                       mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
