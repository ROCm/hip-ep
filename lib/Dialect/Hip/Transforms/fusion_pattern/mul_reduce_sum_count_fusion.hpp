/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- mul_reduce_sum_count_fusion.hpp - masked sum and count in one pass -===//
//
// A weighted sum over several sources, each source valid where its weighted
// value is not zero, is written as a product, the mask of its non-zero terms,
// the sum of the product masked by it and the sum of the mask:
//
//   %m = hip.mul(%x, %w)
//   %c = hip.cast(hip.less(0, hip.abs(%m)))               (the mask, as f32)
//   %num = hip.reduce_sum(hip.mul(%m, %c))
//   %den = hip.reduce_sum(%c)
//
// The masked product is the product itself, bit for bit (a zero or a NaN
// multiplied by a mask of 0 is a zero or a NaN again, any other value keeps
// itself), so the two sums are one pass over x that writes the sum of the
// products and the number of non-zero ones: hip.mul_reduce_sum_count. No
// product, abs, compare, cast or masked product is written.
//
// The pattern declines unless every shape is static, the element type is f16
// or f32, every intermediate is read only inside the chain (the views that
// reshape between the ops are followed), and the layout is one the runtime
// handles (isMulReduceSumLayout).
//
// Before/After IR: mul_reduce_sum_count_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateMulReduceSumCountFusionPattern(mlir::RewritePatternSet &patterns,
                                            mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
