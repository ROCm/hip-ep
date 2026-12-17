/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- gemm_geglu_fusion.hpp - biased GEMM into hip.geglu -----------------===//
//
// Fold the hip.gemm (with a bias) whose [M, 2H] result is the only input of a
// hip.geglu into hip.gemm_geglu, so the projection is never written to
// memory when the runtime's fused kernel applies.
//
// Before/After IR: gemm_geglu_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateGemmGegluFusionPattern(mlir::RewritePatternSet &patterns,
                                    mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
