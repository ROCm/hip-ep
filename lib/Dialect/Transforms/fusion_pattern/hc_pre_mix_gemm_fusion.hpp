/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- hc_pre_mix_gemm_fusion.hpp - gate GEMM into pre_mix ----------------===//
//
// Fold the hip.matmul_nbits that produces the sigmoid feature gate of a
// flattened hip.hyper_connection_pre_mix into hip.matmul_nbits_hc_pre_mix, so
// the [rows, branches * hidden] gate is never written to memory at prefill.
//
// Before/After IR: hc_pre_mix_gemm_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateHcPreMixGemmFusionPattern(mlir::RewritePatternSet &patterns,
                                       mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
