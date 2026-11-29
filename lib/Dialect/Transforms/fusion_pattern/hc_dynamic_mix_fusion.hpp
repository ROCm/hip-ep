/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- hc_dynamic_mix_fusion.hpp - hyper-connection mix weight chain ------===//
//
// Collapse the dynamic weight chain of a Qwen3.8-Flash-Next hyper-connection
//
//   %d   = hip.matmul_nbits(%x)  N = mix + branches, K = branches * hidden
//   %s   = hip.swish(hip.mul(%d[..., :mix], c))
//   %u   = hip.matmul_nbits(%s)  N = branches * hidden, K = mix
//   %mix = hip.hyper_connection_pre_mix(%x, %u)  sigmoid feature gate
//   %g   = %d[..., mix:]
//
// into one hip.hc_dynamic_mix producing %mix and %g, whose decode path is two
// kernels instead of seven.
//
// Before/After IR: hc_dynamic_mix_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateHcDynamicMixFusionPattern(mlir::RewritePatternSet &patterns,
                                       mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
