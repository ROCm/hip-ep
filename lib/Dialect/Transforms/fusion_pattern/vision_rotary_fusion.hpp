/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- vision_rotary_fusion.hpp - decomposed half-rotated RoPE ------------===//
//
// Collapse the rotary position embedding Qwen-VL style vision encoders spell
// out per head tensor
//
//   %x  [S,H,D];  %f [S,D/2] the per-token angles
//   %F  = concat(%f, %f) along the last axis
//   %c  = expand(cast(cos(%F)), [S,1,D]);  %s = expand(cast(sin(%F)), [S,1,D])
//   %rx = concat(neg(%x[..., D/2:]), %x[..., :D/2]) along the last axis
//   %y  = add(mul(%x, %c), mul(%rx, %s))
//
// into one hip.rope (non-interleaved, cos / sin given per token) on a
// [1, S, H*D] view of %x, so the slices, negation, concatenation and the
// three broadcast element-wise passes become one kernel.
//
// Before/After IR: vision_rotary_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateVisionRotaryFusionPattern(mlir::RewritePatternSet &patterns,
                                       mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
