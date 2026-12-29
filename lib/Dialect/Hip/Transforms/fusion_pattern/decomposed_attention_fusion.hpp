/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- decomposed_attention_fusion.hpp - matmul/softmax/matmul to MHA -----===//
//
// Collapse scaled-dot-product attention written out over head-major views of
// [B, S, N, H] tensors, or over tensors that are [B, N, S, H] themselves,
//
//   %s = hip.matmul(%ctx) ins(%q, %kT)     q [B,N,Sq,H], kT [B,N,H,Skv]
//   %p = hip.miopen.softmax(%ctx) ins(%s)  optionally after scalar scales
//   %o = hip.matmul(%ctx) ins(%p, %v)      v [B,N,Skv,H]
//
// into one hip.multi_head_attention on [B, S, N*H] views of those tensors, or
// on the [B, N, S, H] ones.
// Its BSND flash kernel never writes the scores or the probabilities and
// accumulates the output in fp32, so the pattern declines whatever that kernel
// does not take: anything but static f16, Sq = 1, or a head dim that is not a
// multiple of 8 up to 160. It also declines a folded scale that is not
// positive, a scaled V, and probabilities or scores that something else reads.
//
// Before/After IR: decomposed_attention_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateDecomposedAttentionFusionPattern(mlir::RewritePatternSet &patterns,
                                              mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
