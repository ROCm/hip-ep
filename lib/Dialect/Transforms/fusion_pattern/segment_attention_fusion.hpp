/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- segment_attention_fusion.hpp - frame-masked vision attention -------===//
//
// Collapse the decomposed self-attention of Qwen-VL style vision encoders
//
//   %qt = hip.transpose(%q [S,H,D]) {perm = [1, 0, 2]}
//   %kt = hip.transpose(%k [S,H,D]) {perm = [1, 2, 0]}
//   %vt = hip.transpose(%v [S,H,D]) {perm = [1, 0, 2]}
//   %s  = hip.matmul(%qt, %kt)
//   %p  = hip.scaled_masked_softmax(%s, %ids, %ids) {scale, fill}
//   %c  = hip.matmul(%p, %vt)
//   %o  = hip.transpose(%c) {perm = [1, 0, 2]}
//
// into one hip.segment_attention, a flash-attention kernel that never writes
// the [H, S, S] score matrix (1.7 GB per layer at 7292 patches and 16 heads).
// Runs after the scaled-masked-softmax fusion that builds %p.
//
// Before/After IR: segment_attention_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateSegmentAttentionFusionPattern(mlir::RewritePatternSet &patterns,
                                           mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
