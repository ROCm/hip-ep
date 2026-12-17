/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- vision_attention_fusion.hpp - frame-masked attention to MHA --------===//
//
// Collapse the decomposed, frame-masked self-attention of Qwen-VL style vision
// encoders
//
//   %qt = hip.transpose(%q [S,H,D]) {perm = [1, 0, 2]}
//   %kt = hip.transpose(%k [S,H,D]) {perm = [1, 2, 0]}
//   %s  = hip.matmul(%qt, %kt)
//   %p  = hip.scaled_masked_softmax(%s, %ids, %ids)
//   %vt = hip.transpose(%v [S,H,D]) {perm = [1, 0, 2]}
//   %o  = hip.matmul(%p, %vt)
//   %r  = hip.transpose(%o) {perm = [1, 0, 2]}
//
// into one hip.multi_head_attention carrying the ids as its id mask, so the
// [H,S,S] score and probability tensors are never written.
//
// Before/After IR: vision_attention_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateVisionAttentionFusionPattern(mlir::RewritePatternSet &patterns,
                                          mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
