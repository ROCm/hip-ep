/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- rope_fusion.hpp - split-half rotary embedding to hip.rope ----------===//
//
// Some exports spell rotary embedding out on the two halves of each head:
//
//   x0, x1 = Split(x, axis = -1)
//   y = Concat(x0 * cos - x1 * sin, x0 * sin + x1 * cos, axis = -1)
//
// with cos and sin holding one row of head_dim / 2 values per token and
// broadcast over the heads. That is four multiplies, a subtract, an add and
// a concat per tensor, where hip.rope is one kernel. This pattern replaces
// the chain with hip.rope without position_ids, reading cos and sin as
// already expanded per token.
//
// Layouts: x [S, H, D] with cos [S', 1, D/2] (token-major, as paged
// attention feeds it), x [B, S, H, D] with cos [B', S', 1, D/2] (BSNH) and
// x [B, H, S, D] with cos [B', 1, S', D/2] (BNSH). The result keeps x's
// shape.
//
// cos may broadcast onto x: hip.rope reads one row for every token, one per
// sequence position, or one per token of every batch, and its runtime
// wrapper refuses any other row count. The pattern declines what that cannot
// serve: x statically one token long against more rows of cos (x would
// broadcast onto cos), and a batched cos whose sequence axis is not known to
// be x's.
//
// Before/After IR: rope_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateSplitHalfRopeFusionPattern(mlir::RewritePatternSet &patterns,
                                        mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
