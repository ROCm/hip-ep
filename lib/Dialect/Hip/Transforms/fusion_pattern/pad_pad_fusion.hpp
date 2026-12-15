/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- pad_pad_fusion.hpp - two constant hip.pad ops to one ---------------===//
//
// Merge a constant-mode hip.pad into the constant-mode hip.pad that reads it:
//
//   %p = hip.pad(%ctx) ins(%x, %pads0)   // 1x8x4x4 -> 1x8x6x6
//   %y = hip.pad(%ctx) ins(%p, %pads1)   // 1x8x6x6 -> 1x8x8x9
//
// becomes one hip.pad of %x by the summed amounts. The pattern declines unless
// both pads fill with the same value, every amount is known at compile time
// and none is negative, and the inner pad has no other reader.
//
// Before/After IR: pad_pad_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populatePadPadFusionPattern(mlir::RewritePatternSet &patterns,
                                 mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
