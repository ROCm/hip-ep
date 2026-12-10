/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- geglu_fusion.hpp - GEGLU fusion pattern declaration ---------------===//
//
// Collapse an exact-GELU gated activation over complementary last-axis views:
//
//   %value = tensor.extract_slice %input[..., 0:F]
//   %gate  = tensor.extract_slice %input[..., F:2F]
//   %gelu  = hip.gelu(%ctx) ins(%gate) {approximate = "none"}
//   %y     = hip.mul(%ctx) ins(%value, %gelu)
//
// into one hip.geglu over the unsliced input. The outer multiply commutes. The
// pattern declines unless the slices preserve every leading dimension, have
// unit strides, divide a static even trailing dimension exactly in half, and
// produce identical f16 or f32 tensors. Each intermediate must have one value
// use; tensor.dim queries are retargeted before those intermediates are erased.
//
// Before/After IR: geglu_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateGegluFusionPattern(mlir::RewritePatternSet &patterns,
                                mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
