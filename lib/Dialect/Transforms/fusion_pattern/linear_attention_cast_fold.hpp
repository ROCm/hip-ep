/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- linear_attention_cast_fold.hpp - fold f16 casts into the op -------===//
//
// An fp16 model that keeps its linear-attention recurrence in fp32 widens
// query/key/value/beta to f32 before hip.linear_attention and narrows the
// output back to f16. The runtime widens every operand to fp32 on load and
// rounds the output once, so the op can read and write the f16 tensors
// directly with an f32 state.
//
// Before/After IR: linear_attention_cast_fold.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateLinearAttentionCastFoldPattern(mlir::RewritePatternSet &patterns,
                                            mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
