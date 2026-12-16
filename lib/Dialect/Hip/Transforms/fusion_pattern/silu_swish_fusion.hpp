/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- silu_swish_fusion.hpp - x * sigmoid(alpha * x) chains to hip.swish -===//
//
// Collapse SiLU and Swish written out as primitive HIP ops into one hip.swish:
//
//   SiLU    x * sigmoid(x)                    alpha = 1
//   Swish   x * sigmoid(alpha * x)            alpha a scalar constant
//                                             (QuickGelu is alpha = 1.702)
//
// In a quantized graph, a per-tensor requantization round trip between two
// ops of the chain is looked through, and x may be dequantized once per
// consumer. When the sigmoid's operand and the multiply's operand dequantize
// one quantized tensor with one zero point but different scales s_sig and
// s_mul, the chain is a Swish of the multiply's operand with alpha =
// s_sig / s_mul.
//
// A SiLU whose product is read only by another hip.mul is left as it is: that
// is the gate of a gated activation, which the SwiGLU and MatMulNBits group
// fusions consume together with the following multiply.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateSiluSwishFusionPattern(mlir::RewritePatternSet &patterns,
                                    mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
