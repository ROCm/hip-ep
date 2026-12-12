/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- hyper_connection_up_pre_mix.hpp - pre-mix gated by its projection --===//
//
// A hyper-connection block computes its pre-mix gate from the normalized
// residual: a small down projection, ScaledSiLU, an int4 up projection back to
// branches * hidden, and a sigmoid folded into hip.hyper_connection_pre_mix.
// For a decode row the last three are three launches (swish, MatMulNBits,
// pre-mix) over a few kilobytes of activations plus one small weight. This
// pattern replaces them with hip.hyper_connection_up_pre_mix, which the runtime
// serves with one kernel for decode-sized calls and with the original kernels
// otherwise.
//
// It matches a flattened, feature-gated, fp16 pre-mix with gate_sigmoid 1
// whose gate is the sole value use of a symmetric 4-bit hip.matmul_nbits
// (block 32, fp16 scales, no g_idx or bias, N == branches * hidden) whose
// activation is the sole value use of a hip.swish. Declining leaves the ops
// untouched.
//
// Before/After IR: hyper_connection_up_pre_mix.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateHyperConnectionUpPreMixPattern(mlir::RewritePatternSet &patterns,
                                            mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
