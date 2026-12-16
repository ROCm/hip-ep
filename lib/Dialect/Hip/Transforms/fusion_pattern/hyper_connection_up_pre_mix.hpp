/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- hyper_connection_up_pre_mix.hpp - HC up projection + pre-mix -------===//
//
// A hyper-connection block widens a short activation back to the stream
// width and reduces the streams with it:
//
//   hip.swish (ScaledSiLU) -> hip.matmul_nbits (K small, N = C * H)
//     -> hip.hyper_connection_pre_mix (feature gate)
//
// At decode each step is a launch of its own, and the swish and pre-mix
// kernels do almost no work. This pattern replaces the chain with
// hip.hyper_connection_up_pre_mix, which the runtime serves with one kernel
// for a decode row and the few rows of a speculative verify call.
//
// It fires only when that kernel can serve those rows: fp16, symmetric
// int4 weights with fp16 scales, no g_idx, a power-of-two block_size >= 32
// (the last block may be padded), K a multiple of 32 and <= 512,
// hidden % 32 == 0, at most 16 branches and branches * K <= 2048. The swish
// and the matmul must have no other users than tensor.dim ops, which are
// moved to the destinations they took their shapes from.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateHyperConnectionUpPreMixPattern(mlir::RewritePatternSet &patterns,
                                            mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
