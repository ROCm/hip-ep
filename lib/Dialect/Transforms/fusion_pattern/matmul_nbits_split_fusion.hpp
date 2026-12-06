/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- matmul_nbits_split_fusion.hpp - one GEMM per output slice ----------===//
//
// Replace a hip.matmul_nbits whose output is only read through last-axis
// slices that tile [0, N) with one hip.matmul_nbits per slice, each reading
// its own rows of the shared weights through row_offset. The pieces are
// written contiguously, so the strided-slice copies after bufferization go
// away. Gated on the extra activation reads costing less than the copies.
//
// Before/After IR: matmul_nbits_split_fusion.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateMatMulNBitsSplitSlicedOutputPattern(
    mlir::RewritePatternSet &patterns, mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
