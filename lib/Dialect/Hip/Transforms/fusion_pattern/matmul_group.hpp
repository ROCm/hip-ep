/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- matmul_group.hpp - fp16 hip.matmul ops sharing one activation ------===//
//
// Decoder layers project one normalized activation through several dense
// fp16 weights. For a single decode row each hip.matmul is one GEMV launch
// that is mostly fixed cost, and a narrow projection (a per-head gate of a
// few columns) runs on a handful of workgroups. This pattern replaces 2-4
// such ops with one hip.matmul_group, which the runtime serves with one
// launch; a gate/up pair consumed only by hip.swiglu also absorbs the
// activation.
//
// Members multiply the same fp16 activation by a rank-2 fp16 weight without
// transposes. Declining is always safe: the original ops are untouched.
//
// The pattern runs after the other fusions so that it never takes a matmul
// another pattern would rewrite.
//
// Before/After IR: matmul_group.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

void populateMatmulGroupPattern(mlir::RewritePatternSet &patterns,
                                mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
