/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- gemm_to_matmul.hpp - hip.gemm to hip.matmul ------------------------===//
//
// A gemm that is a plain matmul plus a row bias (alpha = 1; no C, or beta = 1
// with a [N] / [1, N] C) becomes hip.matmul with the bias operand, so fusions
// are written against one op. Other gemms stay hip.gemm.
//
// Before/After IR: gemm_to_matmul.cpp.
//===----------------------------------------------------------------------===//
#pragma once

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

namespace hip {
namespace fusion_transform {

/// Element types GemmLowering.cpp accepts (a matmul with a bias lowers there).
inline bool isGemmLoweringElementType(mlir::Type type) {
  return type.isF16() || type.isBF16() || type.isF32() || type.isF64();
}

/// Element types MatmulLowering.cpp passes on as an element width of 2 or 4
/// bytes; the runtime matmul has no other width.
inline bool isPlainMatmulElementType(mlir::Type type) {
  return type.isF16() || type.isBF16() || type.isF32();
}

void populateGemmToMatmulPattern(mlir::RewritePatternSet &patterns,
                                 mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
