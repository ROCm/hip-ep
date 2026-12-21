/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- gemm_to_matmul.hpp - hip.gemm to hip.matmul ------------------------===//
//
// A gemm that is a plain matmul plus a row bias (alpha = beta = 1 and a [N] /
// [1, N] C) becomes hip.matmul with the bias operand, so fusions and quant
// types are written against one op. Other gemms, including one without a C,
// stay hip.gemm.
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

void populateGemmToMatmulPattern(mlir::RewritePatternSet &patterns,
                                 mlir::PatternBenefit benefit);

} // namespace fusion_transform
} // namespace hip
