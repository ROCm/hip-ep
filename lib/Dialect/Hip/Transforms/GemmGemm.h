/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_DIALECT_TRANSFORMS_GEMMGEMM_H
#define HIP_DIALECT_TRANSFORMS_GEMMGEMM_H

#include <mlir/Dialect/Func/IR/FuncOps.h>

#include <cstdint>
#include <string>

namespace mlir::hip {

// The head dims the attention merge takes. rocMLIR tiles larger ones, but no
// test compiles or measures them.
inline constexpr int64_t kMaxAttentionHeadDim = 256;

/// Merges each matmul or gemm rocMLIR kernel into the kernel that reads its
/// only result as the A operand of its own matmul or gemm, while the
/// gemm-elementwise-gemm gates pass. `counter` numbers the merged kernels.
/// Both gemms must read an element type listed in `accelTypes`.
void fuseGemmGemmKernels(func::FuncOp funcOp, int &counter,
                         ArrayRef<std::string> accelTypes);

/// Merges each matmul or gemm rocMLIR kernel, the last-axis softmax that reads
/// its only result (directly or through reshapes), and the matmul or gemm
/// kernel that reads the softmax as its A operand into one attention kernel.
/// Both gemms must read a float type listed in `accelTypes`, or f32 with a
/// score matrix larger than `f32MinScoreBytes` (0 disables that case), and have
/// head dims of at most 256. That f32 case also needs head dims of at most
/// `f32MaxHeadDim` (0 for no limit).
void fuseAttentionKernels(func::FuncOp funcOp, int &counter,
                          ArrayRef<std::string> accelTypes,
                          int64_t f32MinScoreBytes, int64_t f32MaxHeadDim);

} // namespace mlir::hip

#endif // HIP_DIALECT_TRANSFORMS_GEMMGEMM_H
