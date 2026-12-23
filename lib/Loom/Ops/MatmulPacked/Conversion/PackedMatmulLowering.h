/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_COMPILER_LOOM_PACKEDMATMULLOWERING_H
#define HIP_COMPILER_LOOM_PACKEDMATMULLOWERING_H

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;
} // namespace mlir

namespace mlir::hip::loom {

/// Lowers each compiled hip.matmul_packed to a wrap_packed_matmul call; the
/// packed-matmul provider contributes these patterns to convert-hip-to-llvm.
void populatePackedMatmulLoweringPatterns(const LLVMTypeConverter &converter,
                                          RewritePatternSet &patterns);

} // namespace mlir::hip::loom

#endif // HIP_COMPILER_LOOM_PACKEDMATMULLOWERING_H
