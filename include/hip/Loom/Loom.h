/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Loom.h - The Loom compiler backend's entry points ------------------===//
//
// The only Loom declarations the rest of hip-ep sees. The HIP pipeline calls
// them when hip-ep is built with HIP_EP_ENABLE_LOOM
// (lib/Dialect/Hip/Transforms/Pipelines.cpp). See
// docs/design/packed-matmul-loom-backend.md.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_COMPILER_LOOM_LOOM_H
#define HIP_COMPILER_LOOM_LOOM_H

#include "mlir/Pass/Pass.h"

#include <memory>
#include <string>
#include <vector>

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;
} // namespace mlir

namespace mlir::hip::loom {

/// Block encodings (GGUF names) whose hip.matmul_packed this backend compiles.
std::vector<std::string> getAcceptedEncodings();

/// Compiles each hip.matmul_packed in the module into a packed-matmul image
/// and host grid function (hip.packed.image, hip.packed.grid).
std::unique_ptr<Pass> createCompilePackedMatmulPass();

/// Lowers each compiled hip.matmul_packed to a wrap_packed_matmul call
/// (lib/Loom/Ops/MatmulPacked/Conversion/PackedMatmulLowering.cpp), for
/// convert-hip-to-llvm.
void populatePackedMatmulLoweringPatterns(const LLVMTypeConverter &converter,
                                          RewritePatternSet &patterns);

/// Identity of everything that can change Loom's output: the pinned
/// toolchain, recipes and schedule tables. Part of the compiler identity.
std::string getPackageIdentity();

} // namespace mlir::hip::loom

#endif // HIP_COMPILER_LOOM_LOOM_H
