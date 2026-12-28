/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Loom.h - The Loom compiler backend's entry points ------------------===//
//
// The only Loom declarations the rest of hip-ep sees. The HIP pipeline calls
// them when hip-ep is built with HIP_EP_ENABLE_LOOM
// (lib/Dialect/Hip/Transforms/Pipelines.cpp). Each operator the backend
// compiles is a provider behind these entry points (lib/Loom/Core/
// OperatorProvider.h). See docs/design/loom-backend.md.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_COMPILER_LOOM_LOOM_H
#define HIP_COMPILER_LOOM_LOOM_H

#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringRef.h"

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

/// loom-compile: compiles every operation a Loom operator provider owns and
/// selects into an image and a host grid function, after bufferization and
/// before the HIP-to-LLVM lowering.
std::unique_ptr<Pass> createCompilePass();
std::unique_ptr<Pass> createCompilePass(llvm::StringRef boardCacheDirectory);

/// loom-compile-packed-matmul, the earlier name of loom-compile, kept while
/// scripts and tests move to the new name.
std::unique_ptr<Pass> createCompilePackedMatmulPass();

/// Lowers every compiled Loom operation to its launcher call, for
/// convert-hip-to-llvm.
void populateLoweringPatterns(const LLVMTypeConverter &converter,
                              RewritePatternSet &patterns);

/// Identity of everything that can change Loom's output: the pinned
/// toolchain, recipes and schedule tables. Part of the compiler identity.
std::string getPackageIdentity();

} // namespace mlir::hip::loom

#endif // HIP_COMPILER_LOOM_LOOM_H
