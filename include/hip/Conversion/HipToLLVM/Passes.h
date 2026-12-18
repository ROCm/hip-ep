/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_COMPILER_CONVERSION_HIPTOLLVM_PASSES_H
#define HIP_COMPILER_CONVERSION_HIPTOLLVM_PASSES_H

#include "mlir/Pass/Pass.h"
#include "llvm/ADT/ArrayRef.h"
#include <memory>

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;

namespace hip {

/// Creates a pass that converts HIP dialect operations to LLVM dialect.
/// Lowers HIP GPU operations to LLVM calls to MIOpen/HIP runtime.
std::unique_ptr<Pass> createConvertHipToLLVMPass();

/// Adds a compiler backend's lowerings for the HIP operations it prepares.
using HipToLLVMPatternPopulator = void (*)(const LLVMTypeConverter &,
                                           RewritePatternSet &);

/// The same pass, also applying each backend's lowerings. The HIP pipeline
/// passes the backends it was built with
/// (lib/Dialect/Hip/Transforms/Pipelines.cpp).
std::unique_ptr<Pass> createConvertHipToLLVMPass(
    llvm::ArrayRef<HipToLLVMPatternPopulator> backendPatterns);

/// Register access guarantees provided by the native HIP runtime lowerings.
void registerRuntimeAccessOpInterfaceExternalModels(DialectRegistry &registry);

} // namespace hip
} // namespace mlir

#endif // HIP_COMPILER_CONVERSION_HIPTOLLVM_PASSES_H
