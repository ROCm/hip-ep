/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#include "PackedCompiler.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::hip::loom {
// Read the preparer's command bindings, compile their device units and embed
// only manifests whose device ABI matches the prepared host program.
using CompileDeviceUnit = llvm::function_ref<llvm::Error(
    const std::filesystem::path &source, const std::filesystem::path &hsaco,
    const std::filesystem::path &manifest)>;
llvm::Expected<CompiledProjection>
readPreparedProjection(const std::filesystem::path &bundle,
                       const ProjectionSpec &spec, llvm::StringRef codebooks,
                       CompileDeviceUnit compileUnit);
} // namespace mlir::hip::loom
