/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#include "RecipeInvocation.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include <filesystem>
#include <vector>

namespace mlir::hip::loom {
/// One packed matmul to compile: target processor and physical CU count,
/// output storage ("f16" or "f32"), the encoding's GGUF type id (`format`),
/// N, K, block elements and bytes, and the packed weight size in bytes.
struct ProjectionSpec {
  std::string processor, storage;
  int64_t activeCUs, format, n, k, blockElements, blockBytes, packedBytes;
};
/// The compiled result: the host launch functions (launch.json, lowered to the
/// grid function) and the packed-matmul image (packed_matmul_image.fbs).
struct CompiledProjection {
  llvm::json::Object host;
  std::vector<uint8_t> image;
};

/// Whether the package compiles for |processor|: Loom recipes exist for its
/// architecture family (RDNA3 or RDNA4) and the toolchain generates code for
/// it (|toolchainProcessors|; by default the targets the package was built
/// for). An error says which is missing. Admission (getAcceptedEncodings),
/// the compile pass and compilePackedProjection all ask this.
llvm::Error
checkPackedProcessor(llvm::StringRef processor,
                     llvm::ArrayRef<llvm::StringRef> toolchainProcessors);
llvm::Error checkPackedProcessor(llvm::StringRef processor);

/// Whether the packed compiler compiles a projection of |n| output columns and
/// reduction length |k|: both must fit a positive 32-bit index. The packed
/// matmul provider's probe and compilePackedProjection both ask this, so an
/// operation the provider selects never fails this check later.
llvm::Error checkPackedDimensions(int64_t n, int64_t k);

// Locate resources next to the loaded compiler and check their actual bytes
// against the embedded build identity, once per model compilation.
llvm::Expected<std::filesystem::path> verifiedCompilerPackage();
llvm::Expected<CompiledProjection>
compilePackedProjection(const std::filesystem::path &package,
                        const ProjectionSpec &spec);
llvm::Expected<RecipeInvocation>
makePackedInvocation(const std::filesystem::path &package,
                     const ProjectionSpec &spec);
llvm::Expected<CompiledProjection>
assemblePackedProjection(const std::filesystem::path &package,
                         const ProjectionSpec &spec,
                         const RecipeOutputs &outputs);

} // namespace mlir::hip::loom
