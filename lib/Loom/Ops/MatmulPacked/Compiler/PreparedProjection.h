/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
#include "PackedCompiler.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::hip::loom {
struct PreparedDeviceUnit {
  std::string entry;
  std::string hsaco, manifest;
};

struct PreparedProjection {
  llvm::json::Object host;
  llvm::json::Array commands;
  std::vector<PreparedDeviceUnit> units;
};

// Read and validate the preparer's command bindings and collect device units
// in dispatch order.
llvm::Expected<PreparedProjection>
readPreparedProjection(const RecipeOutputs &outputs, const ProjectionSpec &spec,
                       llvm::StringRef codebooks);

// Only manifests
// whose device ABI matches the prepared host program are embedded.
llvm::Expected<CompiledProjection>
assembleProjection(PreparedProjection &prepared, const ProjectionSpec &spec,
                   llvm::StringRef codebooks, const RecipeOutputs &outputs);
} // namespace mlir::hip::loom
