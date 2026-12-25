/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_COMPILER_LOOM_RECIPEINVOCATION_H
#define HIP_COMPILER_LOOM_RECIPEINVOCATION_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <map>
#include <string>
#include <vector>

namespace mlir::hip::loom {

struct RecipeArgument {
  enum class Kind {
    Literal,
    PackagePath,
    ScratchPath,
    UnitObject,
    UnitManifest
  };
  Kind kind;
  std::string value;
  std::string prefix;
};

using RecipeFiles = std::map<std::string, std::string>;

struct RecipeInvocation {
  std::string rootRecipe;
  std::vector<RecipeArgument> linkArguments;
  RecipeFiles inputs;
  std::string entry;
  std::string prepareTarget;
  std::vector<RecipeArgument> compileArguments;

  /// The environment contains fixed locale settings and the captured platform
  /// loader settings passed to the tools. The runner adds the scratch temporary
  /// directory and package-local loader directories separately. Those resolved
  /// paths are private to execution and do not identify tool inputs.
  std::string digest(llvm::StringRef packageIdentity, llvm::StringRef target,
                     llvm::ArrayRef<std::string> environment) const;
};

struct RecipeOutputs {
  RecipeFiles files;
};

} // namespace mlir::hip::loom

#endif
