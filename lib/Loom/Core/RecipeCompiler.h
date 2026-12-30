/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include "CompileScheduler.h"
#include "RecipeInvocation.h"

#include <filesystem>

namespace mlir::hip::loom {

std::vector<std::string> recipeEnvironment();

class RecipeCompiler final : public CompileProduct {
public:
  RecipeCompiler(std::filesystem::path package, RecipeInvocation invocation,
                 std::vector<std::string> environment);
  ~RecipeCompiler() override;

  llvm::Expected<size_t> prepare(llvm::function_ref<bool()> shouldRun) override;
  llvm::Error compileUnit(size_t index) override;
  llvm::Expected<RecipeOutputs> collect() const;

private:
  struct Unit {
    std::filesystem::path source, object, manifest;
  };

  llvm::Error run(llvm::StringRef tool, const std::filesystem::path &log,
                  std::vector<std::string> arguments) const;

  std::filesystem::path package, scratch;
  RecipeInvocation invocation;
  std::vector<std::string> environment;
  std::vector<Unit> units;
};

} // namespace mlir::hip::loom
