/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <filesystem>
#include <string>
#include <vector>

namespace mlir::hip::loom {

/// Run a package tool with an argument vector and no shell. Stdin and stdout
/// go to the null device, and stderr goes to log. A tool that reaches the
/// deadline is stopped and compilation fails. On POSIX the child is sent
/// SIGKILL and reaped before returning. Concurrent calls are safe and
/// serialize process creation.
llvm::Error runCompilerTool(const std::filesystem::path &package,
                            const std::filesystem::path &log,
                            llvm::StringRef name, std::vector<std::string> args,
                            unsigned timeoutSeconds = 600,
                            llvm::ArrayRef<std::string> environment = {});

} // namespace mlir::hip::loom
