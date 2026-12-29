/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Utf8Path.h - Paths as the UTF-8 strings LLVM takes -----------------===//
//
// LLVM's file and process functions take UTF-8 paths on every platform. On
// Windows, std::filesystem::path::string() and the path constructor from
// std::string use the ANSI code page instead, which cannot represent every
// path, so Loom converts through UTF-8 explicitly.
//
//===----------------------------------------------------------------------===//
#ifndef HIP_COMPILER_LOOM_UTF8PATH_H
#define HIP_COMPILER_LOOM_UTF8PATH_H

#include "llvm/ADT/StringRef.h"

#include <filesystem>
#include <string>

namespace mlir::hip::loom {

inline std::string utf8(const std::filesystem::path &path) {
#ifdef _WIN32
  return path.u8string();
#else
  return path.string();
#endif
}

inline std::filesystem::path pathFromUtf8(llvm::StringRef utf8) {
#ifdef _WIN32
  return std::filesystem::u8path(utf8.begin(), utf8.end());
#else
  return std::filesystem::path(utf8.str());
#endif
}

} // namespace mlir::hip::loom

#endif // HIP_COMPILER_LOOM_UTF8PATH_H
