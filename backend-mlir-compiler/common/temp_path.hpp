/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>

#ifdef _WIN32
#include <process.h>
#define MORPHIZEN_GETPID() _getpid()
#else
#include <unistd.h>
#define MORPHIZEN_GETPID() ::getpid()
#endif

namespace mlir_compiler_utils {

// Generate a collision-resistant temporary file path.
// Combines OS temp directory, PID, millisecond timestamp, and an atomic
// counter to avoid races across processes, threads, and rapid successive calls.
// suffix should include the file extension, e.g. ".dll", or "" for no
// extension.
inline std::string generateTempPath(const std::string &suffix) {
  auto now = std::chrono::system_clock::now();
  auto timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                       now.time_since_epoch())
                       .count();

  static std::atomic<int> counter{0};
  int pid = static_cast<int>(MORPHIZEN_GETPID());

  std::string filename = "morphizen_mlir_" + std::to_string(pid) + "_" +
                         std::to_string(timestamp) + "_" +
                         std::to_string(counter++) + suffix;

  return (std::filesystem::temp_directory_path() / filename).string();
}

// Create a new temporary directory exclusively with owner-only permissions.
// On POSIX, mkdtemp creates it atomically with mode 0700 (no race window
// between creation and chmod, independent of process umask). On Windows, the
// OS temp directory is per-user, so an exclusive create_directory suffices.
// Returns an empty path and sets `ec` on failure.
inline std::filesystem::path createPrivateTempDir(const std::string &suffix,
                                                  std::error_code &ec) {
  ec.clear();
#ifdef _WIN32
  std::filesystem::path dir = generateTempPath(suffix);
  if (!std::filesystem::create_directory(dir, ec)) {
    if (!ec)
      ec = std::make_error_code(std::errc::file_exists);
    return {};
  }
  return dir;
#else
  std::string tmpl = generateTempPath(suffix + "_XXXXXX");
  if (!::mkdtemp(tmpl.data())) {
    ec = std::error_code(errno, std::generic_category());
    return {};
  }
  return std::filesystem::path(std::move(tmpl));
#endif
}

} // namespace mlir_compiler_utils
