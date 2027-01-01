/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The switch for the external rocMLIR problem cache, shared by the ONNX
// Runtime provider (CompilerDriver) and hip-rocmlir-compiler so both behave
// the same. Header-only on purpose: it needs nothing from the autotuner.
//
// The cache is ON by default. Every compile that autotunes reads the JSON
// file and merges the winners its search picked back into it, so the next run
// finds them. A problem is looked up in the shipped FlatBuffer LUT, then this
// compile's winners, then this file, and only then searched. An explicit
// HIPDNN_EP_ROCMLIR_AUTOTUNE (--autotune on the tool) skips the shipped LUT
// and the file for hits: every problem is searched in that space and its
// winner replaces the file's row. One exception makes a tuning sweep over many
// models cumulative: with the exhaustive space and a directory named by
// HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR, the file's rows are used and only the
// problems it does not hold are searched. A row does not say which space found
// it, so use a directory that holds exhaustive winners only.
//
// The switch (HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW, or --enable-problem-cache-rw
// [=value] on the tool, which overrides the variable) only turns the cache on
// or off. It never names the file.
//   - not set, or a bare --enable-problem-cache-rw: on;
//   - 1, true, on, yes: on;
//   - 0, false, off, no: off;
//   - any other value, including an empty one: on, with a warning.
//
// The file is always <cache dir>/rocmlir_problem_cache_<arch>.json, so every
// later run on the same GPU finds the winners of the earlier ones. The cache
// dir is HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR when set, otherwise hipep/ in the
// user cache directory (XDG_CACHE_HOME or ~/.cache on Linux, %LOCALAPPDATA%
// on Windows). The arch is in the name because a table is for one gpu_arch
// and a table for another is refused.
//
// The messages below are shared so the provider and the tool say the same
// thing. Each caller adds its own prefix.

#ifndef HIP_COMPILER_ROCMLIRPROBLEMCACHE_H
#define HIP_COMPILER_ROCMLIRPROBLEMCACHE_H

#include "hip/debug_log.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Path.h"

#include <optional>
#include <string>

namespace mlir {
namespace hip {

enum class ProblemCacheRwValue { On, Off, Unrecognized };

// 0, false, off and no turn the cache off. 1, true, on and yes turn it on.
// Anything else, an empty value included, is Unrecognized: the cache is on,
// and the caller warns.
inline ProblemCacheRwValue classifyProblemCacheRw(llvm::StringRef value) {
  const std::string lowered = value.lower();
  if (lowered == "0" || lowered == "false" || lowered == "off" ||
      lowered == "no")
    return ProblemCacheRwValue::Off;
  if (lowered == "1" || lowered == "true" || lowered == "on" ||
      lowered == "yes")
    return ProblemCacheRwValue::On;
  return ProblemCacheRwValue::Unrecognized;
}

// The warning for an Unrecognized value. The cache is on.
inline std::string problemCacheRwUnrecognizedMessage(llvm::StringRef value) {
  return "problem cache switch '" + value.str() +
         "' is not a recognized value; the problem cache stays on. Use 0, "
         "false, off or no to turn it off";
}

// The switch is set but autotune is off, so the file is never touched.
inline std::string problemCacheRwAutotuneOffMessage(llvm::StringRef path) {
  return "problem cache ignored: autotune is off, so " + path.str() +
         " is not read or updated";
}

// The file failed its check before the compile. \p error names the file.
inline std::string problemCacheRwBadFileMessage(llvm::StringRef error) {
  return "problem cache ignored, not read or updated: " + error.str();
}

// The merge after the compile could not write the file.
inline std::string problemCacheRwUpdateFailedMessage(llvm::StringRef path) {
  return "failed to update problem cache " + path.str() +
         "; the output is written anyway";
}

struct ProblemCacheRwSetting {
  // Empty when the cache is off.
  std::string path;
  // The switch was set. A default that does not apply stays silent; a request
  // that does not apply is reported.
  bool requested = false;
  // Not empty for an Unrecognized value. The cache is on.
  std::string warning;
  // HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR names the directory.
  bool userDir = false;
};

// The value of HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW. std::nullopt when it is
// not set at all; an empty value is set, and is Unrecognized.
inline std::optional<std::string> problemCacheRwEnv() {
  std::string value;
  if (!hip_env_lookup("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW", value))
    return std::nullopt;
  return value;
}

// Resolves \p value for the GPU \p arch. std::nullopt is the default, on, with
// no warning. Creates nothing on disk.
inline ProblemCacheRwSetting
resolveProblemCacheRw(llvm::StringRef arch,
                      const std::optional<std::string> &value) {
  ProblemCacheRwSetting result;
  result.requested = value.has_value();
  if (value) {
    const ProblemCacheRwValue kind = classifyProblemCacheRw(*value);
    if (kind == ProblemCacheRwValue::Off)
      return result;
    if (kind == ProblemCacheRwValue::Unrecognized)
      result.warning = problemCacheRwUnrecognizedMessage(*value);
  }

  llvm::SmallString<256> dir(
      hip_get_env("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR"));
  result.userDir = !dir.empty();
  if (dir.empty()) {
    if (!llvm::sys::path::cache_directory(dir))
      llvm::sys::path::system_temp_directory(/*ErasedOnReboot=*/false, dir);
    llvm::sys::path::append(dir, "hipep");
  }
  // gfx942:sramecc+:xnack- is not a usable file name on every system.
  std::string name;
  for (char c : arch)
    name += llvm::isAlnum(c) ? c : '_';
  if (name.empty())
    name = "unknown";
  llvm::sys::path::append(dir, "rocmlir_problem_cache_" + name + ".json");
  result.path = std::string(dir);
  return result;
}

} // namespace hip
} // namespace mlir

#endif // HIP_COMPILER_ROCMLIRPROBLEMCACHE_H
