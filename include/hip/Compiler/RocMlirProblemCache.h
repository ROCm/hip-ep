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
// winner replaces the file's row.
//
// The switch value (HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW, or the tool's flag):
//   - unset or empty: on, with a generated file (the default);
//   - 0, false, off, no: off, so only the shipped LUT is consulted;
//   - 1, true, on, yes: on, with a generated file;
//   - anything else: on, and the value is the JSON file to use.
//
// The generated file is <cache dir>/rocmlir_problem_cache_<arch>.json, so
// every later run on the same GPU finds the winners of the earlier ones. The
// cache dir is HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR when set, otherwise hipep/
// in the user cache directory (XDG_CACHE_HOME or ~/.cache on Linux,
// %LOCALAPPDATA% on Windows). The arch is in the name because a table is for
// one gpu_arch and a table for another is refused.

#ifndef HIP_COMPILER_ROCMLIRPROBLEMCACHE_H
#define HIP_COMPILER_ROCMLIRPROBLEMCACHE_H

#include "hip/debug_log.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Path.h"

#include <string>

namespace mlir {
namespace hip {

struct ProblemCacheRwSetting {
  // Empty when the cache is off.
  std::string path;
  // The user set the switch, or named the file. A default that does not apply
  // stays silent; a request that does not apply is reported, and a file that
  // cannot be used stops the tool.
  bool requested = false;
  // The file name was generated rather than given.
  bool generated = false;
};

// The switch value of HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW; "" when unset.
inline std::string problemCacheRwEnv() {
  return hip_get_env("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW");
}

// False for 0, false, off and no. \p value is the switch value; "" is on.
inline bool problemCacheRwOn(llvm::StringRef value) {
  const std::string lowered = value.lower();
  return !(lowered == "0" || lowered == "false" || lowered == "off" ||
           lowered == "no");
}

// Resolves \p value for the GPU \p arch. Creates nothing on disk.
inline ProblemCacheRwSetting resolveProblemCacheRw(llvm::StringRef arch,
                                                   llvm::StringRef value) {
  ProblemCacheRwSetting result;
  result.requested = !value.empty();
  if (!problemCacheRwOn(value))
    return result;
  const std::string lowered = value.lower();
  const bool generatedName = lowered.empty() || lowered == "1" ||
                             lowered == "true" || lowered == "on" ||
                             lowered == "yes";
  if (!generatedName) {
    result.path = value.str();
    return result;
  }
  result.generated = true;

  llvm::SmallString<256> dir(
      hip_get_env("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR"));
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
