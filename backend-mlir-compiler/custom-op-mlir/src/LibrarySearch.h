/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef LIBRARY_SEARCH_H
#define LIBRARY_SEARCH_H

#include <string>
#include <vector>

namespace mlir_compilation::customop {

// The ROCm libraries the JIT-linked runtime calls into (the EP only imports
// amdhip64 directly), each with its aliases in the order to try them. On
// Linux the unversioned name is an SDK symlink; ROCm in Python wheels
// (TheRock's rocm-sdk, PyTorch's ROCm builds) ships only the soname.
inline std::vector<std::vector<std::string>> rocmLibraryAliases() {
#ifdef _WIN32
  return {{"hipblaslt.dll", "libhipblaslt.dll"}};
#else
  return {{"libhipblaslt.so", "libhipblaslt.so.1"}};
#endif
}

// The paths to load a library by, in order: every alias in `ep_dir` (the EP's
// own directory, empty when unknown), then every bare alias, which the loader
// searches for (RUNPATH on Linux, PATH on Windows). A bare name reaches
// whatever the loader finds first, such as an installed ROCm on Windows' PATH,
// so it must not win over any alias shipped beside the EP: Windows does not
// search the EP's directory for a bare name.
inline std::vector<std::string>
libraryCandidates(const std::string &ep_dir,
                  const std::vector<std::string> &aliases, char dir_sep) {
  std::vector<std::string> candidates;
  if (!ep_dir.empty()) {
    for (const std::string &alias : aliases)
      candidates.push_back(ep_dir + dir_sep + alias);
  }
  candidates.insert(candidates.end(), aliases.begin(), aliases.end());
  return candidates;
}

} // namespace mlir_compilation::customop

#endif // LIBRARY_SEARCH_H
