/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free tests for LibrarySearch.h: the order in which the JIT loads the
// ROCm libraries the runtime calls into. Every alias shipped beside the EP
// comes before any bare name, and on Linux the soname follows the SDK's
// unversioned symlink.

#include "LibrarySearch.h"

#include <iostream>
#include <string>
#include <vector>

namespace {

using mlir_compilation::customop::libraryCandidates;
using mlir_compilation::customop::rocmLibraryAliases;

int g_failures = 0;

void check(bool cond, const std::string &what) {
  if (cond) {
    std::cout << "[ OK ] " << what << "\n";
  } else {
    std::cerr << "[FAIL] " << what << "\n";
    ++g_failures;
  }
}

using Names = std::vector<std::string>;

void testEveryAliasBesideTheEpComesBeforeAnyBareName() {
  const Names got = libraryCandidates("/ep", {"a.so", "a.so.1"}, '/');
  check(got == Names{"/ep/a.so", "/ep/a.so.1", "a.so", "a.so.1"},
        "every alias in the EP's directory, then every bare name, in order");
}

void testWithoutTheEpDirectoryOnlyBareNamesAreTried() {
  const Names got = libraryCandidates("", {"a.dll", "liba.dll"}, '\\');
  check(got == Names{"a.dll", "liba.dll"},
        "an unknown EP directory leaves the loader's search alone");
}

void testTheSeparatorIsThePlatforms() {
  const Names got = libraryCandidates("C:\\ep", {"a.dll"}, '\\');
  check(got == Names{"C:\\ep\\a.dll", "a.dll"}, "a Windows path");
}

void testHipBlasLtHasItsWheelAlias() {
  const std::vector<Names> libs = rocmLibraryAliases();
  check(libs.size() == 1, "one ROCm library the runtime calls into");
#ifdef _WIN32
  check(!libs.empty() && libs[0] == Names{"hipblaslt.dll", "libhipblaslt.dll"},
        "hipBLASLt by both of its Windows names");
#else
  check(!libs.empty() &&
            libs[0] == Names{"libhipblaslt.so", "libhipblaslt.so.1"},
        "hipBLASLt by the SDK symlink, then by the soname rocm-sdk ships");
#endif
}

} // namespace

int main() {
  testEveryAliasBesideTheEpComesBeforeAnyBareName();
  testWithoutTheEpDirectoryOnlyBareNamesAreTried();
  testTheSeparatorIsThePlatforms();
  testHipBlasLtHasItsWheelAlias();
  if (g_failures) {
    std::cerr << g_failures << " check(s) failed\n";
    return 1;
  }
  return 0;
}
