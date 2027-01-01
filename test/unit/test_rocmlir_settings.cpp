/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free checks of resolveRocMlirSettings: the provider options rocmlir and
// rocmlir_autotune override HIPDNN_EP_ROCMLIR and HIPDNN_EP_ROCMLIR_AUTOTUNE,
// which override the defaults (rocMLIR off; LUT + quick). Also checks the
// autotune space and LUT decision derived from the resolved settings, and which
// problem cache directory counts as named by the user.

#include "hip/Compiler/RocMlir/RocMlirArtifactTarget.h"
#include "hip/Compiler/RocMlir/RocMlirAutotune.h"
#include "hip/Compiler/RocMlir/RocMlirProblemCache.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdlib>
#include <optional>
#include <string>

#ifdef _WIN32
extern "C" __declspec(dllimport) int __stdcall SetEnvironmentVariableA(
    const char *, const char *);
#endif

namespace {

using hip::compiler::resolveRocMlirSettings;
using hip::compiler::RocMlirSettings;
using mlir::hip::AutotuneSpace;

int g_failures = 0;

void check(bool cond, llvm::StringRef what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

// hip_get_env reads the process environment block on Windows, so set it there
// rather than through the CRT copy.
void setEnv(const char *name, const char *value) {
#ifdef _WIN32
  SetEnvironmentVariableA(name, value);
#else
  if (value)
    setenv(name, value, 1);
  else
    unsetenv(name);
#endif
}

const std::optional<std::string> kUnset = std::nullopt;
std::optional<std::string> opt(const char *v) { return std::string(v); }

bool enabled(const std::optional<std::string> &option) {
  return resolveRocMlirSettings(option, kUnset).enabled;
}

void testEnable() {
  setEnv("HIPDNN_EP_ROCMLIR", nullptr);
  check(!enabled(kUnset), "no option, no env: rocMLIR off by default");
  check(enabled(opt("1")), "rocmlir=1 turns it on without the env var");
  check(enabled(opt("true")), "rocmlir=true is on");
  check(enabled(opt("TRUE")), "option values are case-insensitive");
  check(!enabled(opt("0")), "rocmlir=0 is off");
  check(!enabled(opt("false")), "rocmlir=false is off");
  check(!enabled(opt("")), "rocmlir= (empty) is off, as an empty env var is");

  setEnv("HIPDNN_EP_ROCMLIR", "1");
  check(enabled(kUnset), "no option: HIPDNN_EP_ROCMLIR=1 turns it on");
  check(!enabled(opt("0")), "rocmlir=0 beats HIPDNN_EP_ROCMLIR=1");
  check(!enabled(opt("false")), "rocmlir=false beats HIPDNN_EP_ROCMLIR=1");

  setEnv("HIPDNN_EP_ROCMLIR", "0");
  check(!enabled(kUnset), "no option: HIPDNN_EP_ROCMLIR=0 is off");
  check(enabled(opt("1")), "rocmlir=1 beats HIPDNN_EP_ROCMLIR=0");
  setEnv("HIPDNN_EP_ROCMLIR", nullptr);
}

void testAutotune() {
  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", nullptr);

  RocMlirSettings s = resolveRocMlirSettings(kUnset, kUnset);
  AutotuneSpace space = AutotuneSpace::Exhaustive;
  check(s.autotune.empty() && !s.autotuneFromOption,
        "no option, no env: autotune empty, from the env");
  check(mlir::hip::rocMlirAutotuneSpace(s, space) &&
            space == AutotuneSpace::Quick,
        "default space is quick");
  check(!mlir::hip::rocMlirTuningTypeProvided(s),
        "default consults the shipped LUT");

  s = resolveRocMlirSettings(kUnset, opt("full"));
  check(s.autotune == "full" && s.autotuneFromOption,
        "rocmlir_autotune=full without the env var");
  check(mlir::hip::rocMlirAutotuneSpace(s, space) &&
            space == AutotuneSpace::Full,
        "rocmlir_autotune=full tunes the full space");
  check(mlir::hip::rocMlirTuningTypeProvided(s),
        "rocmlir_autotune=full skips the LUT");

  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", "exhaustive");
  s = resolveRocMlirSettings(kUnset, kUnset);
  check(s.autotune == "exhaustive" && !s.autotuneFromOption,
        "no option: HIPDNN_EP_ROCMLIR_AUTOTUNE decides");
  check(mlir::hip::rocMlirAutotuneSpace(s, space) &&
            space == AutotuneSpace::Exhaustive,
        "HIPDNN_EP_ROCMLIR_AUTOTUNE=exhaustive tunes the exhaustive space");

  s = resolveRocMlirSettings(kUnset, opt("quick"));
  check(mlir::hip::rocMlirAutotuneSpace(s, space) &&
            space == AutotuneSpace::Quick &&
            mlir::hip::rocMlirTuningTypeProvided(s),
        "rocmlir_autotune=quick beats the env var and skips the LUT");

  s = resolveRocMlirSettings(kUnset, opt(""));
  check(s.autotune.empty() && s.autotuneFromOption,
        "rocmlir_autotune= (empty) beats the env var");
  check(mlir::hip::rocMlirAutotuneSpace(s, space) &&
            space == AutotuneSpace::Quick &&
            !mlir::hip::rocMlirTuningTypeProvided(s),
        "rocmlir_autotune= selects LUT + quick");

  // Unknown values warn and fall back to quick, as the env var always has,
  // and a named (if unknown) type still skips the LUT.
  s = resolveRocMlirSettings(kUnset, opt("bogus"));
  space = AutotuneSpace::Exhaustive;
  check(mlir::hip::rocMlirAutotuneSpace(s, space) &&
            space == AutotuneSpace::Quick &&
            mlir::hip::rocMlirTuningTypeProvided(s),
        "unknown rocmlir_autotune warns and uses quick");
  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", "bogus");
  s = resolveRocMlirSettings(kUnset, kUnset);
  space = AutotuneSpace::Exhaustive;
  check(mlir::hip::rocMlirAutotuneSpace(s, space) &&
            space == AutotuneSpace::Quick,
        "unknown HIPDNN_EP_ROCMLIR_AUTOTUNE warns and uses quick");

  // HIP_ROCMLIR_SKIP_BENCHMARKING still turns tuning off under the option.
  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", "1");
  s = resolveRocMlirSettings(kUnset, opt("full"));
  check(!mlir::hip::rocMlirAutotuneSpace(s, space),
        "HIP_ROCMLIR_SKIP_BENCHMARKING skips tuning under rocmlir_autotune");
  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", nullptr);
}

// Exhaustive tuning reuses the rows of a cache directory only when the user
// named it: the default file also holds the winners of quick sessions.
void testProblemCacheDir() {
  setEnv("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR", nullptr);
  mlir::hip::ProblemCacheRwSetting cache =
      mlir::hip::resolveProblemCacheRw("gfx1151", std::nullopt);
  check(!cache.path.empty() && !cache.userDir,
        "no cache directory set: the default file, not named by the user");

  setEnv("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR", "sweep");
  cache = mlir::hip::resolveProblemCacheRw("gfx1151", std::nullopt);
  check(cache.userDir && llvm::StringRef(cache.path).starts_with("sweep") &&
            llvm::StringRef(cache.path)
                .ends_with("rocmlir_problem_cache_gfx1151.json"),
        "HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR: the user's directory");

  cache = mlir::hip::resolveProblemCacheRw("gfx1151", std::string("0"));
  check(cache.path.empty() && !cache.userDir,
        "the cache switched off names no directory");

  using mlir::hip::autotuneReusesProblemCache;
  using mlir::hip::AutotuneSpace;
  check(autotuneReusesProblemCache(AutotuneSpace::Exhaustive, true),
        "exhaustive with a named directory reuses the file");
  check(!autotuneReusesProblemCache(AutotuneSpace::Exhaustive, false) &&
            !autotuneReusesProblemCache(AutotuneSpace::Quick, true) &&
            !autotuneReusesProblemCache(AutotuneSpace::Full, true),
        "exhaustive without a named directory, quick and full search");
  setEnv("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR", nullptr);
}

} // namespace

int main() {
  testEnable();
  testAutotune();
  testProblemCacheDir();
  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "all checks passed\n";
  return 0;
}
