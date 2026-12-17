/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free checks of resolveRocMlirSettings: the provider options rocmlir and
// rocmlir_autotune override HIPDNN_EP_ROCMLIR and HIPDNN_EP_ROCMLIR_AUTOTUNE,
// which override the defaults (rocMLIR off; LUT + quick). Also checks the
// autotune space and LUT decision derived from the resolved settings.

#include "hip/Compiler/RocMlir/RocMlirArtifactTarget.h"
#include "hip/Compiler/RocMlir/RocMlirAutotune.h"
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

void testPrecision() {
  setEnv("HIPDNN_EP_ROCMLIR_PRECISION", nullptr);
  check(resolveRocMlirSettings(kUnset, kUnset, kUnset).precision.empty(),
        "no option, no env: fp32 (empty precision)");
  check(resolveRocMlirSettings(kUnset, kUnset, opt("fp16")).precision == "fp16",
        "rocmlir_precision=fp16 without the env var");
  check(resolveRocMlirSettings(kUnset, kUnset, opt("FP16")).precision == "fp16",
        "rocmlir_precision is case-insensitive");
  check(resolveRocMlirSettings(kUnset, kUnset, opt("fp32")).precision.empty(),
        "rocmlir_precision=fp32 is the default");
  check(resolveRocMlirSettings(kUnset, kUnset, opt("bogus")).precision.empty(),
        "unknown rocmlir_precision warns and stays fp32");

  setEnv("HIPDNN_EP_ROCMLIR_PRECISION", "fp16");
  check(resolveRocMlirSettings(kUnset, kUnset).precision == "fp16",
        "no option: HIPDNN_EP_ROCMLIR_PRECISION decides");
  check(resolveRocMlirSettings(kUnset, kUnset, opt("fp32")).precision.empty(),
        "rocmlir_precision=fp32 beats HIPDNN_EP_ROCMLIR_PRECISION=fp16");
  setEnv("HIPDNN_EP_ROCMLIR_PRECISION", nullptr);
}

} // namespace

int main() {
  testEnable();
  testAutotune();
  testPrecision();
  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "all checks passed\n";
  return 0;
}
