/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free checks of how the rocMLIR target is chosen: which compute-unit count
// is stamped as rock.num_cu (and so keys the problem cache), and the artifact
// target string a model cache or EPContext is checked against, from the env
// vars and from the rocmlir / rocmlir_autotune provider options. ROCK_ARCH
// names an arch no device reports, so the result does not depend on the
// machine.

#include "hip/Compiler/RocMlir/RocMlirArtifactTarget.h"
#include "hip/Compiler/RocMlir/RocMlirKernelCompiler.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdlib>
#include <optional>
#include <string>

#ifdef _WIN32
extern "C" __declspec(dllimport) int __stdcall SetEnvironmentVariableA(
    const char *, const char *);
#endif

namespace {

int g_failures = 0;

void check(bool cond, llvm::StringRef what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

void expectEq(const std::string &got, const std::string &want,
              llvm::StringRef what) {
  if (got != want)
    llvm::errs() << "       got '" << got << "', want '" << want << "'\n";
  check(got == want, what);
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

void testSelectNumCU() {
  using mlir::hip::RocMlirDevice;
  using mlir::hip::selectRocMlirNumCU;
  const std::optional<RocMlirDevice> device = RocMlirDevice{"gfx1151", 20};

  check(selectRocMlirNumCU("gfx1151", device) == 20,
        "device count used when the device is the target arch");
  check(selectRocMlirNumCU("gfx1151:xnack-", device) == 20,
        "target features ignored when matching the device");
  check(selectRocMlirNumCU("gfx1150", device) == 0,
        "device count not used for another target arch");
  check(selectRocMlirNumCU("gfx1151", std::nullopt) == 0,
        "no device leaves rock.num_cu unset");
  check(selectRocMlirNumCU("gfx1151", RocMlirDevice{"gfx1151", 0}) == 0,
        "a device without a count leaves rock.num_cu unset");
}

void testResolveNumCU() {
  setEnv("ROCK_ARCH", "gfx9999");
  check(mlir::hip::resolveRocMlirNumCU() == 0,
        "ROCK_ARCH for another chip leaves rock.num_cu unset");
}

// Stands in for the device's multiProcessorCount, so the key is GPU-free.
int64_t noCU() { return 0; }
int64_t twentyCU() { return 20; }

// The env-only selection: no provider options, as hip-compiler resolves it.
hip::compiler::RocMlirSettings envSettings() {
  return hip::compiler::resolveRocMlirSettings(std::nullopt, std::nullopt);
}

std::string rocMlirArtifactTarget() {
  return hip::compiler::rocMlirArtifactTarget(envSettings());
}

std::string rocMlirArtifactTargetFor(int64_t (*numCU)()) {
  return hip::compiler::rocMlirArtifactTargetFor(envSettings(), numCU);
}

void testArtifactTarget() {
  setEnv("HIPDNN_EP_PIPELINE", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_FORCE_ATTENTION", nullptr);
  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", nullptr);
  setEnv("ROCK_ARCH", "gfx9999");
  setEnv("HIPDNN_EP_ROCMLIR", "1");

  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", nullptr);
  expectEq(rocMlirArtifactTarget(), "gfx9999+autotune=quick",
           "no +cu= suffix when ROCK_ARCH is not the device");
  expectEq(rocMlirArtifactTargetFor(&noCU), "gfx9999+autotune=quick",
           "no +cu= suffix without a known count");

  expectEq(rocMlirArtifactTargetFor(&twentyCU), "gfx9999+autotune=quick+cu=20",
           "+cu= suffix carries the count");

  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", "1");
  expectEq(rocMlirArtifactTargetFor(&twentyCU), "gfx9999+autotune=quick+cu=20",
           "quick tuning has no +splitk suffix");

  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", "exhaustive");
  expectEq(
      rocMlirArtifactTargetFor(&twentyCU),
      "gfx9999+autotune=exhaustive+cu=20+splitk",
      "+splitk suffix for exhaustive tuning with HIPDNN_EP_ROCMLIR_SPLITK");

  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", nullptr);
  expectEq(rocMlirArtifactTargetFor(&twentyCU),
           "gfx9999+autotune=exhaustive+cu=20",
           "no +splitk suffix without HIPDNN_EP_ROCMLIR_SPLITK");

  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", "1");
  expectEq(rocMlirArtifactTargetFor(&twentyCU), "gfx9999+cu=20",
           "an untuned artifact still records the count");

  setEnv("HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE", "1");
  setEnv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", "1");
  expectEq(rocMlirArtifactTargetFor(&twentyCU),
           "gfx9999+cu=20+no-standalone-ew+no-attention",
           "the fusion switches that change the kernels are recorded");
  setEnv("HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE", nullptr);
  expectEq(rocMlirArtifactTargetFor(&twentyCU), "gfx9999+cu=20+no-attention",
           "+no-attention suffix with HIPDNN_EP_ROCMLIR_NO_ATTENTION");
  setEnv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", nullptr);

  setEnv("HIPDNN_EP_ROCMLIR_FORCE_ATTENTION", "1");
  expectEq(rocMlirArtifactTargetFor(&twentyCU), "gfx9999+cu=20+force-attention",
           "+force-attention suffix with HIPDNN_EP_ROCMLIR_FORCE_ATTENTION");
  setEnv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", "1");
  expectEq(rocMlirArtifactTargetFor(&twentyCU), "gfx9999+cu=20+no-attention",
           "HIPDNN_EP_ROCMLIR_NO_ATTENTION wins over the force");
  setEnv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_FORCE_ATTENTION", nullptr);

  setEnv("HIPDNN_EP_ROCMLIR", nullptr);
  expectEq(rocMlirArtifactTarget(), "", "empty target with rocMLIR off");
  expectEq(rocMlirArtifactTargetFor(&twentyCU), "",
           "empty target with rocMLIR off, whatever the count");
}

// The provider options reach the target string: the level-1 pass and the
// custom op build it from the session's options, so an artifact compiled with
// rocmlir=1 or another rocmlir_autotune is keyed apart from one without.
void testArtifactTargetFromOptions() {
  using hip::compiler::resolveRocMlirSettings;
  using hip::compiler::rocMlirArtifactTargetFor;
  setEnv("HIPDNN_EP_PIPELINE", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_FORCE_ATTENTION", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", nullptr);
  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", nullptr);
  setEnv("ROCK_ARCH", "gfx9999");
  setEnv("HIPDNN_EP_ROCMLIR", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", nullptr);

  expectEq(rocMlirArtifactTargetFor(
               resolveRocMlirSettings(std::nullopt, std::nullopt), &twentyCU),
           "", "no option and no env: rocMLIR off, empty target");
  expectEq(
      rocMlirArtifactTargetFor(
          resolveRocMlirSettings(std::string("1"), std::nullopt), &twentyCU),
      "gfx9999+autotune=quick+cu=20",
      "rocmlir=1 with no env turns the target on");
  expectEq(rocMlirArtifactTargetFor(
               resolveRocMlirSettings(std::string("1"), std::string("full")),
               &twentyCU),
           "gfx9999+autotune=full+cu=20",
           "rocmlir_autotune=full is recorded in the target");

  setEnv("HIPDNN_EP_ROCMLIR", "1");
  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", "exhaustive");
  expectEq(
      rocMlirArtifactTargetFor(
          resolveRocMlirSettings(std::string("0"), std::nullopt), &twentyCU),
      "", "rocmlir=0 beats HIPDNN_EP_ROCMLIR=1");
  expectEq(rocMlirArtifactTargetFor(
               resolveRocMlirSettings(std::nullopt, std::string("quick")),
               &twentyCU),
           "gfx9999+autotune=quick+cu=20",
           "rocmlir_autotune=quick beats HIPDNN_EP_ROCMLIR_AUTOTUNE");
  expectEq(rocMlirArtifactTargetFor(
               resolveRocMlirSettings(std::nullopt, std::nullopt), &twentyCU),
           "gfx9999+autotune=exhaustive+cu=20",
           "no options: the env vars decide");
  setEnv("HIPDNN_EP_ROCMLIR", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", nullptr);
}

} // namespace

// The parameter set of the conv rules is part of the target when the
// channels-last layout and Winograd are on; an override adds its own text.
void testLayoutParamsTarget() {
  auto has = [](const std::string &target, llvm::StringRef text) {
    return llvm::StringRef(target).contains(text);
  };
  for (const char *name :
       {"HIPDNN_EP_WINOGRAD", "HIPDNN_EP_WINOGRAD_FORCE",
        "HIPDNN_EP_WINOGRAD_LAYOUT_GATE", "HIPDNN_EP_WINOGRAD_NHWC_LOAD",
        "HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "HIPDNN_EP_ROCMLIR_AUTOTUNE",
        "HIPDNN_EP_ROCMLIR_SPLITK"})
    setEnv(name, nullptr);
  setEnv("HIPDNN_EP_ROCMLIR", "1");
  setEnv("ROCK_ARCH", "gfx1151");
  std::string target = rocMlirArtifactTargetFor(&noCU);
  check(has(target, "+winograd") && !has(target, "+lp=") &&
            !has(target, "+wgate") && !has(target, "+wload"),
        "layout off: no parameter-set suffix");

  setEnv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "1");
  target = rocMlirArtifactTargetFor(&noCU);
  check(has(target, "+lp=gfx1151.") && !has(target, "+wgate") &&
            !has(target, "+wload"),
        "layout on: +lp=<key>.<fit>");
  setEnv("HIPDNN_EP_WINOGRAD_LAYOUT_GATE", "0");
  check(has(rocMlirArtifactTargetFor(&noCU), "+wgate=0"),
        "gate override in the target");
  setEnv("HIPDNN_EP_WINOGRAD_LAYOUT_GATE", nullptr);
  setEnv("HIPDNN_EP_WINOGRAD_NHWC_LOAD", "48:all");
  check(has(rocMlirArtifactTargetFor(&noCU), "+wload=48.all"),
        "load override in the target");
  setEnv("HIPDNN_EP_WINOGRAD_NHWC_LOAD", "0");
  check(has(rocMlirArtifactTargetFor(&noCU), "+wload=0"),
        "load off in the target");
  setEnv("HIPDNN_EP_WINOGRAD_NHWC_LOAD", "default");
  check(!has(rocMlirArtifactTargetFor(&noCU), "+wload"),
        "the set's load has no suffix of its own");
  setEnv("HIPDNN_EP_WINOGRAD_NHWC_LOAD", nullptr);

  // An arch without a set: Winograd is opt-in, and the set is "none".
  setEnv("ROCK_ARCH", "gfx1201");
  target = rocMlirArtifactTargetFor(&noCU);
  check(!has(target, "+winograd") && !has(target, "+lp="),
        "no set: Winograd off by default");
  setEnv("HIPDNN_EP_WINOGRAD", "1");
  check(has(rocMlirArtifactTargetFor(&noCU), "+lp=none."),
        "no set: +lp=none.<fit>");
  // Winograd off: the set is not read.
  setEnv("ROCK_ARCH", "gfx1151");
  setEnv("HIPDNN_EP_WINOGRAD", "0");
  target = rocMlirArtifactTargetFor(&noCU);
  check(!has(target, "+winograd") && !has(target, "+lp="),
        "Winograd off: no parameter-set suffix");
  setEnv("HIPDNN_EP_WINOGRAD", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", nullptr);
}

int main() {
  testSelectNumCU();
  testResolveNumCU();
  testArtifactTarget();
  testArtifactTargetFromOptions();
  testLayoutParamsTarget();
  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "all checks passed\n";
  return 0;
}
