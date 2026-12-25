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

  setEnv("HIPDNN_EP_DEMOTE_F64", "0");
  expectEq(rocMlirArtifactTarget(), "+no-demote-f64",
           "+no-demote-f64 suffix with HIPDNN_EP_DEMOTE_F64=0 and rocMLIR off");
  setEnv("HIPDNN_EP_ROCMLIR", "1");
  expectEq(rocMlirArtifactTargetFor(&twentyCU), "gfx9999+cu=20+no-demote-f64",
           "+no-demote-f64 suffix with HIPDNN_EP_DEMOTE_F64=0 and rocMLIR on");
  setEnv("HIPDNN_EP_DEMOTE_F64", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR", nullptr);

  // A HIPDNN_EP_PIPELINE override bypasses the env-driven builders, so the
  // full override string is fingerprinted into the artifact target.
  setEnv("HIPDNN_EP_PIPELINE",
         "onnx-to-hip-pipeline{demote-f64=false},hip-to-llvm-pipeline");
  std::string pipeNoDemote = rocMlirArtifactTarget();
  expectEq(pipeNoDemote.substr(0, 10),
           "+pipeline=", "HIPDNN_EP_PIPELINE starts with +pipeline=");
  expectEq(std::to_string(pipeNoDemote.size()), "26",
           "HIPDNN_EP_PIPELINE fingerprint is 16 hex chars");
  setEnv("HIPDNN_EP_DEMOTE_F64", "0");
  expectEq(
      rocMlirArtifactTarget(), pipeNoDemote,
      "HIPDNN_EP_DEMOTE_F64 does not alter a HIPDNN_EP_PIPELINE fingerprint");
  setEnv("HIPDNN_EP_PIPELINE",
         "onnx-to-hip-pipeline{demote-f64=true},hip-to-llvm-pipeline");
  std::string pipeDemote = rocMlirArtifactTarget();
  expectEq(
      pipeDemote == pipeNoDemote ? "same" : "diff", "diff",
      "different HIPDNN_EP_PIPELINE strings produce distinct fingerprints");
  setEnv("HIPDNN_EP_DEMOTE_F64", nullptr);
  setEnv("HIPDNN_EP_PIPELINE", nullptr);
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

// The default flow's opt-in Winograd keys its artifact by the gate, since the
// gate decides which convs run as hip.winograd_conv; it leaves the rocMLIR
// target alone.
void testDefaultFlowWinogradTarget() {
  setEnv("HIPDNN_EP_PIPELINE", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_FORCE_ATTENTION", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", nullptr);
  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", nullptr);
  setEnv("HIPDNN_EP_DEMOTE_F64", nullptr);
  setEnv("HIPDNN_EP_WINOGRAD_GATE", nullptr);
  setEnv("ROCK_ARCH", "gfx9999");
  setEnv("HIPDNN_EP_ROCMLIR", nullptr);

  setEnv("HIPDNN_EP_WINOGRAD", nullptr);
  expectEq(rocMlirArtifactTarget(), "",
           "default flow without HIPDNN_EP_WINOGRAD: empty target");
  setEnv("HIPDNN_EP_WINOGRAD", "0");
  expectEq(rocMlirArtifactTarget(), "",
           "default flow with HIPDNN_EP_WINOGRAD=0: empty target");
  setEnv("HIPDNN_EP_WINOGRAD", "1");
  expectEq(rocMlirArtifactTarget(), "hip+winograd=default",
           "default flow with HIPDNN_EP_WINOGRAD=1: the default gate");
  setEnv("HIPDNN_EP_WINOGRAD_GATE", "rocmlir");
  expectEq(rocMlirArtifactTarget(), "hip+winograd=rocmlir",
           "HIPDNN_EP_WINOGRAD_GATE is recorded in the target");
  setEnv("HIPDNN_EP_WINOGRAD_GATE", nullptr);
  setEnv("HIPDNN_EP_DEMOTE_F64", "0");
  expectEq(rocMlirArtifactTarget(), "hip+winograd=default+no-demote-f64",
           "+no-demote-f64 follows the Winograd gate");
  setEnv("HIPDNN_EP_DEMOTE_F64", nullptr);

  // gfx9999 has no Winograd kernels, so the rocMLIR target gets no +winograd
  // and never the default flow's string.
  setEnv("HIPDNN_EP_ROCMLIR", "1");
  expectEq(rocMlirArtifactTargetFor(&twentyCU), "gfx9999+autotune=quick+cu=20",
           "rocMLIR on: no default-flow Winograd suffix");
  setEnv("HIPDNN_EP_ROCMLIR", nullptr);
  setEnv("HIPDNN_EP_WINOGRAD", nullptr);
}

} // namespace

int main() {
  // A shell with the default flow's Winograd on would add its suffix to the
  // rocMLIR-off targets the earlier tests expect empty.
  setEnv("HIPDNN_EP_WINOGRAD", nullptr);
  setEnv("HIPDNN_EP_WINOGRAD_GATE", nullptr);
  testSelectNumCU();
  testResolveNumCU();
  testArtifactTarget();
  testArtifactTargetFromOptions();
  testDefaultFlowWinogradTarget();
  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "all checks passed\n";
  return 0;
}
