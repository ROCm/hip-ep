/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free checks of how the rocMLIR target is chosen: which compute-unit count
// is stamped as rock.num_cu (and so keys the problem cache), and the artifact
// target string a model cache or EPContext is checked against. ROCK_ARCH names
// an arch no device reports, so the result does not depend on the machine.

#include "hip/Compiler/RocMlirArtifactTarget.h"
#include "hip/Compiler/RocMlirKernelCompiler.h"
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

  check(selectRocMlirNumCU(0, "gfx1151", device) == 20,
        "device count used when the device is the target arch");
  check(selectRocMlirNumCU(0, "gfx1151:xnack-", device) == 20,
        "target features ignored when matching the device");
  check(selectRocMlirNumCU(0, "gfx1150", device) == 0,
        "device count not used for another target arch");
  check(selectRocMlirNumCU(16, "gfx1150", device) == 16,
        "explicit count used for another target arch");
  check(selectRocMlirNumCU(16, "gfx1151", device) == 16,
        "explicit count wins over the device's");
  check(selectRocMlirNumCU(0, "gfx1151", std::nullopt) == 0,
        "no device and no explicit count leaves rock.num_cu unset");
  check(selectRocMlirNumCU(0, "gfx1151", RocMlirDevice{"gfx1151", 0}) == 0,
        "a device without a count leaves rock.num_cu unset");
}

void testResolveNumCU() {
  setEnv("ROCK_ARCH", "gfx9999");
  setEnv("HIPDNN_EP_ROCMLIR_NUM_CU", nullptr);
  check(mlir::hip::resolveRocMlirNumCU() == 0,
        "ROCK_ARCH for another chip leaves rock.num_cu unset");
  setEnv("HIPDNN_EP_ROCMLIR_NUM_CU", "24");
  check(mlir::hip::resolveRocMlirNumCU() == 24,
        "HIPDNN_EP_ROCMLIR_NUM_CU sets the count");
  setEnv("HIPDNN_EP_ROCMLIR_NUM_CU", "zero");
  check(mlir::hip::resolveRocMlirNumCU() == 0,
        "a malformed HIPDNN_EP_ROCMLIR_NUM_CU is ignored");
  setEnv("HIPDNN_EP_ROCMLIR_NUM_CU", "-4");
  check(mlir::hip::resolveRocMlirNumCU() == 0,
        "a non-positive HIPDNN_EP_ROCMLIR_NUM_CU is ignored");
}

void testArtifactTarget() {
  using hip::compiler::rocMlirArtifactTarget;
  setEnv("HIPDNN_EP_PIPELINE", nullptr);
  setEnv("HIPDNN_EP_HIPSR", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE", nullptr);
  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", nullptr);
  setEnv("ROCK_ARCH", "gfx9999");
  setEnv("HIPDNN_EP_ROCMLIR", "1");

  setEnv("HIPDNN_EP_ROCMLIR_NUM_CU", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", nullptr);
  expectEq(rocMlirArtifactTarget(), "gfx9999+autotune=quick",
           "no +cu= suffix without a known count");

  setEnv("HIPDNN_EP_ROCMLIR_NUM_CU", "20");
  expectEq(rocMlirArtifactTarget(), "gfx9999+autotune=quick+cu=20",
           "+cu= suffix carries the count");

  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", "1");
  expectEq(rocMlirArtifactTarget(), "gfx9999+autotune=quick+cu=20",
           "quick tuning has no +splitk suffix");

  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", "exhaustive");
  expectEq(
      rocMlirArtifactTarget(), "gfx9999+autotune=exhaustive+cu=20+splitk",
      "+splitk suffix for exhaustive tuning with HIPDNN_EP_ROCMLIR_SPLITK");

  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", nullptr);
  expectEq(rocMlirArtifactTarget(), "gfx9999+autotune=exhaustive+cu=20",
           "no +splitk suffix without HIPDNN_EP_ROCMLIR_SPLITK");

  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", "1");
  expectEq(rocMlirArtifactTarget(), "gfx9999+cu=20",
           "an untuned artifact still records the count");

  setEnv("HIPDNN_EP_ROCMLIR", nullptr);
  expectEq(rocMlirArtifactTarget(), "", "empty target with rocMLIR off");
}

} // namespace

int main() {
  testSelectNumCU();
  testResolveNumCU();
  testArtifactTarget();
  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "all checks passed\n";
  return 0;
}
