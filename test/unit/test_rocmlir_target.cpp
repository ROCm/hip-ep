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

void testAttentionF32MaxHeadDim() {
  using mlir::hip::defaultRocMlirAttentionF32MaxHeadDim;
  using mlir::hip::resolveRocMlirAttentionF32MaxHeadDim;
  check(defaultRocMlirAttentionF32MaxHeadDim("gfx1151") == 64,
        "gfx1151 merges f32 attention with head dims up to 64");
  check(defaultRocMlirAttentionF32MaxHeadDim("gfx1151:xnack-") == 64,
        "target features do not change the chip");
  check(defaultRocMlirAttentionF32MaxHeadDim("gfx1100") == 0,
        "other chips set no head dim limit");

  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MAX_HEAD_DIM", nullptr);
  check(resolveRocMlirAttentionF32MaxHeadDim("gfx1151") == 64,
        "the default needs no device");
  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MAX_HEAD_DIM", "128");
  check(resolveRocMlirAttentionF32MaxHeadDim("gfx1151") == 128,
        "the env var overrides the default");
  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MAX_HEAD_DIM", "0");
  check(resolveRocMlirAttentionF32MaxHeadDim("gfx1151") == 0,
        "0 lifts the limit");
  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MAX_HEAD_DIM", "wide");
  check(resolveRocMlirAttentionF32MaxHeadDim("gfx1151") == 64,
        "a malformed value is ignored");
  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MAX_HEAD_DIM", nullptr);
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
  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", nullptr);
  setEnv("ROCK_ARCH", "gfx9999");
  setEnv("HIPDNN_EP_ROCMLIR", "1");
  // The attention suffix depends on these four, so pin them. The f32 score
  // threshold defaults to the device L2 size, which is 0 for an arch that is
  // not the device.
  setEnv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MIN_SCORE_BYTES", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MAX_HEAD_DIM", nullptr);
  setEnv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", nullptr);
  // The f16 prefill threshold defaults to 1, recorded as -mha=1.
  const std::string attn = "+mha-split+attention-mha=1";

  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", nullptr);
  expectEq(rocMlirArtifactTarget(), "gfx9999+autotune=quick" + attn,
           "no +cu= suffix when ROCK_ARCH is not the device");
  expectEq(rocMlirArtifactTargetFor(&noCU), "gfx9999+autotune=quick" + attn,
           "no +cu= suffix without a known count");

  expectEq(rocMlirArtifactTargetFor(&twentyCU),
           "gfx9999+autotune=quick+cu=20" + attn,
           "+cu= suffix carries the count");

  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", "1");
  expectEq(rocMlirArtifactTargetFor(&twentyCU),
           "gfx9999+autotune=quick+cu=20" + attn,
           "quick tuning has no +splitk suffix");

  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", "exhaustive");
  expectEq(
      rocMlirArtifactTargetFor(&twentyCU),
      "gfx9999+autotune=exhaustive+cu=20+splitk" + attn,
      "+splitk suffix for exhaustive tuning with HIPDNN_EP_ROCMLIR_SPLITK");

  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", nullptr);
  expectEq(rocMlirArtifactTargetFor(&twentyCU),
           "gfx9999+autotune=exhaustive+cu=20" + attn,
           "no +splitk suffix without HIPDNN_EP_ROCMLIR_SPLITK");

  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", "1");
  expectEq(rocMlirArtifactTargetFor(&twentyCU), "gfx9999+cu=20" + attn,
           "an untuned artifact still records the count");

  // +mha-split marks the static attention split, whatever the merge does. The
  // attention suffix follows it: +attention, then -f32=<bytes>, then
  // -mha=<scores>.
  setEnv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", "4096");
  expectEq(rocMlirArtifactTargetFor(&twentyCU),
           "gfx9999+cu=20+mha-split+attention-mha=4096",
           "the prefill threshold env var is recorded as -mha=");
  setEnv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", "0");
  expectEq(rocMlirArtifactTargetFor(&twentyCU),
           "gfx9999+cu=20+mha-split+attention",
           "a zero prefill threshold records +attention alone");
  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MIN_SCORE_BYTES", "1048576");
  expectEq(rocMlirArtifactTargetFor(&twentyCU),
           "gfx9999+cu=20+mha-split+attention-f32=1048576",
           "the f32 score threshold is recorded as -f32=");
  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MAX_HEAD_DIM", "64");
  expectEq(rocMlirArtifactTargetFor(&twentyCU),
           "gfx9999+cu=20+mha-split+attention-f32=1048576-hd=64",
           "the f32 head dim limit is recorded as -hd= after -f32=");
  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MAX_HEAD_DIM", nullptr);
  setEnv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", "4096");
  expectEq(rocMlirArtifactTargetFor(&twentyCU),
           "gfx9999+cu=20+mha-split+attention-f32=1048576-mha=4096",
           "-mha= follows -f32=");
  setEnv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", "1");
  expectEq(rocMlirArtifactTargetFor(&twentyCU), "gfx9999+cu=20+mha-split",
           "NO_ATTENTION drops the attention suffix whatever the thresholds, "
           "but not +mha-split");
  setEnv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MIN_SCORE_BYTES", nullptr);
  setEnv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", nullptr);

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
  setEnv("HIPDNN_EP_ROCMLIR_SPLITK", nullptr);
  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", nullptr);
  setEnv("ROCK_ARCH", "gfx9999");
  setEnv("HIPDNN_EP_ROCMLIR", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", nullptr);
  // An enabled target ends in the attention suffix, so pin its three inputs
  // as testArtifactTarget does: the f32 score threshold is 0 for an arch that
  // is not the device, and the f16 prefill threshold defaults to 1.
  setEnv("HIPDNN_EP_ROCMLIR_NO_ATTENTION", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_ATTENTION_F32_MIN_SCORE_BYTES", nullptr);
  setEnv("HIPDNN_EP_MHA_DECOMPOSE_PREFILL_MIN_SCORES", nullptr);
  const std::string attn = "+mha-split+attention-mha=1";

  expectEq(rocMlirArtifactTargetFor(
               resolveRocMlirSettings(std::nullopt, std::nullopt), &twentyCU),
           "", "no option and no env: rocMLIR off, empty target");
  expectEq(
      rocMlirArtifactTargetFor(
          resolveRocMlirSettings(std::string("1"), std::nullopt), &twentyCU),
      "gfx9999+autotune=quick+cu=20" + attn,
      "rocmlir=1 with no env turns the target on");
  expectEq(rocMlirArtifactTargetFor(
               resolveRocMlirSettings(std::string("1"), std::string("full")),
               &twentyCU),
           "gfx9999+autotune=full+cu=20" + attn,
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
           "gfx9999+autotune=quick+cu=20" + attn,
           "rocmlir_autotune=quick beats HIPDNN_EP_ROCMLIR_AUTOTUNE");
  expectEq(rocMlirArtifactTargetFor(
               resolveRocMlirSettings(std::nullopt, std::nullopt), &twentyCU),
           "gfx9999+autotune=exhaustive+cu=20" + attn,
           "no options: the env vars decide");
  setEnv("HIPDNN_EP_ROCMLIR", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_AUTOTUNE", nullptr);

  // fp16 compute is a different artifact; fp32 keeps today's key.
  setEnv("HIPDNN_EP_ROCMLIR_PRECISION", nullptr);
  expectEq(rocMlirArtifactTargetFor(resolveRocMlirSettings(std::string("1"),
                                                           std::nullopt,
                                                           std::string("fp16")),
                                    &twentyCU),
           "gfx9999+autotune=quick+cu=20" + attn + "+fp16",
           "rocmlir_precision=fp16 adds +fp16 to the target");
  expectEq(rocMlirArtifactTargetFor(resolveRocMlirSettings(std::string("1"),
                                                           std::nullopt,
                                                           std::string("fp32")),
                                    &twentyCU),
           "gfx9999+autotune=quick+cu=20" + attn,
           "rocmlir_precision=fp32 leaves the target unchanged");
  expectEq(rocMlirArtifactTargetFor(resolveRocMlirSettings(std::string("0"),
                                                           std::nullopt,
                                                           std::string("fp16")),
                                    &twentyCU),
           "", "fp16 precision with rocMLIR off keeps the empty target");
}

} // namespace

int main() {
  testSelectNumCU();
  testAttentionF32MaxHeadDim();
  testResolveNumCU();
  testArtifactTarget();
  testArtifactTargetFromOptions();
  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "all checks passed\n";
  return 0;
}
