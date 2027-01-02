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

} // namespace

// The channels-last layout follows the arch's parameter set when its switch
// is unset, and the set is part of the target when the layout and Winograd
// are on. HIPDNN_EP_ROCMLIR_CHANNELS_LAST=0 gives the target without it.
void testLayoutParamsTarget() {
  auto has = [](const std::string &target, llvm::StringRef text) {
    return llvm::StringRef(target).contains(text);
  };
  for (const char *name :
       {"HIPDNN_EP_WINOGRAD", "HIPDNN_EP_ROCMLIR_CHANNELS_LAST",
        "HIPDNN_EP_ROCMLIR_AUTOTUNE", "HIPDNN_EP_ROCMLIR_SPLITK"})
    setEnv(name, nullptr);
  setEnv("HIPDNN_EP_ROCMLIR", "1");
  setEnv("ROCK_ARCH", "gfx1151");
  setEnv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "0");
  const std::string off = rocMlirArtifactTargetFor(&noCU);
  // The Winograd gate and the instance choice read the set without the
  // layout too, so the set names the module whenever Winograd is on.
  check(has(off, "+winograd") && has(off, "+lp=gfx1151.") && !has(off, "+cl="),
        "layout off, Winograd on: +lp=<key>.<fit>, no +cl=");

  // Unset on an arch whose set has the layout on by default = the value 1.
  setEnv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", nullptr);
  std::string target = rocMlirArtifactTargetFor(&noCU);
  check(has(target, "+cl=force:") && has(target, "+lp=gfx1151."),
        "gfx1151, unset: layout on, +lp=<key>.<fit>");
  setEnv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "1");
  check(rocMlirArtifactTargetFor(&noCU) == target, "unset = 1 on gfx1151");
  // Set but empty is off, not the default of the arch.
  setEnv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "");
  check(rocMlirArtifactTargetFor(&noCU) == off, "empty = 0 on gfx1151");

  // The gfx120x family set: gfx1201 and gfx1200 alike.
  setEnv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", nullptr);
  for (const char *arch : {"gfx1201", "gfx1200"}) {
    setEnv("ROCK_ARCH", arch);
    target = rocMlirArtifactTargetFor(&noCU);
    check(has(target, "+winograd") && has(target, "+cl=force:") &&
              has(target, "+lp=gfx120x."),
          std::string(arch) +
              ", unset: layout and Winograd on, +lp=gfx120x.<fit>");
  }
  // An arch without a set: the layout and Winograd are opt-in, and the set
  // is "none". gfx1250 has the gfx12 kernels and is not in the family.
  setEnv("ROCK_ARCH", "gfx1250");
  target = rocMlirArtifactTargetFor(&noCU);
  check(!has(target, "+winograd") && !has(target, "+lp=") &&
            !has(target, "+cl="),
        "no set: layout and Winograd off by default");
  setEnv("HIPDNN_EP_WINOGRAD", "1");
  target = rocMlirArtifactTargetFor(&noCU);
  check(has(target, "+winograd") && has(target, "+lp=none.") &&
            !has(target, "+cl="),
        "no set, Winograd opted in: +lp=none.<fit>, the layout stays off");
  setEnv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "1");
  target = rocMlirArtifactTargetFor(&noCU);
  check(has(target, "+cl=force:") && has(target, "+lp=none."),
        "no set, both opted in: +lp=none.<fit>");
  // Winograd off: the set is not read.
  setEnv("ROCK_ARCH", "gfx1151");
  setEnv("HIPDNN_EP_WINOGRAD", "0");
  target = rocMlirArtifactTargetFor(&noCU);
  check(!has(target, "+winograd") && !has(target, "+lp=") &&
            has(target, "+cl="),
        "Winograd off: no parameter-set suffix");
  // Set but empty is off, not the default of the arch.
  setEnv("HIPDNN_EP_WINOGRAD", "");
  check(rocMlirArtifactTargetFor(&noCU) == target,
        "HIPDNN_EP_WINOGRAD empty = 0 on gfx1151");
  setEnv("HIPDNN_EP_WINOGRAD", nullptr);
  setEnv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", nullptr);
}

// HIPDNN_EP_WINOGRAD covers fp32 convs too: their suffix is there only when
// they are on, so an artifact without them keeps its target.
void testWinogradF32Target() {
  auto has = [](const std::string &target, llvm::StringRef text) {
    return llvm::StringRef(target).contains(text);
  };
  setEnv("HIPDNN_EP_ROCMLIR", "1");
  setEnv("ROCK_ARCH", "gfx1151");
  setEnv("HIPDNN_EP_WINOGRAD", nullptr);
  const std::string unset = rocMlirArtifactTargetFor(&noCU);
  check(has(unset, "+winograd") && has(unset, "+wf32="),
        "gfx1151, unset: fp16 and fp32 Winograd");
  // On by default: the target of 1, so an artifact of an EP version with fp32
  // off (no +wf32=) is refused.
  for (const char *arch : {"gfx1151", "gfx1151:xnack-", "gfx1200", "gfx1201"}) {
    setEnv("ROCK_ARCH", arch);
    setEnv("HIPDNN_EP_WINOGRAD", nullptr);
    const std::string base = rocMlirArtifactTargetFor(&noCU);
    setEnv("HIPDNN_EP_WINOGRAD", "1");
    check(has(base, "+winograd") && has(base, "+wf32=") &&
              rocMlirArtifactTargetFor(&noCU) == base,
          std::string(arch) + ", unset: the target of 1");
    setEnv("HIPDNN_EP_WINOGRAD", "0");
    check(!has(rocMlirArtifactTargetFor(&noCU), "+w"),
          std::string(arch) + ", 0: neither type");
  }
  // fp32 alone by default: 1 adds fp16 on gfx1170, and 0 turns fp32 off.
  for (const char *arch :
       {"gfx1152", "gfx1152:xnack-", "gfx1170", "gfx1170:xnack-"}) {
    setEnv("ROCK_ARCH", arch);
    setEnv("HIPDNN_EP_WINOGRAD", nullptr);
    const std::string base = rocMlirArtifactTargetFor(&noCU);
    check(has(base, "+wf32=") && !has(base, "+winograd") && !has(base, "+lp="),
          std::string(arch) + ", unset: fp32 Winograd only");
    setEnv("HIPDNN_EP_WINOGRAD", "1");
    const std::string on = rocMlirArtifactTargetFor(&noCU);
    check(has(on, "+wf32=") && has(on, "+winograd") ==
                                   llvm::StringRef(arch).starts_with("gfx1170"),
          std::string(arch) + ", 1: also the fp16 kernels where they exist");
    setEnv("HIPDNN_EP_WINOGRAD", "0");
    check(!has(rocMlirArtifactTargetFor(&noCU), "+w"),
          std::string(arch) + ", 0: neither type");
  }
  // Opt-in.
  for (const char *arch : {"gfx1171", "gfx1172"}) {
    setEnv("ROCK_ARCH", arch);
    setEnv("HIPDNN_EP_WINOGRAD", nullptr);
    const std::string base = rocMlirArtifactTargetFor(&noCU);
    setEnv("HIPDNN_EP_WINOGRAD", "1");
    const std::string on = rocMlirArtifactTargetFor(&noCU);
    const bool fp16On = has(base, "+winograd");
    check(has(on, "+winograd") && has(on, "+wf32=") && !has(base, "+wf32=") &&
              (!fp16On || llvm::StringRef(on).starts_with(base)),
          std::string(arch) + ", 1: the fp16 target and +wf32=<fit>");
  }
  for (const char *off : {"0", ""}) {
    setEnv("HIPDNN_EP_WINOGRAD", off);
    check(!has(rocMlirArtifactTargetFor(&noCU), "+w"), "off: neither type");
  }
  // No fp16 kernel: 1 turns on fp32 alone, and unset is the layout target.
  for (const char *arch : {"gfx1150", "gfx1153"}) {
    setEnv("ROCK_ARCH", arch);
    setEnv("HIPDNN_EP_WINOGRAD", nullptr);
    const std::string base = rocMlirArtifactTargetFor(&noCU);
    setEnv("HIPDNN_EP_WINOGRAD", "1");
    const std::string on = rocMlirArtifactTargetFor(&noCU);
    check(!has(base, "+w") && llvm::StringRef(on).starts_with(base) &&
              has(on, "+wf32=") && !has(on, "+winograd") && !has(on, "+lp="),
          std::string(arch) + ", 1: fp32 Winograd only");
  }
  // No fp32 kernel: 1 turns on fp16 alone.
  setEnv("HIPDNN_EP_WINOGRAD", "1");
  for (const char *arch : {"gfx1202", "gfx1250"}) {
    setEnv("ROCK_ARCH", arch);
    const std::string target = rocMlirArtifactTargetFor(&noCU);
    check(has(target, "+winograd") && !has(target, "+wf32="),
          std::string(arch) + ", 1: fp16 Winograd only");
  }
  setEnv("HIPDNN_EP_WINOGRAD", nullptr);
}

// gfx117x (gfx1170-gfx1172) takes the layout-only set: the layout on by
// default, Winograd opt-in (the kernels exist). gfx1150, gfx1152 and gfx1153
// take the same set but have no kernels, so they never get Winograd. The
// other gfx11 parts keep both off by default.
void testGfx117xTarget() {
  auto has = [](const std::string &target, llvm::StringRef text) {
    return llvm::StringRef(target).contains(text);
  };
  for (const char *name :
       {"HIPDNN_EP_WINOGRAD", "HIPDNN_EP_ROCMLIR_CHANNELS_LAST",
        "HIPDNN_EP_ROCMLIR_AUTOTUNE", "HIPDNN_EP_ROCMLIR_SPLITK"})
    setEnv(name, nullptr);
  setEnv("HIPDNN_EP_ROCMLIR", "1");
  for (const char *arch : {"gfx1170", "gfx1171", "gfx1172", "gfx1172:xnack-"}) {
    setEnv("ROCK_ARCH", arch);
    setEnv("HIPDNN_EP_WINOGRAD", nullptr);
    std::string target = rocMlirArtifactTargetFor(&noCU);
    check(!has(target, "+winograd") && !has(target, "+lp=") &&
              has(target, "+cl=force:"),
          std::string(arch) + ", unset: the layout on, Winograd off");
    setEnv("HIPDNN_EP_WINOGRAD", "1");
    target = rocMlirArtifactTargetFor(&noCU);
    check(has(target, "+winograd") && has(target, "+cl=force:") &&
              has(target, "+lp=layout-only."),
          std::string(arch) +
              ", HIPDNN_EP_WINOGRAD=1: Winograd on, +lp=layout-only.<fit>");
    setEnv("HIPDNN_EP_WINOGRAD", "0");
    check(!has(rocMlirArtifactTargetFor(&noCU), "+winograd"),
          std::string(arch) + ", HIPDNN_EP_WINOGRAD=0: Winograd off");
  }
  // gfx1150, gfx1152, gfx1153: the layout on, without Winograd (no
  // fp16 kernels, so HIPDNN_EP_WINOGRAD=1 turns on fp32 only).
  for (const char *arch : {"gfx1150", "gfx1152", "gfx1153"}) {
    setEnv("ROCK_ARCH", arch);
    setEnv("HIPDNN_EP_WINOGRAD", nullptr);
    std::string target = rocMlirArtifactTargetFor(&noCU);
    check(!has(target, "+winograd") && !has(target, "+lp=") &&
              has(target, "+cl=force:"),
          std::string(arch) + ", unset: the layout on, Winograd off");
    setEnv("HIPDNN_EP_WINOGRAD", "1");
    check(!has(rocMlirArtifactTargetFor(&noCU), "+winograd"),
          std::string(arch) + ": no fp16 Winograd kernels, no fp16 Winograd");
  }
  for (const char *arch :
       {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx11-generic"}) {
    setEnv("ROCK_ARCH", arch);
    setEnv("HIPDNN_EP_WINOGRAD", nullptr);
    std::string target = rocMlirArtifactTargetFor(&noCU);
    check(!has(target, "+winograd") && !has(target, "+lp=") &&
              !has(target, "+cl="),
          std::string(arch) + ", unset: Winograd and the layout off");
    setEnv("HIPDNN_EP_WINOGRAD", "1");
    check(!has(rocMlirArtifactTargetFor(&noCU), "+winograd"),
          std::string(arch) + ": no Winograd kernels, no Winograd");
  }
  setEnv("HIPDNN_EP_WINOGRAD", nullptr);
}

int main() {
  testSelectNumCU();
  testResolveNumCU();
  testArtifactTarget();
  testArtifactTargetFromOptions();
  testLayoutParamsTarget();
  testWinogradF32Target();
  testGfx117xTarget();
  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "all checks passed\n";
  return 0;
}
