/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Translation of today's compile-time environment variables. Each rule names
// the hip-ep code whose semantics it reproduces.

#include "LegacyEnvironment.h"

#include <algorithm>
#include <cctype>
#include <optional>

namespace hip::options {
namespace {

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

/// !hip_get_env(name).empty(): set to anything, "0" included.
bool nonEmpty(const Environment &env, const char *name) {
  return !env.get(name).empty();
}

/// hip_env_is_on (debug_log.h): set, and not 0/false/off/no.
bool isOn(const Environment &env, const char *name) {
  std::string v = lower(env.get(name));
  return !v.empty() && !(v == "0" || v == "false" || v == "off" || v == "no");
}

/// rocMlirSkipBenchmarking (RocMlirAutotune.cpp): by presence. A present empty
/// value skips; only "0" benchmarks.
bool skipBenchmarking(const Environment &env) {
  std::string value;
  return env.lookup("HIP_ROCMLIR_SKIP_BENCHMARKING", &value) && value != "0";
}

/// llvm::StringRef::getAsInteger(10, unsigned): digits only, fits unsigned.
std::optional<unsigned long long> parseUnsigned(const std::string &text) {
  if (text.empty())
    return std::nullopt;
  unsigned long long v = 0;
  for (char c : text) {
    if (c < '0' || c > '9')
      return std::nullopt;
    v = v * 10 + static_cast<unsigned>(c - '0');
    if (v > 0xFFFFFFFFull)
      return std::nullopt;
  }
  return v;
}

/// The range the compile-jobs parameter declares. Larger values behave like
/// the maximum, since the pool is also capped by the number of configs.
constexpr unsigned long long maxCompileJobs = 4096;

} // namespace

LegacyTranslation requestFromLegacyEnvironment(const Environment &env,
                                               int optLevel,
                                               LegacyBuild build) {
  LegacyTranslation out;
  CompileRequest &req = out.request;
  std::vector<std::string> &tokens = req.settings;
  auto note = [&](std::string n) { out.notes.push_back(std::move(n)); };

  // CompilationOptions.opt_level is the optimisation level; every level sets
  // llvm-opt-level to itself.
  req.optimisationLevel = optLevel;

  // CompilerDriver dispatch: HIPDNN_EP_HIPSR (any non-empty value) wins over
  // HIPDNN_EP_ROCMLIR silently. Reproduced, and made visible as a note.
  bool hipsr = nonEmpty(env, "HIPDNN_EP_HIPSR");
  // rocMlirPipelineRequested() is false in a build without
  // ENABLE_ROCMLIRTRITON, so the variable is silently ignored there.
  bool rocmlir = isOn(env, "HIPDNN_EP_ROCMLIR");
  if (rocmlir && !build.rocMlir) {
    note("HIPDNN_EP_ROCMLIR ignored: this build has no rocMLIR (legacy "
         "behaviour)");
    rocmlir = false;
  }
  // HIPDNN_EP_PIPELINE replaces the built-in pipeline, so the rocMLIR variant
  // is never reached under it: asking for it would only make the resolver
  // look up a chip that nothing uses. HIPDNN_EP_HIPSR still counts, because
  // it also decides which ONNX dialect parses the input.
  out.rawPipeline = nonEmpty(env, "HIPDNN_EP_PIPELINE");
  if (rocmlir && out.rawPipeline) {
    note("HIPDNN_EP_ROCMLIR ignored: HIPDNN_EP_PIPELINE replaces the "
         "built-in pipeline (legacy behaviour)");
    rocmlir = false;
  }
  if (hipsr) {
    tokens.push_back("+hipsr");
    if (rocmlir)
      note("HIPDNN_EP_HIPSR wins over HIPDNN_EP_ROCMLIR (legacy priority); "
           "rocmlir-fusion not requested");
    rocmlir = false;
  }

  if (rocmlir) {
    tokens.push_back("+rocmlir-fusion");

    // Only inside this variant: a parameter turns its owner on, so emitting
    // these elsewhere would switch rocmlir-fusion on.
    if (isOn(env, "HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE"))
      tokens.push_back("rocmlir-fusion.standalone-elementwise=false");

    // rocMlirAutotuneFromEnv: on unless HIP_ROCMLIR_SKIP_BENCHMARKING.
    if (skipBenchmarking(env)) {
      for (const char *name :
           {"HIPDNN_EP_ROCMLIR_AUTOTUNE", "HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH",
            "HIP_ROCMLIR_COMPILE_JOBS"})
        if (nonEmpty(env, name))
          note(std::string(name) +
               " ignored: HIP_ROCMLIR_SKIP_BENCHMARKING turns autotune off "
               "(legacy behaviour)");
    } else {
      tokens.push_back("+rocmlir-autotune");

      std::string space = env.get("HIPDNN_EP_ROCMLIR_AUTOTUNE");
      // CompilerDriver passes tuningTypeProvided for any non-empty value, an
      // invalid one included: naming a tuning space skips the shipped table.
      if (!space.empty())
        tokens.push_back("rocmlir-autotune.shipped-lut=false");
      if (space == "quick" || space == "full" || space == "exhaustive") {
        tokens.push_back("rocmlir-autotune.space=" + space);
      } else if (!space.empty()) {
        out.warnings.push_back(
            "warning: unknown HIPDNN_EP_ROCMLIR_AUTOTUNE='" + space +
            "'; using quick. Set HIP_ROCMLIR_SKIP_BENCHMARKING=1 to skip "
            "benchmarking (expected quick, full, or exhaustive).");
      }

      std::string bench = env.get("HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH");
      if (bench == "adaptive" || bench == "simple") {
        tokens.push_back("rocmlir-autotune.benchmark=" + bench);
      } else if (!bench.empty()) {
        out.warnings.push_back(
            "warning: ignoring unknown HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH='" +
            bench + "' (expected adaptive or simple)");
      }

      std::string jobs = env.get("HIP_ROCMLIR_COMPILE_JOBS");
      if (!jobs.empty()) {
        std::optional<unsigned long long> parsed = parseUnsigned(jobs);
        if (parsed && *parsed > 0) {
          if (*parsed > maxCompileJobs) {
            note("HIP_ROCMLIR_COMPILE_JOBS=" + jobs + " limited to " +
                 std::to_string(maxCompileJobs));
            parsed = maxCompileJobs;
          }
          tokens.push_back("rocmlir-autotune.compile-jobs=" +
                           std::to_string(*parsed));
        } else {
          out.warnings.push_back(
              "warning: ignoring invalid HIP_ROCMLIR_COMPILE_JOBS='" + jobs +
              "'");
        }
      }
    }
  } else {
    // These are consulted only inside the rocMLIR variant.
    for (const char *name :
         {"HIPDNN_EP_ROCMLIR_AUTOTUNE", "HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH",
          "HIP_ROCMLIR_COMPILE_JOBS",
          "HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE"})
      if (nonEmpty(env, name))
        note(std::string(name) +
             " ignored: the rocMLIR variant is not selected (legacy "
             "behaviour)");
  }

  // Pipelines.cpp: any non-empty value, including "0", turns it on.
  std::string copyBeforeWrite =
      env.get("HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE");
  if (!copyBeforeWrite.empty()) {
    tokens.push_back("+bufferize-copy-before-write");
    if (copyBeforeWrite == "0")
      note("HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE=0 turns it ON (legacy: "
           "any non-empty value)");
  }

  if (out.rawPipeline)
    note("HIPDNN_EP_PIPELINE is set: the driver runs that raw pipeline and "
         "the option set is not used for the hip IR pipeline");
  return out;
}

} // namespace hip::options
