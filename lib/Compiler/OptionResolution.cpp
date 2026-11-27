/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OptionResolution.h"

#include "LegacyEnvironment.h"
#include "hip/Compiler/Orchestrator.h"
#include "hip/debug_log.h"

#include "llvm/Support/raw_ostream.h"

#include <algorithm>

#ifdef ENABLE_ROCMLIRTRITON
#include "hip/Compiler/RocMlirKernelCompiler.h"
#endif

namespace hip::compiler {
namespace {

namespace opt = hip::options;

/// The process environment through hip_env_lookup, which also works from the
/// static-CRT EP DLL where std::getenv cannot see the host's variables.
class ProcessEnvironment : public hip::options::Environment {
public:
  bool lookup(const char *name, std::string *value) const override {
    return hip_env_lookup(name, *value);
  }
};

} // namespace

std::optional<Resolution> resolveFromEnvironment(int optLevel,
                                                 std::string &error) {
  opt::LegacyBuild build;
#ifdef ENABLE_ROCMLIRTRITON
  build.rocMlir = true;
#endif

  const bool levelKnown =
      optLevel >= 0 && optLevel < opt::optimisationLevelCount();
  opt::LegacyTranslation translation =
      opt::requestFromLegacyEnvironment(ProcessEnvironment(), optLevel, build);
  if (!levelKnown)
    translation.request.optimisationLevel =
        opt::CompileRequest().optimisationLevel;

  // The values these warnings are about were only read by the pipeline the
  // driver builds itself, so a raw pipeline never warned about them.
  if (!translation.rawPipeline)
    for (const std::string &warning : translation.warnings)
      llvm::errs() << warning << "\n";

  // Only the rocMLIR variant asks which chip it runs on, so a compile that
  // needs no capability never queries a device.
  opt::TargetDetector detector;
#ifdef ENABLE_ROCMLIRTRITON
  detector = []() -> std::optional<std::string> {
    std::string arch = mlir::hip::resolveRocMlirArch();
    if (arch.empty())
      return std::nullopt;
    return arch;
  };
#endif

  opt::ResolveResult result = opt::resolve(translation.request, detector);
  for (const std::string &note : translation.notes)
    COMPILER_DEBUG_LOG("[CompilerDriver] option resolution: " << note << "\n");
  for (const std::string &note : result.notes)
    COMPILER_DEBUG_LOG("[CompilerDriver] option resolution: " << note << "\n");

  if (!result) {
    error = "Option resolution failed:";
    for (const std::string &e : result.errors)
      error += " " + e + ";";
    return std::nullopt;
  }

  Resolution resolution{std::move(*result.value), translation.rawPipeline, 0};
  resolution.codegenOptLevel =
      levelKnown ? llvmOptLevel(resolution.options()) : optLevel;
  return resolution;
}

bool hipsrRequested() {
  opt::LegacyBuild build;
  opt::LegacyTranslation translation = opt::requestFromLegacyEnvironment(
      ProcessEnvironment(), opt::CompileRequest().optimisationLevel, build);
  const std::vector<std::string> &tokens = translation.request.settings;
  return std::find(tokens.begin(), tokens.end(), "+hipsr") != tokens.end();
}

std::string artifactTarget(const Resolution &resolution) {
  if (resolution.rawPipeline ||
      pipelineVariant(resolution.options()) != PipelineVariant::RocMlir ||
      resolution.chip().empty())
    return "";
  // Which perfConfig each kernel was tuned to is baked into the embedded
  // code object, and the model cache is keyed on the graph alone, so an
  // artifact made under another kernel plan must not be reused.
  return resolution.chip() + artifactTargetSuffix(resolution.options());
}

} // namespace hip::compiler
