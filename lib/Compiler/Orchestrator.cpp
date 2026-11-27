/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Compiler/Orchestrator.h"

#include "hip/Options/Keys.h"

namespace hip::compiler {

namespace keys = hip::options::keys;
using hip::options::OptionSet;

PipelineVariant pipelineVariant(const OptionSet &options) {
  if (options.isOn(keys::Hipsr))
    return PipelineVariant::Hipsr;
  if (options.isOn(keys::RocmlirFusion))
    return PipelineVariant::RocMlir;
  return PipelineVariant::Default;
}

bool bufferizeCopyBeforeWrite(const OptionSet &options) {
  return options.isOn(keys::BufferizeCopyBeforeWrite);
}

int llvmOptLevel(const OptionSet &options) {
  return static_cast<int>(options.get(keys::LlvmOptLevel));
}

RocMlirPlan rocMlirPlan(const OptionSet &options) {
  RocMlirPlan plan;
  plan.gemmAccelTypes = options.get(keys::GemmAccelTypes);
  plan.standaloneElementwise =
      options.get(keys::RocmlirFusionStandaloneElementwise);
  plan.autotune = options.isOn(keys::RocmlirAutotune);
  plan.int4Weights = plan.autotune;
  if (plan.autotune) {
    plan.space = options.get(keys::RocmlirAutotuneSpace);
    plan.benchmark = options.get(keys::RocmlirAutotuneBenchmark);
    plan.compileJobs =
        static_cast<unsigned>(options.get(keys::RocmlirAutotuneCompileJobs));
    plan.shippedLut = options.get(keys::RocmlirAutotuneShippedLut);
  }
  return plan;
}

std::string artifactTargetSuffix(const OptionSet &options) {
  if (pipelineVariant(options) != PipelineVariant::RocMlir)
    return "";
  RocMlirPlan plan = rocMlirPlan(options);
  std::string suffix;
  if (plan.autotune)
    suffix += "+autotune=" + plan.space;
  if (!plan.standaloneElementwise)
    suffix += "+no-standalone-ew";
  return suffix;
}

} // namespace hip::compiler
