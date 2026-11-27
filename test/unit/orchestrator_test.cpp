/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The orchestrator's decisions, from option sets resolved the way the driver
// resolves them: today's environment through the legacy translation. The
// expectations are what CompilerDriver computed from the environment before it
// took its decisions from the option set.

#include "Harness.h"

#include "LegacyEnvironment.h"
#include "hip/Compiler/Orchestrator.h"

#include <map>

using namespace hip::compiler;
using namespace hip::options;
using namespace hip::options::test;

namespace {

class MapEnvironment : public Environment {
public:
  explicit MapEnvironment(std::map<std::string, std::string> vars)
      : vars_(std::move(vars)) {}
  bool lookup(const char *name, std::string *value) const override {
    auto it = vars_.find(name);
    if (it == vars_.end()) {
      value->clear();
      return false;
    }
    *value = it->second;
    return true;
  }

private:
  std::map<std::string, std::string> vars_;
};

/// Resolve the way the driver does, on a chip rocMLIR supports.
OptionSet fromEnvironment(std::map<std::string, std::string> vars,
                          int level = 2) {
  LegacyTranslation t = requestFromLegacyEnvironment(
      MapEnvironment(std::move(vars)), level, LegacyBuild{true});
  return ok("gfx942", level, t.request.settings);
}

const StringList gfx942AccelTypes = {"f32",        "f16",       "bf16",
                                     "i8",         "f8E4M3FN",  "f8E5M2",
                                     "f8E4M3FNUZ", "f8E5M2FNUZ"};

void defaultVariant() {
  OptionSet o = fromEnvironment({});
  CHECK(pipelineVariant(o) == PipelineVariant::Default);
  CHECK(!bufferizeCopyBeforeWrite(o));
  CHECK(artifactTargetSuffix(o).empty());
}

void hipsrVariantWinsOverRocMlir() {
  CHECK(pipelineVariant(fromEnvironment({{"HIPDNN_EP_HIPSR", "1"}})) ==
        PipelineVariant::Hipsr);
  OptionSet both =
      fromEnvironment({{"HIPDNN_EP_HIPSR", "1"}, {"HIPDNN_EP_ROCMLIR", "1"}});
  CHECK(pipelineVariant(both) == PipelineVariant::Hipsr);
  CHECK(artifactTargetSuffix(both).empty());
}

void bufferizeCopyBeforeWriteFollowsTheOption() {
  // Any non-empty value, "0" included, as the builder always read it.
  for (const char *v : {"1", "0"}) {
    OptionSet o =
        fromEnvironment({{"HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE", v}});
    CHECK(bufferizeCopyBeforeWrite(o));
    CHECK(pipelineVariant(o) == PipelineVariant::Default);
  }
  CHECK(!bufferizeCopyBeforeWrite(
      fromEnvironment({{"HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE", ""}})));
}

void llvmOptLevelIsTheOptimisationLevel() {
  for (int level = 0; level < optimisationLevelCount(); ++level)
    CHECK(llvmOptLevel(fromEnvironment({}, level)) == level);
}

void rocMlirDefaultsAutotuneOn() {
  OptionSet o = fromEnvironment({{"HIPDNN_EP_ROCMLIR", "1"}});
  CHECK(pipelineVariant(o) == PipelineVariant::RocMlir);
  RocMlirPlan plan = rocMlirPlan(o);
  CHECK(plan.gemmAccelTypes == gfx942AccelTypes);
  CHECK(plan.standaloneElementwise);
  CHECK(plan.autotune);
  CHECK(plan.int4Weights);
  CHECK(plan.space == "quick");
  CHECK(plan.benchmark == "adaptive");
  CHECK(plan.compileJobs == 0);
  CHECK(plan.shippedLut); // no space named: the shipped table is consulted
  CHECK(artifactTargetSuffix(o) == "+autotune=quick");
}

void rocMlirWithoutBenchmarking() {
  // HIP_ROCMLIR_SKIP_BENCHMARKING: no autotune, so no int4 weights and no
  // space in the artifact identity.
  OptionSet o = fromEnvironment(
      {{"HIPDNN_EP_ROCMLIR", "1"}, {"HIP_ROCMLIR_SKIP_BENCHMARKING", "1"}});
  RocMlirPlan plan = rocMlirPlan(o);
  CHECK(!plan.autotune);
  CHECK(!plan.int4Weights);
  CHECK(plan.standaloneElementwise);
  CHECK(artifactTargetSuffix(o).empty());
}

void namingTheSpaceSkipsTheShippedTable() {
  for (const char *space : {"quick", "full", "exhaustive"}) {
    OptionSet o = fromEnvironment(
        {{"HIPDNN_EP_ROCMLIR", "1"}, {"HIPDNN_EP_ROCMLIR_AUTOTUNE", space}});
    RocMlirPlan plan = rocMlirPlan(o);
    CHECK(plan.space == space);
    CHECK(!plan.shippedLut);
    CHECK(artifactTargetSuffix(o) == std::string("+autotune=") + space);
  }
  // An unknown value also counts as named; the space stays quick.
  OptionSet bad = fromEnvironment(
      {{"HIPDNN_EP_ROCMLIR", "1"}, {"HIPDNN_EP_ROCMLIR_AUTOTUNE", "bogus"}});
  CHECK(rocMlirPlan(bad).space == "quick");
  CHECK(!rocMlirPlan(bad).shippedLut);
  CHECK(artifactTargetSuffix(bad) == "+autotune=quick");
}

void benchmarkAndJobs() {
  OptionSet o = fromEnvironment({{"HIPDNN_EP_ROCMLIR", "1"},
                                 {"HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH", "simple"},
                                 {"HIP_ROCMLIR_COMPILE_JOBS", "6"}});
  RocMlirPlan plan = rocMlirPlan(o);
  CHECK(plan.benchmark == "simple");
  CHECK(plan.compileJobs == 6);
  CHECK(plan.shippedLut);
  // A bad value is ignored by the translation: one job per hardware thread.
  CHECK(rocMlirPlan(fromEnvironment({{"HIPDNN_EP_ROCMLIR", "1"},
                                     {"HIP_ROCMLIR_COMPILE_JOBS", "x"}}))
            .compileJobs == 0);
}

void noStandaloneElementwise() {
  std::map<std::string, std::string> vars = {
      {"HIPDNN_EP_ROCMLIR", "1"},
      {"HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE", "1"}};
  OptionSet o = fromEnvironment(vars);
  CHECK(!rocMlirPlan(o).standaloneElementwise);
  CHECK(artifactTargetSuffix(o) == "+autotune=quick+no-standalone-ew");

  vars["HIPDNN_EP_ROCMLIR_AUTOTUNE"] = "full";
  CHECK(artifactTargetSuffix(fromEnvironment(vars)) ==
        "+autotune=full+no-standalone-ew");

  vars["HIP_ROCMLIR_SKIP_BENCHMARKING"] = "1";
  CHECK(artifactTargetSuffix(fromEnvironment(vars)) == "+no-standalone-ew");
}

void acceleratedTypesFollowTheChip() {
  LegacyTranslation t = requestFromLegacyEnvironment(
      MapEnvironment({{"HIPDNN_EP_ROCMLIR", "1"}}), 2, LegacyBuild{true});
  OptionSet rdna3 = ok("gfx1100", 2, t.request.settings);
  CHECK((rocMlirPlan(rdna3).gemmAccelTypes == StringList{"f16", "bf16", "i8"}));
}

} // namespace

int main() {
  return runTests({
      {"defaultVariant", defaultVariant},
      {"hipsrVariantWinsOverRocMlir", hipsrVariantWinsOverRocMlir},
      {"bufferizeCopyBeforeWriteFollowsTheOption",
       bufferizeCopyBeforeWriteFollowsTheOption},
      {"llvmOptLevelIsTheOptimisationLevel",
       llvmOptLevelIsTheOptimisationLevel},
      {"rocMlirDefaultsAutotuneOn", rocMlirDefaultsAutotuneOn},
      {"rocMlirWithoutBenchmarking", rocMlirWithoutBenchmarking},
      {"namingTheSpaceSkipsTheShippedTable",
       namingTheSpaceSkipsTheShippedTable},
      {"benchmarkAndJobs", benchmarkAndJobs},
      {"noStandaloneElementwise", noStandaloneElementwise},
      {"acceleratedTypesFollowTheChip", acceleratedTypesFollowTheChip},
  });
}
