/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The legacy translation: today's environment variables, quirks included. The
// expected requests are what the driver's current code does with the same
// environment.

#include "Harness.h"
#include "LegacyEnvironment.h"

#include <map>
#include <optional>

using namespace hip::options;
using namespace hip::options::test;

namespace {

class MapEnvironment final : public Environment {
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

LegacyTranslation legacy(std::map<std::string, std::string> vars,
                         int optLevel = 2, bool rocMlir = true) {
  return requestFromLegacyEnvironment(MapEnvironment(std::move(vars)), optLevel,
                                      LegacyBuild{rocMlir});
}

std::string joined(const std::vector<std::string> &v) {
  std::string all;
  for (const auto &s : v)
    all += s + " ";
  return all;
}

std::string tokens(const LegacyTranslation &t) {
  return joined(t.request.settings);
}

void emptyEnvironmentIsTheDefaultVariant() {
  LegacyTranslation t = legacy({});
  CHECK(t.request.settings.empty());
  CHECK(t.notes.empty() && t.warnings.empty());
  CHECK(!t.request.hardware);
  CHECK(!t.rawPipeline);
}

void optLevelIsTheOptimisationLevel() {
  for (int level = 0; level < 4; ++level) {
    LegacyTranslation t = legacy({}, level);
    CHECK(t.request.optimisationLevel == level);
    ResolveResult r = resolve(t.request);
    CHECK(r && r.value->options.get(keys::LlvmOptLevel) == level);
  }
}

void hipsrCountsWhenNonEmptyEvenZero() {
  CHECK(tokens(legacy({{"HIPDNN_EP_HIPSR", "1"}})) == "+hipsr ");
  CHECK(tokens(legacy({{"HIPDNN_EP_HIPSR", "0"}})) == "+hipsr ");
  CHECK(tokens(legacy({{"HIPDNN_EP_HIPSR", ""}})).empty());
}

void hipsrWinsOverRocMlir() {
  LegacyTranslation t =
      legacy({{"HIPDNN_EP_HIPSR", "1"}, {"HIPDNN_EP_ROCMLIR", "1"}});
  CHECK(tokens(t) == "+hipsr ");
  CHECK(has(joined(t.notes), "HIPDNN_EP_HIPSR wins over HIPDNN_EP_ROCMLIR"));
  // The rocMLIR-only variables do not leak into the hipsr variant.
  t = legacy({{"HIPDNN_EP_HIPSR", "1"},
              {"HIPDNN_EP_ROCMLIR", "1"},
              {"HIPDNN_EP_ROCMLIR_AUTOTUNE", "full"},
              {"HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE", "1"}});
  CHECK(tokens(t) == "+hipsr ");
  CHECK(t.warnings.empty());
}

void rocMlirUsesIsOnSemantics() {
  for (const char *off : {"0", "false", "FALSE", "off", "No", ""})
    CHECK(legacy({{"HIPDNN_EP_ROCMLIR", off}}).request.settings.empty());
  for (const char *on : {"1", "true", "yes", "anything"})
    CHECK(has(tokens(legacy({{"HIPDNN_EP_ROCMLIR", on}})), "+rocmlir-fusion"));
}

void rocMlirIsIgnoredWithoutARocMlirBuild() {
  LegacyTranslation t = legacy(
      {{"HIPDNN_EP_ROCMLIR", "1"}, {"HIPDNN_EP_ROCMLIR_AUTOTUNE", "full"}}, 2,
      /*rocMlir=*/false);
  CHECK(t.request.settings.empty());
  CHECK(has(joined(t.notes), "this build has no rocMLIR"));
}

void autotuneIsOnByDefaultInTheRocMlirVariant() {
  LegacyTranslation t = legacy({{"HIPDNN_EP_ROCMLIR", "1"}});
  CHECK(tokens(t) == "+rocmlir-fusion +rocmlir-autotune ");
  CHECK(t.warnings.empty());
  ResolveResult r = resolve(CompileRequest{"gfx942", 2, t.request.settings});
  CHECK(r && r.value->options.isOn(keys::RocmlirAutotune));
  CHECK(r.value->options.get(keys::RocmlirAutotuneSpace) == "quick");
  CHECK(r.value->options.get(keys::RocmlirAutotuneBenchmark) == "adaptive");
}

void skipBenchmarkingIsByPresence() {
  // Present with any value but "0" switches autotune off, an empty value too.
  for (const char *skip : {"1", "yes", "", "false"}) {
    LegacyTranslation t = legacy(
        {{"HIPDNN_EP_ROCMLIR", "1"}, {"HIP_ROCMLIR_SKIP_BENCHMARKING", skip}});
    CHECK(tokens(t) == "+rocmlir-fusion ");
  }
  LegacyTranslation zero = legacy(
      {{"HIPDNN_EP_ROCMLIR", "1"}, {"HIP_ROCMLIR_SKIP_BENCHMARKING", "0"}});
  CHECK(tokens(zero) == "+rocmlir-fusion +rocmlir-autotune ");
}

void skippedAutotuneIgnoresItsParametersWithoutWarning() {
  LegacyTranslation t = legacy({{"HIPDNN_EP_ROCMLIR", "1"},
                                {"HIP_ROCMLIR_SKIP_BENCHMARKING", "1"},
                                {"HIPDNN_EP_ROCMLIR_AUTOTUNE", "bogus"},
                                {"HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH", "bogus"},
                                {"HIP_ROCMLIR_COMPILE_JOBS", "bogus"}});
  CHECK(tokens(t) == "+rocmlir-fusion ");
  CHECK(t.warnings.empty());
}

void autotuneSpace() {
  for (const char *space : {"quick", "full", "exhaustive"}) {
    LegacyTranslation t = legacy(
        {{"HIPDNN_EP_ROCMLIR", "1"}, {"HIPDNN_EP_ROCMLIR_AUTOTUNE", space}});
    CHECK(has(tokens(t), std::string("rocmlir-autotune.space=") + space));
    CHECK(has(tokens(t), "rocmlir-autotune.shipped-lut=false"));
    CHECK(t.warnings.empty());
  }
  // Empty is the default, with no warning.
  LegacyTranslation empty =
      legacy({{"HIPDNN_EP_ROCMLIR", "1"}, {"HIPDNN_EP_ROCMLIR_AUTOTUNE", ""}});
  CHECK(tokens(empty) == "+rocmlir-fusion +rocmlir-autotune ");
  CHECK(empty.warnings.empty());
  // Nothing named: the shipped table stays on.
  CHECK(!has(tokens(legacy({{"HIPDNN_EP_ROCMLIR", "1"}})), "shipped-lut"));
  // Unknown: quick, with today's warning. "0" and "off" are unknown here.
  for (const char *bad : {"bogus", "0", "off"}) {
    LegacyTranslation t = legacy(
        {{"HIPDNN_EP_ROCMLIR", "1"}, {"HIPDNN_EP_ROCMLIR_AUTOTUNE", bad}});
    // Naming a tuning space, even an unknown one, skips the shipped table.
    CHECK(tokens(t) ==
          "+rocmlir-fusion +rocmlir-autotune "
          "rocmlir-autotune.shipped-lut=false ");
    CHECK(t.warnings.size() == 1);
    CHECK(t.warnings.front() ==
          std::string("warning: unknown HIPDNN_EP_ROCMLIR_AUTOTUNE='") + bad +
              "'; using quick. Set HIP_ROCMLIR_SKIP_BENCHMARKING=1 to skip "
              "benchmarking (expected quick, full, or exhaustive).");
  }
}

void autotuneBenchmark() {
  for (const char *mode : {"adaptive", "simple"}) {
    LegacyTranslation t = legacy({{"HIPDNN_EP_ROCMLIR", "1"},
                                  {"HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH", mode}});
    CHECK(has(tokens(t), std::string("rocmlir-autotune.benchmark=") + mode));
  }
  LegacyTranslation t = legacy({{"HIPDNN_EP_ROCMLIR", "1"},
                                {"HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH", "slow"}});
  CHECK(tokens(t) == "+rocmlir-fusion +rocmlir-autotune ");
  CHECK(t.warnings.size() == 1);
  CHECK(t.warnings.front() ==
        "warning: ignoring unknown HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH='slow' "
        "(expected adaptive or simple)");
}

void compileJobs() {
  LegacyTranslation t =
      legacy({{"HIPDNN_EP_ROCMLIR", "1"}, {"HIP_ROCMLIR_COMPILE_JOBS", "8"}});
  CHECK(has(tokens(t), "rocmlir-autotune.compile-jobs=8"));
  CHECK(t.warnings.empty());
  for (const char *bad : {"0", "-3", "abc", "4x", " 4", "99999999999"}) {
    LegacyTranslation w =
        legacy({{"HIPDNN_EP_ROCMLIR", "1"}, {"HIP_ROCMLIR_COMPILE_JOBS", bad}});
    CHECK(tokens(w) == "+rocmlir-fusion +rocmlir-autotune ");
    CHECK(w.warnings.size() == 1);
    CHECK(w.warnings.front() ==
          std::string("warning: ignoring invalid HIP_ROCMLIR_COMPILE_JOBS='") +
              bad + "'");
  }
  // Above the declared range: limited to it, and the result still resolves.
  LegacyTranslation big = legacy(
      {{"HIPDNN_EP_ROCMLIR", "1"}, {"HIP_ROCMLIR_COMPILE_JOBS", "100000"}});
  CHECK(has(tokens(big), "rocmlir-autotune.compile-jobs=4096"));
  CHECK(resolve(CompileRequest{"gfx942", 2, big.request.settings}));
}

void standaloneElementwiseOnlyInsideTheRocMlirVariant() {
  LegacyTranslation t =
      legacy({{"HIPDNN_EP_ROCMLIR", "1"},
              {"HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE", "1"},
              {"HIP_ROCMLIR_SKIP_BENCHMARKING", "1"}});
  CHECK(tokens(t) ==
        "+rocmlir-fusion rocmlir-fusion.standalone-elementwise=false ");
  ResolveResult r = resolve(CompileRequest{"gfx942", 2, t.request.settings});
  CHECK(r && !r.value->options.get(keys::RocmlirFusionStandaloneElementwise));
  // Outside the variant it must not turn rocmlir-fusion on through the
  // parameter's owner.
  LegacyTranslation outside =
      legacy({{"HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE", "1"}});
  CHECK(outside.request.settings.empty());
  CHECK(has(joined(outside.notes), "rocMLIR variant is not selected"));
  // "0" is off for an is-on switch.
  CHECK(tokens(legacy({{"HIPDNN_EP_ROCMLIR", "1"},
                       {"HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE", "0"},
                       {"HIP_ROCMLIR_SKIP_BENCHMARKING", "1"}})) ==
        "+rocmlir-fusion ");
}

void autotuneVariablesOutsideTheVariantAreIgnored() {
  LegacyTranslation t = legacy({{"HIPDNN_EP_ROCMLIR_AUTOTUNE", "full"},
                                {"HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH", "simple"},
                                {"HIP_ROCMLIR_COMPILE_JOBS", "4"}});
  CHECK(t.request.settings.empty());
  CHECK(t.warnings.empty());
  CHECK(has(joined(t.notes), "HIPDNN_EP_ROCMLIR_AUTOTUNE ignored"));
}

void bufferizeCopyBeforeWriteCountsWhenNonEmpty() {
  LegacyTranslation zero =
      legacy({{"HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE", "0"}});
  CHECK(tokens(zero) == "+bufferize-copy-before-write ");
  CHECK(has(joined(zero.notes), "turns it ON"));
  CHECK(tokens(legacy({{"HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE", "1"}})) ==
        "+bufferize-copy-before-write ");
  CHECK(legacy({{"HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE", ""}})
            .request.settings.empty());
  // It combines with any variant.
  CHECK(tokens(legacy({{"HIPDNN_EP_HIPSR", "1"},
                       {"HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE", "1"}})) ==
        "+hipsr +bufferize-copy-before-write ");
}

void rawPipelineStaysOutsideTheModel() {
  LegacyTranslation t = legacy({{"HIPDNN_EP_PIPELINE", "builtin.module()"}});
  CHECK(t.rawPipeline);
  CHECK(t.request.settings.empty());
  CHECK(!legacy({{"HIPDNN_EP_PIPELINE", ""}}).rawPipeline);
}

void rawPipelineNeverRequestsTheRocMlirVariant() {
  // HIPDNN_EP_PIPELINE replaces the built-in pipeline, so the rocMLIR variant
  // is never reached under it. Asking for it anyway would make the resolver
  // look up a chip, and fail on one the tables do not list, for a compile
  // that never uses it.
  LegacyTranslation t = legacy({{"HIPDNN_EP_PIPELINE", "builtin.module()"},
                                {"HIPDNN_EP_ROCMLIR", "1"},
                                {"HIPDNN_EP_ROCMLIR_AUTOTUNE", "full"}});
  CHECK(t.rawPipeline);
  CHECK(t.request.settings.empty());
  CHECK(has(joined(t.notes), "HIPDNN_EP_ROCMLIR ignored"));
  bool detected = false;
  CHECK(resolve(t.request, [&]() -> std::optional<std::string> {
    detected = true;
    return std::string("gfx1100");
  }));
  CHECK(!detected);

  // HIPDNN_EP_HIPSR still counts: it decides which ONNX dialect parses the
  // input, with or without an override.
  CHECK(tokens(legacy({{"HIPDNN_EP_PIPELINE", "builtin.module()"},
                       {"HIPDNN_EP_HIPSR", "1"},
                       {"HIPDNN_EP_ROCMLIR", "1"}})) == "+hipsr ");
}

void everyTranslatedRequestResolves() {
  // A request built from the environment resolves on hardware with rocMLIR
  // and, when it needs no capability, with no hardware at all.
  CHECK(resolve(legacy({{"HIPDNN_EP_HIPSR", "1"}}).request));
  CHECK(resolve(
      legacy({{"HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE", "1"}}).request));
  TargetDetector gfx942 = []() -> std::optional<std::string> {
    return "gfx942";
  };
  ResolveResult r =
      resolve(legacy({{"HIPDNN_EP_ROCMLIR", "1"}}).request, gfx942);
  CHECK(r && r.value->target.chip == "gfx942");
}

} // namespace

int main() {
  return runTests({
      {"emptyEnvironmentIsTheDefaultVariant",
       emptyEnvironmentIsTheDefaultVariant},
      {"optLevelIsTheOptimisationLevel", optLevelIsTheOptimisationLevel},
      {"hipsrCountsWhenNonEmptyEvenZero", hipsrCountsWhenNonEmptyEvenZero},
      {"hipsrWinsOverRocMlir", hipsrWinsOverRocMlir},
      {"rocMlirUsesIsOnSemantics", rocMlirUsesIsOnSemantics},
      {"rocMlirIsIgnoredWithoutARocMlirBuild",
       rocMlirIsIgnoredWithoutARocMlirBuild},
      {"autotuneIsOnByDefaultInTheRocMlirVariant",
       autotuneIsOnByDefaultInTheRocMlirVariant},
      {"skipBenchmarkingIsByPresence", skipBenchmarkingIsByPresence},
      {"skippedAutotuneIgnoresItsParametersWithoutWarning",
       skippedAutotuneIgnoresItsParametersWithoutWarning},
      {"autotuneSpace", autotuneSpace},
      {"autotuneBenchmark", autotuneBenchmark},
      {"compileJobs", compileJobs},
      {"standaloneElementwiseOnlyInsideTheRocMlirVariant",
       standaloneElementwiseOnlyInsideTheRocMlirVariant},
      {"autotuneVariablesOutsideTheVariantAreIgnored",
       autotuneVariablesOutsideTheVariantAreIgnored},
      {"bufferizeCopyBeforeWriteCountsWhenNonEmpty",
       bufferizeCopyBeforeWriteCountsWhenNonEmpty},
      {"rawPipelineStaysOutsideTheModel", rawPipelineStaysOutsideTheModel},
      {"rawPipelineNeverRequestsTheRocMlirVariant",
       rawPipelineNeverRequestsTheRocMlirVariant},
      {"everyTranslatedRequestResolves", everyTranslatedRequestResolves},
  });
}
