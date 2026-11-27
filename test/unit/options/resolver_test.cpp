/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Resolver rules on the real tables: optimisation levels, the request as a
// set, capabilities, settings, domains, and hardware target selection.

#include "Harness.h"

using namespace hip::options;
using namespace hip::options::test;

namespace {

// --- tables -----------------------------------------------------------------

void everyHardwareTargetAndLevelResolvesCleanly() {
  // A table that needs a fix-up to resolve is a table bug.
  for (const std::string &hw : knownHardware())
    for (int level = 0; level < optimisationLevelCount(); ++level) {
      ResolutionReport rep;
      ResolveResult r = run(hw, level, {}, &rep);
      CHECK(r);
      CHECK(rep.notes.empty());
    }
  CHECK(optimisationLevelCount() == 4);
}

void noOptimisationLevelTurnsAnOptionOn() {
  // Every option is opt-in today.
  for (const std::string &hw : knownHardware())
    for (int level = 0; level < optimisationLevelCount(); ++level) {
      std::string s = ok(hw, level).serialize();
      CHECK(s.find('+') == std::string::npos);
    }
}

void optimisationLevelSetsLlvmOptLevel() {
  for (int level = 0; level < 4; ++level)
    CHECK(ok("gfx1151", level).get(keys::LlvmOptLevel) == level);
  CHECK(ok("gfx1151", 3, {"llvm-opt-level=1"}).get(keys::LlvmOptLevel) == 1);
}

void declaredDefaults() {
  OptionSet o = ok("gfx942", 2, {"+rocmlir-autotune"});
  CHECK(o.get(keys::RocmlirAutotuneSpace) == "quick");
  CHECK(o.get(keys::RocmlirAutotuneBenchmark) == "adaptive");
  CHECK(o.get(keys::RocmlirAutotuneCompileJobs) == 0);
  CHECK(o.get(keys::RocmlirAutotuneShippedLut));
  CHECK(o.get(keys::RocmlirFusionStandaloneElementwise));
}

void parameterPrecedence() {
  OptionSet o = ok("gfx942", 2,
                   {"rocmlir-autotune.space=full",
                    "rocmlir-fusion.standalone-elementwise=false"});
  CHECK(o.get(keys::RocmlirAutotuneSpace) == "full");
  CHECK(!o.get(keys::RocmlirFusionStandaloneElementwise));
}

void rowMinusOneNeverTurnsOptionsOn() {
  OptionSet o = ok("gfx942", 3);
  CHECK(!o.isOn(keys::RocmlirFusion));
  bool threw = false;
  try {
    (void)o.get(keys::RocmlirAutotuneSpace);
  } catch (const std::logic_error &) {
    threw = true;
  }
  CHECK(threw); // a parameter of an option that is off is not readable
}

// --- the request is a set
// ------------------------------------------------------

void removingWhatIsNotOnIsAllowed() {
  // The same request must work on every hardware target.
  ResolutionReport rep;
  OptionSet o = ok("gfx1151", 0, {"-rocmlir-fusion"}, &rep);
  CHECK(!o.isOn(keys::RocmlirFusion));
  CHECK(has(notes(rep), "no effect"));
}

void removingAnImpliedOptionIsAnError() {
  // rocmlir-autotune implies rocmlir-fusion (autotuning only exists there).
  std::string e = err("gfx1151", 0, {"+rocmlir-autotune", "-rocmlir-fusion"});
  CHECK(has(e, "'rocmlir-autotune' (user) stays on and implies it via "
               "rocmlir-autotune -> rocmlir-fusion"));
  CHECK(has(e, "also remove 'rocmlir-autotune'"));
  // Through a parameter: setting it turned the owner on.
  CHECK(
      has(err("gfx1151", 0, {"rocmlir-autotune.space=full", "-rocmlir-fusion"}),
          "'rocmlir-autotune' (user (rocmlir-autotune.space)) stays on"));
  // Removing both is fine.
  OptionSet o = ok("gfx942", 3, {"-rocmlir-autotune", "-rocmlir-fusion"});
  CHECK(!o.isOn(keys::RocmlirFusion) && !o.isOn(keys::RocmlirAutotune));
}

void removingAnOptionTheRequestTurnedOnIsAContradiction() {
  CHECK(has(err("gfx942", 2, {"+rocmlir-fusion", "-rocmlir-fusion"}),
            "contradict"));
}

void impliesIsTransitive() {
  OptionSet o = ok("gfx1151", 0, {"rocmlir-autotune.space=full"});
  CHECK(o.isOn(keys::RocmlirAutotune)); // a parameter turns its owner on
  CHECK(o.get(keys::RocmlirAutotuneSpace) == "full");
  CHECK(o.isOn(keys::RocmlirFusion));
}

void contradictionsAreErrors() {
  CHECK(has(
      err("gfx1151", 2,
          {"rocmlir-fusion.standalone-elementwise=false", "-rocmlir-fusion"}),
      "which is removed"));
  CHECK(
      has(err("gfx1151", 2,
              {"rocmlir-autotune.space=full", "rocmlir-autotune.space=quick"}),
          "set twice"));
  // Repeating the same value is not a contradiction.
  CHECK(ok("gfx1151", 2,
           {"rocmlir-autotune.space=full", "rocmlir-autotune.space=full"})
            .get(keys::RocmlirAutotuneSpace) == "full");
}

void orderDoesNotMatter() {
  OptionSet a = ok("gfx942", 3,
                   {"+rocmlir-autotune", "rocmlir-autotune.compile-jobs=8",
                    "+bufferize-copy-before-write"});
  OptionSet b = ok("gfx942", 3,
                   {"+bufferize-copy-before-write",
                    "rocmlir-autotune.compile-jobs=8", "+rocmlir-autotune"});
  CHECK(a == b);
  CHECK(a.serialize() == b.serialize());
}

void unknownAndMalformedSettings() {
  CHECK(has(err("gfx1151", 2, {"+nope"}),
            "unknown option, setting or capability 'nope'"));
  CHECK(has(err("gfx1151", 2, {"-nope"}), "unknown"));
  CHECK(has(err("gfx1151", 2, {"rocmlir-autotune.nope=1"}),
            "has no parameter 'nope'"));
  CHECK(has(err("gfx1151", 2, {"rocmlir-autotune.compile-jobs=abc"}),
            "is not a valid int"));
  CHECK(has(err("gfx1151", 2, {"hipsr=3"}), "is an option"));
  CHECK(has(err("gfx1151", 2, {"+gemm-accel-types"}), "is a capability"));
  CHECK(has(err("gfx1151", 2, {"hipsr"}), "expected +option"));
  // All problems are reported, not just the first.
  ResolveResult r = run("gfx1151", 2, {"+nope", "+also-nope"});
  CHECK(r.errors.size() == 2);
}

// --- hardware target selection ----------------------------------------------

void namedHardwareMustBeInTheTable() {
  std::string e = err("gfx9999", 2, {});
  CHECK(has(e, "unknown hardware target 'gfx9999'"));
  CHECK(has(e, "default"));
  CHECK(
      has(err("gfx1151", 7, {}), "optimisation level 7 is out of range 0..3"));
  CHECK(has(err("gfx1151", -1, {}), "out of range"));
}

void anExplicitNameWinsAndSkipsTheDetector() {
  int calls = 0;
  TargetDetector detector = [&]() -> std::optional<std::string> {
    ++calls;
    return "gfx1201";
  };
  ResolveResult r = run("gfx942", 2, {"+rocmlir-fusion"}, nullptr, detector);
  CHECK(r && r.value->target.chip == "gfx942");
  CHECK(calls == 0);
  // Named hardware is never replaced by an unknown detected chip either.
  CHECK(!run("gfx9999", 2, {}, nullptr, detector));
  CHECK(calls == 0);
}

void withoutANameTheDefaultNeverQueriesADevice() {
  int calls = 0;
  TargetDetector detector = [&]() -> std::optional<std::string> {
    ++calls;
    return "gfx1201";
  };
  for (int level = 0; level < 4; ++level) {
    ResolveResult plain = run(std::nullopt, level, {}, nullptr, detector);
    CHECK(plain && plain.value->target.chip.empty());
    CHECK(plain.value->options.get(keys::LlvmOptLevel) == level);
    CHECK(!plain.value->options.get(keys::RocmlirCodegen));
    CHECK(plain.value->options.get(keys::GemmAccelTypes).empty());
  }
  // hipsr and the other options without requirements do not detect either.
  CHECK(run(std::nullopt, 2, {"+hipsr", "+bufferize-copy-before-write"},
            nullptr, detector));
  CHECK(calls == 0);
  // A detector is optional.
  CHECK(run(std::nullopt, 2, {}));
}

void anOptionWithRequirementsDetectsTheChipOnce() {
  int calls = 0;
  TargetDetector detector = [&]() -> std::optional<std::string> {
    ++calls;
    return "gfx1201";
  };
  ResolveResult r =
      run(std::nullopt, 2, {"+rocmlir-fusion"}, nullptr, detector);
  CHECK(r);
  CHECK(calls == 1);
  CHECK(r.value->target.chip == "gfx1201");
  CHECK(r.value->options.get(keys::RocmlirCodegen));
  // The capabilities are the detected chip's, not the default's.
  CHECK((r.value->options.get(keys::GemmAccelTypes) ==
         StringList{"f16", "bf16", "i8", "f8E4M3FN", "f8E5M2"}));
  // The option set holds no chip.
  CHECK(!has(r.value->options.serialize(), "gfx"));
  // Reaching the requirement through implies counts too.
  calls = 0;
  CHECK(
      run(std::nullopt, 2, {"rocmlir-autotune.space=full"}, nullptr, detector));
  CHECK(calls == 1);
}

void anUnknownDetectedChipFallsBackToTheDefaultWithANote() {
  TargetDetector detector = []() -> std::optional<std::string> {
    return "gfx1234";
  };
  ResolveResult r =
      run(std::nullopt, 2, {"+rocmlir-fusion"}, nullptr, detector);
  CHECK(!r);
  CHECK(has(notes(ResolutionReport{{}, r.notes}),
            "'gfx1234' is not in the hardware table"));
  CHECK(has(r.errors.front(),
            "'rocmlir-fusion' requires capability 'rocmlir-codegen'"));
  CHECK(has(r.errors.front(), "hardware target default"));
}

void noDetectedChipGivesTheNormalRequirementError() {
  TargetDetector none = []() -> std::optional<std::string> {
    return std::nullopt;
  };
  ResolveResult r = run(std::nullopt, 2, {"+rocmlir-fusion"}, nullptr, none);
  CHECK(!r);
  CHECK(has(r.errors.front(), "which is false (hardware target default)"));
  CHECK(has(notes(ResolutionReport{{}, r.notes}), "none detected"));
  // No detector at all behaves the same.
  CHECK(!run(std::nullopt, 2, {"+rocmlir-fusion"}));
}

void errorsAreReportedBeforeAnyDetection() {
  int calls = 0;
  TargetDetector detector = [&]() -> std::optional<std::string> {
    ++calls;
    return "gfx1201";
  };
  CHECK(!run(std::nullopt, 2, {"+rocmlir-fusion", "+nope"}, nullptr, detector));
  CHECK(calls == 0);
}

void theDefaultHardwareTargetCanBeNamed() {
  ResolveResult r = run("default", 1, {});
  CHECK(r && r.value->target.chip.empty());
  CHECK(has(err("default", 2, {"+rocmlir-fusion"}), "hardware target default"));
}

// --- capabilities
// ---------------------------------------------------------------

void capabilitiesComeFromTheHardwareTarget() {
  CHECK((ok("gfx942", 0).get(keys::GemmAccelTypes) ==
         StringList{"f32", "f16", "bf16", "i8", "f8E4M3FN", "f8E5M2",
                    "f8E4M3FNUZ", "f8E5M2FNUZ"}));
  CHECK((ok("gfx950", 0).get(keys::GemmAccelTypes) ==
         StringList{"f32", "f16", "bf16", "i8", "f8E4M3FN", "f8E5M2"}));
  // gfx1170 is numbered gfx11 but has WMMA v2, so OCP fp8 is accelerated.
  CHECK((ok("gfx1170", 0).get(keys::GemmAccelTypes) ==
         StringList{"f16", "bf16", "i8", "f8E4M3FN", "f8E5M2"}));
  CHECK((ok("gfx1100", 0).get(keys::GemmAccelTypes) ==
         StringList{"f16", "bf16", "i8"}));
}

void capabilitiesCanOnlyBeNarrowed() {
  CHECK((ok("gfx1151", 2, {"gemm-accel-types=f16"}).get(keys::GemmAccelTypes) ==
         StringList{"f16"}));
  CHECK(ok("gfx1151", 2, {"gemm-accel-types="})
            .get(keys::GemmAccelTypes)
            .empty());
  std::string e = err("gfx1151", 2, {"gemm-accel-types=f16,f8E4M3FN"});
  CHECK(has(e, "widens the capability with f8E4M3FN"));
  CHECK(has(err("gfx11-generic", 2, {"rocmlir-codegen=true"}),
            "widens the capability"));
  CHECK(!ok("gfx1151", 2, {"rocmlir-codegen=false"}).get(keys::RocmlirCodegen));
}

void theOptionSetHoldsNoHardwareAndNoOptimisationLevel() {
  // Same capabilities and options on two chips give equal option sets, at
  // the same optimisation level.
  OptionSet a = ok("gfx1100", 2, {"+rocmlir-fusion"});
  OptionSet b = ok("gfx1151", 2, {"+rocmlir-fusion"});
  CHECK(a == b);
  std::string s = "\n" + a.serialize();
  CHECK(!has(s, "gfx"));
  CHECK(!has(s, "optimisation"));
}

void settingsAlwaysHaveAValue() {
  for (const std::string &hw : knownHardware())
    for (int level = 0; level < optimisationLevelCount(); ++level)
      CHECK(ok(hw, level).get(keys::LlvmOptLevel) == level);
  CHECK(has(err("gfx1151", 2, {"-llvm-opt-level"}),
            "is a setting; it always has a value"));
  CHECK(has(err("gfx1151", 2, {"+llvm-opt-level"}), "is a setting"));
  CHECK(has(err("gfx1151", 2, {"llvm-opt-level=fast"}), "is not a valid int"));
  CHECK(has(err("gfx1151", 2, {"llvm-opt-level=1", "llvm-opt-level=2"}),
            "set twice"));
  // In the option set a setting is a value, never a "+name".
  std::string s = ok("gfx1151", 2).serialize();
  CHECK(has(s, "llvm-opt-level=2\n"));
  CHECK(!has(s, "+llvm-opt-level"));
}

void genericTargetsAreDerivedFromTheirMembers() {
  OptionSet g11 = ok("gfx11-generic", 2);
  CHECK((g11.get(keys::GemmAccelTypes) == StringList{"f16", "bf16", "i8"}));
  CHECK(!g11.get(keys::RocmlirCodegen));
  // gfx942 (FNUZ native, OCP emulated) and gfx950 (OCP native) share OCP fp8
  // but not FNUZ fp8.
  OptionSet g94 = ok("gfx9-4-generic", 2);
  CHECK((g94.get(keys::GemmAccelTypes) ==
         StringList{"f32", "f16", "bf16", "i8", "f8E4M3FN", "f8E5M2"}));
}

void optionsRequireCapabilities() {
  // rocMLIR cannot compile for a generic target.
  std::string e = err("gfx11-generic", 2, {"+rocmlir-fusion"});
  CHECK(has(e, "'rocmlir-fusion' requires capability 'rocmlir-codegen', which "
               "is false"));
  CHECK(has(e, "hardware target gfx11-generic"));
  CHECK(has(e, "Remove 'rocmlir-fusion'"));
  // Through implies: the root is named, not the implied option.
  CHECK(
      has(err("gfx12-generic", 0, {"rocmlir-autotune.space=full"}),
          "'rocmlir-autotune' (user (rocmlir-autotune.space)) turns it on via "
          "rocmlir-autotune -> rocmlir-fusion"));
  // Narrowing the capability away while the request needs it: no silent drop.
  CHECK(has(err("gfx1201", 3, {"+rocmlir-fusion", "rocmlir-codegen=false"}),
            "'rocmlir-fusion' (user)"));
  OptionSet o = ok("gfx1201", 3, {"rocmlir-codegen=false", "-rocmlir-fusion"});
  CHECK(!o.isOn(keys::RocmlirFusion) && !o.get(keys::RocmlirCodegen));
}

void valuesAreCheckedAgainstTheirDomain() {
  CHECK(has(err("gfx950", 2, {"rocmlir-autotune.space=bogus"}),
            "'bogus' must be one of quick,full,exhaustive"));
  CHECK(has(err("gfx950", 2, {"rocmlir-autotune.benchmark=slow"}),
            "must be one of adaptive,simple"));
  CHECK(has(err("gfx950", 2, {"llvm-opt-level=-5"}), "must be in 0..3"));
  CHECK(has(err("gfx950", 2, {"llvm-opt-level=4"}), "must be in 0..3"));
  CHECK(has(err("gfx950", 2, {"rocmlir-autotune.compile-jobs=4097"}),
            "must be in 0..4096"));
  CHECK(ok("gfx950", 2, {"rocmlir-autotune.compile-jobs=4096"})
            .get(keys::RocmlirAutotuneCompileJobs) == 4096);
  CHECK(ok("gfx950", 2, {"rocmlir-autotune.compile-jobs=0"})
            .get(keys::RocmlirAutotuneCompileJobs) == 0);
  // Out of int64 range is a value error, not an exception.
  CHECK(has(err("gfx950", 2, {"llvm-opt-level=99999999999999999999"}),
            "is not a valid int"));
  CHECK(has(err("gfx950", 2, {"llvm-opt-level=+1"}), "is not a valid int"));
  CHECK(has(err("gfx950", 2, {"rocmlir-fusion.standalone-elementwise=maybe"}),
            "is not a valid bool"));
}

void listsAreSets() {
  // The same set in another order is not a contradiction ...
  OptionSet o = ok("gfx1151", 2,
                   {"gemm-accel-types=f16,bf16", "gemm-accel-types=bf16,f16"});
  // ... and is stored in the hardware target's order, so equal sets serialize
  // equally.
  CHECK((o.get(keys::GemmAccelTypes) == StringList{"f16", "bf16"}));
  CHECK(o == ok("gfx1151", 2, {"gemm-accel-types=bf16,f16"}));
  CHECK(has(err("gfx1151", 2, {"gemm-accel-types=f16,f16"}),
            "names an item twice"));
  CHECK(
      has(err("gfx1151", 2, {"gemm-accel-types=f16", "gemm-accel-types=bf16"}),
          "set twice with different values"));
}

void parametersBelongToOptionsOnly() {
  CHECK(
      has(err("gfx950", 2, {"gemm-accel-types.x=1"}),
          "only options have parameters; 'gemm-accel-types' is a capability"));
  CHECK(has(err("gfx950", 2, {"llvm-opt-level.x=1"}),
            "only options have parameters; 'llvm-opt-level' is a setting"));
  CHECK(has(err("gfx950", 2, {"nope.x=1"}),
            "unknown option, setting or capability 'nope'"));
}

void theReportShowsOrigins() {
  ResolutionReport rep;
  OptionSet o =
      ok("gfx942", 3, {"+rocmlir-autotune", "gemm-accel-types=f16"}, &rep);
  (void)o;
  std::string text;
  for (const auto &e : rep.entries)
    text += e.key + "=" + e.value + " <- " + e.origin + "\n";
  CHECK(has(text, "llvm-opt-level=3 <- optimisation level 3"));
  CHECK(has(text, "rocmlir-codegen=true <- hardware target gfx942"));
  CHECK(has(text, "+rocmlir-fusion= <- implied by rocmlir-autotune"));
  CHECK(has(text, "rocmlir-autotune.space=quick <- default"));
  CHECK(has(text, "gemm-accel-types=f16 <- user (narrowed from"));
}

} // namespace

int main() {
  return runTests({
      {"everyHardwareTargetAndLevelResolvesCleanly",
       everyHardwareTargetAndLevelResolvesCleanly},
      {"noOptimisationLevelTurnsAnOptionOn",
       noOptimisationLevelTurnsAnOptionOn},
      {"optimisationLevelSetsLlvmOptLevel", optimisationLevelSetsLlvmOptLevel},
      {"declaredDefaults", declaredDefaults},
      {"parameterPrecedence", parameterPrecedence},
      {"rowMinusOneNeverTurnsOptionsOn", rowMinusOneNeverTurnsOptionsOn},
      {"removingWhatIsNotOnIsAllowed", removingWhatIsNotOnIsAllowed},
      {"removingAnImpliedOptionIsAnError", removingAnImpliedOptionIsAnError},
      {"removingAnOptionTheRequestTurnedOnIsAContradiction",
       removingAnOptionTheRequestTurnedOnIsAContradiction},
      {"impliesIsTransitive", impliesIsTransitive},
      {"contradictionsAreErrors", contradictionsAreErrors},
      {"orderDoesNotMatter", orderDoesNotMatter},
      {"unknownAndMalformedSettings", unknownAndMalformedSettings},
      {"namedHardwareMustBeInTheTable", namedHardwareMustBeInTheTable},
      {"anExplicitNameWinsAndSkipsTheDetector",
       anExplicitNameWinsAndSkipsTheDetector},
      {"withoutANameTheDefaultNeverQueriesADevice",
       withoutANameTheDefaultNeverQueriesADevice},
      {"anOptionWithRequirementsDetectsTheChipOnce",
       anOptionWithRequirementsDetectsTheChipOnce},
      {"anUnknownDetectedChipFallsBackToTheDefaultWithANote",
       anUnknownDetectedChipFallsBackToTheDefaultWithANote},
      {"noDetectedChipGivesTheNormalRequirementError",
       noDetectedChipGivesTheNormalRequirementError},
      {"errorsAreReportedBeforeAnyDetection",
       errorsAreReportedBeforeAnyDetection},
      {"theDefaultHardwareTargetCanBeNamed",
       theDefaultHardwareTargetCanBeNamed},
      {"capabilitiesComeFromTheHardwareTarget",
       capabilitiesComeFromTheHardwareTarget},
      {"capabilitiesCanOnlyBeNarrowed", capabilitiesCanOnlyBeNarrowed},
      {"theOptionSetHoldsNoHardwareAndNoOptimisationLevel",
       theOptionSetHoldsNoHardwareAndNoOptimisationLevel},
      {"settingsAlwaysHaveAValue", settingsAlwaysHaveAValue},
      {"genericTargetsAreDerivedFromTheirMembers",
       genericTargetsAreDerivedFromTheirMembers},
      {"optionsRequireCapabilities", optionsRequireCapabilities},
      {"valuesAreCheckedAgainstTheirDomain",
       valuesAreCheckedAgainstTheirDomain},
      {"listsAreSets", listsAreSets},
      {"parametersBelongToOptionsOnly", parametersBelongToOptionsOnly},
      {"theReportShowsOrigins", theReportShowsOrigins},
  });
}
