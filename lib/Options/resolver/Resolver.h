/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Resolution: hardware target + optimisation level + user request -> option
// set + codegen target.
//
// Visible to front ends and the driver only. The orchestrator does not link
// the resolver library, so it cannot name CompileRequest, CodegenTarget or the
// optimisation level.
#pragma once

#include "hip/Options/OptionSet.h"

#include <functional>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

namespace hip::options {

/// What a front end collected. Settings are the textual tokens:
///   +opt          turn an option on
///   -opt          remove exactly this option (no cascade; error if something
///                 that stays on implies it)
///   opt.param=v   set a parameter of an option; turns the owner on
///   setting=v     set a setting (it always has a value; no + or -)
///   cap=v         narrow a capability: list to a subset, bool true -> false,
///                 int to a lower value; a fixed capability cannot change
/// Values are checked against their type and declared domain. A request is a
/// set: order does not matter, lists are sets, contradictions are errors.
struct CompileRequest {
  /// The hardware target to compile for. Empty: the `default` hardware target,
  /// and the detector is asked only if an option in the request needs a
  /// capability.
  std::optional<std::string> hardware;
  int optimisationLevel = 2;
  std::vector<std::string> settings;
};

/// Names the chip of the device the compile runs on, if there is one. Injected
/// so that resolution never queries a device itself; called at most once, and
/// only when a requested option has `requires` capabilities.
using TargetDetector = std::function<std::optional<std::string>()>;

/// What code generation needs besides the option set. Not an option: it never
/// enters the OptionSet, so the orchestrator cannot see it.
struct CodegenTarget {
  /// The chip name, when a hardware target was named or had to be detected;
  /// empty otherwise (including for the `default` hardware target).
  std::string chip;
};

struct ResolvedCompilation {
  OptionSet options;
  CodegenTarget target;
};

/// Why each value is what it is. Resolver-side only (--explain); the origins
/// deliberately do not reach the OptionSet.
struct ResolutionReport {
  struct Entry {
    std::string key;    ///< "+opt", "opt.param", "capability"
    std::string value;  ///< empty for "+opt"
    std::string origin; ///< "user", "optimisation level 2", ...
  };
  std::vector<Entry> entries;
  std::vector<std::string> notes;
  void print(std::ostream &os) const;
};

struct ResolveResult {
  std::optional<ResolvedCompilation> value; ///< set iff errors is empty
  std::vector<std::string> errors; ///< all problems, not just the first
  std::vector<std::string> notes;  ///< also in the report
  explicit operator bool() const { return value.has_value(); }
};

ResolveResult resolve(const CompileRequest &request,
                      const TargetDetector &detector = {},
                      ResolutionReport *report = nullptr);

/// Table introspection for tools and tests.
std::vector<std::string> knownHardware();
int optimisationLevelCount();

/// Human-readable views of the tables (--print-tables).
void printHardwareTable(std::ostream &os);
void printImpliesTable(std::ostream &os);
void printDeclarations(std::ostream &os);

} // namespace hip::options
