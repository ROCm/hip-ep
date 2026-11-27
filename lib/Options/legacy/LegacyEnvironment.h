/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The existing interface as a request source: today's compile-time environment
// variables and CompilationOptions.opt_level, translated with their current
// semantics (quirks included), so adopting the resolver changes nothing
// visible. Pure: the environment is injected, warnings are returned as data.
#pragma once

#include "Resolver.h"

#include <string>
#include <vector>

namespace hip::options {

/// The process environment as the driver sees it. Mirrors debug_log.h: in
/// hip-ep, `lookup` is hip_env_lookup (presence) and `get` is hip_get_env
/// (unset and empty look the same).
class Environment {
public:
  virtual ~Environment() = default;

  /// True when the variable is present, including with an empty value.
  virtual bool lookup(const char *name, std::string *value) const = 0;

  /// The value, or empty when unset or empty.
  std::string get(const char *name) const {
    std::string value;
    return lookup(name, &value) ? value : std::string();
  }
};

/// What the build provides, where today's behaviour depends on it.
struct LegacyBuild {
  /// ENABLE_ROCMLIRTRITON: without it, hip-ep ignores HIPDNN_EP_ROCMLIR and
  /// runs the default variant.
  bool rocMlir = false;
};

struct LegacyTranslation {
  CompileRequest request;
  /// Quirks the translation preserved, for --explain.
  std::vector<std::string> notes;
  /// What today's code prints to stderr for bad values, once each, without the
  /// trailing newline. The driver prints them.
  std::vector<std::string> warnings;
  /// HIPDNN_EP_PIPELINE is set: the driver runs that raw pipeline instead of
  /// the orchestrator's. It is not an option and stays outside the model.
  bool rawPipeline = false;
};

/// Build a request from the legacy inputs. The hardware target is left unset:
/// the driver's detector is resolveRocMlirArch, which already honours the
/// ROCK_ARCH override.
LegacyTranslation requestFromLegacyEnvironment(const Environment &env,
                                               int optLevel, LegacyBuild build);

} // namespace hip::options
