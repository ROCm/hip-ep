/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The tables as read from YAML, before any rule is checked: names, types and
// values are plain text. The generator fills this from the files;
// buildTables() checks every rule and turns it into the TableData model.
#pragma once

#include "hip/Options/Value.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hip::options::detail {

/// Where something was written. Opaque to the library: the caller maps it
/// back to a file location.
using SourceRef = size_t;
/// No place to point at (e.g. "no hardware declared").
inline constexpr SourceRef noSource = SIZE_MAX;

/// allowed_values / range / power_of_two.
struct RawDomain {
  enum class Kind { Any, OneOf, Range, PowerOfTwo } kind = Kind::Any;
  StringList values;
  int64_t lo = 0, hi = 0;
};

struct RawParam {
  std::string name, type, defaultText, description;
  RawDomain domain;
  SourceRef where = 0;
};

/// One declaration: an option, a setting or a capability.
struct RawEntry {
  std::string kind, name, type, defaultText, description;
  RawDomain domain;
  std::string narrowing, consumer;             ///< capability
  std::vector<std::string> implies, requires_; ///< option
  std::vector<RawParam> params;                ///< option
  SourceRef where = 0;
};

/// One request token in the hardware table: +option, option.param=value,
/// setting=value or capability=value.
struct RawCell {
  std::string text;
  SourceRef where = 0;
};

/// One hardware target, family inheritance already applied: `base` is the
/// family's `is`, `own` the target's. The default target has no family: its
/// whole `is` is `own`.
struct RawHardware {
  std::string name;
  bool generic = false;
  std::vector<std::string> members; ///< generic targets: chip names
  std::vector<RawCell> base, own;
  std::vector<std::vector<RawCell>> levels;
  SourceRef where = 0;
  /// The `default:` entry: no ISA, no family; what a compile gets when no
  /// hardware target is named or detected.
  bool isDefault = false;
};

struct RawTables {
  std::vector<RawEntry> entries;
  std::vector<RawHardware> hardware; ///< chips, generic targets, then default
};

} // namespace hip::options::detail
