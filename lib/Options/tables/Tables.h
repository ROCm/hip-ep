/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The checked table model, shared by option-gen (which builds it from the
// YAML tables and generates C++ from it) and the resolver (which reads the
// generated data). Not on the orchestrator's include path: the hardware targets
// and the optimisation levels exist only here and in the resolver.
#pragma once

#include "hip/Options/Value.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace hip::options::detail {

/// Which values a parameter or setting accepts beyond its type. buildTables()
/// checks defaults and table cells against it; the resolver checks user input.
struct Domain {
  enum class Kind { Any, OneOf, Range, PowerOfTwo };
  Kind kind = Kind::Any;
  StringList values; ///< OneOf
  int64_t lo = 0;    ///< Range, inclusive
  int64_t hi = 0;

  static Domain any() { return {}; }
  static Domain oneOf(StringList v) {
    return {Kind::OneOf, std::move(v), 0, 0};
  }
  static Domain range(int64_t lo, int64_t hi) {
    return {Kind::Range, {}, lo, hi};
  }
  static Domain powerOfTwo() { return {Kind::PowerOfTwo, {}, 0, 0}; }

  /// Empty if the value is in the domain, otherwise what the domain requires.
  std::string violation(const Value &v) const {
    switch (kind) {
    case Kind::Any:
      return "";
    case Kind::OneOf:
      for (const std::string &allowed : values)
        if (std::get<std::string>(v) == allowed)
          return "";
      return "one of " + formatValue(Value(values));
    case Kind::Range: {
      int64_t i = std::get<int64_t>(v);
      if (i >= lo && i <= hi)
        return "";
      return "in " + std::to_string(lo) + ".." + std::to_string(hi);
    }
    case Kind::PowerOfTwo: {
      int64_t i = std::get<int64_t>(v);
      if (i > 0 && (i & (i - 1)) == 0)
        return "";
      return "a power of two";
    }
    }
    return "";
  }
};

struct ParamDecl {
  std::string name;
  ValueType type;
  Value defaultValue;
  std::string help;
  Domain domain;
};

struct OptionDecl {
  std::string name;
  std::string help;
  std::vector<std::string> implies;
  std::vector<std::string>
      requiredCaps; ///< bool capabilities it cannot run without
  std::vector<ParamDecl> params;

  const ParamDecl *param(const std::string &p) const {
    for (const ParamDecl &d : params)
      if (d.name == p)
        return &d;
    return nullptr;
  }
};

/// A value that always exists (no on/off, cannot be removed).
struct SettingDecl {
  std::string name;
  ValueType type;
  Value defaultValue;
  std::string help;
  Domain domain;
};

/// How a capability may be narrowed (by a user, or by a generic target over
/// its members). Widening is never allowed.
enum class Narrowing {
  Subset,  ///< list: a subset
  ToFalse, ///< bool: true -> false
  Lower,   ///< int: a smaller value
  Fixed,   ///< not overridable
};

struct CapabilityDecl {
  std::string name;
  ValueType type;
  Narrowing narrowing; ///< buildTables() checks it fits the type
  std::string consumer;
  std::string help;
};

/// Equality where a list is a set: lists never carry order meaning here.
inline bool sameValue(const Value &a, const Value &b) {
  if (typeOf(a) == ValueType::StringList &&
      typeOf(b) == ValueType::StringList) {
    StringList x = std::get<StringList>(a), y = std::get<StringList>(b);
    std::sort(x.begin(), x.end());
    std::sort(y.begin(), y.end());
    return x == y;
  }
  return a == b;
}

/// True if `narrow` is a valid narrowing of `wide`: by a user, or by a generic
/// target's own entry over what its members share.
inline bool narrows(Narrowing rule, const Value &wide, const Value &narrow) {
  switch (rule) {
  case Narrowing::Subset: {
    const StringList &have = std::get<StringList>(wide);
    for (const std::string &item : std::get<StringList>(narrow))
      if (std::find(have.begin(), have.end(), item) == have.end())
        return false;
    return true;
  }
  case Narrowing::ToFalse:
    return std::get<bool>(wide) || !std::get<bool>(narrow);
  case Narrowing::Lower:
    return std::get<int64_t>(narrow) <= std::get<int64_t>(wide);
  case Narrowing::Fixed:
    return sameValue(narrow, wide);
  }
  return false;
}

/// One cell entry of the hardware x level table.
struct Cell {
  enum class Kind { On, Param, Setting, Cap };
  Kind kind;
  std::string name; ///< option or capability
  std::string param;
  Value value;

  static Cell makeOn(std::string opt) {
    return {Kind::On, std::move(opt), "", Value(false)};
  }
  static Cell makeParam(std::string opt, std::string p, Value v) {
    return {Kind::Param, std::move(opt), std::move(p), std::move(v)};
  }
  static Cell makeSetting(std::string s, Value v) {
    return {Kind::Setting, std::move(s), "", std::move(v)};
  }
  static Cell makeCap(std::string c, Value v) {
    return {Kind::Cap, std::move(c), "", std::move(v)};
  }
};

/// The name of the hardware target used when none is named or detected. It is
/// not a gfx target: it has no ISA, and no chip name is derived from it.
inline constexpr const char *defaultHardwareName = "default";

/// One column. base is row -1, already resolved by buildTables() (family +
/// chip, or derived from the members of a generic target); levels[k] is what
/// optimisation level k adds. Except for the default target, the name is also
/// the code-generation ISA.
struct HardwareDecl {
  std::string name;
  bool generic;
  std::vector<std::string> members; ///< generic targets only
  std::vector<Cell> base;
  std::vector<std::vector<Cell>> levels;
  bool isDefault = false; ///< the `default:` entry; no ISA
};

struct TableData {
  int levelCount = 0;
  std::vector<OptionDecl> options;
  std::vector<SettingDecl> settings;
  std::vector<CapabilityDecl> capabilities;
  std::vector<HardwareDecl> hardware;

  const OptionDecl *option(const std::string &n) const {
    for (const OptionDecl &o : options)
      if (o.name == n)
        return &o;
    return nullptr;
  }
  const SettingDecl *setting(const std::string &n) const {
    for (const SettingDecl &s : settings)
      if (s.name == n)
        return &s;
    return nullptr;
  }
  const CapabilityDecl *capability(const std::string &n) const {
    for (const CapabilityDecl &c : capabilities)
      if (c.name == n)
        return &c;
    return nullptr;
  }
  const HardwareDecl *findHardware(const std::string &n) const {
    for (const HardwareDecl &h : hardware)
      if (h.name == n)
        return &h;
    return nullptr;
  }
  const HardwareDecl *defaultHardware() const {
    return findHardware(defaultHardwareName);
  }
};

/// The tables built into the resolver (generated by option-gen).
const TableData &builtinTables();

} // namespace hip::options::detail
