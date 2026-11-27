/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The resolved option set: the only thing the orchestrator receives.
//
// It holds which options are on, their parameter values and the capability
// values. It does not hold, and has no way to hold:
//   - the hardware (the code-generation target travels separately),
//   - the level,
//   - where a value came from (user, level row, row -1, implied).
// Origins exist only inside the resolver and its explain report.
#pragma once

#include "hip/Options/Value.h"

#include <map>
#include <set>
#include <stdexcept>
#include <string>

namespace hip::options {

/// Key of an on/off option. Generated, see hip/Options/Keys.h.
struct OptionKey {
  const char *name;
};

/// Key of a parameter owned by an option. Generated.
template <typename T> struct ParamKey {
  const char *option;
  const char *param;
};

/// Key of a setting: a value that always exists. Generated.
template <typename T> struct SettingKey {
  const char *name;
};

/// Key of a capability. Generated.
template <typename T> struct CapabilityKey {
  const char *name;
};

namespace detail {
class OptionSetBuilder;
} // namespace detail

class OptionSet {
public:
  bool isOn(OptionKey key) const { return enabled_.count(key.name) != 0; }

  /// The value of a parameter. Asking for a parameter of an option that is off
  /// is a programming error: the orchestrator decides on isOn() first.
  template <typename T> const T &get(ParamKey<T> key) const {
    if (!enabled_.count(key.option))
      throw std::logic_error(std::string("parameter of disabled option: ") +
                             key.option + "." + key.param);
    return std::get<T>(values_.at(std::string(key.option) + "." + key.param));
  }

  /// A setting always has a value; there is nothing to check first.
  template <typename T> const T &get(SettingKey<T> key) const {
    return std::get<T>(values_.at(key.name));
  }

  template <typename T> const T &get(CapabilityKey<T> key) const {
    return std::get<T>(values_.at(key.name));
  }

  /// Canonical text: one line per entry, sorted. `+option` for every option
  /// that is on, `key=value` for every parameter and capability. Two option
  /// sets are equal iff their serialisations are equal, so this is what goes
  /// into artifact metadata and cache keys.
  std::string serialize() const;

  bool operator==(const OptionSet &other) const {
    return enabled_ == other.enabled_ && values_ == other.values_;
  }

private:
  friend class detail::OptionSetBuilder; // defined in the resolver library
  OptionSet() = default;

  std::set<std::string> enabled_;
  std::map<std::string, Value>
      values_; // "option.param", "setting", "capability"
};

} // namespace hip::options
