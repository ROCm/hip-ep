/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Option values. Shared by the resolver and the orchestrator.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace hip::options {

using StringList = std::vector<std::string>;

enum class ValueType { Bool, Int, String, StringList };

/// Variant order matches ValueType.
using Value = std::variant<bool, int64_t, std::string, StringList>;

inline ValueType typeOf(const Value &v) {
  return static_cast<ValueType>(v.index());
}

const char *typeName(ValueType type);

/// Parse the textual form used on the command line and in the tables:
/// bool `true`/`false`, int decimal, list comma-separated (empty = no items).
std::optional<Value> parseValue(ValueType type, const std::string &text);

/// Inverse of parseValue.
std::string formatValue(const Value &value);

} // namespace hip::options
