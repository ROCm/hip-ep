/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/Options/Value.h"
#include "hip/Options/OptionSet.h"

#include <cctype>
#include <charconv>
#include <sstream>

namespace hip::options {

const char *typeName(ValueType type) {
  switch (type) {
  case ValueType::Bool:
    return "bool";
  case ValueType::Int:
    return "int";
  case ValueType::String:
    return "string";
  case ValueType::StringList:
    return "list";
  }
  return "?";
}

std::optional<Value> parseValue(ValueType type, const std::string &text) {
  switch (type) {
  case ValueType::Bool:
    if (text == "true")
      return Value(true);
    if (text == "false")
      return Value(false);
    return std::nullopt;
  case ValueType::Int: {
    // from_chars: no exceptions, no locale, no leading '+' or whitespace, and
    // out-of-range input is an error rather than a throw.
    int64_t v = 0;
    const char *end = text.data() + text.size();
    auto [ptr, ec] = std::from_chars(text.data(), end, v);
    if (text.empty() || ec != std::errc() || ptr != end)
      return std::nullopt;
    return Value(v);
  }
  case ValueType::String:
    return Value(text);
  case ValueType::StringList: {
    StringList items;
    if (text.empty())
      return Value(items);
    std::string item;
    std::istringstream in(text);
    while (std::getline(in, item, ',')) {
      if (item.empty())
        return std::nullopt;
      items.push_back(item);
    }
    if (text.back() == ',')
      return std::nullopt;
    return Value(items);
  }
  }
  return std::nullopt;
}

std::string formatValue(const Value &value) {
  switch (typeOf(value)) {
  case ValueType::Bool:
    return std::get<bool>(value) ? "true" : "false";
  case ValueType::Int:
    return std::to_string(std::get<int64_t>(value));
  case ValueType::String:
    return std::get<std::string>(value);
  case ValueType::StringList: {
    std::string out;
    for (const std::string &item : std::get<StringList>(value)) {
      if (!out.empty())
        out += ",";
      out += item;
    }
    return out;
  }
  }
  return "";
}

std::string OptionSet::serialize() const {
  // std::set / std::map iterate sorted, which makes the text canonical.
  std::string out;
  for (const std::string &name : enabled_)
    out += "+" + name + "\n";
  for (const auto &[key, value] : values_)
    out += key + "=" + formatValue(value) + "\n";
  return out;
}

} // namespace hip::options
