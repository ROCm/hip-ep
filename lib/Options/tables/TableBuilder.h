/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Checking and resolving the tables: the one place where the table rules
// live. option-gen calls it at build time; nothing else needs to, because the
// resolver reads the data option-gen generates from its result.
#pragma once

#include "RawTables.h"
#include "Tables.h"

#include <optional>
#include <string>
#include <vector>

namespace hip::options::detail {

/// A generated key for the orchestrator (Keys.h): a C++ identifier made from
/// the name (`batch-ops` -> BatchOps, param `max` -> BatchOpsMax), unique.
struct KeyDecl {
  enum class Kind { Option, Param, Setting, Capability } kind;
  std::string identifier; ///< e.g. BatchOpsMax
  std::string name;       ///< option, setting or capability name
  std::string param;      ///< Param only
  ValueType type = ValueType::Bool;
  std::string help;
  std::string consumer; ///< Capability only
};

/// A broken table rule, at the declaration it was found in.
struct TableError {
  SourceRef where;
  std::string message;
};

struct BuiltTables {
  TableData data;
  std::vector<KeyDecl> keys;
};

/// Check every table rule and resolve each hardware target's `is` (a chip's
/// own entries over its family's; generic targets derived from their
/// members). Stops at the first broken rule.
std::optional<TableError> buildTables(const RawTables &raw, BuiltTables &out);

} // namespace hip::options::detail
