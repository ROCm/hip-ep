/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Schedules for shapes a processor's table does not list, for any operator.
// An operator's schedule table holds, per policy, groups keyed by (N, K); the
// preference libraries generated from it give each group one function per
// schedule family. A shape without a group uses the nearest group's
// functions: nearest in (log N, log K), ties to the smaller (N, K), the rule
// packed matmul's schedule_interpolate.py selected and froze ("nearest"). The
// functions read the actual N and K, so legality still holds for the shape.
// The operator supplies the policy and its families. Packed matmul's are in
// Ops/MatmulPacked/Compiler/PackedSchedules.h; its table generator is in
// Ops/MatmulPacked/Schedules/generator.

#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir::hip::loom {

/// A listed group and the configs its ranges use.
struct ScheduleGroup {
  int64_t n = 0, k = 0;
  std::vector<const llvm::json::Object *> configs;
  /// False when some range is marked [m_lo, m_hi, config, 0]: it serves only
  /// this group (schedule_generate.py --forward-margin), and the operator
  /// forwards to functions that hold only the group's other ranges.
  bool forwardsEveryRange = true;
};

/// One provider family of an operator's schedule library: the generated
/// function's name part, the template it provides, the template's fourth
/// argument, and its results.
struct ScheduleFamily {
  llvm::StringRef name, templateName, argument, results;
};

/// The group of |policy| to forward (N, K) to, or nullopt when the table lists
/// the shape itself or has no group for that policy.
llvm::Expected<std::optional<ScheduleGroup>>
nearestScheduleGroup(const llvm::json::Value &table, llvm::StringRef policy,
                     int64_t n, int64_t k);

/// A Loom library whose providers for (N, K) call |group|'s functions in each
/// of |families|. |tag| prefixes the generated function names.
std::string scheduleForwarding(llvm::StringRef tag, int64_t n, int64_t k,
                               const ScheduleGroup &group,
                               llvm::ArrayRef<ScheduleFamily> families);

} // namespace mlir::hip::loom
