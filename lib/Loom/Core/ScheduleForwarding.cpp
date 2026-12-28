/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "ScheduleForwarding.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <tuple>

using namespace llvm;

namespace mlir::hip::loom {
namespace {

void forward(raw_ostream &os, StringRef tag, const ScheduleFamily &family,
             int64_t n, int64_t k, const ScheduleGroup &group) {
  const std::string function =
      formatv("@hip_{0}_group_{1}_{2}_{3}", tag, family.name, group.n, group.k)
          .str();
  const std::string arguments =
      formatv("(%format: index, %n: index, %k: index, {0}: index)",
              family.argument)
          .str();
  SmallVector<StringRef> types;
  family.results.split(types, ", ");
  SmallVector<std::string> outputs;
  for (size_t i = 0; i < types.size(); ++i)
    outputs.push_back("%r" + std::to_string(i));
  const std::string results = join(outputs, ", ");
  os << "func.decl pure " << function << arguments << " -> (" << family.results
     << ")\n";
  os << "template.decl " << family.templateName << arguments << " -> ("
     << family.results << ")\n";
  os << "template.def<" << family.templateName << "> priority(3) @hip_" << tag
     << "_nearest_" << family.name << arguments << " -> (" << family.results
     << ")\n";
  os << "    where [eq(%n, " << n << "), eq(%k, " << k << ")] {\n";
  os << "  " << results << " = func.call pure " << function
     << "(%format, %n, %k, " << family.argument
     << ") : (index, index, index, index) -> (" << family.results << ")\n";
  os << "  template.return " << results << " : " << family.results << "\n}\n";
}

} // namespace

Expected<std::optional<ScheduleGroup>>
nearestScheduleGroup(const json::Value &table, StringRef policy, int64_t n,
                     int64_t k) {
  const json::Object *root = table.getAsObject();
  const json::Object *policies = root ? root->getObject("policies") : nullptr;
  const json::Object *profile =
      policies ? policies->getObject(policy) : nullptr;
  const json::Array *configs = profile ? profile->getArray("configs") : nullptr;
  const json::Array *groups = profile ? profile->getArray("groups") : nullptr;
  if (!configs || !groups)
    return createStringError("malformed schedule table");

  std::optional<ScheduleGroup> best;
  double bestDistance = 0;
  for (const json::Value &value : *groups) {
    const json::Object *group = value.getAsObject();
    if (!group)
      return createStringError("malformed schedule group");
    std::optional<int64_t> gn = group->getInteger("n");
    std::optional<int64_t> gk = group->getInteger("k");
    const json::Array *ranges = group->getArray("ranges");
    if (!gn || !gk || !ranges || *gn <= 0 || *gk <= 0)
      return createStringError("malformed schedule group");
    if (*gn == n && *gk == k)
      return std::nullopt;
    ScheduleGroup candidate{*gn, *gk, {}};
    for (const json::Value &range : *ranges) {
      const json::Array *entry = range.getAsArray();
      const bool marked = entry && entry->size() == 4;
      std::optional<int64_t> index = entry && (entry->size() == 3 || marked)
                                         ? (*entry)[2].getAsInteger()
                                         : std::nullopt;
      // A fourth element may only be 0: the range is not forwarded.
      if (marked && (*entry)[3].getAsInteger() != 0)
        return createStringError("malformed schedule range");
      candidate.forwardsEveryRange &= !marked;
      const json::Object *config =
          index && *index >= 0 && size_t(*index) < configs->size()
              ? (*configs)[*index].getAsObject()
              : nullptr;
      if (!config)
        return createStringError("malformed schedule range");
      candidate.configs.push_back(config);
    }
    // The same arithmetic as schedule_interpolate.py's _nearest_distance.
    // Rounded to 1e-9 so an exact tie goes to the smaller (N, K) whatever
    // the floating-point rounding (schedule_interpolate.py's _rounded).
    const double distance =
        std::floor(std::hypot(std::log(double(n) / double(*gn)),
                              std::log(double(k) / double(*gk))) *
                       1e9 +
                   0.5);
    if (!best || std::tie(distance, candidate.n, candidate.k) <
                     std::tie(bestDistance, best->n, best->k)) {
      best = std::move(candidate);
      bestDistance = distance;
    }
  }
  return best;
}

std::string scheduleForwarding(StringRef tag, int64_t n, int64_t k,
                               const ScheduleGroup &group,
                               ArrayRef<ScheduleFamily> families) {
  std::string text;
  raw_string_ostream os(text);
  os << "// Schedules for " << tag << " N=" << n << " K=" << k
     << " from the nearest measured shape N=" << group.n << " K=" << group.k
     << " (ScheduleForwarding.h).\n";
  for (const ScheduleFamily &family : families)
    forward(os, tag, family, n, k, group);
  return text;
}

} // namespace mlir::hip::loom
