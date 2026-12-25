/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "PackedSchedules.h"

using namespace llvm;

namespace mlir::hip::loom {
namespace {

// Template names and signatures as Schedules/generator/schedule_library.py
// emits them.
constexpr ScheduleFamily kRows{"rows", "@hip.packed.f16.row_preference", "%m",
                               "i1, i1, index"};
constexpr ScheduleFamily kMatrixChoice{
    "matrix_choice", "@hip.packed.f16.matrix_choice", "%m", "index, index"};
constexpr ScheduleFamily kMatrixTile{"matrix_tile",
                                     "@hip.packed.f16.matrix_tile", "%slot",
                                     "index, index, index"};
constexpr ScheduleFamily kChoice{"choice", "@hip.packed.f32.choice", "%m",
                                 "index"};
constexpr ScheduleFamily kHasLayout{"has_layout", "@hip.packed.f32.has_layout",
                                    "%layout", "i1"};
// The F32 families restricted to a group's forwarded ranges
// (schedule_library.py emits them only for groups with unforwarded ranges).
constexpr ScheduleFamily kForwardChoice{
    "forward_choice", "@hip.packed.f32.choice", "%m", "index"};
constexpr ScheduleFamily kForwardHasLayout{
    "forward_has_layout", "@hip.packed.f32.has_layout", "%layout", "i1"};

} // namespace

StringRef packedSchedulePolicy(StringRef storage) {
  return storage == "f16" ? "packed_matmul.f16_f32_f16.tree"
                          : "packed_matmul.f32_io.f16_operands.accum_f32.tree";
}

SmallVector<ScheduleFamily> packedScheduleFamilies(StringRef storage,
                                                   const ScheduleGroup &group) {
  if (storage == "f32" && !group.forwardsEveryRange)
    return {kForwardChoice, kForwardHasLayout};
  if (storage == "f32")
    return {kChoice, kHasLayout};
  bool rows = false, matrix = false, tiles = false;
  for (const json::Object *config : group.configs) {
    rows |= config->get("columns_per_wave") != nullptr;
    if (const json::Object *tile = config->getObject("matrix")) {
      matrix = true;
      tiles |= !tile->empty();
    }
  }
  SmallVector<ScheduleFamily> families;
  if (rows)
    families.push_back(kRows);
  if (matrix)
    families.push_back(kMatrixChoice);
  if (tiles)
    families.push_back(kMatrixTile);
  return families;
}

namespace {

/// Why an FP16 config cannot run at group extents (|n|, |k|); null if it can.
const char *f16ConfigRefusal(const json::Object &config, int64_t k) {
  if (config.size() != 1)
    return "expected one FP16 preference";
  if (const json::Value *columns = config.get("columns_per_wave"))
    return columns->getAsInteger() == 1 ? nullptr : "only one column per wave";
  const json::Object *tile = config.getObject("matrix");
  if (!tile)
    return "unknown FP16 preference";
  if (tile->empty())
    return nullptr;
  std::optional<int64_t> m = tile->getInteger("tile_m");
  std::optional<int64_t> n = tile->getInteger("tile_n");
  std::optional<int64_t> stage = tile->getInteger("stage_k");
  if (tile->size() != 3 || !m || !n || !stage)
    return "invalid FP16 matrix tile";
  // The 128x64 K32 tile and the 128/256x128 K32/K64 wide tiles.
  const bool rectangle = *m == 128 && *n == 64 && *stage == 32;
  const bool wide =
      (*m == 128 || *m == 256) && *n == 128 && (*stage == 32 || *stage == 64);
  if (!rectangle && !wide)
    return "unsupported FP16 matrix tile";
  return k % *stage == 0 ? nullptr : "incomplete FP16 matrix K stage";
}

/// Why an F32 config cannot run an encoding with |blockElements|-element
/// blocks at group extents (|n|, |k|); null if it can.
const char *f32ConfigRefusal(const json::Object &config, int64_t blockElements,
                             int64_t n, int64_t k) {
  std::optional<StringRef> layout = config.getString("layout");
  if (config.size() != 1 || !layout)
    return "expected one F32 output layout";
  if (*layout == "row")
    return nullptr;
  if (*layout == "block_pair") {
    // Two four-element packets per participating lane: four lanes per
    // 32-element block, eight per larger block.
    const int64_t lanes = blockElements == 32 ? 4 : 8;
    return blockElements % (2 * 4 * lanes) == 0
               ? nullptr
               : "paired F32 rows need complete decoder packets";
  }
  if (*layout == "square32")
    return nullptr;
  if (*layout == "square64")
    return n >= 64 ? nullptr : "the 64-row square tile needs N >= 64";
  if (*layout == "rectangle128x64")
    return k % 32 == 0 ? nullptr : "incomplete F32 matrix K stage";
  if (*layout == "wide128x128")
    return k % 64 == 0 ? nullptr : "incomplete F32 matrix K stage";
  return "unknown F32 output layout";
}

} // namespace

Error checkScheduleTable(const json::Value &table, StringRef storage,
                         int64_t blockElements) {
  const json::Object *root = table.getAsObject();
  const json::Object *policies = root ? root->getObject("policies") : nullptr;
  const json::Object *profile =
      policies ? policies->getObject(packedSchedulePolicy(storage)) : nullptr;
  const json::Array *configs = profile ? profile->getArray("configs") : nullptr;
  const json::Array *groups = profile ? profile->getArray("groups") : nullptr;
  if (!configs || !groups)
    return createStringError("malformed schedule table");
  for (const json::Value &value : *groups) {
    const json::Object *group = value.getAsObject();
    std::optional<int64_t> n = group ? group->getInteger("n") : std::nullopt;
    std::optional<int64_t> k = group ? group->getInteger("k") : std::nullopt;
    const json::Array *ranges = group ? group->getArray("ranges") : nullptr;
    if (!n || !k || !ranges)
      return createStringError("malformed schedule group");
    for (const json::Value &range : *ranges) {
      const json::Array *entry = range.getAsArray();
      std::optional<int64_t> index = entry && entry->size() >= 3
                                         ? (*entry)[2].getAsInteger()
                                         : std::nullopt;
      const json::Object *config =
          index && *index >= 0 && size_t(*index) < configs->size()
              ? (*configs)[*index].getAsObject()
              : nullptr;
      if (!config)
        return createStringError("malformed schedule range");
      const char *refusal =
          storage == "f16" ? f16ConfigRefusal(*config, *k)
                           : f32ConfigRefusal(*config, blockElements, *n, *k);
      if (refusal)
        return createStringError(
            "schedule table entry for N=%lld, K=%lld cannot run %lld-element "
            "blocks: %s",
            static_cast<long long>(*n), static_cast<long long>(*k),
            static_cast<long long>(blockElements), refusal);
    }
  }
  return Error::success();
}

} // namespace mlir::hip::loom
