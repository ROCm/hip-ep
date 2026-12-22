/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Prints the group nearestScheduleGroup() picks for each "N K" line on stdin:
// "N K listed-or-none" or "N K -> N' K'", followed by " partial" when that
// group marks some ranges not forwarded and the forwarded schedule calls its
// forward_choice function. Compared with
// Schedules/generator/schedule_interpolate.py by loom_schedule_forwarding.py.
// Usage: test-loom-schedule-forwarding <table.json> <storage>

#include "PackedSchedules.h"
#include "ScheduleForwarding.h"

#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <iostream>

namespace {

/// checkScheduleTable refuses entries no encoding's kernel can run.
bool checkRefusals() {
  struct Case {
    const char *storage, *config;
    int64_t n, k;
  };
  const Case refused[] = {
      {"f16", R"({"columns_per_wave":2})", 4096, 4096},
      {"f16", R"({"square_codebook":"workgroup"})", 4096, 4096},
      {"f16", R"({"matrix":{"tile_m":64,"tile_n":64,"stage_k":32}})", 4096,
       4096},
      {"f16", R"({"matrix":{"tile_m":128,"tile_n":128,"stage_k":64}})", 4096,
       4128},
      {"f32", R"({"layout":"column"})", 4096, 4096},
      {"f32", R"({"layout":"square64"})", 32, 4096},
      {"f32", R"({"layout":"wide128x128"})", 4096, 4128},
  };
  for (const Case &c : refused) {
    const std::string policy =
        mlir::hip::loom::packedSchedulePolicy(c.storage).str();
    const std::string text =
        R"({"policies":{")" + policy + R"(":{"configs":[)" + c.config +
        R"(],"groups":[{"n":)" + std::to_string(c.n) + R"(,"k":)" +
        std::to_string(c.k) + R"(,"ranges":[[1,1,0]]}]}}})";
    auto table = llvm::json::parse(text);
    if (!table) {
      llvm::errs() << llvm::toString(table.takeError()) << "\n";
      return false;
    }
    if (auto err =
            mlir::hip::loom::checkScheduleTable(*table, c.storage, 256)) {
      llvm::consumeError(std::move(err));
      continue;
    }
    llvm::errs() << "accepted " << c.storage << " " << c.config << "\n";
    return false;
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto buffer = llvm::MemoryBuffer::getFile(argv[1]);
  if (!buffer)
    return 2;
  auto table = llvm::json::parse((*buffer)->getBuffer());
  if (!table) {
    llvm::errs() << llvm::toString(table.takeError()) << "\n";
    return 2;
  }
  if (!checkRefusals())
    return 1;
  // The table's every entry runs every block size the decoders use.
  for (int64_t elements : {32, 64, 128, 256})
    if (auto err =
            mlir::hip::loom::checkScheduleTable(*table, argv[2], elements)) {
      llvm::errs() << llvm::toString(std::move(err)) << "\n";
      return 1;
    }
  int64_t n, k;
  while (std::cin >> n >> k) {
    auto group = mlir::hip::loom::nearestScheduleGroup(
        *table, mlir::hip::loom::packedSchedulePolicy(argv[2]), n, k);
    if (!group) {
      llvm::errs() << llvm::toString(group.takeError()) << "\n";
      return 1;
    }
    llvm::outs() << n << " " << k;
    if (!*group) {
      llvm::outs() << " listed-or-none\n";
      continue;
    }
    llvm::outs() << " -> " << (*group)->n << " " << (*group)->k;
    const std::string text = mlir::hip::loom::scheduleForwarding(
        argv[2], n, k, **group,
        mlir::hip::loom::packedScheduleFamilies(argv[2], **group));
    if (!(*group)->forwardsEveryRange &&
        text.find("_group_forward_choice_") != std::string::npos)
      llvm::outs() << " partial";
    llvm::outs() << "\n";
  }
  return 0;
}
