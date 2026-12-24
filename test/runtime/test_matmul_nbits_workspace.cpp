/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/matmul_nbits_workspace.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <utility>

using namespace hipdnn_ep::nbits;

static void require(bool value, const char *message) {
  if (!value) {
    std::fprintf(stderr, "%s\n", message);
    std::abort();
  }
}

int main() {
  const auto quantized = quantizedRows(3, 96, 32);
  require(quantized.scales == 320 && quantized.bytes == 356,
          "scales follow the 64-byte-aligned quantized rows");
  require(required(Buffer::QuantizedRows, 256, 96, 32, 2, 3) == quantized.bytes,
          "query admits the largest DP4A decode shape");
  require(required(Buffer::QuantizedRows, 3, 33, 32, 2, 3) == 0,
          "DP4A is unavailable for unaligned input");
  require(gate(UINT64_MAX, 2, 2).bytes == UINT64_MAX &&
              quantizedRows(UINT64_MAX, 32, 32).bytes == UINT64_MAX,
          "reject shapes whose required bytes overflow");

  constexpr size_t kMiB = 1u << 20;
  constexpr size_t kScratchAndExperts = 384 * kMiB;
  constexpr size_t kSlot = 16 * kMiB;
  for (auto [rows, slots] : {std::pair{2048, 22}, {4096, 20}, {6144, 18}}) {
    const auto runtimeLayout = gate(rows, 8192, 2);
    const size_t planned = required(Buffer::Gate, rows, 8192, 1, 2, 7);
    require(planned == runtimeLayout.bytes &&
                (kScratchAndExperts - planned) / kSlot == slots,
            "changing the gate layout moves the expert admission boundary");
  }

  // Native scratch uses discrete caller-owned ranges and stays inside the
  // announced capacity. Failed requests leave the previous ranges intact.
  std::array<unsigned char, 385> guarded{};
  guarded.fill(0xa5);
  LaunchWorkspace workspace{guarded.data() + 1, 383};
  const int a = 0, b = 0, c = 0;
  auto *left = static_cast<unsigned char *>(workspace.take(&a, 121));
  auto *right = static_cast<unsigned char *>(workspace.take(&b, 255));
  require(left == guarded.data() + 1 && right == left + 128,
          "allocate independent aligned scratch ranges");
  require(workspace.take(&b, 200) == right && !workspace.take(&b, 256) &&
              !workspace.take(&c, 1),
          "bounded scratch refuses runs beyond the planned extent");
  std::fill(left, left + 121, 0);
  std::fill(right, right + 255, 0);
  require(guarded.front() == 0xa5 && guarded.back() == 0xa5 &&
              left[121] == 0xa5,
          "scratch guard bytes and alignment padding survive");
}
