/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- WinogradTable.h - Per-arch Winograd conv tables ----------*- C++ -*-===//
//
// Which NCHW fp16 3x3 convs run as Winograd F(2x2, 3x3) kernels on an arch,
// and with which kernel, from measured data rather than a rule. Each row is
// one conv shape ([N, C, H, W] -> [N, K, H, W]) with its verdict, the best
// runtime-shape kernel instance, and optionally the configuration of a
// kernel instance compiled for exactly that shape (lib/Runtime/Kernels/hip/
// winograd, generated from the same rows). See docs/design/winograd-conv.md.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/StringRef.h>

#include <cstdint>

namespace mlir::hip {

/// A kernel configuration as the digits "nw kw sk fe ft" of one decimal
/// number (41110 = 4 waves, 1 output block, no channel split, fold at end,
/// T store); 0 = none.
struct WinogradKernelDigits {
  int64_t waves = 0, outBlocks = 1, channelSplit = 1;
  bool foldAtEnd = false, fullTransform = false;
};

/// Decode `cfg`; false when it is 0 or not a valid configuration.
bool decodeWinogradKernel(int64_t cfg, WinogradKernelDigits &out);

struct WinogradTableRow {
  int64_t n, c, k, h, w;
  /// The best runtime-shape instance beats the direct conv.
  bool use;
  /// That instance (digits), 0 = the shape rule's choice.
  int64_t cfg;
  /// The configuration of the instance compiled for exactly this shape, 0 =
  /// none. Only set where that instance beats the direct conv.
  int64_t spec;
};

/// The built-in table for `name` (a concrete arch such as "gfx1151"); empty
/// when there is none.
llvm::ArrayRef<WinogradTableRow> winogradTable(llvm::StringRef name);

/// The version tag of that table, part of the artifact target; "" when there
/// is no table.
llvm::StringRef winogradTableVersion(llvm::StringRef name);

/// What a table says about one conv.
struct WinogradTableDecision {
  enum class Source { None, Specialized, Exact, Nearest };
  Source source = Source::None; // None: no row in range, use the shape rule
  bool use = false;
  int64_t cfg = 0;
  bool specialized = false;
};

/// Look `table` up for an NCHW conv [n, c, h, w] -> [n, k, h, w]: an exact
/// row with a specialized instance (when `specialize`), else the exact row,
/// else the rows whose distance (the sum of |log2| ratios of N, C, K, H and
/// W) is at most 1 when they all agree (the nearest one's CFG). Source::None
/// (the shape rule decides) when no row is in range or they disagree.
WinogradTableDecision
lookupWinogradTable(llvm::ArrayRef<WinogradTableRow> table, int64_t n,
                    int64_t c, int64_t k, int64_t h, int64_t w,
                    bool specialize);

} // namespace mlir::hip
