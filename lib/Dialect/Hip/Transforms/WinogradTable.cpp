/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- WinogradTable.cpp - Per-arch Winograd conv tables ------------------===//

#include "hip/Dialect/Hip/Transforms/WinogradTable.h"

#include <cmath>
#include <limits>

namespace mlir::hip {
namespace {

// gfx1151 (Ryzen AI Max+ 395). The rows, their version and how they were
// measured are in the file; lib/Runtime/Kernels/cmake/winograd_spec.cmake
// reads the same file to generate the specialized instances.
constexpr WinogradTableRow kGfx1151[] = {
#define WINOGRAD_TABLE_VERSION(V)
#define WINOGRAD_ROW(N, C, K, H, W, USE, CFG, SPEC)                            \
  {N, C, K, H, W, (USE) != 0, CFG, SPEC},
#include "WinogradTables/gfx1151.inc"
#undef WINOGRAD_ROW
#undef WINOGRAD_TABLE_VERSION
};

constexpr const char *kGfx1151Version =
#define WINOGRAD_TABLE_VERSION(V) #V
#define WINOGRAD_ROW(N, C, K, H, W, USE, CFG, SPEC)
#include "WinogradTables/gfx1151.inc"
#undef WINOGRAD_ROW
#undef WINOGRAD_TABLE_VERSION
    ;

// A fixed table for the LIT tests of the lookup.
constexpr WinogradTableRow kTest[] = {
#define WINOGRAD_TABLE_VERSION(V)
#define WINOGRAD_ROW(N, C, K, H, W, USE, CFG, SPEC)                            \
  {N, C, K, H, W, (USE) != 0, CFG, SPEC},
#include "WinogradTables/test.inc"
#undef WINOGRAD_ROW
#undef WINOGRAD_TABLE_VERSION
};

constexpr const char *kTestVersion =
#define WINOGRAD_TABLE_VERSION(V) #V
#define WINOGRAD_ROW(N, C, K, H, W, USE, CFG, SPEC)
#include "WinogradTables/test.inc"
#undef WINOGRAD_ROW
#undef WINOGRAD_TABLE_VERSION
    ;

double logRatio(int64_t a, int64_t b) {
  return std::fabs(std::log2(static_cast<double>(a) / static_cast<double>(b)));
}

} // namespace

bool decodeWinogradKernel(int64_t cfg, WinogradKernelDigits &out) {
  if (cfg < 10000 || cfg > 99999)
    return false;
  const int64_t nw = cfg / 10000, kw = cfg / 1000 % 10, sk = cfg / 100 % 10,
                fe = cfg / 10 % 10, ft = cfg % 10;
  // The template's constraints (winograd_conv_f23_wmma): SK divides NW, and
  // fold-at-end and SK > 1 both need KW == 1.
  if (nw < 1 || kw < 1 || sk < 1 || fe > 1 || ft > 1 || nw % sk != 0 ||
      (fe && kw != 1) || (sk > 1 && kw != 1))
    return false;
  out.waves = nw;
  out.outBlocks = kw;
  out.channelSplit = sk;
  out.foldAtEnd = fe != 0;
  out.fullTransform = ft != 0;
  return true;
}

llvm::ArrayRef<WinogradTableRow> winogradTable(llvm::StringRef name) {
  if (name == "gfx1151")
    return kGfx1151;
  if (name == "test")
    return kTest;
  return {};
}

llvm::StringRef winogradTableVersion(llvm::StringRef name) {
  if (name == "gfx1151")
    return kGfx1151Version;
  if (name == "test")
    return kTestVersion;
  return "";
}

WinogradTableDecision
lookupWinogradTable(llvm::ArrayRef<WinogradTableRow> table, int64_t n,
                    int64_t c, int64_t k, int64_t h, int64_t w,
                    bool specialize) {
  using Source = WinogradTableDecision::Source;
  WinogradTableDecision d;
  if (n <= 0 || c <= 0 || k <= 0 || h <= 0 || w <= 0)
    return d;
  constexpr double kMaxDistance = 1.0;
  double best = std::numeric_limits<double>::infinity();
  const WinogradTableRow *nearest = nullptr;
  bool anyYes = false, anyNo = false;
  for (const WinogradTableRow &row : table) {
    if (row.n == n && row.c == c && row.k == k && row.h == h && row.w == w) {
      if (specialize && row.spec != 0) {
        d.source = Source::Specialized;
        d.use = true;
        d.cfg = row.spec;
        d.specialized = true;
      } else {
        d.source = Source::Exact;
        d.use = row.use;
        d.cfg = row.cfg;
      }
      return d;
    }
    const double dist = logRatio(n, row.n) + logRatio(c, row.c) +
                        logRatio(k, row.k) + logRatio(h, row.h) +
                        logRatio(w, row.w);
    if (dist > kMaxDistance + 1e-9)
      continue;
    (row.use ? anyYes : anyNo) = true;
    if (dist < best - 1e-9) {
      best = dist;
      nearest = &row;
    }
  }
  // Rows in range that disagree say the verdict is not smooth here: the
  // shape rule decides.
  if (!nearest || (anyYes && anyNo))
    return d;
  d.source = Source::Nearest;
  d.use = anyYes;
  d.cfg = anyYes ? nearest->cfg : 0;
  return d;
}

} // namespace mlir::hip
