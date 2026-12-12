/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free check of the Winograd shape rule (pickWinogradInstance): the
// instance a conv takes, for one shape per branch and both sides of the
// eight-wave threshold, and the HIPDNN_EP_WINOGRAD_CONFIG parse. Every pick
// must be a compiled configuration (waves,fold_at_end,full_transform 4,1,0
// or 8,1,0).

#include "hip/Compiler/WinogradKernel.h"

#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <string>

namespace {

int g_failures = 0;

std::string text(const mlir::hip::WinogradConfig &c) {
  return llvm::formatv("{0},{1},{2}", c.waves, c.foldAtEnd ? 1 : 0,
                       c.fullTransform ? 1 : 0)
      .str();
}

void expectPick(int64_t n, int64_t c, int64_t h, int64_t w, int64_t k,
                const std::string &want) {
  const std::string got = text(mlir::hip::pickWinogradInstance(n, c, k, h, w));
  const std::string what =
      llvm::formatv("{0}x{1}x{2}x{3}->{4}: {5}", n, c, h, w, k, want).str();
  if (got == want) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << " (got " << got << ")\n";
  ++g_failures;
}

void expectParse(const std::string &input, bool ok) {
  mlir::hip::WinogradConfig config;
  const bool got =
      mlir::hip::parseWinogradConfig(input, config) && text(config) == input;
  const std::string what =
      llvm::formatv("parse \"{0}\": {1}", input, ok ? "ok" : "rejected").str();
  if (got == ok) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

} // namespace

int main() {
  // Four waves: small and medium work, including small C over a large image.
  expectPick(1, 64, 576, 672, 64, "4,1,0");
  expectPick(1, 640, 72, 84, 128, "4,1,0");
  expectPick(1, 80, 1024, 1024, 32, "4,1,0");
  expectPick(1, 216, 144, 88, 216, "4,1,0");
  // Both sides of the eight-wave threshold (N * C * K = 1.5M).
  expectPick(1, 1000, 32, 32, 1499, "4,1,0");
  expectPick(1, 1000, 32, 32, 1500, "8,1,0");
  // Eight waves with fold-at-end, never the raw filter (not instantiated):
  // large N * C * K at a large image, and large C * K at a small one.
  expectPick(16, 320, 90, 160, 320, "8,1,0");
  expectPick(16, 640, 90, 160, 320, "8,1,0");
  expectPick(1, 1280, 8, 8, 1280, "8,1,0");
  expectPick(4, 640, 16, 16, 640, "8,1,0");
  // The override takes the compiled form; no raw-filter configuration.
  expectParse("4,1,0", true);
  expectParse("8,1,0", true);
  expectParse("8,0,1", false);
  expectParse("4,1,1,1,0", false);
  expectParse("0,1,0", false);
  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "all checks passed\n";
  return 0;
}
