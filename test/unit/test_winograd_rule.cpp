/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free check of the Winograd shape rule (pickWinogradInstance): the
// instance a conv takes, for one shape per branch and both sides of the
// eight-wave threshold. Every pick must be a compiled configuration
// (waves,fold_at_end,full_transform 4,1,0 or 8,1,0). And the rule that keeps
// a conv on that instance in every layout (winogradFormKeepsInstance).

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
  const std::string got = text(mlir::hip::pickWinogradInstance(
      mlir::hip::findConvLayoutParams("gfx1151"), n, c, k, h, w));
  const std::string what =
      llvm::formatv("{0}x{1}x{2}x{3}->{4}: {5}", n, c, h, w, k, want).str();
  if (got == want) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << " (got " << got << ")\n";
  ++g_failures;
}

// Whether a layout or view form leaves the conv on its instance
// (winogradFormKeepsInstance).
void expectKeeps(int64_t n, int64_t c, int64_t k, bool want) {
  const bool got = mlir::hip::winogradFormKeepsInstance(
      mlir::hip::findConvLayoutParams("gfx1151"), n, c, k);
  const std::string what =
      llvm::formatv("form keeps the instance of {0}x{1}->{2}: {3}", n, c, k,
                    want)
          .str();
  if (got == want) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

void expect(bool ok, const std::string &what) {
  if (ok) {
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
  // The gfx120x set (gfx1200 and gfx1201) has the same threshold.
  const mlir::hip::ConvLayoutParams &gfx1201 =
      mlir::hip::findConvLayoutParams("gfx1201");
  expect(gfx1201.key == "gfx120x" &&
             text(mlir::hip::pickWinogradInstance(gfx1201, 1, 1000, 1499, 32,
                                                  32)) == "4,1,0" &&
             text(mlir::hip::pickWinogradInstance(gfx1201, 1, 1000, 1500, 32,
                                                  32)) == "8,1,0" &&
             !mlir::hip::winogradFormKeepsInstance(gfx1201, 12, 1000, 128) &&
             mlir::hip::winogradFormKeepsInstance(gfx1201, 12, 1008, 128),
         "gfx1201: eight waves from N * C * K = 1.5M, forms keep the instance");
  // Eight waves with fold-at-end, never the raw filter (not instantiated):
  // large N * C * K at a large image, and large C * K at a small one.
  expectPick(16, 320, 90, 160, 320, "8,1,0");
  expectPick(16, 640, 90, 160, 320, "8,1,0");
  expectPick(1, 1280, 8, 8, 1280, "8,1,0");
  expectPick(4, 640, 16, 16, 640, "8,1,0");
  // A layout or view form never changes the instance: the residual-class
  // instances are 4 waves for any C and 8 waves for C a multiple of 16, so
  // an 8-wave conv with another C keeps its channels-first form.
  expectKeeps(12, 1000, 128, false); // 8 waves, C % 16 == 8
  expectKeeps(12, 1008, 128, true);  // 8 waves, C % 16 == 0
  expectKeeps(1, 1000, 128, true);   // 4 waves, any C
  expectKeeps(1, 1000, 1499, true);  // below the eight-wave threshold
  expectKeeps(1, 1000, 1500, false); // at it
  expectKeeps(1, 1001, 8, true);     // 4 waves, an odd C
  using mlir::hip::hasResidualClassInstance;
  expect(hasResidualClassInstance(4, true, false, 1000), "4,1,0 any C");
  expect(hasResidualClassInstance(8, true, false, 1008), "8,1,0 C16");
  expect(!hasResidualClassInstance(8, true, false, 1000), "8,1,0 any C");
  expect(!hasResidualClassInstance(8, false, false, 1008), "no fold-at-end");
  expect(!hasResidualClassInstance(8, true, true, 1008), "raw filter store");
  expect(!hasResidualClassInstance(16, true, false, 1008), "16 waves");
  // The archs with instances (lib/Runtime/Kernels/CMakeLists.txt). Of the
  // gfx11 ones gfx1151 has its own parameter set (Winograd on by default)
  // and gfx117x takes the layout-only one (Winograd opt-in).
  using mlir::hip::findConvLayoutParams;
  using mlir::hip::winogradKernelSupportsArch;
  for (const char *arch : {"gfx1151", "gfx1170", "gfx1171", "gfx1172",
                           "gfx1200", "gfx1201", "gfx1250"})
    expect(winogradKernelSupportsArch(arch),
           std::string(arch) + " has the Winograd kernels");
  for (const char *arch :
       {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1152",
        "gfx1153", "gfx1154", "gfx1173", "gfx11-generic", "gfx11-7-generic",
        "gfx115x", "gfx117x", "gfx942", "gfx1030", "gfx11", ""})
    expect(!winogradKernelSupportsArch(arch),
           std::string("'") + arch + "' has no Winograd kernels");
  // The fp32 kernel needs no WMMA: also on the other gfx115x parts.
  using mlir::hip::winogradF32KernelSupportsArch;
  for (const char *arch :
       {"gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1170", "gfx1171",
        "gfx1172", "gfx1200", "gfx1201"})
    expect(winogradF32KernelSupportsArch(arch) &&
               findConvLayoutParams(arch).gateF32,
           std::string(arch) + " has the fp32 Winograd kernel and a gate");
  for (const char *arch :
       {"gfx1100", "gfx1103", "gfx1154", "gfx1173", "gfx11-generic", "gfx1202",
        "gfx1250", "gfx942", "gfx1030", ""})
    expect(!winogradF32KernelSupportsArch(arch),
           std::string("'") + arch + "' has no fp32 Winograd kernel");
  for (const char *arch : {"gfx1170", "gfx1171", "gfx1172"}) {
    const mlir::hip::ConvLayoutParams &params = findConvLayoutParams(arch);
    expect(params.artifactKey() == "layout-only" && !params.winogradDefaultOn &&
               params.layoutDefaultOn,
           std::string(arch) + ": the layout-only set, Winograd opt-in");
  }
  // gfx1150, gfx1152 and gfx1153: the layout on by default, Winograd off
  // (no instances: they spill on the smaller register file).
  for (const char *arch : {"gfx1150", "gfx1152", "gfx1153"}) {
    const mlir::hip::ConvLayoutParams &params = findConvLayoutParams(arch);
    expect(params.artifactKey() == "layout-only" && !params.winogradDefaultOn &&
               params.layoutDefaultOn,
           std::string(arch) + ": the layout-only set, Winograd off");
  }
  for (const char *arch : {"gfx1100", "gfx1101", "gfx1102", "gfx1103"}) {
    const mlir::hip::ConvLayoutParams &params = findConvLayoutParams(arch);
    expect(params.key == "none" && !params.winogradDefaultOn &&
               !params.layoutDefaultOn,
           std::string(arch) + ": no parameter set, Winograd off by default");
  }
  expect(findConvLayoutParams("gfx1151").winogradDefaultOn,
         "gfx1151: Winograd on by default");
  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "all checks passed\n";
  return 0;
}
