/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- WinogradKernel.cpp - Configure hip.winograd_conv kernels -----------===//
//
// The Winograd conv kernels are compiled ahead of time into
// custom_kernels_<arch> (lib/Runtime/Kernels/hip/winograd), with the shape as
// kernel arguments (runtime-shape and shape-class instances). While a model
// compiles, each hip.winograd_conv only gets its configuration (which
// compiled instance runs it, by the shape rule) and its input guard.
//
//===----------------------------------------------------------------------===//

#include "hip/Compiler/WinogradKernel.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/WinogradOpConfig.h"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/Support/FormatVariadic.h>
#include <mlir/IR/BuiltinAttributes.h>

#include <string>

namespace mlir::hip {

bool winogradKernelSupportsArch(llvm::StringRef arch) {
  // The gfx11 archs whose slices have the instances
  // (lib/Runtime/Kernels/CMakeLists.txt): gfx1151 with the gfx11 WMMA format,
  // gfx117x with the gfx12 one (Winograd opt-in there: the layout-only
  // parameter set, ConvLayoutParams.cpp).
  static constexpr llvm::StringLiteral kGfx11[] = {"gfx1151", "gfx1170",
                                                   "gfx1171", "gfx1172"};
  return llvm::is_contained(kGfx11, arch) || arch.starts_with("gfx12");
}

WinogradConfig pickWinogradInstance(const ConvLayoutParams &params, int64_t n,
                                    int64_t c, int64_t k, int64_t h,
                                    int64_t w) {
  // From per-shape timings of the compiled instances on gfx1151 over the
  // shapes that the gate admits: four waves with fold-at-end and the T store
  // win on nearly every shape, including small C over a large image. Eight
  // waves with fold-at-end win when the work per output tile times the tile
  // count is large (N * C * K from the arch's eightWaveWork up). The raw
  // filter store
  // (8 waves, full transform) lost to fold-at-end on every timed gfx1151
  // shape, so it is not instantiated; the kernel keeps its code path, and it
  // can be instantiated again if gfx12 timings show it winning. Every
  // configuration returned here must be one of the instances compiled in
  // lib/Runtime/Kernels/hip/winograd/winograd_conv_nw<waves>.hip.
  (void)h;
  (void)w;
  return selectWinogradConfig(n, c, k, params.eightWaveWork);
}

void assignWinogradConfigs(ModuleOp module, const ConvLayoutParams &params,
                           bool oddClass, llvm::raw_ostream *log) {
  llvm::StringSet<> logged;
  unsigned convs = 0, inputNhwc = 0, outputNhwc = 0, inputView = 0;
  module.walk([&](WinogradConvOp op) {
    ++convs;
    inputNhwc += op.getInputNhwc() ? 1 : 0;
    outputNhwc += op.getOutputNhwc() ? 1 : 0;
    inputView += op.getInputView() != "none" ? 1 : 0;
    configureWinogradOp(op, params.eightWaveWork, oddClass, log, logged);
  });
  if (log && convs)
    *log << llvm::formatv("[winograd] layout: {0} convs, {1} input_nhwc, {2} "
                          "output_nhwc, {3} input_view\n",
                          convs, inputNhwc, outputNhwc, inputView);
}

} // namespace mlir::hip
