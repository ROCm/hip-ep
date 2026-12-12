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
#include "hip/artifact_abi.h"

#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/Support/FormatVariadic.h>
#include <mlir/IR/BuiltinAttributes.h>

#include <string>

namespace mlir::hip {

bool winogradKernelSupportsArch(llvm::StringRef arch) {
  return arch == "gfx1151" || arch.starts_with("gfx12");
}

WinogradConfig pickWinogradInstance(int64_t n, int64_t c, int64_t k, int64_t h,
                                    int64_t w) {
  // From per-shape timings of the compiled instances on gfx1151 over the
  // shapes that the gate admits: four waves with fold-at-end and the T store
  // win on nearly every shape, including small C over a large image. Eight
  // waves with fold-at-end win when the work per output tile times the tile
  // count is large (N * C * K about 1.5M and up). The raw filter store
  // (8 waves, full transform) lost to fold-at-end on every timed gfx1151
  // shape, so it is not instantiated; the kernel keeps its code path, and it
  // can be instantiated again if gfx12 timings show it winning. Every
  // configuration returned here must be one of the instances compiled in
  // lib/Runtime/Kernels/hip/winograd/winograd_conv_nw<waves>.hip.
  (void)h;
  (void)w;
  WinogradConfig config;
  constexpr int64_t kEightWaveWork = 1500000;
  if (n * c * k >= kEightWaveWork)
    config.waves = 8;
  return config;
}

bool parseWinogradConfig(llvm::StringRef text, WinogradConfig &config) {
  llvm::SmallVector<llvm::StringRef, 3> parts;
  text.trim().split(parts, ',');
  if (parts.size() != 3)
    return false;
  int64_t v[3];
  for (size_t i = 0; i < 3; ++i)
    if (parts[i].trim().getAsInteger(10, v[i]) || v[i] < 0)
      return false;
  if (v[0] < 1 || v[1] > 1 || v[2] != 0)
    return false;
  config.waves = v[0];
  config.foldAtEnd = v[1] != 0;
  config.fullTransform = false;
  return true;
}

namespace {

// Whether `c` has a residual instance for `channels` input channels:
// 4,1,0 for any C, 8,1,0 for C a multiple of 16 (the residual shape class is
// WinogradConvOp::isResidualClass).
bool hasResidualInstance(const WinogradConfig &c, int64_t channels) {
  if (!c.foldAtEnd || c.fullTransform)
    return false;
  return c.waves == 4 || (c.waves == 8 && channels % 16 == 0);
}

// A residual conv's configuration: `c` when it has a residual instance, else
// 4,1,0, the one the runtime falls back to for the T store.
WinogradConfig residualConfig(const WinogradConfig &c, int64_t channels) {
  return hasResidualInstance(c, channels) ? c : WinogradConfig{};
}

} // namespace

LogicalResult assignWinogradConfigs(ModuleOp module, llvm::raw_ostream *log,
                                    const WinogradAssignOptions &options) {
  MLIRContext *ctx = module.getContext();
  Type i64 = IntegerType::get(ctx, 64);
  const WinogradConfig *forced = options.forced;
  llvm::StringSet<> logged;
  module.walk([&](WinogradConvOp op) {
    auto x = cast<ShapedType>(op.getInput().getType()).getShape();
    const int64_t k = cast<ShapedType>(op.getWeights().getType()).getDimSize(0);
    // A configuration already on the op (waves != 0) stays; the rest take
    // the rule's.
    WinogradConfig config;
    if (forced) {
      config = *forced;
    } else if (op.getWaves() != 0) {
      config.waves = op.getWaves();
      config.foldAtEnd = op.getFoldAtEnd();
      config.fullTransform = op.getFullTransform();
    } else {
      config = pickWinogradInstance(x[0], x[1], k, x[2], x[3]);
    }
    // A residual conv runs a residual instance (also under a forced
    // configuration).
    if (op.getResidual())
      config = residualConfig(config, x[1]);
    op.setShapeClassAttr(BoolAttr::get(ctx, options.shapeClass));
    op.setWavesAttr(IntegerAttr::get(i64, config.waves));
    op.setFoldAtEndAttr(BoolAttr::get(ctx, config.foldAtEnd));
    op.setFullTransformAttr(BoolAttr::get(ctx, config.fullTransform));
    op.setInputGuardBytesAttr(
        IntegerAttr::get(i64, hipdnn::abi::kWinogradInputGuardBytes));
    if (!log)
      return;
    std::string line = llvm::formatv(
        "[winograd] config {0}x{1}x{2}x{3}->{4} {5} {6} {7:f2}: nw={8} "
        "fe={9} ft={10} cls={11}",
        x[0], x[1], x[2], x[3], k, op.getBias() ? "true" : "false",
        op.getActivation(), op.getAlpha().convertToDouble(), config.waves,
        config.foldAtEnd ? 1 : 0, config.fullTransform ? 1 : 0,
        options.shapeClass ? 1 : 0);
    if (logged.insert(line).second)
      *log << line << "\n";
  });
  return success();
}

} // namespace mlir::hip
