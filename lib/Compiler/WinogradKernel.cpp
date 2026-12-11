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
  // count is large (N * C * K about 1.5M and up: at 1.64M they win by 3.6 % in
  // a model). The raw filter store (8,1,1,0,1) lost to fold-at-end on every
  // timed shape of that range, so the rule does not pick it. Every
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
  llvm::SmallVector<llvm::StringRef, 5> parts;
  text.trim().split(parts, ',');
  if (parts.size() != 5)
    return false;
  int64_t v[5];
  for (size_t i = 0; i < 5; ++i)
    if (parts[i].trim().getAsInteger(10, v[i]) || v[i] < 0)
      return false;
  if (v[0] < 1 || v[1] < 1 || v[2] < 1 || v[3] > 1 || v[4] > 1)
    return false;
  config.waves = v[0];
  config.outBlocks = v[1];
  config.channelSplit = v[2];
  config.foldAtEnd = v[3] != 0;
  config.fullTransform = v[4] != 0;
  return true;
}

namespace {

WinogradConfig makeConfig(int64_t waves, int64_t outBlocks, bool foldAtEnd,
                          bool fullTransform) {
  WinogradConfig c;
  c.waves = waves;
  c.outBlocks = outBlocks;
  c.foldAtEnd = foldAtEnd;
  c.fullTransform = fullTransform;
  return c;
}

// The configurations with a residual instance for `channels` input
// channels: 4,1,1,1,0, and 8,1,1,0,1 and 8,1,1,1,0 when C % 16 == 0.
bool hasResidualInstance(const WinogradConfig &c, int64_t channels) {
  if (c.outBlocks != 1 || c.channelSplit != 1)
    return false;
  if (c.waves == 4)
    return c.foldAtEnd && !c.fullTransform;
  return channels % 16 == 0 && c.waves == 8 && c.foldAtEnd != c.fullTransform;
}

// A residual conv's configuration: `c` when it has a residual instance, else
// the one the runtime falls back to for its filter store (4,1,1,1,0 when C
// is not a multiple of 16).
WinogradConfig residualConfig(const WinogradConfig &c, int64_t channels) {
  if (hasResidualInstance(c, channels))
    return c;
  return c.fullTransform && channels % 16 == 0 ? makeConfig(8, 1, false, true)
                                               : makeConfig(4, 1, true, false);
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
      config.outBlocks = op.getOutBlocks();
      config.channelSplit = op.getChannelSplit();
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
    op.setOutBlocksAttr(IntegerAttr::get(i64, config.outBlocks));
    op.setChannelSplitAttr(IntegerAttr::get(i64, config.channelSplit));
    op.setFoldAtEndAttr(BoolAttr::get(ctx, config.foldAtEnd));
    op.setFullTransformAttr(BoolAttr::get(ctx, config.fullTransform));
    op.setInputGuardBytesAttr(IntegerAttr::get(i64, kWinogradInputGuardBytes));
    if (!log)
      return;
    std::string line = llvm::formatv(
        "[winograd] config {0}x{1}x{2}x{3}->{4} {5} {6} {7:f2}: nw={8} "
        "kw={9} sk={10} fe={11} ft={12} cls={13}",
        x[0], x[1], x[2], x[3], k, op.getBias() ? "true" : "false",
        op.getActivation(), op.getAlpha().convertToDouble(), config.waves,
        config.outBlocks, config.channelSplit, config.foldAtEnd ? 1 : 0,
        config.fullTransform ? 1 : 0, options.shapeClass ? 1 : 0);
    if (logged.insert(line).second)
      *log << line << "\n";
  });
  return success();
}

} // namespace mlir::hip
