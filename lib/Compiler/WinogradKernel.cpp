/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- WinogradKernel.cpp - Configure hip.winograd_conv kernels -----------===//
//
// The Winograd conv kernels are compiled ahead of time into
// custom_kernels_<arch> (lib/Runtime/Kernels/hip/winograd), with the shape as
// kernel arguments, plus instances specialized to the hot shapes of an arch's
// Winograd table. While a model compiles, each hip.winograd_conv only gets
// its configuration (which compiled instance runs it) and its input guard.
// Nothing is built or timed here.
//
//===----------------------------------------------------------------------===//

#include "hip/Compiler/WinogradKernel.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/Support/FormatVariadic.h>
#include <mlir/IR/BuiltinAttributes.h>

#include <algorithm>
#include <string>

namespace mlir::hip {

bool winogradKernelSupportsArch(llvm::StringRef arch) {
  return arch == "gfx1151" || arch.starts_with("gfx12");
}

WinogradConfig chooseWinogradConfig(int64_t n, int64_t c, int64_t h, int64_t w,
                                    int64_t k) {
  (void)n;
  WinogradConfig config;
  const int64_t spatial = std::min(h, w);
  // From a sweep of the 20 MIGraphX fp16 configurations on gfx1151 over the
  // shapes that the gate admits: fold-at-end with the T store wins most; a
  // narrow output over a large image prefers three output blocks per group
  // and the raw filter; large channel counts prefer eight waves. Every
  // configuration returned here must be one of the instances compiled in
  // lib/Runtime/Kernels/hip/winograd/winograd_conv_nw<waves>.hip.
  if (k <= 32 && spatial >= 256) {
    config.outBlocks = 3;
    config.foldAtEnd = false;
    config.fullTransform = true;
  } else if (std::min(c, k) >= 448) {
    config.waves = 8;
    config.foldAtEnd = false;
    config.fullTransform = true;
  }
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

LogicalResult assignWinogradConfigs(ModuleOp module, llvm::raw_ostream *log,
                                    const WinogradConfig *forced) {
  MLIRContext *ctx = module.getContext();
  Type i64 = IntegerType::get(ctx, 64);
  llvm::StringSet<> logged;
  module.walk([&](WinogradConvOp op) {
    auto x = cast<ShapedType>(op.getInput().getType()).getShape();
    const int64_t k = cast<ShapedType>(op.getWeights().getType()).getDimSize(0);
    // hip-winograd-conv already set the configuration of a conv that a
    // Winograd table row decided (waves != 0); the rest take the rule's.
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
      config = chooseWinogradConfig(x[0], x[1], x[2], x[3], k);
    }
    // A forced configuration is a runtime-shape instance.
    if (forced)
      op.setSpecializedAttr(BoolAttr::get(ctx, false));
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
        "kw={9} sk={10} fe={11} ft={12} spec={13}",
        x[0], x[1], x[2], x[3], k, op.getBias() ? "true" : "false",
        op.getActivation(), op.getAlpha().convertToDouble(), config.waves,
        config.outBlocks, config.channelSplit, config.foldAtEnd ? 1 : 0,
        config.fullTransform ? 1 : 0, op.getSpecialized() ? 1 : 0);
    if (logged.insert(line).second)
      *log << line << "\n";
  });
  return success();
}

} // namespace mlir::hip
