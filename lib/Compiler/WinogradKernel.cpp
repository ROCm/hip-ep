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

bool winogradF32KernelSupportsArch(llvm::StringRef arch) {
  static constexpr llvm::StringLiteral kArchs[] = {
      "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1170",
      "gfx1171", "gfx1172", "gfx1200", "gfx1201"};
  return llvm::is_contained(kArchs, arch);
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
  WinogradConfig config;
  config.waves = winogradWaves(params, n, c, k);
  return config;
}

namespace {

// Whether `c` has a residual instance for `channels` input channels:
// 4,1,0 for any C, 8,1,0 for C a multiple of 16 (the residual shape class is
// WinogradConvOp::isResidualClass).
bool hasResidualInstance(const WinogradConfig &c, int64_t channels) {
  return hasResidualClassInstance(c.waves, c.foldAtEnd, c.fullTransform,
                                  channels);
}

// A residual conv's configuration: `c` when it has a residual instance, else
// 4,1,0, the one the runtime falls back to for the T store. Only a residual
// conv and the odd class reach the fallback: a conv takes a layout or view
// form only with a residual instance for its own configuration
// (winogradFormKeepsInstance, where the form is decided).
WinogradConfig residualConfig(const WinogradConfig &c, int64_t channels) {
  return hasResidualInstance(c, channels) ? c : WinogradConfig{};
}

} // namespace

void assignWinogradConfigs(ModuleOp module, const ConvLayoutParams &params,
                           bool oddClass, llvm::raw_ostream *log) {
  MLIRContext *ctx = module.getContext();
  Type i64 = IntegerType::get(ctx, 64);
  llvm::StringSet<> logged;
  unsigned convs = 0, inputNhwc = 0, outputNhwc = 0, inputView = 0;
  int64_t f32Convs = 0, f32StoreBytes = 0;
  module.walk([&](WinogradConvOp op) {
    if (op.isF32()) { // one kernel, no configuration and no guard
      auto w = cast<ShapedType>(op.getWeights().getType());
      ++f32Convs;
      f32StoreBytes += winogradF32StoreBytes(w.getDimSize(1), w.getDimSize(0));
      return;
    }
    ++convs;
    inputNhwc += op.getInputNhwc() ? 1 : 0;
    outputNhwc += op.getOutputNhwc() ? 1 : 0;
    // [N, C, H, W] of the input, however it is stored.
    SmallVector<int64_t, 4> x = op.getConvInputShape();
    inputView += op.getInputView() != "none" ? 1 : 0;
    const int64_t k = cast<ShapedType>(op.getWeights().getType()).getDimSize(0);
    // A configuration already on the op (waves != 0) stays; the rest take
    // the rule's.
    WinogradConfig config;
    if (op.getWaves() != 0) {
      config.waves = op.getWaves();
      config.foldAtEnd = op.getFoldAtEnd();
      config.fullTransform = op.getFullTransform();
    } else {
      config = pickWinogradInstance(params, x[0], x[1], k, x[2], x[3]);
    }
    // A residual conv runs a residual instance. The channels-last store and
    // load and the odd class have instances for the same configurations.
    const bool odd = x[2] % 2 != 0 || x[3] % 2 != 0;
    const bool oddInstance =
        oddClass && odd && !op.getResidual() &&
        WinogradConvOp::isLayoutClass(static_cast<bool>(op.getBias()), k);
    if (op.getResidual() || op.getOutputNhwc() || op.getInputNhwc() ||
        op.getInputView() != "none" || oddInstance)
      config = residualConfig(config, x[1]);
    if (oddInstance)
      op.setOddClassAttr(BoolAttr::get(ctx, true));
    op.setShapeClassAttr(BoolAttr::get(ctx, true));
    op.setWavesAttr(IntegerAttr::get(i64, config.waves));
    op.setFoldAtEndAttr(BoolAttr::get(ctx, config.foldAtEnd));
    op.setFullTransformAttr(BoolAttr::get(ctx, config.fullTransform));
    op.setInputGuardBytesAttr(
        IntegerAttr::get(i64, hipdnn::abi::kWinogradInputGuardBytes));
    if (!log)
      return;
    std::string line = llvm::formatv(
        "[winograd] config {0}x{1}x{2}x{3}->{4} {5} {6} {7:f2}: nw={8} "
        "fe={9} ft={10}",
        x[0], x[1], x[2], x[3], k, op.getBias() ? "true" : "false",
        op.getActivation(), op.getAlpha().convertToDouble(), config.waves,
        config.foldAtEnd ? 1 : 0, config.fullTransform ? 1 : 0);
    if (logged.insert(line).second)
      *log << line << "\n";
  });
  if (log && convs)
    *log << llvm::formatv("[winograd] layout: {0} convs, {1} input_nhwc, {2} "
                          "output_nhwc, {3} input_view\n",
                          convs, inputNhwc, outputNhwc, inputView);
  if (log && f32Convs)
    *log << llvm::formatv("[winograd] f32: {0} convs, filter stores {1} KiB\n",
                          f32Convs, f32StoreBytes / 1024);
}

} // namespace mlir::hip
