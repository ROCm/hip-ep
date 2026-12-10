/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- WinogradKernel.h - Configure hip.winograd_conv kernels ---*- C++ -*-===//
//
// The Winograd F(2x2, 3x3) conv kernels come from the vendored MIGraphX kernel
// template (third_party/migraphx), compiled ahead of time into
// custom_kernels_<arch> with the shape as kernel arguments, one instance per
// configuration. The compiler only picks each conv's configuration.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_COMPILER_WINOGRADKERNEL_H
#define HIP_COMPILER_WINOGRADKERNEL_H

#include "hip/artifact_abi.h"

#include <mlir/IR/BuiltinOps.h>
#include <mlir/Support/LogicalResult.h>

#include <llvm/Support/raw_ostream.h>

#include <cstdint>
#include <string>

namespace mlir::hip {

/// Whether hip.winograd_conv is used for `arch` (gfx1151 and the gfx12
/// family).
bool winogradKernelSupportsArch(llvm::StringRef arch);

/// Tuning parameters of the MIGraphX kernel template
/// (winograd_conv_f23_wmma<NW, CB, KW, SK, FE, FT, ...>).
struct WinogradConfig {
  int64_t waves = 4;          // NW: waves per workgroup
  int64_t channelBlock = 16;  // CB: input channels per WMMA K step
  int64_t outBlocks = 1;      // KW: 16-wide output-channel blocks per group
  int64_t channelSplit = 1;   // SK: waves that split the channel sum
  bool foldAtEnd = true;      // FE: output transform once, after the c loop
  bool fullTransform = false; // FT: read the raw filter g, not T = G g
};

/// Bytes before and after the input that the kernel may read
/// (MIGRAPHX_WINOGRAD_X_GUARD_BYTES in lib/Runtime/Kernels/hip/winograd). The
/// kernel's edge loads reach at most 2 bytes before and 4 bytes after the
/// input, so it must be at least 4; 16 is a round margin. The guard only
/// shifts the descriptor base and every offset by the same amount, so load
/// alignment does not depend on it. assignWinogradConfigs stores it as the
/// op's input_guard_bytes. The value lives in hip/artifact_abi.h so the
/// runtime can check its pool slack against it.
inline constexpr int64_t kWinogradInputGuardBytes =
    hipdnn::abi::kWinogradInputGuardBytes;

/// The configuration used for an [N, C, H, W] -> [N, K, H, W] conv. Always one
/// of the compiled instances.
WinogradConfig chooseWinogradConfig(int64_t n, int64_t c, int64_t h, int64_t w,
                                    int64_t k);

/// Parse "waves,out_blocks,channel_split,fold_at_end,full_transform" (the
/// HIPDNN_EP_WINOGRAD_CONFIG override, e.g. "8,1,1,0,1"). Whether the
/// configuration was compiled is checked at run time, not here.
bool parseWinogradConfig(llvm::StringRef text, WinogradConfig &config);

/// A timed configuration replaces the rule's pick only when it is faster by
/// more than this fraction (timing noise must not flip picks).
inline constexpr double kWinogradTuneMargin = 0.03;

struct WinogradAssignOptions {
  /// The target arch (names the kernel library the tuning loads).
  std::string arch;
  /// Run every conv with this runtime-shape instance (and no specialized
  /// one); null: the table row's or the rule's configuration.
  const WinogradConfig *forced = nullptr;
  /// Allow the shape-class instances (`shape_class`).
  bool shapeClass = true;
  /// Time the compiled instances on the device for the convs whose
  /// configuration no table row fixed (waves 0, the shape rule's convs), and
  /// keep the fastest when it beats the rule's pick by more than 3%.
  bool tune = false;
};

/// Record the configuration and the input guard of every hip.winograd_conv in
/// `module`: `forced` when given (which also clears `specialized`), else the
/// configuration a Winograd table row already set (waves != 0), else
/// chooseWinogradConfig, or with `tune` the timed pick for those. With `log`,
/// one "[winograd] config" line per distinct conv (shape and epilogue), and the
/// tuning times.
LogicalResult assignWinogradConfigs(ModuleOp module, llvm::raw_ostream *log,
                                    const WinogradAssignOptions &options);

} // namespace mlir::hip

#endif // HIP_COMPILER_WINOGRADKERNEL_H
