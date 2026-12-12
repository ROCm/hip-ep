/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- WinogradKernel.h - Configure hip.winograd_conv kernels ---*- C++ -*-===//
//
// The Winograd F(2x2, 3x3) conv kernels (lib/Runtime/Kernels/hip/winograd)
// are compiled ahead of time into custom_kernels_<arch> with the shape as
// kernel arguments, one instance per configuration. The compiler only picks
// each conv's configuration.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_COMPILER_WINOGRADKERNEL_H
#define HIP_COMPILER_WINOGRADKERNEL_H

#include <mlir/IR/BuiltinOps.h>
#include <mlir/Support/LogicalResult.h>

#include <llvm/Support/raw_ostream.h>

#include <cstdint>
#include <string>

namespace mlir::hip {

/// Whether hip.winograd_conv is used for `arch` (gfx1151; the gfx12
/// family is opt-in and untested).
bool winogradKernelSupportsArch(llvm::StringRef arch);

/// A kernel configuration. The kernels have one output block and no channel
/// split; the compiled instances (lib/Runtime/Kernels/hip/winograd) are
/// 4,1,0 and 8,1,0 (waves, foldAtEnd, fullTransform). The runtime rejects
/// any other.
struct WinogradConfig {
  int64_t waves = 4;          // waves per workgroup
  bool foldAtEnd = true;      // output transform once, after the c loop
  bool fullTransform = false; // read the raw filter g, not T = G g
};

/// The shape rule: the compiled instance that runs an [N, C, H, W] ->
/// [N, K, H, W] conv that the gate (isProfitable in
/// lib/Dialect/Hip/Transforms/WinogradConv.cpp) admitted. 4,1,0 (four waves,
/// fold-at-end, T store) by default; 8,1,0 when N * C * K >= 1.5M. Always
/// one of the compiled instances. Kept as one function so it can be refit
/// from new timings.
WinogradConfig pickWinogradInstance(int64_t n, int64_t c, int64_t k, int64_t h,
                                    int64_t w);

/// Parse "waves,fold_at_end,full_transform" (the HIPDNN_EP_WINOGRAD_CONFIG
/// override, e.g. "8,1,0"). full_transform 1 is rejected: no raw-filter
/// instance is compiled. Whether another configuration was compiled is
/// checked at run time, not here.
bool parseWinogradConfig(llvm::StringRef text, WinogradConfig &config);

struct WinogradAssignOptions {
  /// Run every conv with this runtime-shape instance; null: the rule's.
  const WinogradConfig *forced = nullptr;
  /// Allow the shape-class instances (`shape_class`).
  bool shapeClass = true;
};

/// Record the configuration and the input guard of every hip.winograd_conv in
/// `module`: `forced` when given, else the configuration already on the op
/// (waves != 0), else pickWinogradInstance. With `log`, one
/// "[winograd] config" line per distinct conv (shape and epilogue).
LogicalResult assignWinogradConfigs(ModuleOp module, llvm::raw_ostream *log,
                                    const WinogradAssignOptions &options);

} // namespace mlir::hip

#endif // HIP_COMPILER_WINOGRADKERNEL_H
