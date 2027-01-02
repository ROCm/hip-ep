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

#include <llvm/Support/raw_ostream.h>

#include "hip/RocMlir/Transforms/ConvLayoutParams.h"

#include <cstdint>

namespace mlir::hip {

/// Whether hip.winograd_conv is used for `arch` (gfx1151, gfx1170-gfx1172
/// and the gfx12 parts; on by default where the arch's parameter set says
/// so: gfx1151, gfx1200 and gfx1201; opt-in on gfx117x). CI runs the kernels
/// on gfx1151 only.
bool winogradKernelSupportsArch(llvm::StringRef arch);

/// Whether the fp32 kernel, which needs no WMMA, exists for `arch`:
/// gfx1150-gfx1153, gfx1170-gfx1172, gfx1200 and gfx1201
/// (lib/Runtime/Kernels/CMakeLists.txt). gfx1150, gfx1152 and gfx1153 have it
/// without the fp16 kernels.
bool winogradF32KernelSupportsArch(llvm::StringRef arch);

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
/// lib/RocMlir/Transforms/WinogradConv.cpp) admitted. 4,1,0 (four waves,
/// fold-at-end, T store) by default; 8,1,0 when N * C * K is at least the
/// eightWaveWork of the arch's parameter set. Always one of the compiled
/// instances.
WinogradConfig pickWinogradInstance(const ConvLayoutParams &params, int64_t n,
                                    int64_t c, int64_t k, int64_t h, int64_t w);

/// Record the configuration and the input guard of every fp16
/// hip.winograd_conv in `module` (an fp32 one has neither): the configuration
/// already on the op (waves != 0), else pickWinogradInstance with \p params; a
/// residual conv takes a residual instance. Every op may run its shape-class
/// instance (`shape_class`); with \p oddClass a channels-first conv with an odd
/// H or W in the odd class may run the odd-class instance (`odd_class`). With
/// `log`, one "[winograd] config" line per distinct conv (shape and epilogue).
void assignWinogradConfigs(ModuleOp module, const ConvLayoutParams &params,
                           bool oddClass, llvm::raw_ostream *log);

} // namespace mlir::hip

#endif // HIP_COMPILER_WINOGRADKERNEL_H
