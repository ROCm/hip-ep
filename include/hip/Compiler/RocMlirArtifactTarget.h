/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Dependency-free so the level-1 pass and the custom op can both include it
// without pulling in MLIR or rocMLIR headers.

#ifndef HIP_COMPILER_ROCMLIRARTIFACTTARGET_H
#define HIP_COMPILER_ROCMLIRARTIFACTTARGET_H

#include <cstdint>
#include <string>

namespace hip::compiler {

/// What CompilerDriver would embed rocMLIR code objects for right now, or ""
/// when the rocMLIR path is off (HIPDNN_EP_ROCMLIR unset/0, or a build without
/// ENABLE_ROCMLIRTRITON).
///
/// The string is the GPU arch, plus `+autotune=<space>` when benchmarking is
/// on, and `+attention` (`+attention-f32=<bytes>` with an f32 cutoff) when
/// attention merges. There is no `+lut=` suffix, whether or not the shipped
/// problem-cache LUT was consulted. The model cache / EPContext identity is derived
/// from the graph alone, so an artifact that carries an arch-specific HSACO
/// could otherwise be reused on a different GPU, or after HIPDNN_EP_ROCMLIR
/// or the autotune space changes. The level-1 pass records this value and the
/// custom op refuses a mismatch.
std::string rocMlirArtifactTarget();

/// rocMlirArtifactTarget() with the compute-unit count taken from \p numCU
/// instead of the device (resolveRocMlirNumCU). \p numCU is called only when
/// the rocMLIR path is on, so the device is not queried otherwise. Lets the
/// target string be tested without a GPU.
std::string rocMlirArtifactTargetFor(int64_t (*numCU)());

} // namespace hip::compiler

#endif // HIP_COMPILER_ROCMLIRARTIFACTTARGET_H
