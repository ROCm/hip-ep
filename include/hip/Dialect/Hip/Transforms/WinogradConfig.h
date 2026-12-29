/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DIALECT_HIP_TRANSFORMS_WINOGRADCONFIG_H
#define HIP_DIALECT_HIP_TRANSFORMS_WINOGRADCONFIG_H

#include <cstdint>

namespace mlir::hip {

/// A kernel configuration. The kernels have one output block and no channel
/// split; the compiled instances (lib/Runtime/Kernels/hip/winograd) are
/// 4,1,0 and 8,1,0 (waves, foldAtEnd, fullTransform). The runtime rejects
/// any other.
struct WinogradConfig {
  int64_t waves = 4;          // waves per workgroup
  bool foldAtEnd = true;      // output transform once, after the c loop
  bool fullTransform = false; // read the raw filter g, not T = G g
};

inline WinogradConfig selectWinogradConfig(int64_t n, int64_t c, int64_t k,
                                           int64_t eightWaveWork) {
  return {n * c * k >= eightWaveWork ? 8 : 4, true, false};
}

/// Whether a residual-class instance (the instances of the residual, of the
/// channels-last store and load and of the view reads) is compiled for this
/// configuration and \p channels input channels: fold-at-end with the T
/// store, 4 waves for any C, 8 waves for C a multiple of 16.
inline bool hasResidualClassInstance(int64_t waves, bool foldAtEnd,
                                     bool fullTransform, int64_t channels) {
  return foldAtEnd && !fullTransform &&
         (waves == 4 || (waves == 8 && channels % 16 == 0));
}

// Like the launcher, bound signed byte offsets using the larger T store
// (12 fp16 coefficients per padded channel pair, versus 9 for raw g).
inline bool winogradFilterFits(int64_t k, int64_t c) {
  if (k <= 0 || c <= 0)
    return false;
  constexpr int64_t maxBlocks = INT32_MAX / (16 * 16 * 12 * 2);
  return (k - 1) / 16 + 1 <= maxBlocks / ((c - 1) / 16 + 1);
}

} // namespace mlir::hip
#endif
