/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DIALECT_HIP_TRANSFORMS_DEFAULTFLOWWINOGRADPARAMS_H
#define HIP_DIALECT_HIP_TRANSFORMS_DEFAULTFLOWWINOGRADPARAMS_H

#include "hip/Dialect/Hip/Transforms/WinogradGate.h"

#include <string_view>

namespace mlir::hip {

// Bump the fit when either the gate or the instance rule changes.
inline constexpr char kDefaultWinogradFit[] = "default-v2";
inline constexpr int64_t kDefaultEightWaveWork = 1500000;

inline bool isValidDefaultWinogradGate(std::string_view gate) {
  return gate == "default" || gate == "none";
}

inline bool defaultWinogradGate(const ConvShape &shape) {
  static const ClauseList gate{
      {{{atLeast(ConvFeature::MinC, 1024), below(ConvFeature::BatchTiles, 128)},
        ClauseVerdict::Direct}},
      ClauseVerdict::Winograd};
  return evalClauseList(gate, shape) == ClauseVerdict::Winograd;
}

} // namespace mlir::hip
#endif
