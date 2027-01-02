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
inline constexpr char kDefaultWinogradFit[] = "default-v3";
inline constexpr int64_t kDefaultEightWaveWork = 1500000;

inline bool isValidDefaultWinogradGate(std::string_view gate) {
  return gate == "default" || gate == "none";
}

inline bool defaultWinogradGate(const ConvShape &shape) {
  // MinSide and Pixels fix both sides of a square, so BatchTiles then fixes
  // N. Keep the measured direct wins local to those exact shapes.
  const auto directSquare = [](int64_t side) -> Clause {
    const ConvShape target{2560, 1280, side, side, 2};
    const auto exact = [&](ConvFeature feature) {
      const int64_t value = convFeature(target, feature);
      return within(feature, value, value);
    };
    return {{exact(ConvFeature::InC), exact(ConvFeature::OutC),
             exact(ConvFeature::MinSide), exact(ConvFeature::Pixels),
             exact(ConvFeature::BatchTiles)},
            ClauseVerdict::Direct};
  };
  static const ClauseList gate{
      {{{atLeast(ConvFeature::MinC, 1024), below(ConvFeature::BatchTiles, 128)},
        ClauseVerdict::Direct},
       directSquare(16),
       directSquare(32)},
      ClauseVerdict::Winograd};
  return evalClauseList(gate, shape) == ClauseVerdict::Winograd;
}

} // namespace mlir::hip
#endif
