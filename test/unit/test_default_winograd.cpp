/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/Dialect/Hip/Transforms/DefaultFlowWinogradParams.h"
#include "hip/Dialect/Hip/Transforms/WinogradConfig.h"

#include <cstdio>

int main() {
  using namespace mlir::hip;
  if (!isValidDefaultWinogradGate("default") ||
      !isValidDefaultWinogradGate("none") ||
      isValidDefaultWinogradGate("rocmlir")) {
    std::fprintf(stderr, "default gate name mismatch\n");
    return 1;
  }

  for (int n : {1, 2, 3})
    for (int c : {3, 512, 1023, 1024, 1280})
      for (int k : {512, 1023, 1024, 1280})
        for (int h : {8, 15, 16, 17, 254, 256})
          for (int w : {2, 15, 16, 17}) {
            const ConvShape shape{c, k, h, w, n};
            const int tiles = ((h + 1) / 2) * ((w + 1) / 2);
            const bool direct = c >= 1024 && k >= 1024 && n * tiles < 128;
            if (defaultWinogradGate(shape) == direct ||
                convFeature(shape, ConvFeature::Tiles) != tiles) {
              std::fprintf(stderr, "gate mismatch: %dx%dx%dx%d -> %d\n", n, c,
                           h, w, k);
              return 1;
            }
          }

  // Keep the two direct cases distinct from other convolutions with the same
  // minimum channel count, pixel count or number of batch tiles.
  struct GateCase {
    int n, c, h, w, k;
    bool winograd;
  };
  const GateCase cases[] = {
      {2, 2560, 16, 16, 1280, false},
      {2, 2560, 32, 32, 1280, false},
      {2, 1920, 16, 16, 1280, true},
      {2, 1920, 32, 32, 1280, true},
      {2, 2561, 16, 16, 1280, true},
      {2, 2560, 32, 32, 1281, true},
      {2, 1280, 16, 16, 2560, true},
      {2, 2560, 8, 32, 1280, true},
      {2, 2560, 32, 31, 1280, true},
      {1, 2560, 16, 32, 1280, true},
      {2, 2560, 24, 24, 1280, true},
      {3, 2560, 16, 16, 1280, true},
      {1, 2560, 32, 32, 1280, true},
      {1, 2560, 16, 16, 1280, false}, // Original small-tile rule.
  };
  for (const auto &[n, c, h, w, k, winograd] : cases) {
    if (defaultWinogradGate({c, k, h, w, n}) != winograd) {
      std::fprintf(stderr, "gate mismatch: %dx%dx%dx%d -> %d\n", n, c, h, w, k);
      return 1;
    }
  }

  // With C = 1, K = 89478485 fits without slack but not with it.
  if (!winogradFilterFits(89478484, 1) || winogradFilterFits(89478485, 1) ||
      winogradFilterFits(10240, 10240) || winogradFilterFits(INT64_MAX, 2)) {
    std::fprintf(stderr, "linear filter byte range mismatch\n");
    return 1;
  }

  if (selectWinogradConfig(1, 1000, 1499, kDefaultEightWaveWork).waves != 4 ||
      selectWinogradConfig(2, 1000, 750, kDefaultEightWaveWork).waves != 8) {
    std::fprintf(stderr, "default wave threshold mismatch\n");
    return 1;
  }
  return 0;
}
