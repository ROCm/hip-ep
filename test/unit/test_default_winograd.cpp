/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/Dialect/Hip/Transforms/DefaultFlowWinogradParams.h"
#include "hip/Dialect/Hip/Transforms/WinogradConfig.h"

#include <cstdio>

int main() {
  using namespace mlir::hip;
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
