/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/Dialect/Hip/Transforms/DefaultFlowWinogradParams.h"
#include "hip/Dialect/Hip/Transforms/WinogradConfig.h"
#include "hip_custom_kernels.h"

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

  for (int k : {1, 16, 17, 5592400, 5592401, 10000000})
    for (int c : {4, 16, 17, 512, 1024})
      if (winogradFilterFits(k, c) !=
          (hip_winograd_f23_store_bytes(k, c, 0) <= INT32_MAX)) {
        std::fprintf(stderr, "filter range mismatch: K=%d C=%d\n", k, c);
        return 1;
      }

  if (selectWinogradConfig(1, 1000, 1499, kDefaultEightWaveWork).waves != 4 ||
      selectWinogradConfig(2, 1000, 750, kDefaultEightWaveWork).waves != 8) {
    std::fprintf(stderr, "default wave threshold mismatch\n");
    return 1;
  }
  return 0;
}
