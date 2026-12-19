/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GPU-free check of the Winograd gate and the channels-last load rule
// (WinogradGate.h): one shape per branch and both sides of each edge, for the
// gate without the channels-last layout (unchanged) and with it.

#include "hip/Dialect/Hip/Transforms/WinogradGate.h"

#include <cstdint>
#include <cstdio>

namespace {

int g_failures = 0;

void expectGate(int64_t c, int64_t k, int64_t h, int64_t w, bool channelsLast,
                bool want) {
  const bool got = mlir::hip::winogradGate(c, k, h, w, channelsLast);
  std::printf("[%s] gate %s %lldx%lld@%lldx%lld: %d\n",
              got == want ? " OK " : "FAIL",
              channelsLast ? "channels-last " : "channels-first",
              static_cast<long long>(c), static_cast<long long>(k),
              static_cast<long long>(h), static_cast<long long>(w), want);
  g_failures += got != want;
}

void expectLoad(int64_t c, int64_t k, int64_t h, int64_t w, bool want) {
  const bool got = mlir::hip::winogradNhwcLoadAdmits(
      mlir::hip::kWinogradNhwcLoadGfx1151, c, k, h, w);
  std::printf("[%s] load %lldx%lld@%lldx%lld: %d\n",
              got == want ? " OK " : "FAIL", static_cast<long long>(c),
              static_cast<long long>(k), static_cast<long long>(h),
              static_cast<long long>(w), want);
  g_failures += got != want;
}

} // namespace

int main() {
  // Without the layout: the rule as it was, one point per branch.
  expectGate(64, 64, 72, 84, false, true);
  expectGate(512, 512, 16, 16, false, false);  // minC >= 511, side <= 32
  expectGate(8, 32, 64, 64, false, false);     // few input channels
  expectGate(504, 1392, 16, 16, false, false); // C * K >= 700000
  expectGate(504, 1384, 16, 16, false, true);
  expectGate(224, 224, 32, 32, false, true);
  expectGate(224, 224, 40, 40, false, false); // minC >= 224, side 33..47
  expectGate(256, 320, 64, 64, false, true);  // K in 288..384, side >= 48
  expectGate(256, 256, 64, 64, false, false);
  expectGate(128, 128, 136, 136, false, false); // minC >= 128, side >= 128
  expectGate(120, 120, 136, 136, false, true);
  expectGate(192, 192, 144, 168, false, false);

  // With the layout: the mid bands are Winograd.
  expectGate(224, 224, 40, 40, true, true);
  expectGate(224, 224, 48, 48, true, true);
  expectGate(400, 400, 48, 48, true, true);
  expectGate(256, 256, 64, 64, true, true);
  expectGate(256, 256, 72, 84, true, true);
  expectGate(128, 128, 136, 136, true, true);
  expectGate(128, 128, 144, 168, true, true);
  expectGate(192, 192, 144, 168, true, true);
  expectGate(64, 64, 72, 84, true, true);
  expectGate(80, 80, 1152, 1344, true, true);
  // 511 channels and above: direct at every size.
  expectGate(504, 504, 32, 32, true, true);
  expectGate(512, 512, 32, 32, true, false);
  expectGate(512, 512, 36, 42, true, false);
  expectGate(512, 1024, 14, 14, true, false);
  expectGate(512, 256, 26, 26, true, true); // minC decides
  // Unchanged edges.
  expectGate(8, 32, 64, 64, true, false);
  expectGate(504, 1384, 16, 16, true, true);
  expectGate(504, 1392, 16, 16, true, false);
  // Half a work group of tiles or less: direct.
  expectGate(480, 480, 10, 10, true, false); // 25 tiles
  expectGate(256, 256, 8, 16, true, false);  // 32 tiles
  expectGate(256, 256, 14, 14, true, true);  // 49 tiles
  expectGate(456, 456, 12, 20, true, true);  // 60 tiles
  expectGate(256, 256, 6, 22, true, true);   // 33 tiles
  // An odd side: direct up to side 36, above it the channels-first verdict.
  expectGate(96, 96, 35, 35, true, false);
  expectGate(480, 480, 9, 9, true, false);
  expectGate(456, 456, 12, 21, true, false);
  expectGate(96, 96, 36, 36, true, true);
  expectGate(64, 64, 71, 84, true, true);
  expectGate(192, 192, 143, 168, true, false);
  // Channels that do not fill the 8-wide loads: the channels-first verdict.
  expectGate(51, 80, 576, 672, true, true);
  expectGate(132, 132, 144, 168, true, false);
  expectGate(136, 136, 144, 168, true, true);

  // The load rule: up to 48 channels at every size.
  expectLoad(32, 32, 576, 672, true);
  expectLoad(48, 48, 144, 168, true);
  expectLoad(56, 56, 144, 168, false);
  // Above 48 channels: small images only.
  expectLoad(128, 256, 52, 52, true);
  expectLoad(64, 64, 56, 56, false);
  expectLoad(456, 456, 12, 20, true);
  expectLoad(360, 360, 18, 18, true);
  expectLoad(256, 256, 64, 64, false);
  expectLoad(72, 72, 144, 144, false);
  expectLoad(64, 64, 26, 104, true); // 2704 pixels
  expectLoad(64, 64, 26, 106, false);
  // C * K below 2^18.
  expectLoad(504, 504, 32, 32, true);
  expectLoad(512, 512, 32, 32, false);
  expectLoad(504, 1384, 16, 16, false);
  // A rule of zeros never loads; a channel limit alone has no size part.
  g_failures += mlir::hip::winogradNhwcLoadAdmits({}, 8, 8, 4, 4);
  g_failures += mlir::hip::winogradNhwcLoadAdmits({64, 0, 0}, 72, 72, 4, 4);
  g_failures +=
      !mlir::hip::winogradNhwcLoadAdmits({64, 0, 0}, 64, 64, 400, 400);

  if (g_failures) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("all checks passed\n");
  return 0;
}
